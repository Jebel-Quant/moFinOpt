# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Tests for the worst realisation, first lower partial moment and Gini mean difference (#149)."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable

import mosek.fusion as mf
import numpy as np
import pytest

from mofinopt import constraint, objective, optimize, risk
from mofinopt._problem import Problem, _sorting_network

ASSETS = ("a", "b", "c", "d")
LONG_ONLY = [constraint.LongOnly(), constraint.FullyInvested()]
MU = np.array([0.004, 0.006, 0.008, 0.012])


def _scenarios(t: int = 60, n: int = 4, seed: int = 3) -> np.ndarray:
    """Simulated returns: a common shock plus asset noise, riskier assets earning more."""
    rng = np.random.default_rng(seed)
    market = rng.standard_t(4, size=(t, 1)) * 0.02
    noise = rng.normal(size=(t, n)) * np.linspace(0.01, 0.04, n)
    return MU + market * np.linspace(0.5, 1.5, n) + noise


def _model(probabilities: np.ndarray | None = None) -> risk.ScenarioRiskModel:
    """A labelled scenario model, equally likely scenarios unless ``probabilities`` is given."""
    return risk.ScenarioRiskModel(_scenarios(), probabilities, assets=ASSETS)


def _probabilities(t: int = 60, seed: int = 5) -> np.ndarray:
    """Unequal scenario probabilities."""
    p = np.random.default_rng(seed).uniform(0.5, 1.5, t)
    return p / p.sum()


def _array(weights: dict) -> np.ndarray:
    """Weights in ``ASSETS`` order."""
    return np.array([weights[a] for a in ASSETS])


def _brute_gini(x: np.ndarray, p: np.ndarray) -> float:
    """``sum_{s,k} p_s p_k |x_s - x_k|`` with a double loop."""
    return sum(p[s] * p[k] * abs(x[s] - x[k]) for s, k in itertools.product(range(len(x)), repeat=2))


# --- evaluation ---


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("equal", [True, False], ids=["equal", "unequal"])
def test_evaluators_match_their_definitions(seed: int, equal: bool) -> None:
    """Each evaluator equals a loop over the scenarios, by array or by label, for any probabilities."""
    p = np.full(60, 1 / 60) if equal else _probabilities()
    model = _model(None if equal else p)
    w = np.random.default_rng(seed).normal(size=4)
    x = model.scenarios @ w
    labelled = dict(zip(ASSETS, w, strict=True))
    assert model.worst_realization(w) == pytest.approx(max(-r for r in x), rel=1e-15)
    assert model.worst_realization(labelled) == model.worst_realization(w)
    for target in (None, 0.0, 0.01):
        tau = float(p @ x) if target is None else target
        expected = sum(ps * max(tau - xs, 0.0) for ps, xs in zip(p, x, strict=True))
        assert model.lower_partial_moment(w, target) == pytest.approx(expected, rel=1e-12)
    assert model.gini(w) == pytest.approx(_brute_gini(x, p), rel=1e-12)
    assert model.gini(labelled) == pytest.approx(_brute_gini(x, p), rel=1e-12)


def test_known_identities() -> None:
    """LPM below the mean is half the MAD; the Gini of equal probabilities is (T-1)/T of skfolio's unbiased one."""
    model = _model()
    w = np.array([0.1, 0.2, 0.3, 0.4])
    assert model.lower_partial_moment(w) == pytest.approx(model.mad(w) / 2, rel=1e-12)
    x = model.scenarios @ w
    t = x.size
    unbiased = np.abs(x[:, None] - x[None, :]).sum() / (t * (t - 1))
    assert model.gini(w) == pytest.approx(unbiased * (t - 1) / t, rel=1e-12)


def test_gini_with_ties_and_zero_probabilities() -> None:
    """Tied returns and scenarios of probability zero are handled like the pairwise sum."""
    scenarios = np.array([[0.01], [0.01], [-0.02], [0.03], [0.01]])
    p = np.array([0.2, 0.3, 0.0, 0.4, 0.1])
    model = risk.ScenarioRiskModel(scenarios, p)
    assert model.gini([1.0]) == pytest.approx(_brute_gini(scenarios[:, 0], p), rel=1e-12)
    assert model.worst_realization([1.0]) == pytest.approx(0.02)  # probability zero still counts


def test_a_shift_leaves_the_gini_unchanged() -> None:
    """Adding a constant return to every scenario changes nothing, unlike the worst loss."""
    w = np.array([0.25] * 4)
    shifted = risk.ScenarioRiskModel(_scenarios() + 0.01, assets=ASSETS)
    assert shifted.gini(w) == pytest.approx(_model().gini(w), rel=1e-12)
    assert shifted.worst_realization(w) == pytest.approx(_model().worst_realization(w) - 0.01, rel=1e-12)


def test_lower_partial_moment_target_is_checked() -> None:
    """A non-finite target is refused by the evaluator, the limit and both objectives."""
    model = _model()
    with pytest.raises(ValueError, match="lower_partial_moment: target must be a finite return"):
        model.lower_partial_moment([0.25] * 4, target=math.nan)
    with pytest.raises(ValueError, match="max_lower_partial_moment: target must be a finite return"):
        model.max_lower_partial_moment(0.01, target=math.inf)
    with pytest.raises(ValueError, match="MinimizeLowerPartialMoment: target must be a finite return"):
        objective.MinimizeLowerPartialMoment(target=math.nan)
    with pytest.raises(ValueError, match="MeanLowerPartialMoment: target must be a finite return"):
        objective.MeanLowerPartialMoment(MU, target=math.nan)
    with pytest.raises(ValueError, match="MeanLowerPartialMoment: risk_aversion must be finite and non-negative"):
        objective.MeanLowerPartialMoment(MU, risk_aversion=-1.0)


@pytest.mark.parametrize("method", ["max_lower_partial_moment", "max_gini"])
@pytest.mark.parametrize("limit", [0.0, -0.1, math.inf, math.nan])
def test_limits_must_be_positive(method: str, limit: float) -> None:
    """The LPM and Gini limits need a positive, finite value."""
    with pytest.raises(ValueError, match=f"{method}: limit must be positive and finite"):
        getattr(_model(), method)(limit)


@pytest.mark.parametrize("limit", [math.inf, -math.inf, math.nan])
def test_worst_realization_limit_must_be_finite(limit: float) -> None:
    """The worst-loss limit may be negative, but not infinite."""
    with pytest.raises(ValueError, match="max_worst_realization: limit must be finite"):
        _model().max_worst_realization(limit)


def test_limits_read_like_the_call() -> None:
    """Each limit's repr is the call that made it."""
    model = _model()
    assert repr(model.max_worst_realization(-0.01)) == "ScenarioRiskModel.max_worst_realization(-0.01)"
    assert repr(model.max_gini(0.02)) == "ScenarioRiskModel.max_gini(0.02)"
    assert (
        repr(model.max_lower_partial_moment(0.01, target=0.0))
        == "ScenarioRiskModel.max_lower_partial_moment(0.01, target=0.0)"
    )


def test_gini_optimisation_needs_equal_probabilities() -> None:
    """The sorted form needs ``1/T`` each: the limit refuses at once, the objective when it is built."""
    model = _model(_probabilities())
    with pytest.raises(ValueError, match="max_gini: optimising the Gini mean difference needs equally likely"):
        model.max_gini(0.01)
    with pytest.raises(ValueError, match="gini: optimising the Gini mean difference needs equally likely"):
        optimize(model, objective.MinimizeGini(), LONG_ONLY)


@pytest.mark.parametrize(
    "goal",
    [
        objective.MinimizeWorstRealization(),
        objective.MinimizeLowerPartialMoment(),
        objective.MeanLowerPartialMoment(MU),
        objective.MinimizeGini(),
    ],
)
def test_objectives_need_a_scenario_model(goal: objective.Objective) -> None:
    """Each objective refuses a model without scenarios."""
    covariance = risk.SampleCovariance(np.eye(4) * 0.01)
    with pytest.raises(TypeError, match=rf"{type(goal).__name__} needs a risk\.ScenarioRiskModel"):
        optimize(covariance, goal, LONG_ONLY)


# --- the sorting network and the size of the models ---


@pytest.mark.parametrize("n", [0, 1, 2, 3, 5, 8, 13, 31, 64, 100])
def test_sorting_network_sorts(n: int) -> None:
    """Applying the comparators sorts random inputs (and all 0/1 inputs for small ``n``)."""
    rng = np.random.default_rng(n)
    inputs = [list(rng.normal(size=n)) for _ in range(20)]
    if n <= 13:
        inputs += [list(bits) for bits in itertools.product([0, 1], repeat=n)]  # the 0-1 principle
    network = _sorting_network(n)
    for values in inputs:
        for i, j in network:
            if values[i] > values[j]:
                values[i], values[j] = values[j], values[i]
        assert values == sorted(values)


def _size(model: risk.ScenarioRiskModel, build: Callable[[Problem], object]) -> tuple[int, int]:
    """Rows and variables MOSEK sees after ``build`` on a fresh problem (no solve, no license)."""
    with mf.Model() as m:
        problem = Problem(m, model)
        before = (m.getTask().getnumcon(), m.getTask().getnumvar())
        build(problem)
        build(problem)  # a second request reuses the first
        return m.getTask().getnumcon() - before[0], m.getTask().getnumvar() - before[1]


def test_gini_size_at_t_5000() -> None:
    """At ``T = 5000`` the Gini LP has ``T + 3 C`` rows for ``C ~ T log2(T)^2 / 4`` comparators, not ``T^2 / 2``.

    No exact LP can be ``O(T)``: the Gini mean difference of equally likely scenarios is
    the support function of a permutahedron, whose extension complexity is
    ``Theta(T log T)`` (Goemans 2015). The network gives ``O(T log^2 T)``.
    """
    t = 5000
    model = risk.ScenarioRiskModel(np.random.default_rng(0).normal(size=(t, 3)))
    rows, variables = _size(model, model._gini)
    comparators = len(_sorting_network(t))
    assert comparators <= t * math.ceil(math.log2(t)) ** 2 / 4
    assert rows == t + 3 * comparators
    assert variables == t + 2 * comparators
    assert rows < 0.05 * t * (t - 1) / 2  # under 5% of the pairwise form's rows


def test_linear_measures_are_one_row_per_scenario() -> None:
    """The worst loss and the LPM add ``T`` rows each; the LPM shares its shortfalls with semi_deviation."""
    model = _model()
    t = model.scenarios.shape[0]
    assert _size(model, model._worst_realization) == (t, 1)
    assert _size(model, lambda p: model._lower_partial_moment(p, 0.0)) == (t, t)

    def both(problem: Problem) -> None:
        """Build the LPM and the semi-deviation on the same problem."""
        model._lower_partial_moment(problem, None)
        model._semi_deviation(problem, None)

    assert _size(model, both) == (t, t + 1)  # shortfalls once, plus the cone's bound (a cone, not a row)


# --- optimisation against separate Fusion models ---


def _measure(m: mf.Model, returns: mf.Expression, r: np.ndarray, name: str) -> mf.Expression:
    """The measure ``name`` of the scenario returns ``R x``, written out directly in Fusion."""
    t = r.shape[0]
    if name == "worst":
        v = m.variable(1)
        m.constraint(mf.Expr.add(mf.Expr.repeat(v, t, 0), returns), mf.Domain.greaterThan(0.0))
        return v
    if name == "lpm":
        u = m.variable(t, mf.Domain.greaterThan(0.0))
        m.constraint(mf.Expr.add(u, returns), mf.Domain.greaterThan(0.0))  # target 0
        return mf.Expr.mul(1.0 / t, mf.Expr.sum(u))
    first, second = np.triu_indices(t, k=1)
    a = m.variable(first.size)
    gaps = mf.Expr.sub(returns.pick(first.tolist()), returns.pick(second.tolist()))
    m.constraint(mf.Expr.sub(a, gaps), mf.Domain.greaterThan(0.0))
    m.constraint(mf.Expr.add(a, gaps), mf.Domain.greaterThan(0.0))
    return mf.Expr.mul(2.0 / t**2, mf.Expr.sum(a))


def _reference(r: np.ndarray, name: str, *, limit: float | None = None, target: float | None = None) -> float:
    """Long-only, fully invested. With ``limit``: max ``MU'x`` s.t. measure <= limit; else min measure s.t. return."""
    n = r.shape[1]
    with mf.Model("reference") as m:
        x = m.variable(n, mf.Domain.greaterThan(0.0))
        m.constraint(mf.Expr.sum(x), mf.Domain.equalsTo(1.0))
        returns = m.variable(r.shape[0])
        m.constraint(mf.Expr.sub(returns, mf.Expr.mul(mf.Matrix.dense(r), x)), mf.Domain.equalsTo(0.0))
        measure = _measure(m, returns, r, name)
        if limit is not None:
            m.constraint(measure, mf.Domain.lessThan(limit))
            m.objective(mf.ObjectiveSense.Maximize, mf.Expr.dot(MU, x))
        else:
            m.constraint(mf.Expr.dot(MU, x), mf.Domain.greaterThan(float(target)))
            m.objective(mf.ObjectiveSense.Minimize, measure)
        m.solve()
        return float(m.primalObjValue())


CASES: list[tuple[str, objective.Objective, str, str]] = [
    ("worst", objective.MinimizeWorstRealization(), "worst_realization", "max_worst_realization"),
    ("lpm", objective.MinimizeLowerPartialMoment(target=0.0), "lower_partial_moment", "max_lower_partial_moment"),
    ("gini", objective.MinimizeGini(), "gini", "max_gini"),
]


def _evaluate(model: risk.ScenarioRiskModel, method: str, weights: dict) -> float:
    """The model's evaluator, at target 0 for the LPM."""
    return (
        model.lower_partial_moment(weights, 0.0)
        if method == "lower_partial_moment"
        else getattr(model, method)(weights)
    )


def _limit(model: risk.ScenarioRiskModel, method: str, value: float) -> constraint.Constraint:
    """The model's limit, at target 0 for the LPM."""
    if method == "max_lower_partial_moment":
        return model.max_lower_partial_moment(value, target=0.0)
    return getattr(model, method)(value)


@pytest.mark.usefixtures("mosek_license")
@pytest.mark.parametrize(("name", "goal", "method", "limit_method"), CASES)
def test_minimising_matches_the_reference(name: str, goal: objective.Objective, method: str, limit_method: str) -> None:
    """With a return floor, each objective's optimum matches the Fusion reference, and the bound is exact."""
    model, target = _model(), 0.009
    result = optimize(model, goal, [*LONG_ONLY, constraint.MinReturn(MU, target)])
    expected = _reference(model.scenarios, name, target=target)
    assert _evaluate(model, method, result.weights) == pytest.approx(expected, rel=1e-5)
    assert MU @ _array(result.weights) >= target - 1e-8


@pytest.mark.usefixtures("mosek_license")
@pytest.mark.parametrize(("name", "goal", "method", "limit_method"), CASES)
def test_limit_binds_and_matches_the_reference(
    name: str, goal: objective.Objective, method: str, limit_method: str
) -> None:
    """Between the minimum and the best asset's level the limit binds, and the optimum matches the reference."""
    model = _model()
    unconstrained = optimize(model, objective.MaximizeReturn(MU), LONG_ONLY)
    least = optimize(model, goal, LONG_ONLY)
    value = 0.5 * (_evaluate(model, method, unconstrained.weights) + _evaluate(model, method, least.weights))
    result = optimize(model, objective.MaximizeReturn(MU), [*LONG_ONLY, _limit(model, limit_method, value)])
    assert _evaluate(model, method, result.weights) == pytest.approx(value, rel=1e-5)
    expected = _reference(model.scenarios, name, limit=value)
    assert result.expected_return == pytest.approx(expected, rel=1e-6)


@pytest.mark.usefixtures("mosek_license")
def test_a_negative_worst_loss_limit_requires_every_scenario_to_gain() -> None:
    """``max_worst_realization(-c)`` makes every scenario return at least ``c``, or the problem is infeasible."""
    scenarios = np.array([[0.02, 0.01], [0.01, 0.03], [0.03, 0.02]])
    model = risk.ScenarioRiskModel(scenarios)
    result = optimize(model, objective.MaximizeReturn([0.02, 0.02]), [*LONG_ONLY, model.max_worst_realization(-0.015)])
    assert (scenarios @ np.array(list(result.weights.values()))).min() >= 0.015 - 1e-8


@pytest.mark.usefixtures("mosek_license")
def test_mean_lower_partial_moment_trades_return_for_shortfall() -> None:
    """``MeanLowerPartialMoment`` matches its definition, and more aversion means less shortfall."""
    model = _model()
    levels = []
    for delta in (0.5, 5.0):
        result = optimize(model, objective.MeanLowerPartialMoment(MU, delta), LONG_ONLY)
        w = _array(result.weights)
        levels.append(model.lower_partial_moment(w))
        for other in np.random.default_rng(0).dirichlet(np.ones(4), 50):
            assert MU @ w - delta * levels[-1] >= MU @ other - delta * model.lower_partial_moment(other) - 1e-8
    assert levels[1] < levels[0]


@pytest.mark.usefixtures("mosek_license")
def test_gini_of_one_scenario_is_zero() -> None:
    """A single scenario has no spread: the network is empty and the Gini is 0."""
    model = risk.ScenarioRiskModel([[0.01, 0.02]])
    result = optimize(model, objective.MinimizeGini(), LONG_ONLY)
    assert model.gini(result.weights) == 0.0


@pytest.mark.usefixtures("mosek_license")
def test_measures_combine_in_one_problem() -> None:
    """Minimising the Gini under worst-loss and LPM caps from a feasible portfolio keeps every measure exact."""
    model = _model()
    feasible = np.array([0.0, 0.0, 0.5, 0.5])  # earns 0.010
    worst_cap, lpm_cap = model.worst_realization(feasible), model.lower_partial_moment(feasible)
    limits = [model.max_worst_realization(worst_cap), model.max_lower_partial_moment(lpm_cap)]
    result = optimize(model, objective.MinimizeGini(), [*LONG_ONLY, *limits, constraint.MinReturn(MU, 0.008)])
    w = _array(result.weights)
    assert model.worst_realization(w) <= worst_cap + 1e-8
    assert model.lower_partial_moment(w) <= lpm_cap * (1 + 1e-6)
    assert model.gini(w) <= model.gini(feasible) + 1e-8
