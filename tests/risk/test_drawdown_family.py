# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Tests for the drawdown family on risk.ScenarioRiskModel: average drawdown, CDaR, ulcer index and EDaR (#148)."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable

import mosek.fusion as mf
import numpy as np
import pytest

from mofinopt import constraint, objective, optimize, risk
from mofinopt._problem import Problem

ASSETS = ("a", "b", "c", "d")
LONG_ONLY = [constraint.LongOnly(), constraint.FullyInvested()]
MU = np.array([0.004, 0.006, 0.008, 0.012])


def _scenarios(t: int = 60, n: int = 4, seed: int = 3) -> np.ndarray:
    """Time-ordered simulated returns: a common trend and shock plus asset noise, riskier assets earning more."""
    rng = np.random.default_rng(seed)
    market = rng.standard_t(4, size=(t, 1)) * 0.02
    noise = rng.normal(size=(t, n)) * np.linspace(0.01, 0.04, n)
    return MU + market * np.linspace(0.5, 1.5, n) + noise


def _model() -> risk.ScenarioRiskModel:
    """A labelled scenario model."""
    return risk.ScenarioRiskModel(_scenarios(), assets=ASSETS)


def _array(weights: dict) -> np.ndarray:
    """Weights in ``ASSETS`` order."""
    return np.array([weights[a] for a in ASSETS])


def _loop_drawdowns(returns: np.ndarray) -> list[float]:
    """Each period's drawdown, with a plain loop over the cumulative path from 0."""
    level = peak = 0.0
    out = []
    for r in returns:
        level += r
        peak = max(peak, level)
        out.append(peak - level)
    return out


def _brute_cdar(drawdowns: list[float], confidence: float) -> float:
    """``min_t t + mean(max(D - t, 0)) / (1 - confidence)``; the minimum sits at one of the drawdowns."""
    d = np.array(drawdowns)
    return min(t + np.mean(np.maximum(d - t, 0.0)) / (1.0 - confidence) for t in d)


def _grid_edar(drawdowns: list[float], confidence: float) -> float:
    """``min_z z (log mean exp(D / z) - log(1 - confidence))`` over a fine grid of ``z``."""
    d = np.array(drawdowns)
    worst = d.max()
    best = worst
    for z in np.geomspace(1e-7, 10.0, 200_001):
        best = min(best, worst + z * (np.log(np.mean(np.exp((d - worst) / z))) - np.log(1.0 - confidence)))
    return float(best)


# --- evaluation ---


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_evaluators_match_their_definitions(seed: int) -> None:
    """Every evaluator equals a direct computation on the loop's drawdowns, by array or by label."""
    model = _model()
    w = np.random.default_rng(seed).normal(size=4)
    d = _loop_drawdowns(model.scenarios @ w)
    labelled = dict(zip(ASSETS, w, strict=True))
    assert model.average_drawdown(w) == pytest.approx(np.mean(d), rel=1e-12)
    assert model.average_drawdown(labelled) == pytest.approx(np.mean(d), rel=1e-12)
    assert model.ulcer_index(w) == pytest.approx(math.sqrt(np.mean(np.square(d))), rel=1e-12)
    for confidence in (0.5, 0.9, 0.95):
        assert model.cdar(w, confidence) == pytest.approx(_brute_cdar(d, confidence), rel=1e-10)


@pytest.mark.parametrize("confidence", [0.5, 0.9])
def test_edar_matches_a_grid_search(confidence: float) -> None:
    """The golden-section EDaR agrees with a fine grid over ``z`` and is never above it."""
    model = _model()
    w = np.full(4, 0.25)
    grid = _grid_edar(_loop_drawdowns(model.scenarios @ w), confidence)
    assert model.edar(w, confidence) <= grid + 1e-12
    assert model.edar(w, confidence) == pytest.approx(grid, rel=1e-6)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_measures_are_ordered(seed: int) -> None:
    """Average <= CDaR <= EDaR <= max drawdown; CDaR grows with the confidence and spans average to max."""
    model = _model()
    w = np.random.default_rng(seed).dirichlet(np.ones(4))
    t = model.scenarios.shape[0]
    average, worst = model.average_drawdown(w), model.drawdown(w)
    levels = [0.1, 0.5, 0.8, 0.9, 0.95, 0.99]
    cdars = [model.cdar(w, level) for level in levels]
    assert all(a <= b + 1e-15 for a, b in itertools.pairwise(cdars))
    assert average <= cdars[0] + 1e-15
    assert cdars[-1] <= worst + 1e-15
    for level in levels:
        assert model.cdar(w, level) <= model.edar(w, level) + 1e-12 <= worst + 2e-12
    assert model.cdar(w, 1.0 - 1.0 / t) == pytest.approx(worst, rel=1e-12)
    assert model.cdar(w, 1e-12) == pytest.approx(average, rel=1e-9)
    assert model.ulcer_index(w) >= average  # root mean square >= mean


def test_probabilities_do_not_enter() -> None:
    """Drawdowns are a property of the path: tilting the probabilities changes none of the measures."""
    tilted = np.linspace(1.0, 3.0, 60)
    plain, weighted = _model(), risk.ScenarioRiskModel(_scenarios(), tilted / tilted.sum(), assets=ASSETS)
    w = np.full(4, 0.25)
    for name in ("average_drawdown", "ulcer_index", "cdar", "edar"):
        assert getattr(weighted, name)(w) == getattr(plain, name)(w)


# --- call-site validation ---


@pytest.mark.parametrize("method", ["max_average_drawdown", "max_ulcer_index", "max_cdar", "max_edar"])
@pytest.mark.parametrize("limit", [0.0, -0.1])
def test_limits_must_be_positive(method: str, limit: float) -> None:
    """Drawdowns are never negative, so a limit must be positive."""
    with pytest.raises(ValueError, match=f"{method}: limit must be positive"):
        getattr(_model(), method)(limit)


@pytest.mark.parametrize("method", ["cdar", "edar", "max_cdar", "max_edar"])
@pytest.mark.parametrize("confidence", [0.0, 1.0, 1.5])
def test_confidence_must_be_inside_zero_one(method: str, confidence: float) -> None:
    """The confidence level is checked where the call is written."""
    model = _model()
    args = (np.full(4, 0.25),) if not method.startswith("max_") else (0.05,)
    with pytest.raises(ValueError, match=f"{method}: confidence must be between 0 and 1"):
        getattr(model, method)(*args, confidence)


@pytest.mark.parametrize("cls", [objective.MinimizeCDaR, objective.MinimizeEDaR])
def test_objective_confidence_is_checked(cls: type) -> None:
    """The objectives refuse a confidence outside (0, 1)."""
    with pytest.raises(ValueError, match=f"{cls.__name__}: confidence must be between 0 and 1"):
        cls(1.0)


def test_limits_read_like_the_call() -> None:
    """The reprs name the model, the limit and the confidence."""
    model = _model()
    assert repr(model.max_average_drawdown(0.05)) == "ScenarioRiskModel.max_average_drawdown(0.05)"
    assert repr(model.max_ulcer_index(0.05)) == "ScenarioRiskModel.max_ulcer_index(0.05)"
    assert repr(model.max_cdar(0.05)) == "ScenarioRiskModel.max_cdar(0.05, confidence=0.95)"
    assert repr(model.max_edar(0.05, 0.9)) == "ScenarioRiskModel.max_edar(0.05, confidence=0.9)"


def test_measures_share_the_running_maxima() -> None:
    """Every measure builds on one set of T running maxima, and each is built once."""
    model = _model()
    t = model.scenarios.shape[0]
    with mf.Model("shared") as m:
        problem = Problem(m, model)
        start = m.getTask().getnumvar()
        first = model._drawdown(problem)
        assert model._drawdown(problem) is first
        assert m.getTask().getnumvar() == start + t + 1  # running maxima + the bound
        model._average_drawdown(problem)
        assert m.getTask().getnumvar() == start + t + 1  # no new variables
        model._ulcer_index(problem)
        assert m.getTask().getnumvar() == start + t + 2  # the cone's bound
        model._cdar(problem, 0.9)
        assert m.getTask().getnumvar() == start + 2 * t + 3  # threshold + T excesses
        assert model._cdar(problem, 0.9) is model._cdar(problem, 0.9)
        model._edar(problem, 0.9)
        assert m.getTask().getnumvar() == start + 3 * t + 5  # t, z + T cone entries


@pytest.mark.usefixtures("mosek_license")
@pytest.mark.parametrize(
    "goal",
    [
        objective.MinimizeAverageDrawdown(),
        objective.MinimizeCDaR(),
        objective.MinimizeUlcerIndex(),
        objective.MinimizeEDaR(),
    ],
)
def test_objectives_need_a_scenario_model(goal: objective.Objective) -> None:
    """Each objective refuses a model without scenarios."""
    covariance = risk.SampleCovariance(np.eye(4) * 0.01)
    with pytest.raises(TypeError, match=rf"{type(goal).__name__} needs a risk\.ScenarioRiskModel"):
        optimize(covariance, goal, LONG_ONLY)


# --- optimisation against separate Fusion models ---


def _measure(m: mf.Model, gaps: mf.Expression, t: int, name: str, confidence: float) -> mf.Expression:
    """The measure ``name`` of the drawdown bounds ``gaps``, written out directly in Fusion."""
    if name == "average":
        return mf.Expr.mul(1.0 / t, mf.Expr.sum(gaps))
    if name == "ulcer":
        s = m.variable(1)
        m.constraint(mf.Expr.vstack(s, mf.Expr.mul(1.0 / math.sqrt(t), gaps)), mf.Domain.inQCone())
        return s
    threshold = m.variable(1)
    if name == "cdar":
        excess = m.variable(t, mf.Domain.greaterThan(0.0))
        m.constraint(
            mf.Expr.sub(excess, mf.Expr.sub(gaps, mf.Expr.repeat(threshold, t, 0))), mf.Domain.greaterThan(0.0)
        )
        return mf.Expr.add(threshold, mf.Expr.mul(1.0 / ((1.0 - confidence) * t), mf.Expr.sum(excess)))
    z = m.variable(1, mf.Domain.greaterThan(0.0))
    v = m.variable(t)
    shifted = mf.Expr.sub(gaps, mf.Expr.repeat(threshold, t, 0))
    m.constraint(mf.Expr.hstack(v, mf.Expr.repeat(z, t, 0), shifted), mf.Domain.inPExpCone())
    m.constraint(mf.Expr.sub(z, mf.Expr.mul(1.0 / t, mf.Expr.sum(v))), mf.Domain.greaterThan(0.0))
    return mf.Expr.add(threshold, mf.Expr.mul(-math.log(1.0 - confidence), z))


def _reference(
    r: np.ndarray, name: str, *, confidence: float = 0.9, limit: float | None = None, target: float | None = None
) -> float:
    """Long-only, fully invested. With ``limit``: max ``MU'x`` s.t. measure <= limit; else min measure s.t. return."""
    t, n = r.shape
    with mf.Model("reference") as m:
        x = m.variable(n, mf.Domain.greaterThan(0.0))
        m.constraint(mf.Expr.sum(x), mf.Domain.equalsTo(1.0))
        path = mf.Expr.mul(mf.Matrix.dense(np.cumsum(r, axis=0)), x)
        peak = m.variable(t)
        m.constraint(peak.index(0), mf.Domain.greaterThan(0.0))
        m.constraint(mf.Expr.sub(peak.slice(1, t), peak.slice(0, t - 1)), mf.Domain.greaterThan(0.0))
        gaps = mf.Expr.sub(peak, path)
        m.constraint(gaps, mf.Domain.greaterThan(0.0))
        measure = _measure(m, gaps, t, name, confidence)
        if limit is not None:
            m.constraint(measure, mf.Domain.lessThan(limit))
            m.objective(mf.ObjectiveSense.Maximize, mf.Expr.dot(MU, x))
        else:
            m.constraint(mf.Expr.dot(MU, x), mf.Domain.greaterThan(float(target)))
            m.objective(mf.ObjectiveSense.Minimize, measure)
        m.solve()
        return float(m.primalObjValue())


CASES: list[tuple[str, Callable[..., objective.Objective], str, str]] = [
    ("average", lambda c: objective.MinimizeAverageDrawdown(), "average_drawdown", "max_average_drawdown"),
    ("cdar", objective.MinimizeCDaR, "cdar", "max_cdar"),
    ("ulcer", lambda c: objective.MinimizeUlcerIndex(), "ulcer_index", "max_ulcer_index"),
    ("edar", objective.MinimizeEDaR, "edar", "max_edar"),
]


def _evaluate(model: risk.ScenarioRiskModel, method: str, weights: dict, confidence: float) -> float:
    """The model's own evaluator for ``method``, with ``confidence`` where it takes one."""
    if method in ("cdar", "edar"):
        return getattr(model, method)(weights, confidence)
    return getattr(model, method)(weights)


def _limit(model: risk.ScenarioRiskModel, method: str, value: float, confidence: float) -> constraint.Constraint:
    """The model's limit for ``method``."""
    if method in ("max_cdar", "max_edar"):
        return getattr(model, method)(value, confidence)
    return getattr(model, method)(value)


@pytest.mark.usefixtures("mosek_license")
@pytest.mark.parametrize(("name", "make", "method", "limit_method"), CASES)
def test_minimising_matches_the_reference(
    name: str, make: Callable[..., objective.Objective], method: str, limit_method: str
) -> None:
    """With a return floor, each objective's optimum matches the Fusion reference, and the bound is exact."""
    model, confidence, target = _model(), 0.9, 0.009
    result = optimize(model, make(confidence), [*LONG_ONLY, constraint.MinReturn(MU, target)])
    expected = _reference(model.scenarios, name, confidence=confidence, target=target)
    assert _evaluate(model, method, result.weights, confidence) == pytest.approx(expected, rel=1e-5)
    assert MU @ _array(result.weights) >= target - 1e-8


@pytest.mark.usefixtures("mosek_license")
@pytest.mark.parametrize(("name", "make", "method", "limit_method"), CASES)
def test_limit_binds_and_matches_the_reference(
    name: str, make: Callable[..., objective.Objective], method: str, limit_method: str
) -> None:
    """Below the best asset's level the limit binds, and the optimum matches the Fusion reference."""
    model, confidence = _model(), 0.9
    unconstrained = optimize(model, objective.MaximizeReturn(MU), LONG_ONLY)
    value = 0.5 * _evaluate(model, method, unconstrained.weights, confidence)
    limit = _limit(model, limit_method, value, confidence)
    result = optimize(model, objective.MaximizeReturn(MU), [*LONG_ONLY, limit])
    assert _evaluate(model, method, result.weights, confidence) == pytest.approx(value, rel=1e-5)
    expected = _reference(model.scenarios, name, confidence=confidence, limit=value)
    assert result.expected_return == pytest.approx(expected, rel=1e-6)


@pytest.mark.usefixtures("mosek_license")
def test_objective_and_limits_share_one_path() -> None:
    """Minimising the ulcer index under CDaR and max-drawdown limits keeps every measure exact.

    The caps are a feasible portfolio's own levels, so the optimum can only improve on it.
    """
    model = _model()
    feasible = np.array([0.0, 0.0, 0.5, 0.5])  # earns 0.010
    cdar_cap, max_cap = model.cdar(feasible, 0.9), model.drawdown(feasible)
    limits = [model.max_cdar(cdar_cap, 0.9), model.max_drawdown(max_cap), constraint.MinReturn(MU, 0.008)]
    result = optimize(model, objective.MinimizeUlcerIndex(), [*LONG_ONLY, *limits])
    w = result.weights
    assert model.cdar(w, 0.9) <= cdar_cap * (1 + 1e-6)
    assert model.drawdown(w) <= max_cap * (1 + 1e-6)
    assert model.ulcer_index(w) <= model.ulcer_index(feasible) + 1e-8
    unlimited = optimize(model, objective.MinimizeUlcerIndex(), [*LONG_ONLY, constraint.MinReturn(MU, 0.008)])
    assert model.ulcer_index(w) >= model.ulcer_index(unlimited.weights) - 1e-8
