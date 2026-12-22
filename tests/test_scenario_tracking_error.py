# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Tests for the linear tracking-error measures of cookbook 7.4.3 on risk.ScenarioRiskModel."""

from __future__ import annotations

import mosek.fusion as mf
import numpy as np
import pytest

from mofinopt import constraint, multiperiod, objective, optimize, risk
from mofinopt._problem import Problem

ASSETS = ("a", "b", "c", "d")
LONG_ONLY = [constraint.LongOnly(), constraint.FullyInvested()]
BENCHMARK = {"a": 0.4, "b": 0.3, "c": 0.2, "d": 0.1}
ALPHA = np.array([0.010, 0.004, 0.012, 0.020])


def _scenarios(t: int = 120, n: int = 4, seed: int = 5) -> np.ndarray:
    """Fat-tailed simulated returns: a common shock plus asset noise, with different scales."""
    rng = np.random.default_rng(seed)
    market = rng.standard_t(4, size=(t, 1)) * 0.02
    noise = rng.standard_t(5, size=(t, n)) * np.linspace(0.01, 0.04, n)
    return 0.002 + market * np.linspace(0.5, 1.5, n) + noise


def _probabilities(t: int, seed: int = 2) -> np.ndarray:
    """Unequal scenario probabilities."""
    p = np.random.default_rng(seed).uniform(0.2, 1.0, size=t)
    return p / p.sum()


def _model() -> risk.ScenarioRiskModel:
    """A labelled scenario model with unequal probabilities."""
    r = _scenarios()
    return risk.ScenarioRiskModel(r, _probabilities(r.shape[0]), assets=ASSETS)


def _array(weights: dict) -> np.ndarray:
    """Weights in ``ASSETS`` order."""
    return np.array([weights[a] for a in ASSETS])


def _brute(model: risk.ScenarioRiskModel, w: np.ndarray, bm: np.ndarray) -> tuple[float, float]:
    """Both measures written out with plain loops: ``sum p |active|`` and ``sum p max(-active, 0)``."""
    absolute = downside = 0.0
    for p, r in zip(model.probabilities, model.scenarios, strict=True):
        active = sum(ri * (wi - bi) for ri, wi, bi in zip(r, w, bm, strict=True))
        absolute += p * abs(active)
        downside += p * max(-active, 0.0)
    return absolute, downside


def _reference_max_alpha(model: risk.ScenarioRiskModel, bm: np.ndarray, gamma: float, downside: bool) -> float:
    """Cookbook eq. 7.3 (or 7.4 when ``downside``) in Fusion: max alpha' x, long-only, fully invested."""
    r, p = model.scenarios, model.probabilities
    t, n = r.shape
    with mf.Model("reference") as m:
        x = m.variable("x", n, mf.Domain.greaterThan(0.0))
        m.constraint(mf.Expr.sum(x), mf.Domain.equalsTo(1.0))
        active = mf.Expr.mul(mf.Matrix.dense(r), mf.Expr.sub(x, bm))
        tk = m.variable("t", t, mf.Domain.greaterThan(0.0))
        m.constraint(mf.Expr.add(tk, active), mf.Domain.greaterThan(0.0))
        if not downside:
            m.constraint(mf.Expr.sub(tk, active), mf.Domain.greaterThan(0.0))
        m.constraint(mf.Expr.dot(p, tk), mf.Domain.lessThan(gamma))
        m.objective(mf.ObjectiveSense.Maximize, mf.Expr.dot(ALPHA, x))
        m.solve()
        return float(m.primalObjValue())


# --- evaluation ---


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_measures_match_plain_loops(seed: int) -> None:
    """Both measures equal their definitions, for weights and benchmarks given as arrays or by label."""
    model = _model()
    rng = np.random.default_rng(seed)
    w = rng.normal(size=4)
    bm = rng.dirichlet(np.ones(4))
    absolute, downside = _brute(model, w, bm)
    assert model.absolute_tracking_error(w, bm) == pytest.approx(absolute, rel=1e-12)
    assert model.downside_tracking_error(w, bm) == pytest.approx(downside, rel=1e-12)
    labelled = dict(zip(ASSETS, bm, strict=True))
    assert model.absolute_tracking_error(w, labelled) == pytest.approx(absolute, rel=1e-12)


def test_measures_vanish_at_the_benchmark_and_relate_by_symmetry() -> None:
    """Zero at the benchmark; for active returns symmetric about zero the downside is half the absolute."""
    model = _model()
    bm = _array(BENCHMARK)
    assert model.absolute_tracking_error(bm, BENCHMARK) == 0.0
    assert model.downside_tracking_error(bm, BENCHMARK) == 0.0
    mirrored = risk.ScenarioRiskModel([[0.02, 0.00], [-0.02, 0.00]])
    assert mirrored.downside_tracking_error([1.0, 0.0], [0.0, 1.0]) == pytest.approx(
        0.5 * mirrored.absolute_tracking_error([1.0, 0.0], [0.0, 1.0])
    )


# --- call-site validation ---


@pytest.mark.parametrize(
    "make",
    [
        lambda m: m.max_absolute_tracking_error(BENCHMARK, 0.0),
        lambda m: m.max_downside_tracking_error(BENCHMARK, -0.01),
    ],
)
def test_limits_need_a_positive_limit(make) -> None:
    """A tracking-error limit must be positive."""
    with pytest.raises(ValueError, match="limit must be positive"):
        make(_model())


def test_limits_and_measures_check_the_benchmark() -> None:
    """Benchmarks must cover the assets and be finite, checked when the limit is made."""
    model = _model()
    with pytest.raises(ValueError, match="benchmark_weights"):
        model.max_absolute_tracking_error({"a": 1.0}, 0.01)
    with pytest.raises(ValueError, match="benchmark_weights must be finite"):
        model.downside_tracking_error([0.25] * 4, [np.nan, 0.5, 0.25, 0.25])


@pytest.mark.parametrize("make", [objective.MinimizeAbsoluteTrackingError, objective.MinimizeDownsideTrackingError])
@pytest.mark.parametrize("benchmark", [[], [0.5, np.inf], [[0.5, 0.5]]])
def test_objectives_validate_at_the_call_site(make, benchmark: object) -> None:
    """The objectives need a non-empty, finite vector of benchmark weights."""
    with pytest.raises(ValueError, match="benchmark_weights must be a non-empty, finite vector"):
        make(benchmark)


def test_reprs_read_like_the_call() -> None:
    """Limits print like the call that made them, the benchmark shortened."""
    model = _model()
    assert repr(model.max_absolute_tracking_error(BENCHMARK, 0.01)) == (
        "ScenarioRiskModel.max_absolute_tracking_error(..., 0.01)"
    )
    assert repr(model.max_downside_tracking_error(BENCHMARK, 0.02)) == (
        "ScenarioRiskModel.max_downside_tracking_error(..., 0.02)"
    )


@pytest.mark.parametrize(
    ("goal", "name"),
    [
        (objective.MinimizeAbsoluteTrackingError(BENCHMARK), "MinimizeAbsoluteTrackingError"),
        (objective.MinimizeDownsideTrackingError(BENCHMARK), "MinimizeDownsideTrackingError"),
    ],
)
def test_objectives_need_a_scenario_model(goal: objective.Objective, name: str) -> None:
    """Other risk models are refused with a message naming ScenarioRiskModel."""
    other = risk.SampleCovariance(np.eye(4) * 0.01, assets=ASSETS)
    with pytest.raises(TypeError, match=f"{name} needs a risk.ScenarioRiskModel, got SampleCovariance"):
        optimize(other, goal, LONG_ONLY)


def test_limit_from_another_model_is_refused() -> None:
    """A limit made by a different scenario model is refused."""
    with pytest.raises(ValueError, match="max_downside_tracking_error was created by a different risk model"):
        optimize(_model(), objective.MinimizeRisk(), [_model().max_downside_tracking_error(BENCHMARK, 0.01)])


def test_bounds_are_built_once_per_benchmark() -> None:
    """Objective and limit on the same benchmark share one set of variables; another benchmark gets its own."""
    model = _model()
    bm = _array(BENCHMARK)
    with mf.Model("shared") as m:
        problem = Problem(m, model)
        first = model._absolute_tracking_error(problem, bm)
        variables = m.getTask().getnumvar()
        assert model._absolute_tracking_error(problem, bm) is first
        assert model._downside_tracking_error(problem, bm) is model._downside_tracking_error(problem, bm)
        assert m.getTask().getnumvar() == variables + model.scenarios.shape[0]
        model._absolute_tracking_error(problem, np.full(4, 0.25))
        assert m.getTask().getnumvar() == variables + 2 * model.scenarios.shape[0]


# --- optimisation ---


@pytest.mark.usefixtures("mosek_license")
@pytest.mark.parametrize("make", [objective.MinimizeAbsoluteTrackingError, objective.MinimizeDownsideTrackingError])
def test_minimum_is_the_benchmark(make) -> None:
    """With no other constraints, minimising either measure returns the benchmark."""
    model = _model()
    result = optimize(model, make(BENCHMARK))
    np.testing.assert_allclose(_array(result.weights), _array(BENCHMARK), atol=1e-6)
    assert model.absolute_tracking_error(result.weights, BENCHMARK) == pytest.approx(0.0, abs=1e-7)


@pytest.mark.usefixtures("mosek_license")
@pytest.mark.parametrize("downside", [False, True])
def test_max_alpha_under_a_limit_matches_fusion(downside: bool) -> None:
    """Max alpha under a binding linear tracking-error limit (eq. 7.3 / 7.4) equals a separate Fusion model."""
    model = _model()
    gamma = 0.004
    limit = (
        model.max_downside_tracking_error(BENCHMARK, gamma)
        if downside
        else model.max_absolute_tracking_error(BENCHMARK, gamma)
    )
    alpha = dict(zip(ASSETS, ALPHA, strict=True))
    result = optimize(model, objective.MaximizeReturn(alpha), [*LONG_ONLY, limit])
    measure = model.downside_tracking_error if downside else model.absolute_tracking_error
    assert measure(result.weights, BENCHMARK) == pytest.approx(gamma, rel=1e-6)
    reference = _reference_max_alpha(model, _array(BENCHMARK), gamma, downside)
    assert result.expected_return == pytest.approx(reference, rel=1e-7)
    # The limit binds: without it the best long-only portfolio is all in the top-alpha asset.
    assert reference < ALPHA.max() - 1e-4


@pytest.mark.usefixtures("mosek_license")
def test_objective_and_limit_on_one_benchmark_and_with_cash() -> None:
    """Minimising one measure under a limit on the other; a cash position earns its rate in the active return."""
    model = _model()
    result = optimize(
        model,
        objective.MinimizeDownsideTrackingError(BENCHMARK),
        [
            constraint.LongOnly(),
            constraint.FullyInvested(),
            constraint.PositionBounds(upper=0.35),
            model.max_absolute_tracking_error(BENCHMARK, 0.02),
        ],
    )
    w = _array(result.weights)
    assert w.max() <= 0.35 + 1e-7
    assert model.absolute_tracking_error(w, BENCHMARK) <= 0.02 + 1e-7
    assert model.downside_tracking_error(w, BENCHMARK) > 1e-4
    with_cash = optimize(
        model,
        objective.MinimizeAbsoluteTrackingError(BENCHMARK),
        [constraint.LongOnly(), constraint.FullyInvested(), constraint.Cash(0.0, upper=0.0)],
    )
    np.testing.assert_allclose(_array(with_cash.weights), _array(BENCHMARK), atol=1e-6)


@pytest.mark.usefixtures("mosek_license")
def test_limits_in_a_multiperiod_plan() -> None:
    """The bounds use unnamed variables, so two periods of a plan don't clash by name."""
    model = _model()
    alpha = dict(zip(ASSETS, ALPHA, strict=True))
    limits = [*LONG_ONLY, model.max_absolute_tracking_error(BENCHMARK, 0.004)]
    period = multiperiod.Period(model, objective.MaximizeReturn(alpha), limits)
    plan = multiperiod.optimize([period, period])
    for result in plan.periods:
        assert model.absolute_tracking_error(result.weights, BENCHMARK) == pytest.approx(0.004, rel=1e-6)
