# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Tests for the maximum-drawdown limit on risk.ScenarioRiskModel (MOSEK Modeling Cookbook 2.2.7)."""

from __future__ import annotations

import mosek.fusion as mf
import numpy as np
import pytest

from mofinopt import constraint, multiperiod, objective, optimize, risk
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


def _model(probabilities: np.ndarray | None = None) -> risk.ScenarioRiskModel:
    """A labelled scenario model."""
    return risk.ScenarioRiskModel(_scenarios(), probabilities, assets=ASSETS)


def _array(weights: dict) -> np.ndarray:
    """Weights in ``ASSETS`` order."""
    return np.array([weights[a] for a in ASSETS])


def _brute(returns: np.ndarray) -> float:
    """The maximum drawdown of a return series, with a plain loop over the cumulative path from 0."""
    level = peak = worst = 0.0
    for r in returns:
        level += r
        peak = max(peak, level)
        worst = max(worst, peak - level)
    return worst


def _reference(r: np.ndarray, *, limit: float | None = None, target: float | None = None, rate: float = 0.0) -> float:
    """Modeling Cookbook eq. 2.13 in Fusion, long-only and fully invested, optionally with cash.

    With ``limit``: maximise ``MU' x`` subject to drawdown <= limit; returns that optimum.
    With ``target``: minimise the drawdown subject to ``MU' x >= target``; returns the drawdown.
    ``rate > 0`` adds a cash position (at most 0.6) earning ``rate`` per period.
    """
    t, n = r.shape
    with mf.Model("reference") as m:
        x = m.variable("x", n, mf.Domain.greaterThan(0.0))
        cash = m.variable("cash", 1, mf.Domain.inRange(0.0, 0.6 if rate else 0.0))
        m.constraint(mf.Expr.add(mf.Expr.sum(x), cash), mf.Domain.equalsTo(1.0))
        periods = np.arange(1.0, t + 1.0) * rate
        path = mf.Expr.add(
            mf.Expr.mul(mf.Matrix.dense(np.cumsum(r, axis=0)), x), mf.Expr.mul(mf.Matrix.dense(periods[:, None]), cash)
        )
        u = m.variable("u", t, mf.Domain.unbounded())
        d = m.variable("d", 1, mf.Domain.unbounded())
        m.constraint(u.index(0), mf.Domain.greaterThan(0.0))
        m.constraint(mf.Expr.sub(u.slice(1, t), u.slice(0, t - 1)), mf.Domain.greaterThan(0.0))
        m.constraint(mf.Expr.sub(u, path), mf.Domain.greaterThan(0.0))
        m.constraint(mf.Expr.sub(mf.Expr.sub(u, path), mf.Expr.repeat(d, t, 0)), mf.Domain.lessThan(0.0))
        ret = mf.Expr.add(mf.Expr.dot(MU, x), mf.Expr.mul(rate, cash))
        if limit is not None:
            m.constraint(d, mf.Domain.lessThan(limit))
            m.objective(mf.ObjectiveSense.Maximize, ret)
        else:
            m.constraint(ret, mf.Domain.greaterThan(float(target)))
            m.objective(mf.ObjectiveSense.Minimize, d)
        m.solve()
        return float(m.primalObjValue())


# --- evaluation ---


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_drawdown_matches_a_plain_loop(seed: int) -> None:
    """The drawdown equals its definition, for weights given as an array or by label."""
    model = _model()
    w = np.random.default_rng(seed).normal(size=4)
    expected = _brute(model.scenarios @ w)
    assert model.drawdown(w) == pytest.approx(expected, rel=1e-12)
    assert model.drawdown(dict(zip(ASSETS, w, strict=True))) == pytest.approx(expected, rel=1e-12)


def test_drawdown_conventions() -> None:
    """The path starts at 0, returns are summed, and the probabilities don't enter."""
    model = risk.ScenarioRiskModel([[-0.02], [0.01], [-0.03], [0.05]])
    assert model.drawdown([1.0]) == pytest.approx(0.04)  # 0 -> -0.02 -> -0.01 -> -0.04: a loss from the start
    assert risk.ScenarioRiskModel([[0.01], [0.02]]).drawdown([1.0]) == 0.0
    tilted = np.linspace(1.0, 3.0, 60)
    assert _model(tilted / tilted.sum()).drawdown(np.full(4, 0.25)) == _model().drawdown(np.full(4, 0.25))


# --- call-site validation ---


@pytest.mark.parametrize("limit", [0.0, -0.1])
def test_limit_must_be_positive(limit: float) -> None:
    """A drawdown limit must be positive."""
    with pytest.raises(ValueError, match="max_drawdown: limit must be positive"):
        _model().max_drawdown(limit)


def test_limit_reads_like_the_call() -> None:
    """The repr names the model and the limit."""
    assert repr(_model().max_drawdown(0.05)) == "ScenarioRiskModel.max_drawdown(0.05)"


def test_bound_is_built_once() -> None:
    """Objective and limit share one set of variables: T running maxima and the bound."""
    model = _model()
    with mf.Model("shared") as m:
        problem = Problem(m, model)
        variables = m.getTask().getnumvar()
        first = model._drawdown(problem)
        assert model._drawdown(problem) is first
        assert m.getTask().getnumvar() == variables + model.scenarios.shape[0] + 1


@pytest.mark.usefixtures("mosek_license")
def test_limit_from_another_model_is_refused() -> None:
    """A limit made by one scenario model can't constrain another."""
    with pytest.raises(ValueError, match="max_drawdown was created by a different risk model"):
        optimize(_model(), objective.MaximizeReturn(MU), [*LONG_ONLY, _model().max_drawdown(0.05)])


@pytest.mark.usefixtures("mosek_license")
def test_objective_needs_a_scenario_model() -> None:
    """MinimizeMaxDrawdown refuses a model without scenarios."""
    covariance = risk.SampleCovariance(np.eye(4) * 0.01)
    with pytest.raises(TypeError, match=r"MinimizeMaxDrawdown needs a risk\.ScenarioRiskModel"):
        optimize(covariance, objective.MinimizeMaxDrawdown(), LONG_ONLY)


# --- optimisation ---


@pytest.mark.usefixtures("mosek_license")
@pytest.mark.parametrize("fraction", [0.3, 0.6])
def test_limit_binds_and_matches_the_reference(fraction: float) -> None:
    """Below the best asset's drawdown the limit binds, and the optimum matches eq. 2.13 written in Fusion."""
    model = _model()
    unconstrained = optimize(model, objective.MaximizeReturn(MU), LONG_ONLY)
    limit = fraction * model.drawdown(unconstrained.weights)
    result = optimize(model, objective.MaximizeReturn(MU), [*LONG_ONLY, model.max_drawdown(limit)])
    assert model.drawdown(result.weights) == pytest.approx(limit, rel=1e-6)
    assert result.expected_return == pytest.approx(_reference(model.scenarios, limit=limit), rel=1e-7)


@pytest.mark.usefixtures("mosek_license")
def test_minimize_max_drawdown_matches_the_reference() -> None:
    """With a return floor, the minimal drawdown matches the reference, and the objective is exact."""
    model = _model()
    target = 0.009
    result = optimize(model, objective.MinimizeMaxDrawdown(), [*LONG_ONLY, constraint.MinReturn(MU, target)])
    expected = _reference(model.scenarios, target=target)
    assert model.drawdown(result.weights) == pytest.approx(expected, rel=1e-6)
    assert MU @ _array(result.weights) >= target - 1e-8
    for single in np.eye(4)[target <= MU]:
        assert model.drawdown(result.weights) <= model.drawdown(single) + 1e-8


@pytest.mark.usefixtures("mosek_license")
def test_cash_earns_its_rate_along_the_path() -> None:
    """Cash adds ``rate`` per period to the path, so it lowers the drawdown; the optimum matches the reference."""
    model = _model()
    rate, target = 0.006, 0.008
    result = optimize(
        model,
        objective.MinimizeMaxDrawdown(),
        [*LONG_ONLY, constraint.Cash(rate, upper=0.6), constraint.MinReturn(MU, target)],
    )
    w, cash = _array(result.weights), result.cash
    assert cash is not None
    assert 0.1 < cash < 0.6 - 1e-6  # interior: the drawdown, not a bound, decides how much cash to hold
    realised = _brute(model.scenarios @ w + rate * cash)
    assert realised == pytest.approx(_reference(model.scenarios, target=target, rate=rate), rel=1e-6)
    assert realised < _brute(model.scenarios @ w)  # cash's steady earnings shrink the drawdown


@pytest.mark.usefixtures("mosek_license")
def test_limit_in_a_multiperiod_plan() -> None:
    """The bound uses unnamed variables, so two periods of a plan don't clash by name."""
    model = _model()
    limit = 0.5 * model.drawdown(optimize(model, objective.MaximizeReturn(MU), LONG_ONLY).weights)
    period = multiperiod.Period(model, objective.MaximizeReturn(MU), [*LONG_ONLY, model.max_drawdown(limit)])
    plan = multiperiod.optimize([period, period])
    for result in plan.periods:
        assert model.drawdown(result.weights) == pytest.approx(limit, rel=1e-6)
