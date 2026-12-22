# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Tests for ``objective.MaximizeSharpe`` (MOSEK Modeling Cookbook, section 3.3.4)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from api_data import factor_data, values

from mofinopt import constraint, frontier, multiperiod, objective, optimize, risk
from mofinopt.errors import OptimizationError
from mofinopt.objective import Penalized

N, K = 8, 2
RF = 0.01
FULLY = constraint.FullyInvested()
LONG_ONLY = [constraint.LongOnly(), FULLY]

#: Weights are compared to 1e-4 (the robust factor tests do the same). Near its optimum
#: the ratio is flat, so a solver accurate to ~1e-9 in the objective pins the weights
#: only to about its square root; the ratios themselves are compared much more tightly.
WEIGHT_TOL = 1e-4


def data(seed: int = 0) -> dict[str, Any]:
    """Labelled factor-model inputs, with expected returns that beat ``RF`` on average."""
    d = factor_data(seed, N, K)
    rng = np.random.default_rng(seed + 100)
    d["mu"] = dict(zip(d["assets"], rng.normal(0.05, 0.03, N), strict=True))
    return d


def factor(d: dict[str, Any]) -> risk.FactorRiskModel:
    """The factor model on :func:`data`'s inputs."""
    return risk.FactorRiskModel(
        d["exposures"], d["factor_covariance"], d["specific_variance"], assets=d["assets"], factors=d["factors"]
    )


def sample(d: dict[str, Any]) -> risk.SampleCovariance:
    """A sample covariance with the factor model's covariance."""
    return risk.SampleCovariance(factor(d).covariance(), assets=d["assets"])


def robust(d: dict[str, Any]) -> risk.RobustFactorRiskModel:
    """A robust factor model on the same inputs."""
    return risk.RobustFactorRiskModel(
        d["exposures"],
        d["factor_covariance"],
        d["specific_variance"],
        exposure_radius=0.2,
        assets=d["assets"],
        factors=d["factors"],
    )


def scenarios(d: dict[str, Any]) -> risk.ScenarioRiskModel:
    """Scenarios drawn from the factor model's covariance."""
    rng = np.random.default_rng(7)
    draws = rng.multivariate_normal(np.zeros(N), factor(d).covariance(), size=200)
    return risk.ScenarioRiskModel(draws, assets=d["assets"])


def sharpe(model: risk.RiskModel, mu: np.ndarray, w: np.ndarray, rf: float = RF) -> float:
    """``(mu - rf)' w / volatility`` under ``model``."""
    return float((mu - rf) @ w) / model.volatility(w)


def solve(model: risk.RiskModel, mu: Any, constraints: list[Any], rf: float = RF) -> Any:
    """Maximise the Sharpe ratio under ``constraints``."""
    return optimize(model, objective.MaximizeSharpe(mu, rf), constraints)


class TestValidation:
    """Arguments fail at the call site; penalties, frontier and plans are refused."""

    def test_risk_free_must_be_finite(self) -> None:
        """A NaN or infinite rate is refused."""
        with pytest.raises(ValueError, match="risk_free must be finite"):
            objective.MaximizeSharpe([0.1], float("nan"))

    def test_penalties_are_refused(self) -> None:
        """Neither ``-`` nor ``+`` nor a hand-built ``Penalized`` takes a penalty."""
        sharpe_objective = objective.MaximizeSharpe([0.1, 0.2])
        penalty = objective.L1Penalty(0.01)
        with pytest.raises(TypeError, match="takes no penalties"):
            sharpe_objective - penalty
        with pytest.raises(TypeError, match="takes no penalties"):
            sharpe_objective + penalty
        with pytest.raises(TypeError, match="takes no penalties"):
            Penalized(sharpe_objective, (penalty,))

    def test_other_operands_are_left_to_python(self) -> None:
        """Subtracting a number is Python's ``TypeError``, not the penalty message."""
        with pytest.raises(TypeError, match="unsupported operand"):
            objective.MaximizeSharpe([0.1, 0.2]) - 3  # type: ignore[operator]

    def test_frontier_is_refused(self) -> None:
        """There is a single optimum: ``frontier`` points to ``optimize``."""
        d = data()
        with pytest.raises(TypeError, match=r"frontier does not take objective\.MaximizeSharpe"):
            frontier(sample(d), objective.MaximizeSharpe(d["mu"]), [FULLY], max_volatilities=[0.1])

    def test_multiperiod_is_refused(self) -> None:
        """A plan adds the periods' objectives, so ``Period`` refuses a ratio."""
        d = data()
        with pytest.raises(TypeError, match=r"does not support objective\.MaximizeSharpe"):
            multiperiod.Period(sample(d), objective.MaximizeSharpe(d["mu"]), [FULLY])


@pytest.mark.usefixtures("mosek_license")
class TestRefusedConstraints:
    """Constraints that don't scale with the portfolio are refused by name, before solving."""

    @pytest.mark.parametrize(
        "item",
        [
            constraint.MaxPositions(3),
            constraint.MinPosition(0.01),
            constraint.MaxConcentration(0.3),
            constraint.MaxTurnover(0.5),
            constraint.RoundLots(np.full(N, 100.0), 1e6, on="holdings"),
            constraint.GrossExposure(1.0),
            constraint.Custom(lambda context: None),
        ],
        ids=lambda item: type(item).__name__,
    )
    def test_named(self, item: Any) -> None:
        """The message names the constraint."""
        d = data()
        with pytest.raises(TypeError, match="cannot use") as caught:
            solve(sample(d), d["mu"], [*LONG_ONLY, item])
        assert repr(item) in str(caught.value)

    def test_risk_limits_that_do_not_scale(self) -> None:
        """Tracking-error and scenario limits are refused, though they come from the risk model."""
        d = data()
        model = scenarios(d)
        limits = [model.max_tracking_error(np.full(N, 1 / N), 0.05), model.max_cvar(0.1), model.max_drawdown(0.2)]
        with pytest.raises(TypeError, match="cannot use") as caught:
            solve(model, d["mu"], [*LONG_ONLY, *limits])
        assert all(repr(limit) in str(caught.value) for limit in limits)

    def test_cash(self) -> None:
        """Cash at the risk-free rate leaves the ratio unchanged, so it is refused with its own message."""
        d = data()
        with pytest.raises(TypeError, match=r"does not take constraint\.Cash"):
            solve(sample(d), d["mu"], [constraint.Cash(RF), *LONG_ONLY])

    @pytest.mark.parametrize(
        "constraints", [[constraint.LongOnly()], [constraint.CashNeutral()], [constraint.Budget(-1.0)]], ids=repr
    )
    def test_needs_a_positive_budget(self, constraints: list[Any]) -> None:
        """Without a positive budget the scale of the portfolio is undetermined."""
        d = data()
        with pytest.raises(ValueError, match="needs a budget with a positive total"):
            solve(sample(d), d["mu"], constraints)


@pytest.mark.usefixtures("mosek_license")
class TestTangency:
    """With only a budget the optimum is the closed-form tangency portfolio."""

    @pytest.mark.parametrize("rf", [0.0, RF])
    def test_closed_form(self, rf: float) -> None:
        """``Sigma^-1 (mu - rf)``, normalised to sum to one."""
        d = data()
        model = sample(d)
        mu = values(d["mu"])
        tangency = np.linalg.solve(model.covariance(), mu - rf)
        tangency /= tangency.sum()
        result = solve(model, d["mu"], [FULLY], rf)
        np.testing.assert_allclose(values(result.weights), tangency, atol=WEIGHT_TOL)
        assert result.sharpe_ratio == pytest.approx(sharpe(model, mu, tangency, rf), rel=1e-8)
        assert result.expected_return == pytest.approx(float(mu @ values(result.weights)), rel=1e-12)

    def test_budget_scales_the_portfolio(self) -> None:
        """``Budget(2.5)`` holds 2.5 times the fully invested portfolio, with the same ratio."""
        d = data()
        model = sample(d)
        unit = solve(model, d["mu"], [FULLY])
        scaled = solve(model, d["mu"], [constraint.Budget(2.5)])
        np.testing.assert_allclose(values(scaled.weights), 2.5 * values(unit.weights), atol=2.5 * WEIGHT_TOL)
        assert scaled.sharpe_ratio == pytest.approx(unit.sharpe_ratio, rel=1e-8)

    def test_factor_model_matches_its_covariance(self) -> None:
        """A factor model gives the same portfolio as the sample covariance it implies."""
        d = data()
        by_factor = solve(factor(d), d["mu"], LONG_ONLY)
        by_sample = solve(sample(d), d["mu"], LONG_ONLY)
        np.testing.assert_allclose(values(by_factor.weights), values(by_sample.weights), atol=WEIGHT_TOL)
        assert by_factor.sharpe_ratio == pytest.approx(by_sample.sharpe_ratio, rel=1e-8)

    def test_other_objectives_report_no_ratio(self) -> None:
        """``sharpe_ratio`` is only filled in for ``MaximizeSharpe``."""
        d = data()
        assert optimize(sample(d), objective.MinimizeRisk(), LONG_ONLY).sharpe_ratio is None


#: Constraint sets the Sharpe portfolio must respect, each a function of the risk model.
CONSTRAINT_SETS = {
    "long-only": lambda model: LONG_ONLY,
    "position bounds": lambda model: [*LONG_ONLY, constraint.PositionBounds(upper=0.25)],
    "130/30": lambda model: [FULLY, constraint.MaxShort(0.3), constraint.PositionBounds(-0.2, 0.4)],
    "leverage and collateral": lambda model: [FULLY, constraint.MaxLeverage(1.4), constraint.Collateral(0.5)],
}

#: Risk models to run them under.
MODELS = {"sample": sample, "factor": factor, "robust factor": robust, "scenarios": scenarios}


def assert_on_the_frontier(model: risk.RiskModel, mu: dict[str, float], constraints: list[Any]) -> None:
    """Check the Sharpe portfolio against the efficient frontier under the same constraints.

    It must be the frontier portfolio at its own volatility (maximum return at that
    volatility, ``WEIGHT_TOL`` on weights), and no portfolio on a dense volatility sweep
    may beat its ratio by more than 1e-6 relative, MOSEK's accuracy on ``1 / ratio``
    with several cones binding. The sweep is a brute-force search over the frontier.
    """
    result = solve(model, mu, constraints)
    w = values(result.weights)
    mu_array = values(mu)
    assert result.sharpe_ratio == pytest.approx(sharpe(model, mu_array, w), rel=1e-9)
    at_own_volatility = optimize(
        model, objective.MaximizeReturn(mu), [*constraints, model.max_volatility(result.volatility)]
    )
    np.testing.assert_allclose(values(at_own_volatility.weights), w, atol=WEIGHT_TOL)
    lowest = optimize(model, objective.MinimizeRisk(), constraints).volatility
    sweep = frontier(
        model,
        objective.MaximizeReturn(mu),
        constraints,
        max_volatilities=np.linspace(lowest * 1.0001, 3 * result.volatility, 120),
    )
    best = max(sharpe(model, mu_array, values(point.weights)) for point in sweep)
    assert result.sharpe_ratio >= best * (1 - 1e-6)
    assert result.sharpe_ratio == pytest.approx(best, abs=5e-3)


@pytest.mark.usefixtures("mosek_license")
@pytest.mark.parametrize("name", list(CONSTRAINT_SETS))
@pytest.mark.parametrize("kind", list(MODELS))
def test_best_on_the_frontier(kind: str, name: str) -> None:
    """Under every built-in risk model and several constraint sets, nothing on the frontier does better."""
    d = data()
    model = MODELS[kind](d)
    assert_on_the_frontier(model, d["mu"], CONSTRAINT_SETS[name](model))


@pytest.mark.usefixtures("mosek_license")
class TestScaledConstraints:
    """Every homogenised constraint still holds for the unscaled portfolio ``w = y / z``."""

    def test_linear_limits_hold(self) -> None:
        """Group, beta, top-holdings, return and position limits bind or hold at the solution."""
        d = data()
        model = sample(d)
        mu = values(d["mu"])
        beta = np.linspace(0.6, 1.4, N)
        groups = ["a"] * 4 + ["b"] * 4
        constraints = [
            *LONG_ONLY,
            constraint.GroupLimits(groups, {"a": (0.3, 0.45)}),
            constraint.BetaBounds(beta, lower=0.9, upper=1.05),
            constraint.MaxTopHoldings(2, 0.4),
            constraint.MinReturn(d["mu"], 0.06),
            constraint.PositionBounds(upper=np.array([0.3, np.inf, 0.3, np.inf, 0.3, np.inf, 0.3, np.inf])),
        ]
        result = solve(model, d["mu"], constraints)
        w = values(result.weights)
        tol = 1e-7
        assert w.min() >= -tol
        assert w.sum() == pytest.approx(1.0, abs=tol)
        assert 0.3 - tol <= w[:4].sum() <= 0.45 + tol
        assert 0.9 - tol <= beta @ w <= 1.05 + tol
        assert np.sort(w)[-2:].sum() <= 0.4 + tol
        assert mu @ w >= 0.06 - tol
        assert w[::2].max() <= 0.3 + tol
        assert_on_the_frontier(model, d["mu"], constraints)

    def test_open_position_bounds(self) -> None:
        """An all-infinite bound adds nothing in the scaled problem either."""
        d = data()
        model = sample(d)
        open_bounds = [*LONG_ONLY, constraint.PositionBounds(upper=np.full(N, np.inf))]
        np.testing.assert_allclose(
            values(solve(model, d["mu"], open_bounds).weights),
            values(solve(model, d["mu"], LONG_ONLY).weights),
            atol=WEIGHT_TOL,
        )

    def test_risk_model_limits_hold(self) -> None:
        """Volatility caps and factor exposure bounds scale with the portfolio."""
        d = data()
        model = factor(d)
        unconstrained = solve(model, d["mu"], LONG_ONLY)
        cap = 0.9 * unconstrained.volatility
        constraints = [
            *LONG_ONLY,
            model.max_volatility(cap),
            model.max_factor_volatility(0.95 * cap),
            model.max_specific_volatility(cap),
            model.exposure_bounds({"market": (-0.5, 0.5)}),
        ]
        result = solve(model, d["mu"], constraints)
        w = values(result.weights)
        assert result.volatility <= cap * (1 + 1e-6)
        assert abs(result.factor_exposures["market"]) <= 0.5 + 1e-7
        assert result.sharpe_ratio <= unconstrained.sharpe_ratio + 1e-9
        assert sharpe(model, values(d["mu"]), w) == pytest.approx(result.sharpe_ratio, rel=1e-9)
        assert_on_the_frontier(model, d["mu"], constraints)


@pytest.mark.usefixtures("mosek_license")
class TestNoOptimum:
    """When no ratio is attained, ``optimize`` says why."""

    def test_nothing_beats_the_risk_free_rate(self) -> None:
        """Long-only with every expected return below ``risk_free``."""
        d = data()
        with pytest.raises(OptimizationError, match=r"earns more than risk_free=0\.5"):
            solve(sample(d), d["mu"], LONG_ONLY, rf=0.5)

    def test_ratio_not_attained(self) -> None:
        """With shorts allowed and ``1' Sigma^-1 (mu - rf) < 0`` the supremum lies at infinity.

        Two uncorrelated assets with excess returns ``(1, -2)``: ``w = (a, 1 - a)`` has
        ratio ``(3a - 2) / sqrt(a^2 + (1 - a)^2)``, which rises towards ``3 / sqrt(2)`` as
        ``a`` grows without bound.
        """
        model = risk.SampleCovariance(np.eye(2))
        with pytest.raises(OptimizationError, match="grow without bound"):
            solve(model, [1.0, -2.0], [FULLY], rf=0.0)

    def test_a_leverage_limit_restores_an_optimum(self) -> None:
        """Bounding the positions makes the same problem solvable, at the leverage limit."""
        model = risk.SampleCovariance(np.eye(2))
        result = solve(model, [1.0, -2.0], [FULLY, constraint.MaxLeverage(5.0)], rf=0.0)
        assert result.gross_leverage == pytest.approx(5.0, rel=1e-6)
        assert result.sharpe_ratio < 3 / np.sqrt(2)
