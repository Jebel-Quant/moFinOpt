# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Shadow prices and constraint attribution in results (MOSEK Modeling Cookbook, sections 2.4.4 and 8.5.2).

A shadow price is checked against a finite difference of the optimal objective: perturb
the limit by ``H`` either way, re-solve, and divide. At MOSEK's default tolerances the
optimal objective is accurate to about ``1e-9``, so the difference quotient is good to
about ``1e-6``; the duals themselves to about ``1e-5`` (``TOL``).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator

import mosek.fusion as mf
import numpy as np
import pytest
from api_data import factor_data, factor_model, values

import mofinopt.optimizer as optimizer_module
from mofinopt import PortfolioResult, constraint, frontier, multiperiod, objective, optimize, risk, risk_budgeting
from mofinopt._problem import Problem
from mofinopt.uncertainty import Box

ASSETS = ("a", "b", "c", "d", "e")
_A = np.random.default_rng(0).normal(size=(5, 5))
COV = _A @ _A.T / 5 + 0.05 * np.eye(5)
MU = np.array([0.05, 0.08, 0.03, 0.10, 0.06])
MODEL = risk.SampleCovariance(COV, assets=ASSETS)
GAMMA = 2.0
H = 1e-3
TOL = 1e-4
BUDGET = [constraint.LongOnly(), constraint.FullyInvested()]


def mean_variance_value(result: PortfolioResult) -> float:
    """``mu' w - (GAMMA / 2) w' COV w`` at the result."""
    w = values(result.weights)
    return float(MU @ w - 0.5 * GAMMA * w @ COV @ w)


def expected_return(result: PortfolioResult) -> float:
    """The result's ``mu' w``."""
    return float(result.expected_return or 0.0)


def volatility(result: PortfolioResult) -> float:
    """The result's volatility."""
    return result.volatility


def price(result: PortfolioResult, prefix: str) -> float | dict:
    """The one shadow price whose key starts with ``prefix``."""
    prices = result.shadow_prices
    assert prices is not None
    (key,) = (key for key in prices if key.startswith(prefix))
    return prices[key]


def difference(
    solve: Callable[[float], PortfolioResult], value: Callable[[PortfolioResult], float], at: float, h: float = H
) -> float:
    """Central difference of the optimal ``value`` in the limit ``at``, with step ``h``."""
    return (value(solve(at + h)) - value(solve(at - h))) / (2 * h)


@pytest.mark.usefixtures("mosek_license")
class TestShadowPrices:
    """Each price matches a finite difference of the optimum, in its documented direction."""

    def test_upper_limit_matches_finite_difference(self) -> None:
        """Raising a binding upper limit (MaxLeverage) gains its price, maximising."""
        cap = MODEL.max_volatility(0.4)

        def solve(limit: float) -> PortfolioResult:
            """Max return under a volatility cap and a leverage limit."""
            return optimize(MODEL, objective.MaximizeReturn(MU), [constraint.MaxLeverage(limit), cap])

        result = solve(1.5)
        cost = price(result, "MaxLeverage(")
        assert cost > 1e-3
        assert cost == pytest.approx(difference(solve, expected_return, 1.5), abs=TOL)

    def test_volatility_cap_is_the_frontier_slope(self) -> None:
        """A cone limit's price is the derivative of the optimum in the cap."""

        def solve(limit: float) -> PortfolioResult:
            """Max return, long-only and fully invested, under a volatility cap."""
            return optimize(MODEL, objective.MaximizeReturn(MU), [*BUDGET, MODEL.max_volatility(limit)])

        result = solve(0.3)
        cost = price(result, "SampleCovariance.max_volatility(")
        assert cost > 1e-3
        assert cost == pytest.approx(difference(solve, expected_return, 0.3), abs=TOL)

    def test_lower_limit_when_minimising(self) -> None:
        """Lowering a binding MinReturn target lowers the volatility by its (positive) price."""

        def solve(target: float) -> PortfolioResult:
            """Minimum volatility with a return target."""
            return optimize(MODEL, objective.MinimizeRisk(), [*BUDGET, constraint.MinReturn(MU, target)])

        result = solve(0.08)
        cost = price(result, "MinReturn(")
        assert cost > 1e-3
        # Relaxing lowers the target, which lowers (improves) the minimised volatility
        # by d(volatility) / d(target) per unit. The volatility is strongly curved in the
        # target, so the step is smaller here.
        assert cost == pytest.approx(difference(solve, volatility, 0.08, h=1e-4), abs=TOL)

    def test_equality_is_per_unit_increase(self) -> None:
        """A budget's price is the gain per unit increase of its total (signed)."""

        def solve(total: float) -> PortfolioResult:
            """Mean-variance with weights summing to ``total``."""
            return optimize(MODEL, objective.MeanVariance(MU, GAMMA), [constraint.LongOnly(), constraint.Budget(total)])

        gain = price(solve(1.0), "Budget(")
        assert gain == pytest.approx(difference(solve, mean_variance_value, 1.0), abs=TOL)
        # Past the unconstrained total, more weight costs more risk than it earns.
        assert price(solve(3.0), "Budget(") < 0

    def test_per_asset_prices(self) -> None:
        """PositionBounds prices by asset: the binding caps match per-asset differences, the rest are zero."""

        def solve(cap: float, asset: str) -> PortfolioResult:
            """Mean-variance with 0.3 caps, ``asset``'s cap set to ``cap``."""
            upper = {name: cap if name == asset else 0.3 for name in ASSETS}
            return optimize(MODEL, objective.MeanVariance(MU, GAMMA), [*BUDGET, constraint.PositionBounds(upper=upper)])

        result = solve(0.3, "a")
        prices = price(result, "PositionBounds(")
        assert isinstance(prices, dict)
        assert tuple(prices) == ASSETS
        weights = values(result.weights)
        for i, asset in enumerate(ASSETS):
            if weights[i] < 0.3 - 1e-4:
                assert prices[asset] == pytest.approx(0.0, abs=1e-7)
            else:
                expected = difference(lambda cap, asset=asset: solve(cap, asset), mean_variance_value, 0.3)
                assert prices[asset] == pytest.approx(expected, abs=TOL)
                assert prices[asset] > 1e-3

    def test_group_and_factor_prices_are_labelled(self) -> None:
        """GroupLimits by group, exposure_bounds by factor; each matches its difference."""
        model, mean = factor_model(0, 12, 3)
        groups = ["x"] * 6 + ["y"] * 6

        def solve(limit: float, which: str) -> PortfolioResult:
            """Mean-variance with a cap on group ``x`` and on the market exposure."""
            group = limit if which == "group" else 0.4
            market = limit if which == "market" else 0.5
            return optimize(
                model,
                objective.MeanVariance(mean, 1.0),
                [
                    constraint.FullyInvested(),
                    constraint.PositionBounds(-0.5, 0.5),
                    constraint.GroupLimits(groups, {"x": (None, group)}),
                    model.exposure_bounds({"market": (None, market)}),
                ],
            )

        result = solve(0.4, "group")
        group_prices = price(result, "GroupLimits(")
        factor_prices = price(result, "FactorRiskModel.exposure_bounds(")
        assert isinstance(group_prices, dict)
        assert isinstance(factor_prices, dict)
        assert set(group_prices) == {"x"}
        assert set(factor_prices) == {"market"}
        values_of = {"group": group_prices["x"], "market": factor_prices["market"]}
        for which, cost in values_of.items():
            at = 0.4 if which == "group" else 0.5

            def value(result: PortfolioResult) -> float:
                """The mean-variance objective under the factor model."""
                w = values(result.weights)
                return float(values(mean) @ w - 0.5 * w @ model.covariance() @ w)

            assert cost == pytest.approx(difference(lambda limit, which=which: solve(limit, which), value, at), abs=TOL)

    def test_slack_limits_have_zero_price(self) -> None:
        """Limits that do not bind cost nothing."""
        result = optimize(
            MODEL,
            objective.MeanVariance(MU, GAMMA),
            [*BUDGET, constraint.MaxLeverage(5.0), constraint.MaxTurnover(10.0), MODEL.max_volatility(10.0)],
            initial_weights=np.full(5, 0.2),
        )
        for prefix in ("MaxLeverage(", "MaxTurnover(", "SampleCovariance.max_volatility("):
            assert price(result, prefix) == pytest.approx(0.0, abs=1e-7)

    def test_repeated_repr_is_numbered(self) -> None:
        """Two equal constraints get distinct keys, in order."""
        result = optimize(
            MODEL,
            objective.MeanVariance(MU, GAMMA),
            [*BUDGET, constraint.MaxLeverage(1.0), constraint.MaxLeverage(1.0)],
        )
        first = repr(constraint.MaxLeverage(1.0))
        assert {first, f"{first} (2)"} <= set(result.shadow_prices or {})

    def test_cash_bounds_and_unpriced_constraints(self) -> None:
        """Cash bounds are priced; Custom and an unbounded Cash add no entry of their own."""

        def nothing(context: constraint.FusionContext) -> None:
            """Add nothing."""

        result = optimize(
            MODEL,
            objective.MeanVariance(MU, GAMMA),
            [
                constraint.Cash(rate=0.0, upper=0.1),
                constraint.LongOnly(),
                constraint.FullyInvested(),
                constraint.Custom(nothing),
            ],
        )
        keys = list(result.shadow_prices)
        assert any(key.startswith("Cash(") for key in keys)
        assert not any(key.startswith("Custom(") for key in keys)

    def test_drawdown_limit_matches_finite_difference(self) -> None:
        """Raising a binding drawdown cap (Modeling Cookbook 2.2.7) gains its price, maximising."""
        rng = np.random.default_rng(3)
        model = risk.ScenarioRiskModel(rng.normal(MU / 12, 0.04, size=(36, 5)), assets=ASSETS)

        def solve(limit: float) -> PortfolioResult:
            """Max return, long-only and fully invested, under a drawdown cap."""
            return optimize(model, objective.MaximizeReturn(MU), [*BUDGET, model.max_drawdown(limit)])

        lowest = optimize(model, objective.MinimizeMaxDrawdown(), BUDGET).weights
        # Between the smallest drawdown possible and the equal-weight one: feasible and binding.
        at = 0.5 * (model.drawdown(lowest) + model.drawdown(np.full(5, 0.2)))
        result = solve(at)
        cost = price(result, "ScenarioRiskModel.max_drawdown(")
        assert cost > 1e-3
        assert cost == pytest.approx(difference(solve, expected_return, at, h=1e-4), abs=TOL)

    def test_infinite_bounds_are_left_out_of_the_prices(self) -> None:
        """A per-asset bound that is infinite for some assets prices only the finite ones."""
        upper = np.array([0.3, np.inf, 0.3, np.inf, 0.3])
        result = optimize(MODEL, objective.MaximizeReturn(MU), [*BUDGET, constraint.PositionBounds(None, upper)])
        prices = price(result, "PositionBounds(")
        assert isinstance(prices, dict)
        assert set(prices) == {"a", "c", "e"}

    def test_none_for_maximize_sharpe(self) -> None:
        """The Sharpe problem is solved rescaled, so its duals price no user limit."""
        result = optimize(MODEL, objective.MaximizeSharpe(MU), BUDGET)
        assert result.shadow_prices is None
        assert result.attribution is None

    def test_none_with_integer_variables(self) -> None:
        """Mixed-integer problems have no duals."""
        result = optimize(
            MODEL,
            objective.MeanVariance(MU, GAMMA),
            [*BUDGET, constraint.PositionBounds(0.0, 1.0), constraint.MaxPositions(2)],
        )
        assert result.shadow_prices is None
        assert result.attribution is None

    def test_none_for_risk_budgeting(self) -> None:
        """risk_budgeting has no user limits to price."""
        result = risk_budgeting(MODEL)
        assert result.shadow_prices is None
        assert result.attribution is None

    def test_frontier_prices_its_cap_per_point(self) -> None:
        """Each frontier point prices its own cap: the slope optimize gives for that cap."""
        caps = [0.25, 0.3, 0.35]
        points = frontier(MODEL, objective.MaximizeReturn(MU), BUDGET, max_volatilities=caps)
        for cap, point in zip(caps, points, strict=True):
            single = optimize(MODEL, objective.MaximizeReturn(MU), [*BUDGET, MODEL.max_volatility(cap)])
            slope = price(point, "frontier max_volatility")
            assert slope > 0
            assert slope == pytest.approx(price(single, "SampleCovariance.max_volatility("), abs=TOL)

    def test_plan_prices_per_period_and_terminal(self) -> None:
        """A plan reports prices per period; the terminal weights appear in the last."""
        terminal = np.full(5, 0.2)
        plan = multiperiod.optimize(
            [multiperiod.Period(MODEL, objective.MeanVariance(MU, GAMMA), BUDGET) for _ in range(2)],
            terminal_weights=terminal,
        )
        first, last = plan.periods
        assert "terminal_weights" not in first.shadow_prices
        assert tuple(last.shadow_prices["terminal_weights"]) == ASSETS
        assert "FullyInvested()" in first.shadow_prices
        # Attribution needs a single period: the plan's objective couples them.
        assert first.attribution is None

    def test_limit_outside_an_owner_is_an_internal_error(self) -> None:
        """Every limit row must have an owner."""
        with mf.Model() as model:
            problem = Problem(model, MODEL)
            with pytest.raises(RuntimeError, match="internal error"):
                problem.limit(problem.weights, mf.Domain.greaterThan(0.0), "lower")


@pytest.fixture
def tight_tolerances() -> Iterator[None]:
    """Solve to interior-point tolerances of ``1e-11``, so the weights are accurate to about ``1e-7``.

    Much tighter (``1e-12`` and below) and MOSEK stalls short of them on these problems.
    """
    original = optimizer_module._SolverOptions.apply

    def apply(self: optimizer_module._SolverOptions, model: mf.Model) -> None:
        """MOSEK's settings, plus tight interior-point tolerances."""
        original(self, model)
        for name in ("intpntCoTolRelGap", "intpntCoTolPfeas", "intpntCoTolDfeas", "intpntCoTolMuRed"):
            model.setSolverParam(name, 1e-11)

    optimizer_module._SolverOptions.apply = apply  # type: ignore[method-assign]
    try:
        yield
    finally:
        optimizer_module._SolverOptions.apply = original  # type: ignore[method-assign]


def total(attribution: optimizer_module.Attribution) -> np.ndarray:
    """``unconstrained`` plus every contribution."""
    return values(attribution.unconstrained) + sum(
        (values(move) for move in attribution.contributions.values()), np.zeros(len(attribution.unconstrained))
    )


@pytest.mark.usefixtures("mosek_license")
class TestAttribution:
    """``w* = w_hat + sum of contributions`` (MOSEK Modeling Cookbook, eq. 8.12)."""

    CONSTRAINTS = (
        constraint.LongOnly(),
        constraint.FullyInvested(),
        constraint.PositionBounds(upper=0.3),
        constraint.MinReturn(MU, 0.02),
        MODEL.max_volatility(0.25),
    )

    def test_budget_only_matches_closed_form(self) -> None:
        """With only a budget, w_hat and the budget's contribution have closed forms."""
        result = optimize(MODEL, objective.MeanVariance(MU, GAMMA), [constraint.FullyInvested()])
        inverse = np.linalg.inv(COV)
        ones = np.ones(5)
        multiplier = (ones @ inverse @ MU - GAMMA) / (ones @ inverse @ ones)
        attribution = result.attribution
        assert attribution is not None
        assert values(attribution.unconstrained) == pytest.approx(inverse @ MU / GAMMA, abs=1e-12)
        expected = -inverse @ ones * multiplier / GAMMA
        assert values(attribution.contributions["FullyInvested()"]) == pytest.approx(expected, abs=TOL)

    def test_reconstructs_the_weights(self) -> None:
        """At default tolerances the pieces add up to the weights within the residual, which is small."""
        result = optimize(MODEL, objective.MeanVariance(MU, GAMMA), list(self.CONSTRAINTS))
        attribution = result.attribution
        assert attribution is not None
        residual = values(attribution.residual)
        assert total(attribution) + residual == pytest.approx(values(result.weights), abs=1e-12)
        assert np.abs(residual).max() < TOL

    @pytest.mark.usefixtures("tight_tolerances")
    def test_reconstructs_to_2e_6_when_the_solver_is_accurate(self) -> None:
        """With tight tolerances, w_hat plus the contributions is the optimum to 2e-6.

        The residual is the interior-point solution's own error, which is not exactly
        reproducible across runs: on Linux (x86-64) with numpy 2.0, the lowest supported
        version, some CI runs gave 1.12e-6 and others stayed below 1e-6, with the same
        code. At default tolerances it is of order 1e-5 (see ``optimizer.Attribution``).
        """
        result = optimize(MODEL, objective.MeanVariance(MU, GAMMA), list(self.CONSTRAINTS))
        attribution = result.attribution
        assert attribution is not None
        assert total(attribution) == pytest.approx(values(result.weights), abs=2e-6)

    def test_slack_constraints_contribute_nothing(self) -> None:
        """MinReturn at 0.02 and a 1.0 volatility cap do not bind: zero contributions."""
        cap = MODEL.max_volatility(1.0)
        result = optimize(MODEL, objective.MeanVariance(MU, GAMMA), [*BUDGET, constraint.MinReturn(MU, 0.02), cap])
        attribution = result.attribution
        assert attribution is not None
        for prefix in ("MinReturn(", "SampleCovariance.max_volatility("):
            (key,) = (key for key in attribution.contributions if key.startswith(prefix))
            assert values(attribution.contributions[key]) == pytest.approx(np.zeros(5), abs=1e-6)

    @pytest.mark.usefixtures("tight_tolerances")
    def test_cash_beta_tracking_error_and_exposures(self) -> None:
        """Cash, BetaBounds, a tracking-error cap and factor exposure bounds are attributable."""
        model, mean = factor_model(1, 8, 2)
        benchmark = np.full(8, 1 / 8)
        beta = np.linspace(0.5, 1.5, 8)
        result = optimize(
            model,
            objective.MeanVariance(mean, 1.0),
            [
                constraint.Cash(rate=0.0),
                constraint.LongOnly(),
                constraint.FullyInvested(),
                constraint.BetaBounds(beta, upper=1.0),
                model.max_tracking_error(benchmark, 0.05),
                model.exposure_bounds({"market": (-0.2, 0.2)}),
            ],
        )
        attribution = result.attribution
        assert attribution is not None
        # This problem's unconstrained portfolio is far out (weights up to 1.7), so the
        # tight solve leaves a few 1e-6 over.
        assert np.abs(values(attribution.residual)).max() < 1e-5

    def test_frontier_uses_the_swept_risk_aversion(self) -> None:
        """Each frontier point's w_hat uses its own risk aversion."""
        points = frontier(MODEL, objective.MeanVariance(MU, GAMMA), BUDGET, risk_aversions=[1.0, 4.0])
        for gamma, point in zip([1.0, 4.0], points, strict=True):
            attribution = point.attribution
            assert attribution is not None
            assert values(attribution.unconstrained) == pytest.approx(np.linalg.solve(COV, MU) / gamma, abs=1e-12)

    @pytest.mark.parametrize(
        ("objective_", "constraints"),
        [
            (objective.MinimizeRisk(), BUDGET),
            (objective.MeanVariance(MU, GAMMA) - objective.L1Penalty(0.01), BUDGET),
            (objective.MeanVariance(MU, GAMMA, uncertainty=Box(0.01)), BUDGET),
            (objective.MeanVariance(MU, GAMMA), [*BUDGET, constraint.MaxLeverage(1.0)]),
            (objective.MeanVariance(MU, GAMMA), [*BUDGET, constraint.MinReturn(MU, 0.02, uncertainty=Box(0.01))]),
            (objective.MeanVariance(MU, GAMMA), [*BUDGET, constraint.Custom(lambda context: None)]),
        ],
    )
    def test_none_where_it_does_not_apply(self, objective_: objective.Objective, constraints: list) -> None:
        """Other objectives, penalties, uncertainty and non-differentiable or opaque constraints: None."""
        assert optimize(MODEL, objective_, constraints).attribution is None

    def test_none_for_robust_or_singular_models(self) -> None:
        """A robust factor model (worst case) or a singular covariance has no w_hat."""
        data = factor_data(2, 6, 2)
        robust = risk.RobustFactorRiskModel(
            data["exposures"],
            data["factor_covariance"],
            data["specific_variance"],
            exposure_radius=0.01,
            assets=data["assets"],
            factors=data["factors"],
        )
        assert optimize(robust, objective.MeanVariance(data["mean"], 1.0), BUDGET).attribution is None
        loadings = np.random.default_rng(3).normal(size=(5, 2)) * 0.2
        singular = risk.SampleCovariance(loadings @ loadings.T)
        result = optimize(singular, objective.MeanVariance(MU, GAMMA), BUDGET)
        assert result.attribution is None
        assert result.shadow_prices is not None
