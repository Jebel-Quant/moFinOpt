# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Tests for constraint.SelfFinancing: transaction costs paid out of the portfolio."""

from __future__ import annotations

import numpy as np
import pytest
from api_data import sample_model, values

from mofinopt import OptimizationError, PortfolioResult, constraint, frontier, objective, optimize, risk

COSTS = [objective.TradingCost(0.002, sell=0.004), objective.MarketImpact(0.05)]


def equal_weights(assets: tuple) -> dict:
    """An equally weighted, fully invested portfolio over ``assets``."""
    return dict.fromkeys(assets, 1 / len(assets))


def exact_cost(w: np.ndarray, x0: np.ndarray) -> float:
    """The cost of ``COSTS`` for the trade ``w - x0``, written out by hand."""
    trade = w - x0
    linear = 0.002 * np.maximum(trade, 0).sum() + 0.004 * np.maximum(-trade, 0).sum()
    return float(linear + 0.05 * (np.abs(trade) ** 1.5).sum())


class TestCallSite:
    """Construction and argument checks; no license needed."""

    def test_single_cost_becomes_a_tuple(self) -> None:
        """One cost or a sequence of them is stored as a tuple."""
        cost = objective.TradingCost(0.001)
        assert constraint.SelfFinancing(cost).costs == (cost,)
        assert constraint.SelfFinancing(COSTS).costs == tuple(COSTS)

    @pytest.mark.parametrize("costs", [[], [objective.L1Penalty(0.1)], "cost"])
    def test_costs_must_be_transaction_costs(self, costs: object) -> None:
        """Only TradingCost and MarketImpact can be paid out of the portfolio."""
        with pytest.raises(TypeError, match="TradingCost"):
            constraint.SelfFinancing(costs)  # type: ignore[arg-type]

    @pytest.mark.parametrize("total", [float("nan"), float("inf")])
    def test_total_finite(self, total: float) -> None:
        """The total must be finite."""
        with pytest.raises(ValueError, match="total"):
            constraint.SelfFinancing(COSTS, total)

    def test_needs_cash(self) -> None:
        """Without a cash position the error says to add one."""
        model, mean = sample_model()
        with pytest.raises(ValueError, match=r"needs constraint\.Cash"):
            optimize(
                model,
                objective.MeanVariance(mean),
                [constraint.SelfFinancing(COSTS)],
                initial_weights=equal_weights(model.assets),
            )

    @pytest.mark.parametrize("budget", [constraint.FullyInvested(), constraint.CashNeutral()])
    def test_not_with_another_budget(self, budget: constraint.Budget) -> None:
        """SelfFinancing replaces the budget constraints, in either order."""
        model, mean = sample_model()
        for constraints in (
            [constraint.Cash(), budget, constraint.SelfFinancing(COSTS)],
            [constraint.Cash(), constraint.SelfFinancing(COSTS), budget],
        ):
            with pytest.raises(ValueError, match="replaces Budget"):
                optimize(model, objective.MeanVariance(mean), constraints, initial_weights=equal_weights(model.assets))

    def test_needs_initial_weights(self) -> None:
        """The costs need the current holdings."""
        model, mean = sample_model()
        with pytest.raises(ValueError, match="initial_weights="):
            optimize(model, objective.MeanVariance(mean), [constraint.Cash(), constraint.SelfFinancing(COSTS)])


@pytest.mark.usefixtures("mosek_license")
class TestSolve:
    """Costs paid out of the portfolio; needs a MOSEK license."""

    def test_budget_identity_and_exact_cost(self) -> None:
        """Weights + cash + cost add up to the total, and the cost is the exact one."""
        model, mean = sample_model()
        x0 = equal_weights(model.assets)
        result = optimize(
            model,
            objective.MeanVariance(mean, 5.0),
            [constraint.Cash(0.001), constraint.SelfFinancing(COSTS)],
            initial_weights=x0,
        )

        assert result.trading_cost is not None
        assert result.cash is not None
        assert result.trading_cost > 1e-4
        assert result.trading_cost == pytest.approx(exact_cost(values(result.weights), values(x0)), abs=1e-12)
        assert result.net_exposure + result.cash + result.trading_cost == pytest.approx(1.0, abs=1e-12)

    def test_zero_costs_match_fully_invested(self) -> None:
        """With free trading, SelfFinancing is FullyInvested with cash."""
        model, mean = sample_model()
        x0 = equal_weights(model.assets)
        free = objective.TradingCost(0.0)
        paid = optimize(
            model,
            objective.MeanVariance(mean, 5.0),
            [constraint.Cash(0.001), constraint.SelfFinancing(free)],
            initial_weights=x0,
        )
        plain = optimize(model, objective.MeanVariance(mean, 5.0), [constraint.Cash(0.001), constraint.FullyInvested()])

        np.testing.assert_allclose(values(paid.weights), values(plain.weights), atol=1e-5)
        assert paid.cash == pytest.approx(plain.cash, abs=1e-5)
        assert paid.trading_cost == pytest.approx(0.0, abs=1e-12)

    def test_selling_out_pays_the_cost_from_the_proceeds(self) -> None:
        """MinimizeRisk sells everything into cash and keeps what is left after costs.

        At a zero cash rate the solver is indifferent between holding cash and
        overpaying, so this also checks that any overpayment is returned to cash.
        """
        model = risk.SampleCovariance(np.diag([0.04, 0.09, 0.16]))
        x0 = np.array([0.2, 0.3, 0.5])
        result = optimize(
            model,
            objective.MinimizeRisk(),
            [constraint.Cash(), constraint.SelfFinancing(objective.TradingCost(0.01))],
            initial_weights=x0,
        )

        np.testing.assert_allclose(values(result.weights), 0.0, atol=1e-6)
        assert result.trading_cost == pytest.approx(0.01, abs=1e-6)
        assert result.cash == pytest.approx(0.99, abs=1e-6)

    def test_costs_shrink_the_invested_portfolio(self) -> None:
        """Paying for trades leaves less invested than trading for free."""
        model, mean = sample_model()
        mean = {asset: value + 0.03 for asset, value in mean.items()}  # risky assets beat cash
        x0 = equal_weights(model.assets)
        paid = optimize(
            model,
            objective.MaximizeReturn(mean),
            [constraint.Cash(), constraint.LongOnly(), constraint.SelfFinancing(COSTS), model.max_volatility(0.5)],
            initial_weights=x0,
        )

        assert paid.cash == pytest.approx(0.0, abs=1e-6)
        assert paid.trading_cost is not None
        assert paid.net_exposure == pytest.approx(1.0 - paid.trading_cost, abs=1e-6)

    def test_total_sets_the_starting_wealth(self) -> None:
        """A different total (say, after an inflow) is honoured."""
        model, mean = sample_model()
        x0 = equal_weights(model.assets)
        result = optimize(
            model,
            objective.MeanVariance(mean, 5.0),
            [constraint.Cash(), constraint.SelfFinancing(COSTS, total=1.1)],
            initial_weights=x0,
        )

        assert result.cash is not None
        assert result.trading_cost is not None
        assert result.net_exposure + result.cash + result.trading_cost == pytest.approx(1.1, abs=1e-12)

    def test_frontier_keeps_the_identity(self) -> None:
        """Every frontier point pays its own costs."""
        model, mean = sample_model()
        x0 = equal_weights(model.assets)
        points = frontier(
            model,
            objective.MeanVariance(mean),
            [constraint.Cash(0.001), constraint.SelfFinancing(COSTS)],
            risk_aversions=[2.0, 10.0],
            initial_weights=x0,
        )

        for point in points:
            assert point.trading_cost == pytest.approx(exact_cost(values(point.weights), values(x0)), abs=1e-12)
            assert point.net_exposure + point.cash + point.trading_cost == pytest.approx(1.0, abs=1e-12)  # type: ignore[operator]

    def test_no_trading_cost_without_it(self) -> None:
        """trading_cost is None unless SelfFinancing is used, even with cost penalties."""
        model, mean = sample_model()
        x0 = equal_weights(model.assets)
        result = optimize(
            model,
            objective.MeanVariance(mean) - objective.TradingCost(0.001),
            [constraint.FullyInvested()],
            initial_weights=x0,
        )

        assert result.trading_cost is None


@pytest.mark.usefixtures("mosek_license")
class TestOverpayment:
    """Costs overpaid to dispose of budget are refused when cash is capped (#137); needs a MOSEK license."""

    ASSETS = tuple(f"S{i}" for i in range(1, 9))
    MU = np.array([0.0720, 0.1552, 0.1754, 0.0898, 0.4290, 0.3929, 0.3217, 0.1838])

    def solve(self, risk_aversion: float, cash: constraint.Cash) -> PortfolioResult:
        """Long-only mean-variance from equal weights, costs paid out of the portfolio."""
        a = np.random.default_rng(0).normal(size=(8, 8))
        model = risk.SampleCovariance(a @ a.T / 80 + 0.01 * np.eye(8), assets=self.ASSETS)
        return optimize(
            model,
            objective.MeanVariance(self.MU, risk_aversion),
            [constraint.LongOnly(), cash, constraint.SelfFinancing(objective.TradingCost(0.01, 0.02))],
            initial_weights=equal_weights(self.ASSETS),
        )

    def test_overpaying_past_the_cap_is_refused(self) -> None:
        """At high risk aversion the solver overpays 0.66 rather than invest; cash capped at 0 can't take it."""
        with pytest.raises(
            OptimizationError, match=r"No portfolio within Cash\(upper=0\): the optimum overpays"
        ) as error:
            self.solve(100.0, constraint.Cash(0.0, upper=0.0))
        assert "Raise Cash(upper=...)" in str(error.value)

    def test_exact_costs_within_the_cap_pass(self) -> None:
        """At low risk aversion the money is invested: cash stays at its cap and the cost is exact."""
        result = self.solve(1.0, constraint.Cash(0.0, upper=0.0))
        assert result.cash is not None
        assert result.trading_cost is not None
        assert result.cash == pytest.approx(0.0, abs=1e-6)
        assert result.net_exposure + result.cash + result.trading_cost == pytest.approx(1.0, abs=1e-12)

    def test_without_a_cap_the_excess_is_cash(self) -> None:
        """Uncapped, the same solve keeps the money as cash, which the problem allows."""
        result = self.solve(100.0, constraint.Cash(0.0))
        assert result.cash is not None
        assert result.trading_cost is not None
        assert result.cash > 0.5
        assert result.net_exposure + result.cash + result.trading_cost == pytest.approx(1.0, abs=1e-12)
