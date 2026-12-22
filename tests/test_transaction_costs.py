# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Tests for the transaction cost penalties: TradingCost and MarketImpact."""

from __future__ import annotations

import numpy as np
import pytest
from api_data import sample_model, values

from mofinopt import constraint, objective, optimize, risk

LONG_ONLY = [constraint.LongOnly(), constraint.FullyInvested()]


def equal_weights(assets: tuple) -> dict:
    """An equally weighted, fully invested portfolio over ``assets``."""
    return dict.fromkeys(assets, 1 / len(assets))


class TestCallSite:
    """Construction and validation; no license needed."""

    @pytest.mark.parametrize("rate", [-0.01, float("nan"), float("inf"), [0.01, -0.01], {"a": float("nan")}])
    def test_trading_cost_rates_checked(self, rate: object) -> None:
        """Rates must be finite and non-negative, as numbers or per asset."""
        with pytest.raises(ValueError, match="TradingCost: buy"):
            objective.TradingCost(rate)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="TradingCost: sell"):
            objective.TradingCost(0.01, rate)  # type: ignore[arg-type]

    def test_market_impact_coefficient_checked(self) -> None:
        """Coefficients must be finite and non-negative."""
        with pytest.raises(ValueError, match="coefficient"):
            objective.MarketImpact(-1.0)

    @pytest.mark.parametrize("exponent", [1.0, 0.5, float("inf"), float("nan")])
    def test_market_impact_exponent_above_one(self, exponent: float) -> None:
        """The exponent must exceed one; a linear cost is TradingCost."""
        with pytest.raises(ValueError, match="exponent"):
            objective.MarketImpact(0.01, exponent)

    @pytest.mark.parametrize("penalty", [objective.TradingCost(0.01), objective.MarketImpact(0.01)])
    def test_need_initial_weights(self, penalty: objective.Penalty) -> None:
        """Without current holdings the error says how to pass them."""
        model, mean = sample_model()
        with pytest.raises(ValueError, match="initial_weights="):
            optimize(model, objective.MeanVariance(mean, 1.0) - penalty, LONG_ONLY)


@pytest.mark.usefixtures("mosek_license")
class TestSolve:
    """Costs inside an optimisation; they need a MOSEK license."""

    @pytest.mark.parametrize("penalty", [objective.TradingCost(0.0), objective.MarketImpact(0.0)])
    def test_zero_cost_changes_nothing(self, penalty: objective.Penalty) -> None:
        """Zero costs reproduce the cost-free portfolio."""
        model, mean = sample_model()
        x0 = equal_weights(model.assets)
        free = optimize(model, objective.MeanVariance(mean, 5.0), LONG_ONLY)
        costed = optimize(model, objective.MeanVariance(mean, 5.0) - penalty, LONG_ONLY, initial_weights=x0)

        np.testing.assert_allclose(values(costed.weights), values(free.weights), atol=1e-4)

    @pytest.mark.parametrize("penalty", [objective.TradingCost(1.0), objective.MarketImpact(100.0)])
    def test_large_cost_keeps_holdings(self, penalty: objective.Penalty) -> None:
        """Prohibitive costs leave the current portfolio unchanged."""
        model, mean = sample_model()
        x0 = equal_weights(model.assets)
        result = optimize(model, objective.MeanVariance(mean, 1.0) - penalty, LONG_ONLY, initial_weights=x0)

        np.testing.assert_allclose(values(result.weights), values(x0), atol=1e-3)

    def test_costs_reduce_turnover(self) -> None:
        """Moderate costs trade less than no costs, and market impact trades less than that."""
        model, mean = sample_model()
        x0 = equal_weights(model.assets)
        mv = objective.MeanVariance(mean, 5.0)
        free = optimize(model, mv, LONG_ONLY, initial_weights=x0).turnover
        linear = optimize(model, mv - objective.TradingCost(0.002), LONG_ONLY, initial_weights=x0).turnover
        both = optimize(
            model, mv - objective.TradingCost(0.002) - objective.MarketImpact(0.05), LONG_ONLY, initial_weights=x0
        ).turnover

        assert free is not None
        assert linear is not None
        assert both is not None
        assert both < linear - 1e-3
        assert linear < free - 1e-3

    def test_buy_and_sell_rates_apply_separately(self) -> None:
        """Free selling and costly buying moves to cash; the reverse keeps the holdings."""
        model = risk.SampleCovariance(np.diag([0.04, 0.09, 0.16]))
        x0 = [0.2, 0.3, 0.5]

        cheap_sell = optimize(
            model, objective.MinimizeRisk() + objective.TradingCost(buy=1.0, sell=0.0), initial_weights=x0
        )
        np.testing.assert_allclose(values(cheap_sell.weights), 0.0, atol=1e-6)

        dear_sell = optimize(
            model, objective.MinimizeRisk() + objective.TradingCost(buy=0.0, sell=1.0), initial_weights=x0
        )
        np.testing.assert_allclose(values(dear_sell.weights), x0, atol=1e-6)

    def test_per_asset_rates_by_label(self) -> None:
        """A prohibitive rate on one asset, given by label, freezes only that asset."""
        model, mean = sample_model()
        x0 = equal_weights(model.assets)
        frozen = model.assets[0]
        rates = {asset: 1.0 if asset == frozen else 0.0 for asset in reversed(model.assets)}
        result = optimize(
            model, objective.MeanVariance(mean, 5.0) - objective.TradingCost(rates), LONG_ONLY, initial_weights=x0
        )

        assert result.weights[frozen] == pytest.approx(x0[frozen], abs=1e-6)
        assert result.turnover is not None
        assert result.turnover > 0.1

    @pytest.mark.parametrize("exponent", [1.5, 2.0, 3.0])
    def test_market_impact_closed_form(self, exponent: float) -> None:
        """Without other limits, each trade solves mu d - a |d|^p: d = sign(mu) (|mu| / (p a))^(1 / (p - 1))."""
        mu = np.array([0.02, -0.01, 0.005])
        x0 = np.array([0.1, 0.2, 0.3])
        a = np.array([0.5, 0.2, 1.0])
        model = risk.SampleCovariance(np.diag([0.04, 0.09, 0.16]))
        result = optimize(
            model,
            objective.MaximizeReturn(mu) - objective.MarketImpact(a, exponent),
            initial_weights=x0,
        )

        trade = np.sign(mu) * (np.abs(mu) / (exponent * a)) ** (1 / (exponent - 1))
        np.testing.assert_allclose(values(result.weights), x0 + trade, atol=1e-5)
