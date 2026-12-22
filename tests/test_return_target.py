# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Tests for objective.MeanVolatility and constraint.MinReturn."""

from __future__ import annotations

import numpy as np
import pytest
from api_data import sample_model, values

from mofinopt import OptimizationError, constraint, objective, optimize

LONG_ONLY = [constraint.LongOnly(), constraint.FullyInvested()]


def above_cash(mean: dict) -> dict:
    """Expected returns shifted well above the cash rate."""
    return {asset: value + 0.03 for asset, value in mean.items()}


class TestCallSite:
    """Construction and validation; no license needed."""

    def test_reprs(self) -> None:
        """Both print as written."""
        assert (
            repr(objective.MeanVolatility([0.1], 1.645))
            == "MeanVolatility(expected_returns=[0.1], risk_aversion=1.645)"
        )
        assert repr(constraint.MinReturn([0.1], 0.05)) == "MinReturn(expected_returns=[0.1], target=0.05)"

    @pytest.mark.parametrize("risk_aversion", [-0.1, float("nan"), float("inf")])
    def test_mean_volatility_risk_aversion_checked(self, risk_aversion: float) -> None:
        """The risk aversion must be finite and non-negative (zero is allowed)."""
        objective.MeanVolatility([0.1], 0.0)
        with pytest.raises(ValueError, match="MeanVolatility: risk_aversion"):
            objective.MeanVolatility([0.1], risk_aversion)

    @pytest.mark.parametrize("target", [float("nan"), float("inf"), float("-inf")])
    def test_min_return_target_finite(self, target: float) -> None:
        """The target must be finite (negative targets are allowed)."""
        constraint.MinReturn([0.1], -0.05)
        with pytest.raises(ValueError, match="MinReturn: target"):
            constraint.MinReturn([0.1], target)

    def test_min_return_assets_must_match(self) -> None:
        """Expected returns are aligned by label, every asset required."""
        model, mean = sample_model()
        partial = dict(list(mean.items())[1:])
        with pytest.raises(ValueError, match=r"MinReturn\.expected_returns"):
            optimize(model, objective.MinimizeRisk(), [*LONG_ONLY, constraint.MinReturn(partial, 0.0)])


@pytest.mark.usefixtures("mosek_license")
class TestMeanVolatility:
    """The volatility-penalised objective; needs a MOSEK license."""

    @pytest.mark.parametrize("risk_aversion", [0.2, 1.0])
    def test_matches_mean_variance(self, risk_aversion: float) -> None:
        """The optimum is the MeanVariance optimum at risk aversion delta / volatility."""
        model, mean = sample_model()
        result = optimize(model, objective.MeanVolatility(mean, risk_aversion), [constraint.FullyInvested()])
        same = optimize(
            model, objective.MeanVariance(mean, risk_aversion / result.volatility), [constraint.FullyInvested()]
        )

        np.testing.assert_allclose(values(result.weights), values(same.weights), atol=1e-4)

    def test_zero_is_maximize_return(self) -> None:
        """risk_aversion=0 is MaximizeReturn under the same limits."""
        model, mean = sample_model()
        limits = [*LONG_ONLY, model.max_volatility(0.08)]
        result = optimize(model, objective.MeanVolatility(mean, 0.0), limits)
        plain = optimize(model, objective.MaximizeReturn(mean), limits)

        np.testing.assert_allclose(values(result.weights), values(plain.weights), atol=1e-5)

    def test_more_aversion_less_risk(self) -> None:
        """A higher risk aversion never raises volatility."""
        model, mean = sample_model()
        vols = [optimize(model, objective.MeanVolatility(mean, d), LONG_ONLY).volatility for d in (0.0, 0.1, 0.5)]

        assert vols[0] > vols[1] > vols[2]

    @pytest.mark.parametrize(("risk_aversion", "cash"), [(0.01, 0.0), (0.1, 0.0), (1.0, 1.0), (10.0, 1.0)])
    def test_cash_is_all_or_nothing(self, risk_aversion: float, cash: float) -> None:
        """With a cash position, the optimum is all cash or fully invested."""
        model, mean = sample_model()
        result = optimize(
            model, objective.MeanVolatility(above_cash(mean), risk_aversion), [*LONG_ONLY, constraint.Cash(0.002)]
        )

        assert result.cash == pytest.approx(cash, abs=1e-5)

    def test_penalties_combine(self) -> None:
        """Penalties are subtracted like from any maximised objective."""
        model, mean = sample_model()
        x0 = dict.fromkeys(model.assets, 1 / model.n_assets)
        free = optimize(model, objective.MeanVolatility(mean, 0.05), LONG_ONLY, initial_weights=x0)
        costed = optimize(
            model, objective.MeanVolatility(mean, 0.05) - objective.TradingCost(0.01), LONG_ONLY, initial_weights=x0
        )

        assert costed.turnover is not None
        assert free.turnover is not None
        assert costed.turnover < free.turnover - 1e-3


@pytest.mark.usefixtures("mosek_license")
class TestMinReturn:
    """The return floor; needs a MOSEK license."""

    @pytest.mark.parametrize("target", [0.005, 0.02])
    def test_markowitz_closed_form(self, target: float) -> None:
        """Min variance with 1'w = 1 and mu'w = r: w = inv(S) [1 mu] inv(A) [1, r]."""
        model, mean = sample_model()
        result = optimize(
            model, objective.MinimizeRisk(), [constraint.FullyInvested(), constraint.MinReturn(mean, target)]
        )

        mu = values(mean)
        ones_mu = np.column_stack([np.ones_like(mu), mu])
        inv_s_b = np.linalg.solve(model.covariance(), ones_mu)
        w = inv_s_b @ np.linalg.solve(ones_mu.T @ inv_s_b, [1.0, target])
        np.testing.assert_allclose(values(result.weights), w, atol=1e-5)
        assert result.expected_return is None  # MinimizeRisk reports no return
        assert float(mu @ values(result.weights)) == pytest.approx(target, abs=1e-6)

    def test_slack_floor_changes_nothing(self) -> None:
        """A floor below the minimum-risk portfolio's return does not bind."""
        model, mean = sample_model()
        plain = optimize(model, objective.MinimizeRisk(), LONG_ONLY)
        floored = optimize(model, objective.MinimizeRisk(), [*LONG_ONLY, constraint.MinReturn(mean, -1.0)])

        np.testing.assert_allclose(values(floored.weights), values(plain.weights), atol=1e-5)

    def test_unreachable_target_is_infeasible(self) -> None:
        """Long-only cannot beat the best single asset."""
        model, mean = sample_model()
        best = max(mean.values())
        with pytest.raises(OptimizationError):
            optimize(model, objective.MinimizeRisk(), [*LONG_ONLY, constraint.MinReturn(mean, best + 0.01)])

    def test_cash_counts_towards_the_target(self) -> None:
        """With cash earning 2%, a 2% target is met by holding only cash."""
        model, mean = sample_model()
        result = optimize(
            model,
            objective.MinimizeRisk(),
            [*LONG_ONLY, constraint.Cash(0.02), constraint.MinReturn(mean, 0.02)],
        )

        assert result.cash == pytest.approx(1.0, abs=1e-5)
        np.testing.assert_allclose(values(result.weights), 0.0, atol=1e-5)
