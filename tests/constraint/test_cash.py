# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Tests for the cash position (``constraint.Cash``): budget, returns, result and frontier."""

from __future__ import annotations

import numpy as np
import pytest
from api_data import factor_model, sample_model, values

from mofinopt import constraint, frontier, objective, optimize

RATE = 0.002


class TestCallSite:
    """Construction and validation; no license needed."""

    def test_repr(self) -> None:
        """Cash prints as written, defaulting to no borrowing at a zero rate."""
        assert repr(constraint.Cash()) == "Cash(rate=0.0, lower=0.0, upper=None)"

    @pytest.mark.parametrize("rate", [float("nan"), float("inf")])
    def test_rate_finite(self, rate: float) -> None:
        """The rate must be finite (negative rates are allowed)."""
        constraint.Cash(-0.005)
        with pytest.raises(ValueError, match="rate"):
            constraint.Cash(rate)

    def test_bounds_checked(self) -> None:
        """Bounds must not be NaN or inverted; open sides are fine."""
        constraint.Cash(lower=None, upper=None)
        with pytest.raises(ValueError, match="NaN"):
            constraint.Cash(upper=float("nan"))
        with pytest.raises(ValueError, match="exceeds"):
            constraint.Cash(lower=0.5, upper=0.1)

    def test_one_cash_position(self) -> None:
        """Two cash positions are rejected."""
        model, _ = sample_model()
        with pytest.raises(ValueError, match="at most one"):
            optimize(model, objective.MinimizeRisk(), [constraint.Cash(), constraint.Cash(0.01)])


def above_cash(mean: dict) -> dict:
    """Expected returns shifted well above the cash rate, so the risky part is net long."""
    return {asset: value + 0.03 for asset, value in mean.items()}


def tangency(model: object, mean: dict) -> np.ndarray:
    """``inv(S) (mu - r)``: the direction of the risky part with cash."""
    excess = values(mean) - RATE
    return np.linalg.solve(model.covariance(), excess)  # type: ignore[attr-defined]


@pytest.mark.usefixtures("mosek_license")
class TestSolve:
    """Cash inside an optimisation; needs a MOSEK license."""

    @pytest.mark.parametrize("gamma", [2.0, 20.0])
    def test_mean_variance_closed_form(self, gamma: float) -> None:
        """With free borrowing: w = inv(S) (mu - r) / gamma, and cash is the rest."""
        model, mean = sample_model()
        result = optimize(
            model,
            objective.MeanVariance(mean, gamma),
            [constraint.FullyInvested(), constraint.Cash(RATE, lower=None)],
        )

        w = tangency(model, mean) / gamma
        np.testing.assert_allclose(values(result.weights), w, atol=1e-5)
        assert result.cash == pytest.approx(1 - w.sum(), abs=1e-5)
        assert result.expected_return == pytest.approx(values(mean) @ w + RATE * (1 - w.sum()), abs=1e-6)

    def test_maximize_return_with_volatility_cap(self) -> None:
        """Max return at a volatility cap: the tangency direction scaled to the cap."""
        model, mean = sample_model()
        result = optimize(
            model,
            objective.MaximizeReturn(mean),
            [constraint.FullyInvested(), constraint.Cash(RATE, lower=None), model.max_volatility(0.05)],
        )

        z = tangency(model, mean)
        w = 0.05 * z / np.sqrt(z @ model.covariance() @ z)
        np.testing.assert_allclose(values(result.weights), w, atol=1e-5)
        assert result.volatility == pytest.approx(0.05, abs=1e-6)

    def test_frontier_keeps_the_risky_mix(self) -> None:
        """Two-fund separation: across risk aversions only the cash share changes."""
        model, mean = sample_model()
        mean = above_cash(mean)
        points = frontier(
            model,
            objective.MeanVariance(mean),
            [constraint.FullyInvested(), constraint.Cash(RATE, lower=None)],
            risk_aversions=[2.0, 5.0, 20.0],
        )

        mixes = [values(point.weights) / values(point.weights).sum() for point in points]
        for mix in mixes[1:]:
            np.testing.assert_allclose(mix, mixes[0], atol=1e-5)
        cash = [point.cash for point in points]
        assert cash[0] < cash[1] < cash[2]  # type: ignore[operator]

    def test_minimize_risk_holds_only_cash(self) -> None:
        """The minimum-risk portfolio with cash is all cash."""
        model, _ = sample_model()
        result = optimize(model, objective.MinimizeRisk(), [constraint.FullyInvested(), constraint.Cash()])

        np.testing.assert_allclose(values(result.weights), 0.0, atol=1e-6)
        assert result.cash == pytest.approx(1.0, abs=1e-6)

    def test_no_borrowing_by_default(self) -> None:
        """A risk-tolerant investor would borrow, but the default lower bound is zero."""
        model, mean = sample_model()
        mean = above_cash(mean)
        unlimited = optimize(
            model, objective.MeanVariance(mean, 0.5), [constraint.FullyInvested(), constraint.Cash(RATE, lower=None)]
        )
        assert unlimited.cash is not None
        assert unlimited.cash < -0.1
        constraints = [constraint.FullyInvested(), constraint.Cash(RATE)]
        result = optimize(model, objective.MeanVariance(mean, 0.5), constraints)

        assert result.cash == pytest.approx(0.0, abs=1e-6)
        assert result.net_exposure == pytest.approx(1.0, abs=1e-6)

    def test_upper_bound(self) -> None:
        """A cash cap binds for a cautious investor."""
        model, mean = sample_model()
        result = optimize(
            model,
            objective.MeanVariance(mean, 100.0),
            [constraint.FullyInvested(), constraint.Cash(RATE, upper=0.1)],
        )

        assert result.cash == pytest.approx(0.1, abs=1e-6)
        assert result.net_exposure == pytest.approx(0.9, abs=1e-6)

    def test_position_in_list_does_not_matter(self) -> None:
        """Cash is applied first, wherever it is listed."""
        model, mean = sample_model()
        before = optimize(
            model, objective.MeanVariance(mean, 20.0), [constraint.Cash(RATE), constraint.FullyInvested()]
        )
        after = optimize(model, objective.MeanVariance(mean, 20.0), [constraint.FullyInvested(), constraint.Cash(RATE)])

        np.testing.assert_allclose(values(before.weights), values(after.weights), atol=1e-8)
        assert before.cash == pytest.approx(after.cash, abs=1e-8)

    def test_cash_neutral_counts_cash(self) -> None:
        """CashNeutral with a cash position: risky net exposure offsets the cash."""
        model, mean = factor_model()
        result = optimize(
            model,
            objective.MaximizeReturn(mean),
            [
                constraint.CashNeutral(),
                constraint.Cash(0.05, upper=0.5),
                constraint.MaxLeverage(2.0),
                model.max_volatility(0.10),
            ],
        )

        assert result.cash is not None
        assert result.net_exposure + result.cash == pytest.approx(0.0, abs=1e-6)

    def test_no_cash_reported_without_it(self) -> None:
        """Cash is None when no cash position was allowed."""
        model, _ = sample_model()
        assert optimize(model, objective.MinimizeRisk(), [constraint.FullyInvested()]).cash is None
