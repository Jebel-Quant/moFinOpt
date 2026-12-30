# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Tests for mofinopt.objective against closed forms."""

from __future__ import annotations

import numpy as np
import pytest
from api_data import factor_model, sample_model, values

from mofinopt import constraint, objective, optimize


def test_mean_variance_risk_aversion_positive() -> None:
    """Risk aversion must be positive, checked at the call."""
    with pytest.raises(ValueError, match="risk_aversion"):
        objective.MeanVariance([0.1, 0.2], risk_aversion=0.0)


def test_reprs() -> None:
    """Objectives print as written."""
    assert repr(objective.MinimizeRisk()) == "MinimizeRisk()"
    assert repr(objective.MeanVariance([0.1], 2.0)).startswith("MeanVariance(")


@pytest.mark.usefixtures("mosek_license")
class TestSolve:
    """Objectives inside an optimisation; they need a MOSEK license."""

    def test_minimize_risk_matches_closed_form(self) -> None:
        """Fully invested minimum variance: w = inv(S) 1 / (1' inv(S) 1)."""
        model, _ = sample_model()
        sigma = model.covariance()
        expected = np.linalg.solve(sigma, np.ones(model.n_assets))
        expected /= expected.sum()

        result = optimize(model, objective.MinimizeRisk(), [constraint.FullyInvested()])

        assert result.volatility == pytest.approx(np.sqrt(expected @ sigma @ expected), rel=1e-6)
        np.testing.assert_allclose(values(result.weights), expected, atol=1e-4)
        assert result.expected_return is None

    def test_mean_variance_matches_closed_form(self) -> None:
        """Fully invested, unconstrained sign: w = inv(S)(mu - lambda 1) / gamma."""
        model, mean = sample_model()
        sigma = model.covariance()
        mu = values(mean)
        gamma = 20.0
        inv_one = np.linalg.solve(sigma, np.ones(len(mu)))
        inv_mu = np.linalg.solve(sigma, mu)
        lam = (inv_mu.sum() - gamma) / inv_one.sum()
        expected = (inv_mu - lam * inv_one) / gamma

        result = optimize(model, objective.MeanVariance(mean, gamma), [constraint.FullyInvested()])

        def utility(w: np.ndarray) -> float:
            """Mean-variance utility of ``w``."""
            return float(mu @ w - 0.5 * gamma * w @ sigma @ w)

        np.testing.assert_allclose(values(result.weights), expected, atol=1e-4)
        assert utility(values(result.weights)) == pytest.approx(utility(expected), abs=1e-8)

    def test_maximize_return_matches_closed_form(self) -> None:
        """Cash-neutral, vol-capped: w proportional to inv(S)(mu - lambda 1), scaled to the cap."""
        model, mean = factor_model(seed=4, n=10)
        sigma = model.covariance()
        mu = values(mean)
        inv = np.linalg.inv(sigma)
        one = np.ones(len(mu))
        direction = inv @ (mu - (one @ inv @ mu) / (one @ inv @ one))
        expected = direction * 0.10 / np.sqrt(direction @ sigma @ direction)

        result = optimize(model, objective.MaximizeReturn(mean), [constraint.CashNeutral(), model.max_volatility(0.10)])

        assert result.expected_return == pytest.approx(mu @ expected, rel=1e-6)
        np.testing.assert_allclose(values(result.weights), expected, atol=1e-3)
