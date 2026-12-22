# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Tests for the long-only Markowitz portfolio."""

from __future__ import annotations

import numpy as np
import pytest

from mofinopt.portfolio import long_only_markowitz


def test_license_is_available(mosek_license: None) -> None:
    """The license is usable; on CI this fails loudly if the setup hook broke."""


@pytest.mark.usefixtures("mosek_license")
class TestSolve:
    """Solver-backed tests; they need a MOSEK license."""

    def test_weights_are_long_only_and_fully_invested(self) -> None:
        """Weights are non-negative and sum to one."""
        rng = np.random.default_rng(42)
        returns = rng.normal(0.001, 0.02, size=(250, 8))
        weights = long_only_markowitz(returns.mean(axis=0), np.cov(returns, rowvar=False), 5.0)

        assert weights.shape == (8,)
        assert weights.min() >= -1e-8
        assert weights.sum() == pytest.approx(1.0, abs=1e-8)

    def test_minimum_variance_for_uncorrelated_assets(self) -> None:
        """With equal means the optimum is minimum variance: w_i proportional to 1/sigma_i^2."""
        variances = np.array([0.04, 0.09, 0.16])
        weights = long_only_markowitz(np.zeros(3), np.diag(variances))

        expected = (1 / variances) / (1 / variances).sum()
        np.testing.assert_allclose(weights, expected, atol=1e-6)

    def test_low_risk_aversion_picks_the_best_asset(self) -> None:
        """When risk barely matters, everything goes into the highest expected return."""
        weights = long_only_markowitz([0.05, 0.10, 0.07], np.eye(3) * 0.04, risk_aversion=1e-6)

        np.testing.assert_allclose(weights, [0.0, 1.0, 0.0], atol=1e-6)

    def test_long_only_constraint_binds(self) -> None:
        """An asset that would be shorted unconstrained gets zero weight instead."""
        # Asset 1 is dominated: same variance as asset 0, lower return, perfectly correlated.
        covariance = np.array([[0.04, 0.04], [0.04, 0.04]]) + np.eye(2) * 1e-4
        weights = long_only_markowitz([0.10, 0.02], covariance, risk_aversion=1.0)

        np.testing.assert_allclose(weights, [1.0, 0.0], atol=1e-6)

    def test_singular_covariance_is_accepted(self) -> None:
        """A positive semi-definite (rank-deficient) covariance still solves."""
        loadings = np.array([[1.0], [0.5], [0.2]])
        covariance = loadings @ loadings.T * 0.04
        weights = long_only_markowitz([0.05, 0.04, 0.03], covariance, risk_aversion=2.0)

        assert weights.sum() == pytest.approx(1.0, abs=1e-8)
        assert weights.min() >= -1e-8


class TestValidation:
    """Input checks; these run before MOSEK is touched and need no license."""

    def test_mean_must_be_one_dimensional(self) -> None:
        """A 2-D mean is rejected."""
        with pytest.raises(ValueError, match="1-D"):
            long_only_markowitz([[0.1, 0.2]], np.eye(2))

    def test_mean_must_not_be_empty(self) -> None:
        """An empty mean is rejected."""
        with pytest.raises(ValueError, match="non-empty"):
            long_only_markowitz([], np.zeros((0, 0)))

    def test_covariance_shape_must_match(self) -> None:
        """The covariance must be n x n."""
        with pytest.raises(ValueError, match="shape"):
            long_only_markowitz([0.1, 0.2], np.eye(3))

    def test_covariance_must_be_symmetric(self) -> None:
        """An asymmetric covariance is rejected."""
        with pytest.raises(ValueError, match="symmetric"):
            long_only_markowitz([0.1, 0.2], [[1.0, 0.5], [0.0, 1.0]])

    def test_covariance_must_be_psd(self) -> None:
        """An indefinite covariance is rejected."""
        with pytest.raises(ValueError, match="positive semi-definite"):
            long_only_markowitz([0.1, 0.2], [[1.0, 2.0], [2.0, 1.0]])

    @pytest.mark.parametrize("gamma", [0.0, -1.0, float("nan")])
    def test_risk_aversion_must_be_positive(self, gamma: float) -> None:
        """Zero, negative and NaN risk aversion are rejected."""
        with pytest.raises(ValueError, match="risk_aversion"):
            long_only_markowitz([0.1, 0.2], np.eye(2), risk_aversion=gamma)
