# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Tests for ``estimate.cm_iewma``, the combined iterated EWMA (Johansson et al. 2023, section 3.2)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from mofinopt import constraint, estimate, objective, optimize, risk

PAIRS = [(5, 15), (20, 60)]
THREE = [(5, 15), (20, 60), (60, 120)]


def returns(seed: int = 0, periods: int = 120, n: int = 4) -> np.ndarray:
    """Returns whose volatility doubles halfway, so short and long half-lives disagree."""
    rng = np.random.default_rng(seed)
    scale = np.where(np.arange(periods) < periods // 2, 0.01, 0.02)[:, None]
    mixing = np.eye(n) + 0.3
    return rng.standard_normal((periods, n)) @ mixing * scale


def precision_factor(covariance: np.ndarray) -> np.ndarray:
    """Lower-triangular ``L`` with ``L L' = covariance^-1``."""
    return np.linalg.cholesky(np.linalg.inv(covariance))


def candidate_factors(r: np.ndarray, pairs: list[tuple[float, float]], end: int) -> list[np.ndarray]:
    """Each candidate's precision factor from the public ``estimate.iewma`` on ``r[:end]``."""
    return [precision_factor(estimate.iewma(r[:end], vol, cor).covariance()) for vol, cor in pairs]


def log_likelihood(r: np.ndarray, pairs: list[tuple[float, float]], window: int, weights: np.ndarray) -> float:
    """The paper's objective, written out directly: ``sum_j [sum_i log (L_j)_ii - ||L_j' r_j||^2 / 2]``."""
    total = 0.0
    for j in range(r.shape[0] - window, r.shape[0]):
        mixed = sum(w * f for w, f in zip(weights, candidate_factors(r, pairs, j), strict=True))
        total += float(np.sum(np.log(np.diag(mixed))) - 0.5 * np.sum((mixed.T @ r[j]) ** 2))
    return total


def golden_section(function, low: float = 0.0, high: float = 1.0, tolerance: float = 1e-10) -> float:
    """The maximiser of a concave ``function`` on ``[low, high]``."""
    ratio = (np.sqrt(5.0) - 1.0) / 2.0
    a, b = low, high
    while b - a > tolerance:
        c, d = b - ratio * (b - a), a + ratio * (b - a)
        if function(c) >= function(d):
            b = d
        else:
            a = c
    return (a + b) / 2.0


class TestEstimate:
    """The combination, its weights and its fit."""

    def test_one_pair_is_iewma(self) -> None:
        """With a single candidate the combination is that candidate's IEWMA."""
        r = returns()
        combined = estimate.cm_iewma(r, [(20, 60)])
        np.testing.assert_allclose(combined.covariance(), estimate.iewma(r, 20, 60).covariance(), rtol=1e-10)
        assert combined.weights == (1.0,)
        assert combined.halflife_pairs == ((20.0, 60.0),)

    def test_returns_a_labelled_risk_model(self) -> None:
        """It is a SampleCovariance (so it goes into optimize) and keeps the labels."""
        combined = estimate.cm_iewma(returns(), PAIRS, assets=list("ABCD"))
        assert isinstance(combined, risk.SampleCovariance)
        assert combined.assets == ("A", "B", "C", "D")

    def test_works_in_optimize(self, mosek_license: None) -> None:
        """The combination is a working risk model: the minimum-variance portfolio has its volatility."""
        combined = estimate.cm_iewma(returns(), THREE)
        result = optimize(combined, objective.MinimizeRisk(), [constraint.FullyInvested()])
        w = np.array(list(result.weights.values()))
        assert result.volatility == pytest.approx(float(np.sqrt(w @ combined.covariance() @ w)), rel=1e-9)

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_weights_are_on_the_simplex(self, seed: int) -> None:
        """The mixture weights are non-negative and add up to one."""
        weights = np.array(estimate.cm_iewma(returns(seed), THREE).weights)
        assert np.all(weights >= 0.0)
        assert weights.sum() == pytest.approx(1.0, abs=1e-12)

    @pytest.mark.parametrize(("seed", "window"), [(0, 10), (1, 20), (3, 5)])
    def test_two_candidates_match_a_line_search(self, seed: int, window: int) -> None:
        """Two candidates: the weight matches a golden-section search on the paper's objective."""
        r = returns(seed)
        combined = estimate.cm_iewma(r, PAIRS, window=window)
        best = golden_section(lambda s: log_likelihood(r, PAIRS, window, np.array([s, 1.0 - s])))
        reference = np.array([best, 1.0 - best])
        # The barrier method stops within 1e-10 of the optimal log-likelihood; the weight
        # itself is determined to about the square root of that over the curvature.
        assert (
            log_likelihood(r, PAIRS, window, np.array(combined.weights))
            >= log_likelihood(r, PAIRS, window, reference) - 1e-9
        )
        np.testing.assert_allclose(combined.weights, reference, atol=1e-4)

    def test_three_candidates_beat_every_grid_point(self) -> None:
        """Three candidates: the fit is at least as likely as every point of a 0.05 simplex grid."""
        r = returns(4)
        fitted = log_likelihood(r, THREE, 10, np.array(estimate.cm_iewma(r, THREE).weights))
        grid = [
            np.array([a, b, 1.0 - a - b]) / 1.0
            for a, b in itertools.product(np.linspace(0.0, 1.0, 21), repeat=2)
            if a + b <= 1.0 + 1e-12
        ]
        assert fitted >= max(log_likelihood(r, THREE, 10, np.clip(g, 0.0, None)) for g in grid) - 1e-9

    def test_covariance_is_the_mixed_precision_factor(self) -> None:
        """The prediction is ``(L L')^-1`` with ``L`` the weighted sum of the final factors."""
        r = returns(5)
        combined = estimate.cm_iewma(r, THREE)
        mixed = sum(w * f for w, f in zip(combined.weights, candidate_factors(r, THREE, r.shape[0]), strict=True))
        np.testing.assert_allclose(combined.covariance(), np.linalg.inv(mixed @ mixed.T), rtol=1e-8)

    def test_is_positive_definite(self) -> None:
        """The combination is symmetric positive definite."""
        covariance = estimate.cm_iewma(returns(6), THREE).covariance()
        np.testing.assert_array_equal(covariance, covariance.T)
        assert np.linalg.eigvalsh(covariance).min() > 0.0

    def test_identical_candidates_split_evenly(self) -> None:
        """Two copies of one candidate leave the fit indifferent; it stays at the even split."""
        combined = estimate.cm_iewma(returns(7), [(20, 60), (20, 60)])
        np.testing.assert_allclose(combined.weights, [0.5, 0.5], atol=1e-9)
        np.testing.assert_allclose(combined.covariance(), estimate.iewma(returns(7), 20, 60).covariance(), rtol=1e-9)

    def test_clip_is_passed_to_the_candidates(self) -> None:
        """``clip=None`` reaches every candidate IEWMA."""
        r = returns(8)
        combined = estimate.cm_iewma(r, [(10, 30)], clip=None)
        np.testing.assert_allclose(combined.covariance(), estimate.iewma(r, 10, 30, clip=None).covariance(), rtol=1e-10)


class TestCallSite:
    """Mistakes fail at the call, with the estimator named."""

    @pytest.mark.parametrize("pairs", [[], [(10,)], [(10, 20, 30)], [10]])
    def test_pairs_must_be_pairs(self, pairs: list) -> None:
        """At least one pair, and every entry a (volatility, correlation) pair."""
        with pytest.raises(ValueError, match="cm_iewma: halflife_pairs"):
            estimate.cm_iewma(returns(), pairs)

    @pytest.mark.parametrize(
        ("pairs", "name"), [([(0, 10)], "volatility_halflife"), ([(10, -1)], "correlation_halflife")]
    )
    def test_halflives_must_be_positive(self, pairs: list, name: str) -> None:
        """Each half-life is positive."""
        with pytest.raises(ValueError, match=f"cm_iewma: {name}"):
            estimate.cm_iewma(returns(), pairs)

    @pytest.mark.parametrize("window", [0, 119, 2.5, True])
    def test_window_is_checked(self, window: object) -> None:
        """The window is an integer from 1 to T - 2."""
        with pytest.raises(ValueError, match="cm_iewma: window"):
            estimate.cm_iewma(returns(), PAIRS, window=window)  # type: ignore[arg-type]

    def test_clip_is_checked(self) -> None:
        """``clip`` is positive and finite, or None."""
        with pytest.raises(ValueError, match="cm_iewma: clip"):
            estimate.cm_iewma(returns(), PAIRS, clip=0.0)

    def test_singular_candidates_are_refused(self) -> None:
        """More assets than periods leaves a candidate singular, which cannot be inverted."""
        r = np.random.default_rng(9).normal(0.0, 0.01, size=(6, 10))
        with pytest.raises(ValueError, match="cm_iewma: a candidate IEWMA covariance is singular"):
            estimate.cm_iewma(r, PAIRS, window=2)

    def test_candidate_errors_name_cm_iewma(self) -> None:
        """An asset with no volatility to standardise by fails with this estimator's name."""
        r = returns()
        r[:, 0] = 0.0
        with pytest.raises(ValueError, match="cm_iewma: an asset has zero EWMA volatility"):
            estimate.cm_iewma(r, PAIRS)
