# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Tests for ``estimate.nearest_psd`` (Higham 1988, 2002)."""

from __future__ import annotations

import numpy as np
import pytest

from mofinopt import estimate, risk
from mofinopt.estimate import _spectral

#: Higham (2002), section 4: the 3x3 example and its nearest correlation matrix to 4 decimals.
HIGHAM = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0]])
HIGHAM_NEAREST = np.array([[1.0, 0.7607, 0.1573], [0.7607, 1.0, 0.7607], [0.1573, 0.7607, 1.0]])


def _broken_correlation(n: int, seed: int) -> np.ndarray:
    """A symmetric matrix with unit diagonal and off-diagonals in [-1, 1], typically not PSD."""
    rng = np.random.default_rng(seed)
    upper = np.triu(rng.uniform(-1.0, 1.0, size=(n, n)), 1)
    return upper + upper.T + np.eye(n)


def _smallest_eigenvalue(matrix: np.ndarray) -> float:
    """The smallest eigenvalue of a symmetric matrix."""
    return float(np.linalg.eigvalsh(matrix)[0])


class TestCallSite:
    """Bad input fails before any computation."""

    @pytest.mark.parametrize("matrix", [np.ones(3), np.ones((2, 3)), np.ones((0, 0))])
    def test_rejects_non_square(self, matrix: np.ndarray) -> None:
        """Only non-empty square matrices are accepted."""
        with pytest.raises(ValueError, match="square and non-empty"):
            estimate.nearest_psd(matrix)

    def test_rejects_non_finite(self) -> None:
        """NaN and infinity are refused."""
        with pytest.raises(ValueError, match="NaN or infinite"):
            estimate.nearest_psd([[1.0, np.nan], [np.nan, 1.0]])


class TestCovariance:
    """``correlation=False``: clip the negative eigenvalues of the symmetric part."""

    def test_psd_input_is_unchanged(self) -> None:
        """A PSD matrix comes back exactly."""
        a = np.array([[0.04, 0.01], [0.01, 0.09]])
        assert np.array_equal(estimate.nearest_psd(a), a)

    def test_repairs_an_indefinite_matrix(self) -> None:
        """The result is symmetric PSD and accepted by SampleCovariance."""
        a = 0.04 * _broken_correlation(6, 1)
        assert _smallest_eigenvalue(a) < 0
        repaired = estimate.nearest_psd(a)
        assert np.allclose(repaired, repaired.T, atol=1e-15)
        assert _smallest_eigenvalue(repaired) > -1e-12
        risk.SampleCovariance(repaired)

    def test_is_the_nearest(self) -> None:
        """No other PSD matrix nearby is closer (Higham 1988 optimality, spot-checked)."""
        a = _broken_correlation(5, 2)
        repaired = estimate.nearest_psd(a)
        distance = np.linalg.norm(repaired - a)
        rng = np.random.default_rng(3)
        for _ in range(200):
            noise = rng.normal(scale=0.05, size=a.shape)
            other = estimate.nearest_psd(repaired + (noise + noise.T) / 2)
            assert np.linalg.norm(other - a) >= distance - 1e-12

    def test_symmetrises_its_input(self) -> None:
        """A non-symmetric input is replaced by its symmetric part first."""
        a = np.array([[1.0, 0.2], [0.0, 1.0]])
        assert np.allclose(estimate.nearest_psd(a), [[1.0, 0.1], [0.1, 1.0]])


class TestCorrelation:
    """``correlation=True``: Higham's alternating projections."""

    def test_higham_example(self) -> None:
        """Reproduces the published nearest correlation matrix."""
        assert np.allclose(estimate.nearest_psd(HIGHAM, correlation=True), HIGHAM_NEAREST, atol=5e-5)

    def test_valid_correlation_is_unchanged(self) -> None:
        """A correlation matrix comes back exactly."""
        a = np.array([[1.0, 0.3], [0.3, 1.0]])
        assert np.array_equal(estimate.nearest_psd(a, correlation=True), a)

    @pytest.mark.parametrize("seed", range(5))
    def test_unit_diagonal_and_psd(self, seed: int) -> None:
        """The result has an exact unit diagonal, is PSD and goes into SampleCovariance."""
        repaired = estimate.nearest_psd(_broken_correlation(8, seed), correlation=True)
        assert np.allclose(np.diag(repaired), 1.0, rtol=0, atol=1e-15)
        assert np.allclose(repaired, repaired.T, atol=1e-15)
        assert _smallest_eigenvalue(repaired) > -1e-12
        risk.SampleCovariance(repaired)

    def test_psd_with_wrong_diagonal_is_rescaled(self) -> None:
        """A PSD matrix whose diagonal is not one still gets projected."""
        repaired = estimate.nearest_psd(np.diag([4.0, 1.0]), correlation=True)
        assert np.allclose(repaired, np.eye(2))

    def test_reports_non_convergence(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Running out of iterations is an error, not a silently wrong answer."""
        monkeypatch.setattr(_spectral, "_MAX_ITERATIONS", 1)
        with pytest.raises(ValueError, match="did not converge in 1 iterations"):
            estimate.nearest_psd(HIGHAM, correlation=True)
