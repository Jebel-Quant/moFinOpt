# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Tests for the spectral estimators ``estimate.nonlinear_shrinkage`` and ``estimate.denoise``."""

from __future__ import annotations

import math

import numpy as np
import pytest

from mofinopt import estimate, risk
from mofinopt.estimate._spectral import _clip_eigenvalues


def _matlab_analytical_shrinkage(x: np.ndarray) -> np.ndarray:
    """Element-by-element transcription of Ledoit and Wolf's Matlab ``analytical_shrinkage``.

    Written independently of ``estimate._spectral._analytical_shrinkage``, with loops in place of
    the vectorised kernel sums, so that a slip in either shows up as a mismatch.
    """
    t_obs, p = x.shape
    x = x - x.mean(axis=0)
    n = t_obs - 1
    sample = x.T @ x / n
    lam_all, u = np.linalg.eigh(sample)
    lam = lam_all[max(0, p - n) :]
    m = len(lam)
    h = n ** (-1.0 / 3.0)
    ftilde = np.zeros(m)
    hftilde = np.zeros(m)
    for i in range(m):
        f_sum = 0.0
        hf_sum = 0.0
        for j in range(m):
            width = h * lam[j]
            z = (lam[i] - lam[j]) / width
            f_sum += 3.0 / 4.0 / math.sqrt(5.0) * max(1.0 - z * z / 5.0, 0.0) / width
            if abs(z) == math.sqrt(5.0):
                hf = -3.0 / 10.0 / math.pi * z
            else:
                hf = -3.0 / 10.0 / math.pi * z + 3.0 / 4.0 / math.sqrt(5.0) / math.pi * (1.0 - z * z / 5.0) * math.log(
                    abs((math.sqrt(5.0) - z) / (math.sqrt(5.0) + z))
                )
            hf_sum += hf / width
        ftilde[i] = f_sum / m
        hftilde[i] = hf_sum / m
    c = p / n
    if p <= n:
        d = [
            lam[i] / ((math.pi * c * lam[i] * ftilde[i]) ** 2 + (1.0 - c - math.pi * c * lam[i] * hftilde[i]) ** 2)
            for i in range(m)
        ]
    else:
        hf0 = (
            (1.0 / math.pi)
            * (
                3.0 / 10.0 / h**2
                + 3.0
                / 4.0
                / math.sqrt(5.0)
                / h
                * (1.0 - 1.0 / 5.0 / h**2)
                * math.log((1.0 + math.sqrt(5.0) * h) / (1.0 - math.sqrt(5.0) * h))
            )
            * float(np.mean(1.0 / lam))
        )
        d0 = 1.0 / (math.pi * (p - n) / n * hf0)
        d = [d0] * (p - n) + [
            lam[i] / (math.pi**2 * lam[i] ** 2 * (ftilde[i] ** 2 + hftilde[i] ** 2)) for i in range(m)
        ]
    return u @ np.diag(d) @ u.T


def _returns(t: int, n: int, seed: int) -> np.ndarray:
    """Correlated returns: three factors plus noise with uneven volatilities."""
    rng = np.random.default_rng(seed)
    loadings = rng.normal(size=(n, 3))
    return (rng.normal(size=(t, 3)) @ loadings.T + rng.normal(size=(t, n)) * np.linspace(0.5, 2.0, n)) * 0.01


def _eig(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Ascending eigenvalues and matching eigenvectors of a symmetric matrix."""
    return np.linalg.eigh(matrix)


class TestCallSite:
    """Input checks before any computation."""

    def test_nonlinear_shrinkage_needs_thirteen_periods(self) -> None:
        """The kernel bandwidth needs ``T - 1 >= 12``."""
        with pytest.raises(ValueError, match="needs at least 13 periods, got 12"):
            estimate.nonlinear_shrinkage(np.ones((12, 3)))

    @pytest.mark.parametrize("function", [estimate.nonlinear_shrinkage, estimate.denoise])
    def test_rejects_non_finite_returns(self, function) -> None:
        """Both reuse the common returns check."""
        bad = _returns(20, 3, 0)
        bad[0, 0] = np.nan
        with pytest.raises(ValueError, match="returns must be finite"):
            function(bad)

    def test_denoise_needs_positive_variance(self) -> None:
        """A constant asset has no correlation to clean."""
        x = _returns(40, 3, 1)
        x[:, 1] = 0.0
        with pytest.raises(ValueError, match="positive sample variance"):
            estimate.denoise(x)

    @pytest.mark.parametrize("function", [estimate.nonlinear_shrinkage, estimate.denoise])
    def test_labels(self, function) -> None:
        """``assets=`` labels the result."""
        model = function(_returns(40, 3, 2), assets=["a", "b", "c"])
        assert isinstance(model, risk.SampleCovariance)
        assert model.assets == ("a", "b", "c")


class TestNonlinearShrinkage:
    """Against the transcribed reference code, and its defining properties."""

    @pytest.mark.parametrize(("t", "n", "seed"), [(60, 10, 0), (100, 40, 1), (30, 50, 2), (13, 20, 3), (250, 5, 4)])
    def test_matches_reference_code(self, t: int, n: int, seed: int) -> None:
        """Agrees with the loop transcription of the authors' Matlab, for n < T and n > T."""
        x = _returns(t, n, seed)
        expected = _matlab_analytical_shrinkage(x)
        assert np.allclose(estimate.nonlinear_shrinkage(x).covariance(), expected, rtol=1e-10, atol=1e-16)

    def test_fixed_example(self) -> None:
        """Pins the eigenvalues on one fixed example, so a change in the formula shows."""
        x = _returns(40, 5, 7)
        shrunk = np.linalg.eigvalsh(estimate.nonlinear_shrinkage(x).covariance())
        reference = np.linalg.eigvalsh(_matlab_analytical_shrinkage(x))
        assert np.allclose(shrunk, reference, rtol=1e-12)

    @pytest.mark.parametrize(("t", "n"), [(60, 20), (30, 50)])
    def test_keeps_eigenvectors_and_is_positive_definite(self, t: int, n: int) -> None:
        """Same eigenvectors as the sample covariance; positive definite even for n > T."""
        x = _returns(t, n, 5)
        sample = np.cov(x, rowvar=False)
        estimate_ = estimate.nonlinear_shrinkage(x).covariance()
        _, vectors = _eig(sample)
        # In the sample's eigenbasis the estimate is diagonal (up to the null space for n > T).
        rotated = vectors.T @ estimate_ @ vectors
        off = rotated - np.diag(np.diag(rotated))
        assert np.abs(off).max() <= 1e-10 * np.abs(rotated).max()
        assert np.linalg.eigvalsh(estimate_).min() > 0

    def test_shrinks_the_spread(self) -> None:
        """The largest eigenvalue comes down and the smallest goes up; the trace barely moves."""
        x = _returns(60, 30, 6)
        sample = np.linalg.eigvalsh(np.cov(x, rowvar=False))
        shrunk = np.linalg.eigvalsh(estimate.nonlinear_shrinkage(x).covariance())
        assert shrunk[-1] < sample[-1]
        assert shrunk[0] > sample[0]
        assert shrunk.sum() == pytest.approx(sample.sum(), rel=0.05)


class TestDenoise:
    """Marchenko-Pastur clipping of the correlation eigenvalues."""

    def test_clipping_keeps_trace_and_eigenvectors_and_lifts(self) -> None:
        """The cleaned correlation has the same trace and eigenvectors; the clipped eigenvalues rise."""
        x = _returns(60, 30, 8)
        correlation = np.corrcoef(x, rowvar=False)
        edge = (1 + math.sqrt(30 / 60)) ** 2
        before, vectors = _eig(correlation)
        cleaned = _clip_eigenvalues(correlation, edge)
        after = np.diag(vectors.T @ cleaned @ vectors)
        assert np.trace(cleaned) == pytest.approx(np.trace(correlation), rel=1e-12)
        rotated = vectors.T @ cleaned @ vectors
        assert np.abs(rotated - np.diag(after)).max() <= 1e-12
        noise = before < edge
        assert noise.sum() >= 2
        assert np.allclose(after[noise], before[noise].mean())
        assert after[noise].min() > before[noise].min()
        assert np.allclose(after[~noise], before[~noise])

    def test_keeps_variances_and_is_positive_definite(self) -> None:
        """Every asset keeps its sample variance; the noisy small eigenvalues no longer make it near-singular."""
        x = _returns(60, 30, 9)
        sample = np.cov(x, rowvar=False)
        cleaned = estimate.denoise(x).covariance()
        assert np.allclose(np.diag(cleaned), np.diag(sample), rtol=1e-12)
        assert np.trace(cleaned) == pytest.approx(np.trace(sample), rel=1e-12)
        assert np.linalg.cond(cleaned) < np.linalg.cond(sample)

    def test_no_eigenvalue_below_the_edge_is_a_no_op(self) -> None:
        """Strongly correlated returns with long history: the sample covariance comes back."""
        rng = np.random.default_rng(10)
        common = rng.normal(size=(2000, 1))
        x = common + 0.01 * rng.normal(size=(2000, 2))
        # Two assets, eigenvalues near 2 and near 0: at most one is below the edge.
        assert np.array_equal(estimate.denoise(x).covariance(), estimate.sample(x).covariance())

    def test_single_eigenvalue_below_the_edge_is_left(self) -> None:
        """Replacing one eigenvalue by its own average changes nothing."""
        correlation = np.array([[1.0, 0.9], [0.9, 1.0]])
        assert _clip_eigenvalues(correlation, 1.5) is correlation
