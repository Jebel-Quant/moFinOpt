# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Tests for ``estimate.ewma`` and ``estimate.iewma`` (RiskMetrics; Johansson et al. 2023)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from mofinopt import estimate, risk


def _returns(t: int = 40, n: int = 3, seed: int = 0) -> np.ndarray:
    """Correlated returns with uneven volatilities."""
    rng = np.random.default_rng(seed)
    mixing = np.array([[1.0, 0.0, 0.0], [0.6, 0.8, 0.0], [-0.3, 0.2, 0.9]])[:n, :n]
    return rng.normal(size=(t, n)) @ mixing.T * np.array([0.01, 0.02, 0.03])[:n]


def _beta(halflife: float) -> float:
    """``2^(-1/H)``, written out independently of the module."""
    return math.exp(-math.log(2.0) / halflife)


def _direct_ewma(r: np.ndarray, halflife: float) -> np.ndarray:
    """``sum_t w_t r_t r_t' / sum_t w_t`` with ``w_t = beta^(T-1-t)``, as an explicit loop."""
    t_count, n = r.shape
    beta = _beta(halflife)
    total = np.zeros((n, n))
    weight_sum = 0.0
    for t in range(t_count):
        w = beta ** (t_count - 1 - t)
        total += w * np.outer(r[t], r[t])
        weight_sum += w
    return total / weight_sum


def _direct_iewma(r: np.ndarray, h_vol: float, h_cor: float, clip: float | None = None) -> np.ndarray:
    """Section 2.5 of the paper, period by period, with every EWMA summed out in full (no recursion)."""
    t_count, _n = r.shape

    def vol_after(t: int) -> np.ndarray:
        """Volatilities predicted from periods ``0 .. t`` (inclusive)."""
        return np.sqrt(np.diag(_direct_ewma(r[: t + 1], h_vol)))

    standardised = []
    for t in range(1, t_count):
        z = r[t] / vol_after(t - 1)
        standardised.append(z if clip is None else np.clip(z, -clip, clip))
    r_tilde = _direct_ewma(np.array(standardised), h_cor)
    d = np.diag(1 / np.sqrt(np.diag(r_tilde)))
    correlation = d @ r_tilde @ d
    vol = np.diag(vol_after(t_count - 1))
    return vol @ correlation @ vol


class TestCallSite:
    """Bad arguments fail before any computation."""

    @pytest.mark.parametrize("halflife", [0.0, -1.0, math.nan, True])
    def test_ewma_rejects_bad_halflife(self, halflife: float) -> None:
        """The half-life must be positive; infinity is allowed."""
        with pytest.raises(ValueError, match="ewma: halflife must be positive"):
            estimate.ewma(_returns(), halflife)

    def test_iewma_rejects_bad_halflives(self) -> None:
        """Each half-life is checked under its own name."""
        with pytest.raises(ValueError, match="volatility_halflife must be positive"):
            estimate.iewma(_returns(), 0.0, 10.0)
        with pytest.raises(ValueError, match="correlation_halflife must be positive"):
            estimate.iewma(_returns(), 10.0, -2.0)

    @pytest.mark.parametrize("clip", [0.0, -1.0, math.inf, math.nan])
    def test_iewma_rejects_bad_clip(self, clip: float) -> None:
        """``clip`` must be positive and finite."""
        with pytest.raises(ValueError, match="clip must be positive and finite"):
            estimate.iewma(_returns(), 5.0, 10.0, clip=clip)

    def test_rejects_bad_returns(self) -> None:
        """The returns table is validated like the other estimators'."""
        with pytest.raises(ValueError, match="T >= 2"):
            estimate.ewma(np.ones((1, 3)), 5.0)
        with pytest.raises(ValueError, match="finite"):
            estimate.iewma([[0.01, np.nan], [0.02, 0.01]], 5.0, 10.0)

    def test_iewma_needs_a_volatility_to_standardise_by(self) -> None:
        """An asset with no return so far cannot be divided by its volatility."""
        r = _returns()
        r[0, 1] = 0.0
        with pytest.raises(ValueError, match="zero EWMA volatility"):
            estimate.iewma(r, 5.0, 10.0)

    def test_iewma_needs_standardised_returns_to_correlate(self) -> None:
        """An asset that only moved in the first period has no correlations."""
        r = _returns()
        r[1:, 2] = 0.0
        with pytest.raises(ValueError, match="standardised returns are all zero"):
            estimate.iewma(r, 5.0, 10.0, clip=None)


class TestEwma:
    """The RiskMetrics estimate, against an explicit weighted sum."""

    @pytest.mark.parametrize("halflife", [1.0, 5.0, 20.0])
    def test_matches_the_weighted_sum(self, halflife: float) -> None:
        """Normalised exponential weights, no demeaning."""
        r = _returns()
        model = estimate.ewma(r, halflife)
        assert isinstance(model, risk.SampleCovariance)
        assert np.allclose(model.covariance(), _direct_ewma(r, halflife), rtol=1e-12, atol=0)

    def test_infinite_halflife_is_the_second_moment(self) -> None:
        """Equal weights: ``R'R / T`` (the returns are not demeaned)."""
        r = _returns() + 0.05
        assert np.allclose(estimate.ewma(r, math.inf).covariance(), r.T @ r / len(r), rtol=1e-12, atol=0)

    def test_latest_period_counts_most(self) -> None:
        """A shock in the last period moves the estimate more than the same shock earlier."""
        r = _returns()
        late, early = r.copy(), r.copy()
        late[-1, 0] = early[0, 0] = 0.2
        assert estimate.ewma(late, 5.0).variance([1, 0, 0]) > estimate.ewma(early, 5.0).variance([1, 0, 0])

    def test_labels(self) -> None:
        """``assets`` labels the result."""
        assert estimate.ewma(_returns(), 5.0, assets=["a", "b", "c"]).assets == ("a", "b", "c")


class TestIewma:
    """The iterated EWMA, against the paper's definition written out period by period."""

    @pytest.mark.parametrize(("h_vol", "h_cor"), [(5.0, 20.0), (10.0, 10.0), (3.0, math.inf)])
    def test_matches_the_paper(self, h_vol: float, h_cor: float) -> None:
        """Volatilities, standardisation by the previous prediction, correlation, rescale."""
        r = _returns(t=60)
        model = estimate.iewma(r, h_vol, h_cor, assets=["a", "b", "c"], clip=None)
        assert model.assets == ("a", "b", "c")
        assert np.allclose(model.covariance(), _direct_iewma(r, h_vol, h_cor), rtol=1e-10, atol=0)

    @pytest.mark.parametrize("clip", [4.2, 2.0])
    def test_clip_matches_the_paper(self, clip: float) -> None:
        """Winsorising the standardised returns (4.2 by default), with a shock large enough to be clipped."""
        r = _returns(t=60)
        r[30, 1] = 0.5
        model = estimate.iewma(r, 5.0, 20.0, clip=clip)
        assert np.allclose(model.covariance(), _direct_iewma(r, 5.0, 20.0, clip=clip), rtol=1e-10, atol=0)
        assert not np.allclose(model.covariance(), estimate.iewma(r, 5.0, 20.0, clip=None).covariance())

    def test_clips_at_4_2_by_default(self) -> None:
        """The default is the paper's rule of thumb."""
        r = _returns(t=60)
        r[30, 1] = 0.5
        default = estimate.iewma(r, 5.0, 20.0).covariance()
        assert np.array_equal(default, estimate.iewma(r, 5.0, 20.0, clip=4.2).covariance())

    def test_diagonal_is_the_volatility_ewma(self) -> None:
        """The variances are exactly the EWMA variances; only the correlations differ."""
        r = _returns(t=60)
        assert np.allclose(
            np.diag(estimate.iewma(r, 5.0, 20.0).covariance()),
            np.diag(estimate.ewma(r, 5.0).covariance()),
            rtol=1e-12,
            atol=0,
        )

    def test_is_psd(self) -> None:
        """``D C D`` with ``C`` a correlation matrix, so the estimate is PSD; so is the EWMA."""
        r = _returns(t=200, seed=3)
        for model in (estimate.iewma(r, 5.0, 40.0), estimate.ewma(r, 10.0)):
            assert np.linalg.eigvalsh(model.covariance())[0] > 0
