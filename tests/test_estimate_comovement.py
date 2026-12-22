# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Tests for ``estimate.ewma_mean``, ``estimate.detone`` and ``estimate.gerber`` (#151)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from skfolio.moments import DetoneCovariance, EmpiricalCovariance, GerberCovariance

from mofinopt import estimate, risk


def _returns(t: int = 200, n: int = 6, seed: int = 0) -> np.ndarray:
    """Returns with a common market factor and uneven volatilities."""
    rng = np.random.default_rng(seed)
    market = rng.normal(size=(t, 1)) * 0.02
    return market * np.linspace(0.5, 1.5, n) + rng.normal(size=(t, n)) * np.linspace(0.01, 0.03, n)


# --- ewma_mean ---


def test_ewma_mean_matches_a_weighted_average() -> None:
    """Weight ``beta^(T-1-t)``, normalised, with ``beta = 2^(-1/halflife)``."""
    x = _returns(t=50, n=3)
    beta = 0.5 ** (1 / 10)
    weights = np.array([beta ** (49 - t) for t in range(50)])
    expected = weights @ x / weights.sum()
    mu = estimate.ewma_mean(x, 10, assets=["a", "b", "c"])
    assert isinstance(mu, estimate.MeanEstimate)
    assert list(mu) == ["a", "b", "c"]
    assert mu.vector == pytest.approx(expected, rel=1e-12)


def test_ewma_mean_with_an_infinite_halflife_is_the_sample_mean() -> None:
    """Equal weights give the plain mean."""
    x = _returns(t=30, n=4)
    assert estimate.ewma_mean(x, math.inf).vector == pytest.approx(x.mean(axis=0), rel=1e-12)


@pytest.mark.parametrize("halflife", [0, -1.0, True])
def test_ewma_mean_halflife_must_be_positive(halflife: float) -> None:
    """The half-life is checked where the call is written."""
    with pytest.raises(ValueError, match="ewma_mean: halflife must be positive"):
        estimate.ewma_mean(_returns(), halflife)


# --- detone ---


def test_detone_with_no_components_is_the_sample_covariance() -> None:
    """Removing nothing leaves the sample covariance."""
    x = _returns()
    expected = estimate.sample(x).covariance()
    assert np.allclose(estimate.detone(x, 0).covariance(), expected, rtol=1e-12, atol=1e-18)


@pytest.mark.parametrize("components", [1, 2])
def test_detone_zeroes_the_removed_eigenvalues(components: int) -> None:
    """Exactly ``components`` zero eigenvalues, the rest positive; sample variances kept."""
    x = _returns()
    model = estimate.detone(x, components, assets=list("abcdef"))
    covariance = model.covariance()
    eigenvalues = np.linalg.eigvalsh(covariance)
    assert np.all(np.abs(eigenvalues[:components]) <= 1e-12 * eigenvalues[-1])
    assert np.all(eigenvalues[components:] > 1e-6 * eigenvalues[-1])
    assert np.diag(covariance) == pytest.approx(x.var(axis=0, ddof=1), rel=1e-10)
    assert model.assets == tuple("abcdef")


def test_detone_removes_the_market_direction() -> None:
    """The largest sample-correlation eigenvector ``v`` spans the null space, after both rescalings.

    Removing it leaves ``C - lambda v v'``, whose diagonal ``s^2 = 1 - lambda v^2`` is
    rescaled to one, and the volatilities ``d`` scale it back: the null vector is ``s v / d``.
    """
    x = _returns()
    volatility = x.std(axis=0, ddof=1)
    values, vectors = np.linalg.eigh(np.corrcoef(x, rowvar=False))
    v = vectors[:, -1]
    direction = np.sqrt(1.0 - values[-1] * v**2) * v / volatility
    covariance = estimate.detone(x).covariance()
    assert np.linalg.norm(covariance @ direction) <= 1e-10 * np.linalg.norm(covariance) * np.linalg.norm(direction)


@pytest.mark.parametrize("components", [1, 2])
def test_detone_matches_skfolio(components: int) -> None:
    """Detoning matches skfolio's DetoneCovariance on the sample covariance, without its PSD repair."""
    x = _returns()
    reference = DetoneCovariance(
        covariance_estimator=EmpiricalCovariance(nearest=False), n_markets=components, nearest=False
    )
    expected = reference.fit(x).covariance_
    assert np.allclose(estimate.detone(x, components).covariance(), expected, rtol=1e-10, atol=1e-18)


@pytest.mark.parametrize("components", [-1, 6, 1.0, True])
def test_detone_components_are_checked(components: int) -> None:
    """``components`` is an integer from 0 to n - 1."""
    with pytest.raises(ValueError, match=r"detone: components must be an integer from 0 to n - 1 = 5"):
        estimate.detone(_returns(), components)


def test_detone_needs_varying_assets() -> None:
    """A constant asset has no correlation to remove."""
    x = _returns()
    x[:, 2] = 0.0
    with pytest.raises(ValueError, match="detone: every asset needs a positive sample variance"):
        estimate.detone(x)


# --- gerber ---


def _loop_gerber(x: np.ndarray, threshold: float) -> np.ndarray:
    """Gerber et al. (2022): (concordant - discordant) / (T - neither), pair by pair and period by period."""
    t, n = x.shape
    limit = threshold * x.std(axis=0)
    g = np.eye(n)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            same = opposite = neither = 0
            for k in range(t):
                up_i, down_i = x[k, i] >= limit[i], x[k, i] <= -limit[i]
                up_j, down_j = x[k, j] >= limit[j], x[k, j] <= -limit[j]
                same += (up_i and up_j) or (down_i and down_j)
                opposite += (up_i and down_j) or (down_i and up_j)
                neither += not (up_i or down_i or up_j or down_j)
            g[i, j] = (same - opposite) / (t - neither) if t > neither else 0.0
    return g


def _correlation_of(covariance: np.ndarray) -> np.ndarray:
    """The correlation matrix of ``covariance``."""
    volatility = np.sqrt(np.diag(covariance))
    return covariance / np.outer(volatility, volatility)


@pytest.mark.parametrize("threshold", [0.3, 0.5, 1.0])
def test_gerber_matches_the_loop(threshold: float) -> None:
    """The covariance is the statistic scaled by the sample volatilities."""
    x = _returns(t=120)
    volatility = x.std(axis=0, ddof=1)
    expected = _loop_gerber(x, threshold) * np.outer(volatility, volatility)
    assert np.allclose(estimate.gerber(x, threshold).covariance(), expected, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("threshold", [0.3, 0.5, 0.9])
def test_gerber_matches_skfolio(threshold: float) -> None:
    """The correlation equals skfolio's GerberCovariance (PSD variant); the variances are the sample ones."""
    x = _returns(t=120)
    reference = GerberCovariance(threshold=threshold, nearest=False).fit(x).covariance_
    ours = estimate.gerber(x, threshold).covariance()
    assert np.allclose(_correlation_of(ours), _correlation_of(reference), rtol=0.0, atol=1e-12)
    assert np.diag(ours) == pytest.approx(x.var(axis=0, ddof=1), rel=1e-12)


def test_gerber_is_psd_where_the_2015_statistic_is_not() -> None:
    """With few periods, (c - d) / (c + d) is indefinite; the 2022 statistic stays a valid risk model."""
    x = np.random.default_rng(0).normal(size=(12, 5))
    limit = 0.5 * x.std(axis=0)
    moves = (x >= limit).astype(float) - (x <= -limit)
    beyond = np.abs(moves)
    old = (moves.T @ moves) / (beyond.T @ beyond)
    assert np.linalg.eigvalsh(old)[0] < -0.05
    covariance = estimate.gerber(x).covariance()
    eigenvalues = np.linalg.eigvalsh(covariance)
    assert eigenvalues[0] >= -1e-12 * eigenvalues[-1]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_gerber_is_scale_invariant(seed: int) -> None:
    """Scaling an asset scales only its row and column."""
    x = _returns(t=60, seed=seed)
    scale = np.array([1.0, 2.0, 0.5, 10.0, 1.0, 3.0])
    base = estimate.gerber(x).covariance()
    scaled = estimate.gerber(x * scale).covariance()
    assert np.allclose(scaled, base * np.outer(scale, scale), rtol=1e-10, atol=0.0)
    assert isinstance(estimate.gerber(x), risk.SampleCovariance)


def test_gerber_assets_that_never_move_are_uncorrelated() -> None:
    """Above threshold 1 an asset can have no moves: it gets zero correlation and keeps its variance."""
    x = np.array([[1.0, 2.0], [-1.0, -2.0], [1.0, 0.1], [-1.0, -0.1]])
    covariance = estimate.gerber(x, threshold=1.5).covariance()
    assert covariance[0, 1] == 0.0
    assert np.diag(covariance) == pytest.approx(x.var(axis=0, ddof=1))


@pytest.mark.parametrize("threshold", [0.0, -0.5, math.inf, True])
def test_gerber_threshold_is_checked(threshold: float) -> None:
    """The threshold is positive and finite."""
    with pytest.raises(ValueError, match="gerber: threshold must be positive and finite"):
        estimate.gerber(_returns(), threshold)


def test_gerber_needs_varying_assets() -> None:
    """A constant asset has no moves to count."""
    x = _returns()
    x[:, 0] = 0.0
    with pytest.raises(ValueError, match="gerber: every asset needs a positive sample variance"):
        estimate.gerber(x)
