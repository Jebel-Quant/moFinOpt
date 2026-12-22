# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Tests for uncertainty.Box.estimate / Ellipsoid.estimate and the chi-square quantile behind them (#150)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from mofinopt import constraint, objective, optimize, risk, uncertainty
from mofinopt._stats import chi2_cdf, chi2_quantile, regularized_gamma

MU = np.array([0.01, 0.005, 0.0, 0.008])
SIGMA = np.diag([0.05, 0.03, 0.02, 0.04]) @ (0.5 * np.eye(4) + 0.5) @ np.diag([0.05, 0.03, 0.02, 0.04])
CHOLESKY = np.linalg.cholesky(SIGMA)


def _returns(t: int, rng: np.random.Generator) -> np.ndarray:
    """``t`` normal returns with mean ``MU`` and covariance ``SIGMA``."""
    return MU + rng.standard_normal((t, 4)) @ CHOLESKY.T


class TestChiSquare:
    """The chi-square quantile agrees with scipy without depending on it."""

    @pytest.mark.parametrize("degrees", [1, 2, 3, 4, 7, 20, 100, 500])
    @pytest.mark.parametrize("probability", [1e-6, 0.01, 0.3, 0.5, 0.9, 0.95, 0.99, 1 - 1e-6])
    def test_quantile_matches_scipy(self, degrees: int, probability: float) -> None:
        """Relative error below 1e-10 across small and large degrees and both tails."""
        assert chi2_quantile(probability, degrees) == pytest.approx(stats.chi2.ppf(probability, degrees), rel=1e-10)

    @pytest.mark.parametrize("degrees", [1, 5, 50])
    def test_cdf_matches_scipy(self, degrees: int) -> None:
        """The CDF on both sides of the series / continued-fraction switch."""
        for x in [0.01, 0.5, degrees / 2, degrees, 2 * degrees + 5, 4 * degrees + 40]:
            assert chi2_cdf(x, degrees) == pytest.approx(stats.chi2.cdf(x, degrees), rel=1e-12, abs=1e-300)

    def test_gamma_at_zero(self) -> None:
        """P(a, 0) = 0."""
        assert regularized_gamma(2.0, 0.0) == 0.0

    @pytest.mark.parametrize("probability", [0.0, 1.0, -0.1, float("nan")])
    def test_rejects_bad_probabilities(self, probability: float) -> None:
        """The quantile needs 0 < p < 1."""
        with pytest.raises(ValueError, match="probability must be between 0 and 1"):
            chi2_quantile(probability, 3)


class TestEstimate:
    """The sets' sizes, labels and argument checks."""

    def test_box_radius_is_the_normal_interval(self) -> None:
        """z_{(1+c)/2} s_i / sqrt(T) per asset."""
        x = _returns(80, np.random.default_rng(0))
        box = uncertainty.Box.estimate(x, 0.9)
        z = stats.norm.ppf(0.95)
        assert np.allclose(box.radius, z * x.std(axis=0, ddof=1) / math.sqrt(80), rtol=1e-10)

    def test_ellipsoid_is_the_chi_square_set(self) -> None:
        """Q = S / T and radius sqrt(chi2_n(c))."""
        x = _returns(80, np.random.default_rng(0))
        ellipsoid = uncertainty.Ellipsoid.estimate(x, 0.9)
        assert np.allclose(ellipsoid.covariance, np.cov(x, rowvar=False) / 80)
        assert ellipsoid.radius == pytest.approx(math.sqrt(stats.chi2.ppf(0.9, 4)), rel=1e-10)
        assert ellipsoid.assets is None

    def test_one_asset(self) -> None:
        """A single column gives a 1 x 1 shape matrix."""
        x = _returns(50, np.random.default_rng(1))[:, :1]
        assert np.asarray(uncertainty.Ellipsoid.estimate(x).covariance).shape == (1, 1)

    def test_labels(self) -> None:
        """A DataFrame lends its columns; given labels win."""
        frame = pd.DataFrame(_returns(40, np.random.default_rng(2)), columns=list("abcd"))
        box = uncertainty.Box.estimate(frame)
        assert list(box.radius) == list("abcd")
        assert uncertainty.Ellipsoid.estimate(frame).assets == tuple("abcd")
        assert uncertainty.Ellipsoid.estimate(frame.to_numpy(), assets="wxyz").assets == tuple("wxyz")

    @pytest.mark.parametrize("cls", [uncertainty.Box, uncertainty.Ellipsoid])
    def test_bootstrap_is_seeded_and_close_to_the_formula(self, cls: type) -> None:
        """Seeded resamples repeat, and land near the normal-theory size for normal data."""
        x = _returns(400, np.random.default_rng(3))
        one = cls.estimate(x, 0.9, bootstrap=4000, seed=7)
        two = cls.estimate(x, 0.9, bootstrap=4000, seed=7)
        formula = cls.estimate(x, 0.9)
        assert np.array_equal(np.asarray(one.radius), np.asarray(two.radius))
        assert np.allclose(np.asarray(one.radius), np.asarray(formula.radius), rtol=0.08)

    @pytest.mark.parametrize("cls", [uncertainty.Box, uncertainty.Ellipsoid])
    @pytest.mark.parametrize(
        ("returns", "kwargs", "match"),
        [
            (np.ones(5), {}, "returns must be a T x n matrix"),
            (np.ones((1, 3)), {}, "returns must be a T x n matrix"),
            (np.array([[np.nan, 1.0], [1.0, 1.0]]), {}, "returns must be finite"),
            (np.ones((5, 2)), {"confidence": 1.0}, "confidence must be between 0 and 1"),
            (np.ones((5, 2)), {"bootstrap": 0}, "bootstrap must be a positive number of resamples"),
            (np.ones((5, 2)), {"bootstrap": True}, "bootstrap must be a positive number of resamples"),
            (np.ones((5, 2)), {"assets": "abc"}, "asset"),
        ],
    )
    def test_rejects_bad_arguments(self, cls: type, returns: np.ndarray, kwargs: dict, match: str) -> None:
        """Bad tables, confidence levels, resample counts and labels fail at the call."""
        with pytest.raises(ValueError, match=match):
            cls.estimate(returns, **kwargs)


class TestCoverage:
    """In a simulation the sets hold the true mean at the stated confidence, within Monte Carlo error."""

    REPEATS = 2000
    #: Four standard errors of a binomial proportion near 0.9 over REPEATS draws.
    TOLERANCE = 4 * math.sqrt(0.9 * 0.1 / REPEATS)

    def test_ellipsoid(self) -> None:
        """(m - mu)' Q^-1 (m - mu) <= radius^2 in about 90% of samples."""
        rng = np.random.default_rng(11)
        hits = 0
        for _ in range(self.REPEATS):
            x = _returns(250, rng)
            ellipsoid = uncertainty.Ellipsoid.estimate(x, 0.9)
            gap = x.mean(axis=0) - MU
            hits += gap @ np.linalg.solve(np.asarray(ellipsoid.covariance), gap) <= ellipsoid.radius**2
        assert abs(hits / self.REPEATS - 0.9) < self.TOLERANCE

    def test_box(self) -> None:
        """Each asset's interval holds its mean in about 90% of samples."""
        rng = np.random.default_rng(12)
        hits = np.zeros(4)
        for _ in range(self.REPEATS):
            x = _returns(250, rng)
            hits += np.abs(x.mean(axis=0) - MU) <= np.asarray(uncertainty.Box.estimate(x, 0.9).radius)
        assert np.all(np.abs(hits / self.REPEATS - 0.9) < self.TOLERANCE)


@pytest.mark.usefixtures("mosek_license")
def test_estimated_sets_go_into_an_objective() -> None:
    """The estimated sets plug into uncertainty=, around the sample mean, and cost return."""
    frame = pd.DataFrame(_returns(120, np.random.default_rng(5)), columns=list("abcd"))
    model = risk.SampleCovariance(np.cov(frame.to_numpy(), rowvar=False), assets=list("abcd"))
    mu = frame.mean()
    budget = [constraint.FullyInvested(), constraint.LongOnly()]
    nominal = optimize(model, objective.MeanVariance(mu, 5.0), budget)
    box, ellipsoid = uncertainty.Box.estimate(frame, 0.9), uncertainty.Ellipsoid.estimate(frame, 0.9)
    radius = np.array([box.radius[a] for a in "abcd"])
    q = np.asarray(ellipsoid.covariance)
    shortfalls = {
        box: lambda w: radius @ np.abs(w),
        ellipsoid: lambda w: ellipsoid.radius * math.sqrt(w @ q @ w),
    }
    for chosen, shortfall in shortfalls.items():
        robust = optimize(model, objective.MeanVariance(mu, 5.0, uncertainty=chosen), budget)

        def worst_case(weights: dict, shortfall=shortfall) -> float:
            """The robust objective: nominal mean-variance less the set's shortfall."""
            w = np.array([weights[a] for a in "abcd"])
            return float(mu.to_numpy() @ w - 2.5 * w @ model.covariance() @ w - shortfall(w))

        assert worst_case(robust.weights) >= worst_case(nominal.weights) - 1e-7
        assert not np.allclose(list(robust.weights.values()), list(nominal.weights.values()), atol=1e-3)
