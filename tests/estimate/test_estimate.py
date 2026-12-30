# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Tests for ``mofinopt.estimate``: risk models estimated from a returns table."""

from __future__ import annotations

import numpy as np
import pytest

from mofinopt import constraint, estimate, objective, optimize, risk


def returns_data(seed: int = 0, periods: int = 40, n: int = 5) -> np.ndarray:
    """Returns with a common factor, so the targets differ from the sample covariance."""
    rng = np.random.default_rng(seed)
    market = rng.normal(0.005, 0.03, periods)
    return market[:, None] * rng.uniform(0.5, 1.5, n) + rng.normal(0.0, 0.02, (periods, n)) * rng.uniform(0.5, 2, n)


class Table:
    """A minimal returns table with ``columns``, like a ``pd.DataFrame``."""

    def __init__(self, values: np.ndarray, columns: list[str]) -> None:
        """Hold the values and column names."""
        self.values, self.columns = values, columns

    def __array__(self, dtype: object = None, copy: object = None) -> np.ndarray:
        """The values as an array."""
        return np.asarray(self.values, dtype=dtype)


# Reference implementations, element by element from the papers' definitions.


def _centred_sample(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Demeaned returns and their sample covariance with 1/T."""
    x = x - x.mean(axis=0)
    return x, x.T @ x / x.shape[0]


def _pi(x: np.ndarray, s: np.ndarray) -> np.ndarray:
    """``pi_ij = 1/T sum_t (x_ti x_tj - s_ij)^2``."""
    t, n = x.shape
    return np.array(
        [[sum((x[k, i] * x[k, j] - s[i, j]) ** 2 for k in range(t)) / t for j in range(n)] for i in range(n)]
    )


def reference_identity(x: np.ndarray) -> tuple[float, np.ndarray]:
    """Ledoit & Wolf (2004a): target ``m I``, intensity ``pi / (T gamma)``."""
    x, s = _centred_sample(x)
    t, n = x.shape
    m = sum(s[i, i] for i in range(n)) / n
    prior = m * np.eye(n)
    gamma = sum((s[i, j] - prior[i, j]) ** 2 for i in range(n) for j in range(n))
    shrinkage = min(1.0, max(0.0, _pi(x, s).sum() / gamma / t))
    return shrinkage, shrinkage * prior + (1 - shrinkage) * s


def reference_constant_correlation(x: np.ndarray) -> tuple[float, np.ndarray]:
    """Ledoit & Wolf (2004b): constant-correlation target, ``kappa = (pi - rho) / gamma``."""
    x, s = _centred_sample(x)
    t, n = x.shape
    vol = [np.sqrt(s[i, i]) for i in range(n)]
    r_bar = sum(s[i, j] / (vol[i] * vol[j]) for i in range(n) for j in range(n) if i != j) / (n * (n - 1))
    prior = np.array([[s[i, i] if i == j else r_bar * vol[i] * vol[j] for j in range(n)] for i in range(n)])
    pi = _pi(x, s)

    def theta(a: int, b: int) -> float:
        """``theta_ii,ij = 1/T sum_t (x_ti^2 - s_ii)(x_ti x_tj - s_ij)``."""
        return sum((x[k, a] ** 2 - s[a, a]) * (x[k, a] * x[k, b] - s[a, b]) for k in range(t)) / t

    rho = sum(pi[i, i] for i in range(n))
    for i in range(n):
        for j in range(n):
            if i != j:
                rho += r_bar / 2 * (vol[j] / vol[i] * theta(i, j) + vol[i] / vol[j] * theta(j, i))
    gamma = sum((s[i, j] - prior[i, j]) ** 2 for i in range(n) for j in range(n))
    shrinkage = min(1.0, max(0.0, (pi.sum() - rho) / gamma / t))
    return shrinkage, shrinkage * prior + (1 - shrinkage) * s


def reference_single_factor(x: np.ndarray) -> tuple[float, np.ndarray]:
    """Ledoit & Wolf (2003): one-factor target on the equal-weighted market, ``r_ij`` as in their appendix."""
    x, s = _centred_sample(x)
    t, n = x.shape
    mkt = x.mean(axis=1)
    s_m = [sum(x[k, i] * mkt[k] for k in range(t)) / t for i in range(n)]
    s_mm = sum(mkt[k] ** 2 for k in range(t)) / t
    f = np.array([[s[i, i] if i == j else s_m[i] * s_m[j] / s_mm for j in range(n)] for i in range(n)])
    pi = _pi(x, s)
    rho = sum(pi[i, i] for i in range(n))
    for i in range(n):
        for j in range(n):
            if i != j:
                rho += (
                    sum(
                        (s_m[j] * s_mm * x[k, i] + s_m[i] * s_mm * x[k, j] - s_m[i] * s_m[j] * mkt[k])
                        * mkt[k]
                        * x[k, i]
                        * x[k, j]
                        / s_mm**2
                        - f[i, j] * s[i, j]
                        for k in range(t)
                    )
                    / t
                )
    gamma = sum((s[i, j] - f[i, j]) ** 2 for i in range(n) for j in range(n))
    shrinkage = min(1.0, max(0.0, (pi.sum() - rho) / gamma / t))
    return shrinkage, shrinkage * f + (1 - shrinkage) * s


def reference_oas(x: np.ndarray) -> tuple[float, np.ndarray]:
    """Chen, Wiesel, Eldar & Hero (2010), eq. (23)."""
    _, s = _centred_sample(x)
    t, p = x.shape
    tr, tr2 = np.trace(s), np.trace(s @ s)
    shrinkage = min(1.0, ((1 - 2 / p) * tr2 + tr**2) / ((t + 1 - 2 / p) * (tr2 - tr**2 / p)))
    return shrinkage, shrinkage * tr / p * np.eye(p) + (1 - shrinkage) * s


class TestCallSite:
    """Input checks; no license needed."""

    @pytest.mark.parametrize("shape", [(10,), (1, 3), (10, 0), (2, 3, 4)])
    def test_returns_must_be_a_matrix(self, shape: tuple[int, ...]) -> None:
        """Returns are a T x n matrix with T >= 2 and n >= 1."""
        with pytest.raises(ValueError, match="T x n matrix"):
            estimate.sample(np.zeros(shape))

    def test_returns_must_be_finite(self) -> None:
        """A NaN fails at the call site."""
        x = returns_data()
        x[3, 1] = np.nan
        with pytest.raises(ValueError, match="finite"):
            estimate.ledoit_wolf(x)

    def test_asset_labels_are_checked(self) -> None:
        """One unique label per column."""
        with pytest.raises(ValueError, match="5 labels"):
            estimate.sample(returns_data(), assets=["a", "b"])

    def test_unknown_target(self) -> None:
        """The target is one of the three named."""
        with pytest.raises(ValueError, match="identity, constant_correlation, single_factor"):
            estimate.ledoit_wolf(returns_data(), target="diagonal")

    @pytest.mark.parametrize("factors", [0, 6, 1.5, True])
    def test_factor_count(self, factors: object) -> None:
        """``factors`` is an integer between 1 and n."""
        with pytest.raises(ValueError, match="factors must be an integer from 1 to"):
            estimate.pca_factor_model(returns_data(), factors)  # type: ignore[arg-type]

    def test_constant_correlation_needs_variance(self) -> None:
        """A constant column has no correlation to average."""
        x = returns_data()
        x[:, 2] = 0.01
        with pytest.raises(ValueError, match="positive variance"):
            estimate.ledoit_wolf(x, target="constant_correlation")
        with pytest.raises(ValueError, match="n >= 2"):
            estimate.ledoit_wolf(x[:, :1], target="constant_correlation")

    def test_single_factor_needs_a_moving_market(self) -> None:
        """Columns that cancel leave a flat market return."""
        a = returns_data()[:, 0]
        with pytest.raises(ValueError, match="market"):
            estimate.ledoit_wolf(np.column_stack([a, -a]), target="single_factor")


class TestEstimates:
    """The estimates themselves; no license needed."""

    def test_labels_from_columns_or_default(self) -> None:
        """A table's columns label the assets; explicit labels win; else 0..n-1."""
        x = returns_data(n=3)
        assert estimate.sample(Table(x, ["A", "B", "C"])).assets == ("A", "B", "C")
        assert estimate.sample(Table(x, ["A", "B", "C"]), assets=["x", "y", "z"]).assets == ("x", "y", "z")
        assert estimate.sample(x).assets == (0, 1, 2)

    def test_sample_is_numpy_cov(self) -> None:
        """The baseline divides by T - 1."""
        x = returns_data()
        np.testing.assert_allclose(estimate.sample(x).covariance(), np.cov(x, rowvar=False))

    @pytest.mark.parametrize(
        ("target", "reference"),
        [
            ("identity", reference_identity),
            ("constant_correlation", reference_constant_correlation),
            ("single_factor", reference_single_factor),
        ],
    )
    def test_ledoit_wolf_matches_closed_form(self, target: str, reference: object) -> None:
        """Intensity and estimate agree with the element-wise formulas of the papers."""
        x = returns_data(seed=4, periods=12, n=4)
        model = estimate.ledoit_wolf(x, target=target)
        shrinkage, expected = reference(x)  # type: ignore[operator]

        assert 0.0 < model.shrinkage < 1.0
        assert model.shrinkage == pytest.approx(shrinkage, abs=1e-12)
        assert model.target == target
        np.testing.assert_allclose(model.covariance(), expected, atol=1e-14)

    def test_oas_matches_closed_form(self) -> None:
        """Intensity and estimate agree with eq. (23)."""
        x = returns_data(seed=5, periods=12, n=4)
        model = estimate.oas(x)
        shrinkage, expected = reference_oas(x)

        assert model.shrinkage == pytest.approx(shrinkage, abs=1e-12)
        np.testing.assert_allclose(model.covariance(), expected, atol=1e-14)

    def test_target_equal_to_sample_gives_full_shrinkage(self) -> None:
        """When the sample is already a multiple of the identity, the intensity is 1 (and harmless)."""
        x = np.array([[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]])
        for model in (estimate.ledoit_wolf(x), estimate.oas(x)):
            assert model.shrinkage == 1.0
            np.testing.assert_allclose(model.covariance(), np.eye(2))

    def test_shrinkage_falls_with_more_data(self) -> None:
        """More periods, less estimation error, less shrinkage."""
        short = estimate.ledoit_wolf(returns_data(periods=20)).shrinkage
        long = estimate.ledoit_wolf(returns_data(periods=2000)).shrinkage
        assert long < short

    def test_pca_with_every_factor_is_the_sample_covariance(self) -> None:
        """K = n reproduces the sample covariance, with no specific variance left."""
        x = returns_data()
        model = estimate.pca_factor_model(x, 5)

        assert isinstance(model, risk.FactorRiskModel)
        assert model.factors == ("PC1", "PC2", "PC3", "PC4", "PC5")
        np.testing.assert_allclose(model.covariance(), np.cov(x, rowvar=False), atol=1e-14)

    def test_pca_keeps_the_diagonal(self) -> None:
        """With fewer factors the variances are kept: the specific part makes up the rest."""
        x = returns_data()
        model = estimate.pca_factor_model(x, np.int64(2))
        np.testing.assert_allclose(np.diag(model.covariance()), np.diag(np.cov(x, rowvar=False)), atol=1e-14)

    def test_estimates_are_psd_and_well_conditioned_for_n_above_t(self) -> None:
        """With 30 assets and 20 periods the sample is singular; the other estimates are not."""
        x = returns_data(periods=20, n=30)
        assert np.linalg.eigvalsh(estimate.sample(x).covariance())[0] < 1e-12

        for model in (
            estimate.ledoit_wolf(x),
            estimate.ledoit_wolf(x, target="constant_correlation"),
            estimate.ledoit_wolf(x, target="single_factor"),
            estimate.oas(x),
            estimate.pca_factor_model(x, 3),
        ):
            eigenvalues = np.linalg.eigvalsh(model.covariance())
            assert eigenvalues[0] > 0
            assert eigenvalues[-1] / eigenvalues[0] < 1e4


@pytest.mark.usefixtures("mosek_license")
class TestOptimize:
    """Estimated models go straight into optimize."""

    @pytest.mark.parametrize(
        "make",
        [
            estimate.sample,
            estimate.ledoit_wolf,
            estimate.oas,
            lambda x, assets: estimate.pca_factor_model(x, 2, assets=assets),
        ],
    )
    def test_minimum_variance(self, make: object) -> None:
        """Each estimate gives a long-only minimum-variance portfolio over the labelled assets."""
        x = returns_data()
        names = ["A", "B", "C", "D", "E"]
        model = make(x, assets=names)  # type: ignore[operator]
        result = optimize(model, objective.MinimizeRisk(), [constraint.LongOnly(), constraint.FullyInvested()])

        assert list(result.weights) == names
        assert sum(result.weights.values()) == pytest.approx(1.0, abs=1e-6)
