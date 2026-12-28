# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Tests for the expected-return estimators (MOSEK Portfolio Cookbook, section 4.1).

Each estimator is checked against a plain transcription of the cookbook's formula,
written with explicit inverses as the cookbook's own code does.
"""

from __future__ import annotations

import numpy as np
import pytest

from mofinopt import constraint, estimate, objective, optimize, risk

ASSETS = ["A", "B", "C", "D", "E", "F"]
REL = 1e-12


def spread_out_returns(seed: int = 0, periods: int = 80, n: int = 6) -> np.ndarray:
    """Weakly correlated returns with distinct means: N_eff well above 3, so James-Stein shrinks."""
    rng = np.random.default_rng(seed)
    means = np.linspace(-0.002, 0.004, n)
    return means + 0.02 * rng.standard_normal((periods, n)) @ (np.eye(n) + 0.05)


def one_factor_returns(seed: int = 1, periods: int = 80, n: int = 6) -> np.ndarray:
    """Returns driven by one strong common factor: N_eff close to 1."""
    rng = np.random.default_rng(seed)
    market = 0.05 * rng.standard_normal((periods, 1))
    return 0.001 + market + 0.002 * rng.standard_normal((periods, n))


def reference_james_stein(r: np.ndarray, b: np.ndarray, reduce: int, sigma: np.ndarray) -> tuple[np.ndarray, float]:
    """The cookbook's James-Stein code (section 4.5), for a given target ``b`` and ``Sigma``."""
    t = r.shape[0]
    m = r.mean(axis=0)
    n_eff = np.trace(sigma) / np.max(np.linalg.eigvalsh(sigma))
    alpha = max(n_eff - reduce - 2, 0) / (t * (m - b) @ np.linalg.inv(sigma) @ (m - b))
    return b + max(1 - alpha, 0) * (m - b), alpha


def reference_jorion(r: np.ndarray, sigma: np.ndarray | None = None) -> tuple[np.ndarray, float, float]:
    """Jorion's estimator as written in section 4.1.2."""
    t, n = r.shape
    m = r.mean(axis=0)
    if sigma is None:
        sigma = (t - 1) / (t - n - 2) * np.cov(r.T)
    inv = np.linalg.inv(sigma)
    ones = np.ones(n)
    b = ones @ inv @ m / (ones @ inv @ ones)
    alpha = (n + 2) / (n + 2 + t * (m - b) @ inv @ (m - b))
    return b + (1 - alpha) * (m - b), alpha, b


def reference_black_litterman(
    pi: np.ndarray, q_matrix: np.ndarray, b: np.ndarray, q: np.ndarray, v: np.ndarray
) -> np.ndarray:
    """Eq. 4.1: ``M q + (I - M B) pi`` with ``M = Q B' (B Q B' + V)^-1``."""
    m = q_matrix @ b.T @ np.linalg.inv(b @ q_matrix @ b.T + v)
    return m @ q + (np.eye(len(pi)) - m @ b) @ pi


def reference_gls(pi: np.ndarray, q_matrix: np.ndarray, b: np.ndarray, q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Eq. 4.3, the generalised least-squares form (needs ``Q`` and ``V`` nonsingular)."""
    qi, vi = np.linalg.inv(q_matrix), np.linalg.inv(v)
    return np.linalg.solve(qi + b.T @ vi @ b, qi @ pi + b.T @ vi @ q)


# James-Stein


def test_james_stein_matches_the_cookbook_code_with_the_mean_of_means() -> None:
    """Default target: the mean of means, with N_eff reduced by one (N_eff - 3 in the cookbook's code)."""
    r = spread_out_returns()
    result = estimate.james_stein(r, assets=ASSETS)
    m = r.mean(axis=0)
    expected, alpha = reference_james_stein(r, np.full(6, m.mean()), 1, np.cov(r.T))
    assert 0.0 < alpha < 1.0
    np.testing.assert_allclose(result.vector, expected, rtol=REL)
    assert result.shrinkage == pytest.approx(alpha, rel=REL)
    assert result.target == pytest.approx(dict.fromkeys(ASSETS, m.mean()), rel=REL)
    sigma = np.cov(r.T)
    assert result.effective_dimension == pytest.approx(np.trace(sigma) / np.linalg.eigvalsh(sigma).max(), rel=REL)


@pytest.mark.parametrize("target", [0.0, 0.001])
def test_james_stein_towards_a_constant(target: float) -> None:
    """A constant target is not estimated from the data, so N_eff is not reduced."""
    r = spread_out_returns(seed=2)
    result = estimate.james_stein(r, target)
    expected, _ = reference_james_stein(r, np.full(6, target), 0, np.cov(r.T))
    np.testing.assert_allclose(result.vector, expected, rtol=REL)


def test_james_stein_towards_a_vector_matched_by_label() -> None:
    """A mapping target is aligned by label, whatever its order."""
    r = spread_out_returns(seed=3)
    b = np.linspace(0.0, 0.002, 6)
    result = estimate.james_stein(r, dict(reversed(list(zip(ASSETS, b, strict=True)))), assets=ASSETS)
    expected, _ = reference_james_stein(r, b, 0, np.cov(r.T))
    np.testing.assert_allclose(result.vector, expected, rtol=REL)


def test_james_stein_positive_part_gives_the_target() -> None:
    """When alpha exceeds 1 the positive-part rule returns the target itself."""
    rng = np.random.default_rng(4)
    r = 0.02 * rng.standard_normal((80, 6))
    r -= r.mean(axis=0) - 1e-5 * np.arange(6)  # sample means almost equal: alpha is huge
    result = estimate.james_stein(r)
    _, alpha = reference_james_stein(r, np.full(6, r.mean()), 1, np.cov(r.T))
    assert alpha > 1.0
    assert result.shrinkage == 1.0
    np.testing.assert_allclose(result.vector, np.full(6, r.mean()), rtol=REL)


def test_james_stein_does_not_shrink_when_the_effective_dimension_is_low() -> None:
    """N_eff <= 3 with the mean of means (the cookbook's 4.5 finding): the sample mean, shrinkage 0."""
    r = one_factor_returns()
    result = estimate.james_stein(r)
    assert result.effective_dimension is not None
    assert result.effective_dimension < 3.0
    assert result.shrinkage == 0.0
    np.testing.assert_allclose(result.vector, r.mean(axis=0), rtol=REL)
    expected, _ = reference_james_stein(r, np.full(6, r.mean()), 1, np.cov(r.T))
    np.testing.assert_allclose(result.vector, expected, rtol=REL)


def test_james_stein_with_the_target_equal_to_the_sample_mean() -> None:
    """No gap to the target: the estimate is the sample mean, which is the target."""
    r = spread_out_returns(seed=5)
    m = r.mean(axis=0)
    result = estimate.james_stein(r, m)
    assert result.shrinkage == 1.0
    np.testing.assert_allclose(result.vector, m, rtol=REL)


def test_james_stein_with_a_given_covariance() -> None:
    """A risk model (the cookbook uses Ledoit-Wolf) or an array replaces the sample covariance."""
    r = spread_out_returns(seed=6)
    model = estimate.ledoit_wolf(r, assets=ASSETS)
    expected, _ = reference_james_stein(r, np.full(6, r.mean()), 1, model.covariance())
    np.testing.assert_allclose(estimate.james_stein(r, covariance=model, assets=ASSETS).vector, expected, rtol=REL)
    np.testing.assert_allclose(estimate.james_stein(r, covariance=model.covariance()).vector, expected, rtol=REL)


def test_james_stein_needs_a_shrunk_covariance_when_n_exceeds_t() -> None:
    """With n >= T the sample covariance is singular; a shrunk one works."""
    r = np.random.default_rng(7).normal(0.001, 0.02, size=(5, 8))
    with pytest.raises(ValueError, match=r"positive definite.*ledoit_wolf"):
        estimate.james_stein(r)
    assert len(estimate.james_stein(r, covariance=estimate.ledoit_wolf(r))) == 8


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"covariance": np.eye(3)}, "6 x 6"),
        ({"covariance": risk.SampleCovariance(np.eye(6))}, "assets"),
        ({"covariance": np.triu(np.ones((6, 6)))}, "symmetric"),
        ({"target": [0.0, 0.0]}, "target"),
    ],
)
def test_james_stein_rejects_bad_inputs(kwargs: dict, match: str) -> None:
    """Shapes, labels and symmetry are checked at the call."""
    with pytest.raises(ValueError, match=match):
        estimate.james_stein(spread_out_returns(), assets=ASSETS, **kwargs)


# Jorion


def test_jorion_matches_the_formula() -> None:
    """Target b 1 (b the minimum-variance-weighted mean) and alpha as in section 4.1.2."""
    r = spread_out_returns(seed=8)
    result = estimate.jorion(r, assets=ASSETS)
    expected, alpha, b = reference_jorion(r)
    assert 0.0 < alpha < 1.0
    np.testing.assert_allclose(result.vector, expected, rtol=REL)
    assert result.shrinkage == pytest.approx(alpha, rel=REL)
    assert result.target == pytest.approx(dict.fromkeys(ASSETS, b), rel=REL)
    assert result.effective_dimension is None


def test_jorion_with_a_given_covariance() -> None:
    """A given covariance is used as it is, without the (T - 1) / (T - n - 2) factor."""
    r = spread_out_returns(seed=9)
    sigma = estimate.ledoit_wolf(r).covariance()
    expected, _, _ = reference_jorion(r, sigma)
    np.testing.assert_allclose(estimate.jorion(r, covariance=sigma).vector, expected, rtol=REL)


def test_jorion_needs_more_periods_than_assets_plus_two() -> None:
    """The scaled sample covariance needs T > n + 2."""
    r = np.random.default_rng(10).normal(0.0, 0.02, size=(8, 6))
    with pytest.raises(ValueError, match="T > n \\+ 2"):
        estimate.jorion(r)
    assert len(estimate.jorion(r, covariance=np.eye(6))) == 6


# Black-Litterman


def black_litterman_data(seed: int = 11) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A prior from reverse optimisation, Q = tau Sigma, and two views (one absolute, one relative)."""
    rng = np.random.default_rng(seed)
    g = rng.standard_normal((6, 6))
    sigma = 0.01 * (g @ g.T / 6 + np.eye(6))
    pi = 2.5 * sigma @ np.full(6, 1 / 6)
    b = np.array([[1.0, 0, 0, 0, 0, 0], [0, 1.0, -1.0, 0, 0, 0]])
    return pi, 0.05 * sigma, b, np.array([0.03, 0.01]), np.array([[0.001, 0.0], [0.0, 0.002]])


def test_black_litterman_matches_both_forms() -> None:
    """Eq. 4.1 and the GLS form eq. 4.3 agree with the result."""
    pi, q_matrix, b, q, v = black_litterman_data()
    result = estimate.black_litterman(pi, q_matrix, b, q, v)
    np.testing.assert_allclose(result.vector, reference_black_litterman(pi, q_matrix, b, q, v), rtol=REL)
    np.testing.assert_allclose(result.vector, reference_gls(pi, q_matrix, b, q, v), rtol=1e-10)
    assert result.target == pytest.approx(dict(enumerate(pi)), rel=REL)
    assert result.shrinkage is None


def test_black_litterman_without_views_is_the_prior() -> None:
    """No views: the posterior is the prior, labelled by the prior's keys."""
    pi, q_matrix, *_ = black_litterman_data()
    result = estimate.black_litterman(dict(zip(ASSETS, pi, strict=True)), q_matrix)
    assert result.assets == tuple(ASSETS)
    np.testing.assert_array_equal(result.vector, pi)


def test_black_litterman_satisfies_a_certain_view_exactly() -> None:
    """A view with zero variance holds exactly in the posterior."""
    pi, q_matrix, b, q, _ = black_litterman_data()
    result = estimate.black_litterman(pi, q_matrix, b[1], q[1:], 0.0)
    assert result.vector @ b[1] == pytest.approx(q[1], abs=1e-15)
    both = estimate.black_litterman(pi, q_matrix, b, q, [0.0, 0.0])
    np.testing.assert_allclose(b @ both.vector, q, atol=1e-15)


def test_black_litterman_views_as_mappings() -> None:
    """Views as {asset: coefficient} rows equal the matrix form; assets left out count 0."""
    pi, q_matrix, b, q, v = black_litterman_data()
    prior = dict(zip(ASSETS, pi, strict=True))
    by_label = estimate.black_litterman(prior, q_matrix, [{"A": 1.0}, {"B": 1.0, "C": -1.0}], q, np.diag(v))
    np.testing.assert_allclose(by_label.vector, estimate.black_litterman(pi, q_matrix, b, q, v).vector, rtol=REL)
    assert by_label.assets == tuple(ASSETS)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"prior_covariance": np.eye(3)}, "prior_covariance"),
        ({"views": [{"Z": 1.0}]}, "'Z'"),
        ({"views": np.ones((2, 3))}, "k x 6"),
        ({"view_returns": [0.01]}, "view_returns"),
        ({"view_returns": None}, "need view_returns"),
        ({"view_covariance": [-0.01, 0.01]}, "view_covariance"),
        ({"views": np.array([[1.0, 0, 0, 0, 0, 0]] * 2), "view_covariance": [0.0, 0.0]}, "singular"),
        ({"views": None}, "need views"),
        ({"view_covariance": None}, "either view_covariance or view_confidence"),
        ({"view_confidence": 0.5}, "either view_covariance or view_confidence"),
        ({"view_covariance": None, "view_confidence": 1.1}, "view_confidence"),
        ({"view_covariance": None, "view_confidence": [0.5, -0.1]}, "view_confidence"),
        ({"view_covariance": None, "view_confidence": [0.5, np.nan]}, "view_confidence"),
        ({"view_covariance": None, "view_confidence": [0.5]}, "view_confidence"),
        ({"views": None, "view_returns": None, "view_covariance": None, "view_confidence": 0.5}, "need views"),
    ],
)
def test_black_litterman_rejects_bad_inputs(change: dict, match: str) -> None:
    """Shapes, labels, variances and singular systems fail at the call."""
    pi, q_matrix, b, q, v = black_litterman_data()
    kwargs = {"prior_covariance": q_matrix, "views": b, "view_returns": q, "view_covariance": v} | change
    with pytest.raises(ValueError, match=match):
        estimate.black_litterman(dict(zip(ASSETS, pi, strict=True)), **kwargs)


def test_black_litterman_rejects_a_non_finite_prior() -> None:
    """The prior must be finite."""
    with pytest.raises(ValueError, match="prior"):
        estimate.black_litterman([0.01, np.nan], np.eye(2))


def test_black_litterman_posterior_covariance() -> None:
    """The posterior covariance is the inverse of the summed precisions, and ``Q`` without views."""
    pi, q_matrix, b, q, v = black_litterman_data()
    result = estimate.black_litterman(pi, q_matrix, b, q, v)
    expected = np.linalg.inv(np.linalg.inv(q_matrix) + b.T @ np.linalg.inv(v) @ b)
    np.testing.assert_allclose(result.posterior_covariance, expected, rtol=1e-10, atol=1e-16)
    np.testing.assert_array_equal(estimate.black_litterman(pi, q_matrix).posterior_covariance, q_matrix)
    assert estimate.implied_returns(q_matrix, np.ones(6), 1.0).posterior_covariance is None


def test_black_litterman_posterior_covariance_is_a_copy() -> None:
    """Changing the returned matrix, or the caller's own, leaves the estimate alone."""
    pi, q_matrix, *_ = black_litterman_data()
    before = q_matrix.copy()
    result = estimate.black_litterman(pi, q_matrix)
    result.posterior_covariance[0, 0] = 1.0
    q_matrix[0, 0] = 2.0
    np.testing.assert_array_equal(result.posterior_covariance, before)


def test_black_litterman_certain_views_leave_no_uncertainty() -> None:
    """A certain view has zero posterior variance, and the matrix stays usable as a risk model."""
    pi, q_matrix, b, q, _ = black_litterman_data()
    posterior = estimate.black_litterman(pi, q_matrix, b, q, 0.0).posterior_covariance
    np.testing.assert_allclose(b @ posterior @ b.T, 0.0, atol=1e-17)
    np.testing.assert_array_equal(posterior, posterior.T)
    risk.SampleCovariance(20 * q_matrix + posterior)


@pytest.mark.parametrize("confidence", [0.0, 0.25, 0.65, 1.0])
def test_black_litterman_confidence_is_the_share_of_the_certain_tilt(confidence: float) -> None:
    """One view at confidence c moves the posterior c of the way to the certain one (Idzorek 2005)."""
    pi, q_matrix, b, q, _ = black_litterman_data()
    certain = estimate.black_litterman(pi, q_matrix, b[1], q[1:], 0.0).vector
    result = estimate.black_litterman(pi, q_matrix, b[1], q[1:], view_confidence=confidence)
    np.testing.assert_allclose(result.vector, pi + confidence * (certain - pi), rtol=REL)


def test_black_litterman_confidence_per_view() -> None:
    """Confidences equal their variances (1 - c) / c b'Qb, and a view at 0 is the same as leaving it out."""
    pi, q_matrix, b, q, _ = black_litterman_data()
    confidence = np.array([0.4, 0.8])
    variances = (1 - confidence) / confidence * np.diag(b @ q_matrix @ b.T)
    by_confidence = estimate.black_litterman(pi, q_matrix, b, q, view_confidence=confidence)
    by_variance = estimate.black_litterman(pi, q_matrix, b, q, variances)
    np.testing.assert_allclose(by_confidence.vector, by_variance.vector, rtol=REL)
    ignored = estimate.black_litterman(pi, q_matrix, b, q, view_confidence=[0.4, 0.0])
    alone = estimate.black_litterman(pi, q_matrix, b[0], q[:1], variances[:1])
    np.testing.assert_allclose(ignored.vector, alone.vector, rtol=REL)
    np.testing.assert_allclose(ignored.posterior_covariance, alone.posterior_covariance, rtol=REL, atol=1e-18)


def test_black_litterman_reproduces_idzorek() -> None:
    """Idzorek (2005): the full-confidence weights of table 7 and the tilt of each stated confidence."""
    rows = [
        [0.001005, 0.001328, -0.000579, -0.000675, 0.000121, 0.000128, -0.000445, -0.000437],
        [0.001328, 0.007277, -0.001307, -0.000610, -0.002237, -0.000989, 0.001442, -0.001535],
        [-0.000579, -0.001307, 0.059852, 0.027588, 0.063497, 0.023036, 0.032967, 0.048039],
        [-0.000675, -0.000610, 0.027588, 0.029609, 0.026572, 0.021465, 0.020697, 0.029854],
        [0.000121, -0.002237, 0.063497, 0.026572, 0.102488, 0.042744, 0.039943, 0.065994],
        [0.000128, -0.000989, 0.023036, 0.021465, 0.042744, 0.032056, 0.019881, 0.032235],
        [-0.000445, 0.001442, 0.032967, 0.020697, 0.039943, 0.019881, 0.028355, 0.035064],
        [-0.000437, -0.001535, 0.048039, 0.029854, 0.065994, 0.032235, 0.035064, 0.079958],
    ]
    sigma = np.array(rows)
    market = np.array([19.34, 26.13, 12.09, 12.09, 1.34, 1.34, 24.18, 3.49]) / 100
    aversion = 0.03 / (market @ sigma @ market)
    prior = estimate.implied_returns(sigma, market, aversion)
    views = np.array([[0, 0, 0, 0, 0, 0, 1, 0], [-1, 1, 0, 0, 0, 0, 0, 0], [0, 0, 0.9, -0.9, 0.1, -0.1, 0, 0]])
    q = np.array([0.0525, 0.0025, 0.02])

    def weights(rows: np.ndarray, returns: np.ndarray, confidence: float) -> np.ndarray:
        """The unconstrained optimum for some of the views."""
        mean = estimate.black_litterman(prior, 0.025 * sigma, rows, returns, view_confidence=confidence)
        return np.linalg.solve(aversion * sigma, mean.vector)

    printed = [43.82, 1.65, 3.81, 20.37, 0.42, 2.26, 35.21, 3.49]
    np.testing.assert_allclose(100 * weights(views, q, 1.0), printed, atol=0.0125)
    for k, confidence in enumerate((0.25, 0.50, 0.65)):
        tilt = weights(views[k], q[k : k + 1], 1.0) - market
        np.testing.assert_allclose(weights(views[k], q[k : k + 1], confidence), market + confidence * tilt, atol=1e-12)


# implied_returns and MeanEstimate


def test_implied_returns_is_delta_sigma_x() -> None:
    """Pi = delta Sigma x_mkt, from an array (labelled by assets) or a risk model."""
    sigma = estimate.sample(spread_out_returns()).covariance()
    x = np.linspace(1.0, 2.0, 6) / np.linspace(1.0, 2.0, 6).sum()
    from_array = estimate.implied_returns(sigma, x, 2.5, assets=ASSETS)
    np.testing.assert_allclose(from_array.vector, 2.5 * sigma @ x, rtol=REL)
    from_model = estimate.implied_returns(
        risk.SampleCovariance(sigma, assets=ASSETS), dict(zip(ASSETS, x, strict=True)), 2.5
    )
    np.testing.assert_allclose(from_model.vector, from_array.vector, rtol=REL)
    assert from_model.target is None
    assert from_model.shrinkage is None


@pytest.mark.parametrize(
    ("covariance", "delta", "match"), [(np.eye(2), 0.0, "risk_aversion"), (np.ones(3), 1.0, "square")]
)
def test_implied_returns_rejects_bad_inputs(covariance: np.ndarray, delta: float, match: str) -> None:
    """A non-positive risk aversion or a non-square covariance fails."""
    with pytest.raises(ValueError, match=match):
        estimate.implied_returns(covariance, [0.5, 0.5], delta)


def test_mean_estimate_is_a_read_only_mapping() -> None:
    """Behaves as {asset: mu} in asset order; vector is a copy."""
    result = estimate.jorion(spread_out_returns(), assets=ASSETS)
    assert list(result) == ASSETS
    assert len(result) == 6
    assert dict(result) == dict(zip(ASSETS, result.vector.tolist(), strict=True))
    assert result.assets == tuple(ASSETS)
    copy = result.vector
    copy[0] = 99.0
    assert result["A"] != 99.0
    assert repr(result).startswith("MeanEstimate({'A': ")
    assert "shrinkage=" in repr(result)
    assert "shrinkage" not in repr(estimate.implied_returns(np.eye(2), [0.5, 0.5], 1.0))


@pytest.mark.usefixtures("mosek_license")
def test_implied_returns_reproduce_the_market_portfolio() -> None:
    """Reverse optimisation: mean-variance with pi and the same delta recovers x_mkt.

    The optimum is flat: a solution accurate to the solver's gap in the objective
    pins the weights only to about the square root of that gap. So the weights are
    compared at 1e-4, as elsewhere for mean-variance, and the objective at 1e-7.
    """
    model = risk.SampleCovariance(52 * estimate.ledoit_wolf(spread_out_returns()).covariance(), assets=ASSETS)
    x = dict(zip(ASSETS, np.linspace(1.0, 2.0, 6) / np.linspace(1.0, 2.0, 6).sum(), strict=True))
    pi = estimate.implied_returns(model, x, 2.5)
    result = optimize(model, objective.MeanVariance(pi, 2.5), [constraint.FullyInvested()])
    assert result.weights == pytest.approx(x, abs=1e-4)
    w, x_mkt = np.array(list(result.weights.values())), np.array(list(x.values()))
    sigma = model.covariance()

    def utility(v: np.ndarray) -> float:
        """The mean-variance objective ``pi'v - (delta / 2) v' Sigma v``."""
        return float(pi.vector @ v - 1.25 * v @ sigma @ v)

    assert utility(w) == pytest.approx(utility(x_mkt), rel=1e-7)


@pytest.mark.usefixtures("mosek_license")
def test_an_estimate_goes_straight_into_an_objective() -> None:
    """A shrunk mean is an expected-return mapping: long-only max return buys its largest entry."""
    r = spread_out_returns()
    mu = estimate.james_stein(r, assets=ASSETS)
    result = optimize(
        estimate.sample(r, assets=ASSETS),
        objective.MaximizeReturn(mu),
        [constraint.LongOnly(), constraint.FullyInvested()],
    )
    best = max(mu, key=mu.__getitem__)
    assert result.weights[best] == pytest.approx(1.0, abs=1e-6)
    assert result.expected_return == pytest.approx(mu[best], rel=1e-6)
