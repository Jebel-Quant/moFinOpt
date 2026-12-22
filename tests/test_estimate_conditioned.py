# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Tests for well-conditioned estimates: ``nearest_psd(min_eigenvalue=)`` and ``condition_regularized``.

Both are numpy-only in the library. The references here are the MOSEK Modeling
Cookbook's semidefinite formulations, solved with Fusion: the nearest correlation
matrix of section 6.3.1 (eq. 6.35) with ``X >= gamma I``, and the maximum-likelihood
covariance under a condition-number bound, written in the precision matrix as the LMIs
``mu I <= P <= kappa mu I`` (section 6.2.2) with ``log det P`` as in section 6.2.3.
"""

from __future__ import annotations

import mosek.fusion as mf
import numpy as np
import pytest

from mofinopt import estimate, risk
from mofinopt.estimate import _spectral

#: The interior-point SDP solutions reach their objective to about 1e-8, which pins the
#: matrices down only to about its square root: entries agree to 1e-4 (relative to the
#: largest), while our objective must be at least as good as the solver's to 1e-9.
SDP_ENTRY_TOLERANCE = 1e-4
SDP_OBJECTIVE_TOLERANCE = 1e-9


def _broken_correlation(n: int, seed: int) -> np.ndarray:
    """A symmetric matrix with unit diagonal and off-diagonals in [-1, 1], typically not PSD."""
    rng = np.random.default_rng(seed)
    upper = np.triu(rng.uniform(-1.0, 1.0, size=(n, n)), 1)
    return upper + upper.T + np.eye(n)


def _eigenvalues(matrix: np.ndarray) -> np.ndarray:
    """The eigenvalues of a symmetric matrix, ascending."""
    return np.linalg.eigvalsh(matrix)


def _returns(periods: int, n: int, seed: int) -> np.ndarray:
    """Correlated returns with a wide eigenvalue spread, so the bound binds."""
    rng = np.random.default_rng(seed)
    mixing = rng.normal(size=(n, n)) * np.geomspace(1.0, 0.05, n)
    return rng.normal(size=(periods, n)) @ mixing.T


def _fusion_nearest(a: np.ndarray, gamma: float, *, correlation: bool) -> np.ndarray:
    """Modeling Cookbook eq. 6.35: min ||A - X||_F over X >= gamma I (and diag(X) = 1)."""
    n = a.shape[0]
    with mf.Model("nearest") as m:
        x = m.variable("X", mf.Domain.inPSDCone(n))
        m.constraint(mf.Expr.sub(x, mf.Matrix.diag(n, gamma)), mf.Domain.inPSDCone(n))
        if correlation:
            m.constraint(x.diag(), mf.Domain.equalsTo(1.0))
        t = m.variable("t", 1, mf.Domain.unbounded())
        residual = mf.Expr.flatten(mf.Expr.sub(mf.Matrix.dense(a), x))
        m.constraint(mf.Expr.vstack(t, residual), mf.Domain.inQCone())
        m.objective(mf.ObjectiveSense.Minimize, t)
        m.solve()
        return np.asarray(x.level()).reshape(n, n)


def _log_det(m: mf.Model, x: mf.Variable, n: int) -> mf.Variable:
    """A variable ``t <= log det X``: Modeling Cookbook 6.2.3, ``[[X, Z], [Z', Diag(Z)]] >= 0``."""
    y = m.variable(mf.Domain.inPSDCone(2 * n))
    m.constraint(mf.Expr.sub(y.slice([0, 0], [n, n]), x), mf.Domain.equalsTo(0.0))
    # Block (2, 1) is Z' with Z lower triangular: zero strictly below its diagonal.
    below = [[n + i, j] for i in range(n) for j in range(i)]
    off_diagonal = [[n + i, n + j] for i in range(n) for j in range(i + 1, n)]
    m.constraint(y.pick(below + off_diagonal), mf.Domain.equalsTo(0.0))
    z_diagonal = mf.Var.vstack([y.index(n + i, i) for i in range(n)])
    lower_diagonal = mf.Var.vstack([y.index(n + i, n + i) for i in range(n)])
    m.constraint(mf.Expr.sub(z_diagonal, lower_diagonal), mf.Domain.equalsTo(0.0))
    logs = m.variable(n, mf.Domain.unbounded())
    m.constraint(mf.Expr.hstack(lower_diagonal, mf.Expr.constTerm(n, 1.0), logs), mf.Domain.inPExpCone())
    t = m.variable(1, mf.Domain.unbounded())
    m.constraint(mf.Expr.sub(t, mf.Expr.sum(logs)), mf.Domain.lessThan(0.0))
    return t


def _fusion_conditioned(sample: np.ndarray, kappa: float) -> np.ndarray:
    """Max log det P - tr(C P) s.t. mu I <= P <= kappa mu I; returns the covariance P^-1."""
    n = sample.shape[0]
    with mf.Model("conditioned") as m:
        p = m.variable("P", mf.Domain.inPSDCone(n))
        mu = m.variable("mu", 1, mf.Domain.greaterThan(0.0))
        identity = mf.Matrix.eye(n)
        mu_identity = mf.Expr.mul(identity, mu.index(0))
        m.constraint(mf.Expr.sub(p, mu_identity), mf.Domain.inPSDCone(n))
        m.constraint(mf.Expr.sub(mf.Expr.mul(kappa, mu_identity), p), mf.Domain.inPSDCone(n))
        t = _log_det(m, p, n)
        m.objective(mf.ObjectiveSense.Maximize, mf.Expr.sub(t, mf.Expr.dot(mf.Matrix.dense(sample), p)))
        m.solve()
        precision = np.asarray(p.level()).reshape(n, n)
    return np.linalg.inv((precision + precision.T) / 2)


class TestNearestWithFloor:
    """``nearest_psd(..., min_eigenvalue=gamma)``."""

    @pytest.mark.parametrize("correlation", [False, True])
    @pytest.mark.parametrize("seed", range(4))
    def test_default_floor_is_unchanged(self, seed: int, correlation: bool) -> None:
        """``min_eigenvalue=0`` gives exactly what the call without it gives."""
        a = _broken_correlation(6, seed)
        assert np.array_equal(
            estimate.nearest_psd(a, correlation=correlation, min_eigenvalue=0.0),
            estimate.nearest_psd(a, correlation=correlation),
        )

    @pytest.mark.parametrize("correlation", [False, True])
    @pytest.mark.parametrize("gamma", [0.05, 0.2])
    def test_eigenvalues_respect_the_floor(self, gamma: float, correlation: bool) -> None:
        """Every eigenvalue is at least the floor, and the result goes into SampleCovariance."""
        repaired = estimate.nearest_psd(_broken_correlation(8, 1), correlation=correlation, min_eigenvalue=gamma)
        assert _eigenvalues(repaired)[0] >= gamma - 1e-12
        if correlation:
            assert np.allclose(np.diag(repaired), 1.0, rtol=0, atol=1e-15)
        risk.SampleCovariance(repaired)

    def test_qualifying_matrix_is_unchanged(self) -> None:
        """A correlation matrix already above the floor comes back exactly."""
        a = np.array([[1.0, 0.3], [0.3, 1.0]])
        assert np.array_equal(estimate.nearest_psd(a, correlation=True, min_eigenvalue=0.5), a)
        assert np.array_equal(estimate.nearest_psd(a, min_eigenvalue=0.5), a)

    def test_psd_matrix_below_the_floor_is_moved(self) -> None:
        """PSD is not enough when the floor is higher: the small eigenvalue is raised."""
        a = np.array([[1.0, 0.99], [0.99, 1.0]])  # eigenvalues 0.01 and 1.99
        repaired = estimate.nearest_psd(a, min_eigenvalue=0.1)
        assert np.allclose(_eigenvalues(repaired), [0.1, 1.99])

    @pytest.mark.parametrize("value", [-0.1, np.inf, np.nan])
    def test_rejects_bad_floor(self, value: float) -> None:
        """A negative or non-finite floor fails at the call."""
        with pytest.raises(ValueError, match="finite and non-negative"):
            estimate.nearest_psd(np.eye(2), min_eigenvalue=value)

    @pytest.mark.parametrize("value", [1.0, 1.5])
    def test_rejects_floor_of_one_for_correlation(self, value: float) -> None:
        """A correlation matrix's eigenvalues average 1, so the floor must be below it."""
        with pytest.raises(ValueError, match="below 1 for a correlation matrix"):
            estimate.nearest_psd(np.eye(2), correlation=True, min_eigenvalue=value)

    def test_floor_of_one_without_unit_diagonal(self) -> None:
        """Without a unit diagonal any floor is allowed: eigenvalues clip at it."""
        repaired = estimate.nearest_psd(np.diag([0.5, 3.0]), min_eigenvalue=1.5)
        assert np.allclose(repaired, np.diag([1.5, 3.0]))

    @pytest.mark.usefixtures("mosek_license")
    @pytest.mark.parametrize("correlation", [False, True])
    @pytest.mark.parametrize(("seed", "gamma"), [(0, 0.0), (1, 0.1), (2, 0.25)])
    def test_matches_the_cookbook_sdp(self, seed: int, gamma: float, correlation: bool) -> None:
        """Matches the Fusion solution of eq. 6.35 with ``X >= gamma I``, and is never farther from A."""
        a = _broken_correlation(5, seed)
        ours = estimate.nearest_psd(a, correlation=correlation, min_eigenvalue=gamma)
        reference = _fusion_nearest(a, gamma, correlation=correlation)
        assert _eigenvalues(ours)[0] >= gamma - 1e-12
        assert np.linalg.norm(a - ours) <= np.linalg.norm(a - reference) + SDP_OBJECTIVE_TOLERANCE
        assert np.allclose(ours, reference, rtol=0, atol=SDP_ENTRY_TOLERANCE)


class TestConditionRegularized:
    """``condition_regularized(returns, max_condition)`` (Won, Lim, Kim and Rajaratnam, 2013)."""

    @pytest.mark.parametrize("kappa", [2.0, 10.0, 50.0])
    def test_condition_number_is_bounded(self, kappa: float) -> None:
        """The largest eigenvalue is at most kappa times the smallest, and the bound binds."""
        model = estimate.condition_regularized(_returns(40, 8, 0), kappa)
        eigenvalues = _eigenvalues(model.covariance())
        assert eigenvalues[-1] / eigenvalues[0] == pytest.approx(kappa, rel=1e-12)
        lower, upper = model.eigenvalue_bounds
        assert upper == pytest.approx(kappa * lower, rel=1e-15)
        assert eigenvalues[0] == pytest.approx(lower, rel=1e-12)
        assert model.max_condition == kappa

    def test_keeps_the_sample_eigenvectors(self) -> None:
        """Only the eigenvalues change: the estimate commutes with the sample covariance."""
        returns = _returns(40, 6, 1)
        model = estimate.condition_regularized(returns, 5.0)
        s = estimate.sample(returns).covariance()
        c = model.covariance()
        assert np.allclose(c @ s, s @ c, rtol=0, atol=1e-12 * np.abs(s).max() ** 2)

    def test_well_conditioned_sample_is_unchanged(self) -> None:
        """When the sample already meets the bound, it comes back exactly."""
        returns = _returns(60, 5, 2)
        s = estimate.sample(returns).covariance()
        eigenvalues = _eigenvalues(s)
        model = estimate.condition_regularized(returns, 1.01 * eigenvalues[-1] / eigenvalues[0])
        assert np.array_equal(model.covariance(), s)
        assert model.eigenvalue_bounds[0] == pytest.approx(eigenvalues[0])

    def test_kappa_one_gives_a_scaled_identity(self) -> None:
        """``max_condition = 1`` leaves only ``trace(C) / n`` times the identity."""
        returns = _returns(40, 6, 3)
        s = estimate.sample(returns).covariance()
        model = estimate.condition_regularized(returns, 1.0)
        scale = np.trace(s) / 6
        assert np.allclose(model.covariance(), scale * np.eye(6), rtol=0, atol=1e-12 * scale)

    def test_more_assets_than_periods(self) -> None:
        """A singular sample (n >= T) becomes invertible and goes into SampleCovariance."""
        model = estimate.condition_regularized(_returns(6, 12, 4), 30.0, assets=list("ABCDEFGHIJKL"))
        eigenvalues = _eigenvalues(model.covariance())
        assert eigenvalues[0] > 0.0
        assert eigenvalues[-1] / eigenvalues[0] == pytest.approx(30.0, rel=1e-12)
        assert model.assets == tuple("ABCDEFGHIJKL")

    def test_is_the_likelihood_maximum(self) -> None:
        """No other interval ``[u, kappa u]`` gives a higher likelihood (dense grid in log u)."""
        returns = _returns(30, 7, 5)
        s = estimate.sample(returns).covariance()
        d = np.clip(_eigenvalues(s), 0.0, None)
        kappa = 8.0
        lower = estimate.condition_regularized(returns, kappa).eigenvalue_bounds[0]
        best = _spectral._negative_log_likelihood(lower, d, kappa)
        for u in np.geomspace(d[d > 0].min() / kappa / 10, d.max() * 10, 20_001):
            assert _spectral._negative_log_likelihood(u, d, kappa) >= best - 1e-12 * abs(best)

    @pytest.mark.parametrize("value", [0.5, -1.0, np.inf, np.nan])
    def test_rejects_bad_bound(self, value: float) -> None:
        """The bound must be a finite number of at least 1."""
        with pytest.raises(ValueError, match="finite and at least 1"):
            estimate.condition_regularized(_returns(10, 3, 0), value)

    def test_rejects_constant_returns(self) -> None:
        """Without any variance there is nothing to scale the bounds by."""
        with pytest.raises(ValueError, match="zero variance in every direction"):
            estimate.condition_regularized(np.ones((5, 3)), 10.0)

    def test_optimizes(self) -> None:
        """The result is a risk model like any other (no solver needed to build it)."""
        model = estimate.condition_regularized(_returns(20, 4, 6), 10.0)
        assert isinstance(model, risk.SampleCovariance)

    @pytest.mark.usefixtures("mosek_license")
    @pytest.mark.parametrize(("periods", "n", "kappa", "seed"), [(40, 5, 4.0, 0), (30, 6, 20.0, 1), (4, 6, 10.0, 2)])
    def test_matches_the_cookbook_sdp(self, periods: int, n: int, kappa: float, seed: int) -> None:
        """Matches the Fusion SDP with the condition-number LMIs and a log-det objective, and is never less likely."""
        returns = _returns(periods, n, seed)
        sample = estimate.sample(returns).covariance()
        ours = estimate.condition_regularized(returns, kappa).covariance()
        reference = _fusion_conditioned(sample, kappa)

        def negative_log_likelihood(covariance: np.ndarray) -> float:
            """``log det S + tr(S^-1 C)``, the quantity both minimise."""
            return float(np.linalg.slogdet(covariance)[1] + np.trace(np.linalg.solve(covariance, sample)))

        assert negative_log_likelihood(ours) <= negative_log_likelihood(reference) + SDP_OBJECTIVE_TOLERANCE
        assert np.allclose(ours, reference, rtol=0, atol=SDP_ENTRY_TOLERANCE * np.abs(ours).max())
