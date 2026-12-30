# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""``RobustFactorRiskModel``: a factor model with uncertain loadings and factor covariance (ch. 10.3)."""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from typing import TYPE_CHECKING

import mosek.fusion as mf
import numpy as np
from numpy.typing import ArrayLike, NDArray

from mofinopt._bounds import (
    check_exposures,
    check_factor_covariance,
    check_specific_variance,
)
from mofinopt._linalg import psd_factor
from mofinopt._problem import Labels, Vector, align, labelled, labels
from mofinopt.risk._base import RiskModel

if TYPE_CHECKING:
    from mofinopt._problem import Problem


class RobustFactorRiskModel(RiskModel):
    """A factor model whose loadings, specific and factor variances are uncertain (Cookbook, section 10.3).

    Returns follow ``r = mu + beta f + eps`` (eq. 10.4) with the loadings anywhere in
    ``U_beta = {beta0 + B : ||B_i||_G <= rho_i}`` (eq. 10.7), each specific variance
    anywhere up to its upper end (eq. 10.6) and, optionally, the factor covariance
    anywhere in ``{Q0 + Delta : ||N^(-1/2) Delta N^(-1/2)||_2 <= zeta}`` (eq. 10.14). Its
    volatility is the worst case over all of these (Goldfarb and Iyengar 2003):

    ``sqrt(max_beta w' beta (Q0 + zeta N) beta' w + sum(d_i w_i^2))``,

    which grows with ``rho' |w|``, so the model prefers portfolios whose factor
    exposure the loading errors cannot move much. Uncertain expected returns (eq. 10.8)
    are the ``uncertainty=`` argument of the return objectives, e.g.
    ``uncertainty.Box(gamma)``.

    Uncertain loadings raise the volatility above that of the nominal factor model:

    >>> from mofinopt import risk
    >>> model = risk.RobustFactorRiskModel(
    ...     [[1.0], [0.5]], [[0.04]], {"a": 0.01, "b": 0.02}, exposure_radius=0.2, assets=["a", "b"]
    ... )
    >>> weights = {"a": 0.5, "b": 0.5}
    >>> round(model.volatility(weights), 3)
    0.209
    >>> nominal = risk.FactorRiskModel([[1.0], [0.5]], [[0.04]], [0.01, 0.02], assets=["a", "b"])
    >>> round(nominal.volatility(weights), 3)
    0.173

    Args:
        exposures: Nominal loadings ``beta0``, an ``n x k`` array (assets x factors).
        factor_covariance: Nominal factor covariance ``Q0`` (``k x k``), symmetric PSD.
        specific_variance: The upper ends of the specific variances (non-negative,
            one per asset): a mapping from asset to variance, or an array in asset order.
        exposure_radius: ``rho``, how far each asset's loadings may stray from
            ``beta0`` in the ``G``-norm: one number for every asset, a mapping, or an
            array; ``0`` means the loadings are known.
        exposure_shape: ``G`` (``k x k``, symmetric positive definite), the shape of
            the loading ellipsoids, ``||b||_G = sqrt(b' G b)``; the identity if omitted.
            Section 10.4.2 estimates it from the factor returns.
        factor_covariance_radius: ``zeta >= 0``, the size of the factor-covariance
            uncertainty (spectral norm); ``0`` means ``Q0`` is known (section 10.3.4).
        factor_covariance_shape: ``N`` (``k x k``, symmetric PSD), its shape; ``Q0`` if
            omitted. The worst case is ``Q0 + zeta N`` (eq. 10.15).
        assets: Labels for the rows of ``beta0``; ``0 .. n-1`` if omitted.
        factors: Labels for its columns; ``0 .. k-1`` if omitted.

    With every radius ``0`` it is :class:`FactorRiskModel` with the same inputs.

    """

    def __init__(
        self,
        exposures: ArrayLike,
        factor_covariance: ArrayLike,
        specific_variance: Vector,
        *,
        exposure_radius: float | Vector,
        exposure_shape: ArrayLike | None = None,
        factor_covariance_radius: float = 0.0,
        factor_covariance_shape: ArrayLike | None = None,
        assets: Iterable[Hashable] | None = None,
        factors: Iterable[Hashable] | None = None,
    ) -> None:
        """Validate the inputs and precompute the worst-case transform."""
        b = np.asarray(exposures, dtype=np.float64)
        check_exposures(b)
        n, k = b.shape
        super().__init__(labels(assets, n, "asset"))
        self._factors = labels(factors, k, "factor")

        q0 = np.asarray(factor_covariance, dtype=np.float64)
        check_factor_covariance(q0, k)
        psd_factor(q0, "factor_covariance")
        d = align(specific_variance, self.assets, "specific_variance")
        check_specific_variance(d, n)
        rho = _radius(exposure_radius, self.assets)

        g = np.eye(k) if exposure_shape is None else np.asarray(exposure_shape, dtype=np.float64)
        g_values, g_vectors = _positive_definite(g, k)
        if not (np.isfinite(factor_covariance_radius) and factor_covariance_radius >= 0):
            msg = f"factor_covariance_radius must be a finite number >= 0, got {factor_covariance_radius!r}"
            raise ValueError(msg)
        shape = q0 if factor_covariance_shape is None else np.asarray(factor_covariance_shape, dtype=np.float64)
        if shape.shape != (k, k):
            msg = f"factor_covariance_shape must have shape ({k}, {k}), got {shape.shape}"
            raise ValueError(msg)
        psd_factor(shape, "factor_covariance_shape")
        q = q0 + float(factor_covariance_radius) * shape

        g_half = (g_vectors * np.sqrt(g_values)) @ g_vectors.T
        g_inverse_half = (g_vectors / np.sqrt(g_values)) @ g_vectors.T
        eigenvalues, v = np.linalg.eigh(g_inverse_half @ q @ g_inverse_half)
        self._lambda = np.clip(eigenvalues, 0.0, None)
        self._rotate = v.T @ g_half  # c = V' G^(1/2) y
        self._unrotate = g_inverse_half @ v  # delta = G^(-1/2) V v
        self._b, self._q0, self._q, self._d, self._rho = b, q0, q, d, rho

    @property
    def factors(self) -> Labels:
        """The factor labels, in the model's order."""
        return self._factors

    def covariance(self) -> NDArray[np.float64]:
        """The nominal covariance ``beta0 Q0 beta0' + diag(d)``, ``d`` at the upper ends.

        The worst case depends on the portfolio, so there is no single worst-case
        matrix; :meth:`variance` and :meth:`volatility` give the worst case.

        >>> from mofinopt import risk
        >>> model = risk.RobustFactorRiskModel(
        ...     [[1.0], [0.5]], [[0.04]], {"a": 0.01, "b": 0.02}, exposure_radius=0.2, assets=["a", "b"]
        ... )
        >>> model.covariance().round(4).tolist()
        [[0.05, 0.02], [0.02, 0.03]]
        """
        return self._b @ self._q0 @ self._b.T + np.diag(self._d)

    def _worst_case(self, w: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
        """The worst-case factor variance of ``w`` and a perturbation ``delta`` of ``beta0' w`` attaining it."""
        c = self._rotate @ (self._b.T @ w)
        radius = float(self._rho @ np.abs(w))
        value, scale = _worst_factor_variance(c, self._lambda, radius)
        if scale is None:
            return value, np.zeros_like(c)
        # The maximiser of (a + v)' H (a + v) over ||v|| <= radius, in H's eigenbasis.
        active = self._lambda * c**2 > 0
        v = np.zeros_like(c)
        v[active] = scale * self._lambda[active] * c[active] / (1.0 - scale * self._lambda[active])
        missing = radius**2 - float(v @ v)
        if missing > 0:  # the hard case: the rest of the radius along the top eigenvector
            v[int(np.argmax(self._lambda))] += np.sqrt(missing)
        # The maximiser lies on the sphere ||v|| = radius; the bisection's ``scale`` only gets it there
        # to its own accuracy (and can overshoot it), so put it there exactly.
        v *= radius / float(np.linalg.norm(v))
        return value, self._unrotate @ v

    def variance(self, weights: Vector) -> float:
        """The worst-case variance ``max_beta w' beta Q beta' w + sum(d_i w_i^2)``.

        >>> from mofinopt import risk
        >>> model = risk.RobustFactorRiskModel(
        ...     [[1.0], [0.5]], [[0.04]], {"a": 0.01, "b": 0.02}, exposure_radius=0.2, assets=["a", "b"]
        ... )
        >>> round(model.variance({"a": 0.5, "b": 0.5}), 4)
        0.0436
        """
        w = self._weights(weights)
        return self._worst_case(w)[0] + float(self._d @ w**2)

    def worst_case_exposures(self, weights: Vector) -> NDArray[np.float64]:
        """Loadings ``beta`` in the uncertainty set at which ``weights`` attain the worst case (``n x k``).

        Each asset's loadings move by ``sign(w_i) rho_i delta / (rho' |w|)``, so the
        portfolio's exposure moves by ``delta`` (the worst direction).

        For a long-only portfolio the worst case raises both loadings by the radius, 0.2:

        >>> from mofinopt import risk
        >>> model = risk.RobustFactorRiskModel(
        ...     [[1.0], [0.5]], [[0.04]], {"a": 0.01, "b": 0.02}, exposure_radius=0.2, assets=["a", "b"]
        ... )
        >>> model.worst_case_exposures({"a": 0.5, "b": 0.5}).round(3).tolist()
        [[1.2], [0.7]]
        """
        w = self._weights(weights)
        _, delta = self._worst_case(w)
        radius = float(self._rho @ np.abs(w))
        if radius == 0:
            return self._b.copy()
        return self._b + np.outer(np.sign(w) * self._rho / radius, delta)

    def risk_contributions(self, weights: Vector) -> dict[Hashable, float]:
        """Each asset's share of the worst-case volatility, ``w_i (Sigma* w)_i / volatility``.

        ``Sigma* = beta* Q beta*' + diag(d)`` at the worst-case loadings ``beta*`` (see
        :meth:`worst_case_exposures`); by Danskin's theorem it gives the gradient of the
        worst case, so the contributions add up to the volatility.

        >>> from mofinopt import risk
        >>> model = risk.RobustFactorRiskModel(
        ...     [[1.0], [0.5]], [[0.04]], {"a": 0.01, "b": 0.02}, exposure_radius=0.2, assets=["a", "b"]
        ... )
        >>> parts = model.risk_contributions({"a": 0.5, "b": 0.5})
        >>> {asset: round(part, 3) for asset, part in parts.items()}
        {'a': 0.121, 'b': 0.088}
        >>> abs(sum(parts.values()) - model.volatility({"a": 0.5, "b": 0.5})) < 1e-9
        True
        """
        w = self._weights(weights)
        volatility = self.volatility(w)
        if volatility == 0.0:
            return labelled(np.zeros_like(w), self.assets)
        beta = self.worst_case_exposures(w)
        marginal = beta @ (self._q @ (beta.T @ w)) + self._d * w
        return labelled(w * marginal / volatility, self.assets)

    def _robust_vector(self, problem: Problem, weights: mf.Expression) -> mf.Expression:
        """``(phi, sqrt(d) * x)`` for ``x = weights``, ``phi`` bounding the worst-case factor volatility."""
        exposure = mf.Expr.mul(mf.Matrix.dense(self._b.T), weights)
        radius = mf.Expr.dot(self._rho, problem.absolute(weights))
        transform = np.sqrt(self._lambda)[:, None] * self._rotate
        phi = problem.worst_case_factor_norm(exposure, radius, transform, self._lambda)
        return mf.Expr.vstack(phi, mf.Expr.mulElm(np.sqrt(self._d), weights))

    def _risk_vector(self, problem: Problem) -> mf.Expression:
        """The worst-case risk of ``w``: ``(phi, sqrt(d) * w)`` (Cookbook, eqs. 10.12 and 10.13)."""
        return self._robust_vector(problem, problem.weights)

    def _active_risk_vector(self, problem: Problem, benchmark: NDArray[np.float64]) -> mf.Expression:
        """The worst-case risk of the active weights ``w - w_bm``."""
        return self._robust_vector(problem, mf.Expr.sub(problem.weights, benchmark))


def _radius(radius: float | Vector, assets: Labels) -> NDArray[np.float64]:
    """``exposure_radius`` as one finite, non-negative number per asset."""
    if isinstance(radius, int | float):
        rho = np.full(len(assets), float(radius))
    else:
        rho = align(radius, assets, "exposure_radius")
    if not np.all(np.isfinite(rho) & (rho >= 0)):
        msg = "exposure_radius must be finite and >= 0"
        raise ValueError(msg)
    return rho


def _positive_definite(g: NDArray[np.float64], k: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The eigendecomposition of ``exposure_shape``, which must be symmetric positive definite ``k x k``."""
    if g.shape != (k, k):
        msg = f"exposure_shape must have shape ({k}, {k}), got {g.shape}"
        raise ValueError(msg)
    if not np.allclose(g, g.T):
        msg = "exposure_shape must be symmetric"
        raise ValueError(msg)
    values, vectors = np.linalg.eigh(g)
    if not values[0] > 1e-12 * max(1.0, float(values[-1])):
        msg = "exposure_shape must be positive definite"
        raise ValueError(msg)
    return values, vectors


def _worst_factor_variance(
    c: NDArray[np.float64], eigenvalues: NDArray[np.float64], radius: float
) -> tuple[float, float | None]:
    """``max (a + v)' H (a + v)`` over ``||v|| <= radius``, with ``c = V' a`` in ``H``'s eigenbasis.

    By the S-lemma it equals ``min r^2/s + sum(lambda_i c_i^2 / (1 - s lambda_i))`` over
    ``0 < s <= 1/lambda_max`` (the dual behind the Cookbook's eq. 10.10); that function
    is convex in ``s``, so bisection on its derivative finds the minimiser. Returns the
    value and the minimising ``s`` (``None`` when the radius or ``H`` is zero).
    """
    weight = eigenvalues * c**2
    largest = float(np.max(eigenvalues))
    if radius == 0 or largest <= 0:
        return float(np.sum(weight)), None
    active = weight > 0
    lam, wt = eigenvalues[active], weight[active]

    def slope(s: float) -> float:
        """Derivative of the dual objective in ``s`` (``inf`` past a pole)."""
        gap = 1.0 - s * lam
        if np.any(gap <= 0):
            return float("inf")
        return float(-(radius**2) / s**2 + np.sum(lam * wt / gap**2))

    low, high = 0.0, 1.0 / largest
    if slope(high) > 0:
        for _ in range(200):
            middle = 0.5 * (low + high)
            if slope(middle) > 0:
                high = middle
            else:
                low = middle
        s = 0.5 * (low + high)
    else:
        s = high
    return float(radius**2 / s + np.sum(wt / (1.0 - s * lam))), s
