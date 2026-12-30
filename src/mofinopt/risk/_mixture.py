# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""``GaussianMixture``: a mixture of normal regimes, with its certainty equivalent and EVaR (ch. 8.3)."""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from typing import TYPE_CHECKING

import mosek.fusion as mf
import numpy as np
from numpy.typing import ArrayLike, NDArray

from mofinopt._constraint import Constraint
from mofinopt._linalg import psd_factor
from mofinopt._problem import Vector, labelled, labels
from mofinopt.risk._base import RiskModel, check_risk_aversion
from mofinopt.risk._scenario_checks import check_confidence
from mofinopt.risk._scenario_limits import MaxEVaR

if TYPE_CHECKING:
    from mofinopt._problem import Problem


class GaussianMixture(RiskModel):
    """Risk from Gaussian-mixture returns: regime ``k`` has probability ``p_k`` and returns ``N(mu_k, S_k)``.

    A mixture of ``K`` Gaussians can be skewed and fat-tailed; each component reads as
    the return distribution in one market regime (MOSEK Portfolio Cookbook, section
    8.3). The optimisation problems grow with ``K``, not with a number of scenarios.
    Like every risk model it has a covariance, here the mixture's (law of total
    variance), so ``objective.MinimizeRisk`` and :meth:`max_volatility` work as usual.
    It also knows the mixture-specific measures:

    - :meth:`certainty_equivalent` evaluates expected exponential utility, and
      ``objective.MaximizeExpectedUtility`` maximises it (section 8.3.1);
    - :meth:`evar` evaluates the entropic value at risk, :meth:`max_evar` limits it and
      ``objective.MinimizeEVaR`` minimises it (section 8.3.2).

    With ``K = 1`` it is a single Gaussian ``N(mu, S)``; with every ``S_k = 0`` it is a
    scenario distribution.

    Args:
        probabilities: The ``K`` component probabilities, positive and adding up to one.
        means: The ``K x n`` component mean returns, one row per component.
        covariances: The ``K x n x n`` component covariance matrices, each symmetric PSD.
        assets: Labels for the columns, e.g. tickers; ``0 .. n-1`` if omitted.

    >>> from mofinopt import risk
    >>> calm = ([0.01, 0.01], [[0.01, 0.0], [0.0, 0.02]])
    >>> crash = ([-0.10, -0.02], [[0.09, 0.0], [0.0, 0.04]])
    >>> model = risk.GaussianMixture([0.9, 0.1], [calm[0], crash[0]], [calm[1], crash[1]])
    >>> round(model.evar([0.5, 0.5], confidence=0.95), 2)
    0.35

    """

    def __init__(
        self,
        probabilities: ArrayLike,
        means: ArrayLike,
        covariances: ArrayLike,
        assets: Iterable[Hashable] | None = None,
    ) -> None:
        """Validate the components and factor each covariance."""
        p = _mixture_probabilities(probabilities)
        mu, sigma = _mixture_moments(p.size, means, covariances)
        n = mu.shape[1]
        super().__init__(labels(assets, n, "asset"))
        self._p = p
        self._mu = mu
        self._sigma = sigma
        self._factors = [psd_factor(s, f"GaussianMixture: covariance {i}") for i, s in enumerate(sigma)]
        self._mean = p @ mu
        spread = np.sqrt(p)[:, None] * (mu - self._mean)
        self._covariance = np.einsum("k,kij->ij", p, sigma) + spread.T @ spread
        self._g = psd_factor(self._covariance)

    @property
    def probabilities(self) -> NDArray[np.float64]:
        """The component probabilities (a copy)."""
        return self._p.copy()

    @property
    def means(self) -> NDArray[np.float64]:
        """The ``K x n`` component means (a copy), columns in :attr:`assets` order."""
        return self._mu.copy()

    @property
    def covariances(self) -> NDArray[np.float64]:
        """The ``K x n x n`` component covariances (a copy)."""
        return self._sigma.copy()

    def expected_returns(self) -> dict[Hashable, float]:
        """The mixture's mean return of each asset, ``sum_k p_k mu_k``.

        >>> from mofinopt import risk
        >>> covariances = [[[0.01, 0.0], [0.0, 0.02]], [[0.09, 0.0], [0.0, 0.04]]]
        >>> model = risk.GaussianMixture([0.9, 0.1], [[0.01, 0.01], [-0.10, -0.02]], covariances, assets=["a", "b"])
        >>> {asset: round(mean, 4) for asset, mean in model.expected_returns().items()}
        {'a': -0.001, 'b': 0.007}
        """
        return labelled(self._mean, self._assets)

    def covariance(self) -> NDArray[np.float64]:
        """The mixture covariance ``sum_k p_k S_k + sum_k p_k (mu_k - m)(mu_k - m)'``.

        >>> from mofinopt import risk
        >>> covariances = [[[0.01, 0.0], [0.0, 0.02]], [[0.09, 0.0], [0.0, 0.04]]]
        >>> model = risk.GaussianMixture([0.9, 0.1], [[0.01, 0.01], [-0.10, -0.02]], covariances, assets=["a", "b"])
        >>> model.covariance().round(4).tolist()
        [[0.0191, 0.0003], [0.0003, 0.0221]]
        """
        return self._covariance.copy()

    def _cgf(self, w: NDArray[np.float64], s: float) -> float:
        """``log E[exp(-s R)]`` for the portfolio return ``R = r' w`` (Cookbook, eq. 8.28)."""
        exponents = np.log(self._p) - s * (self._mu @ w) + 0.5 * s * s * np.einsum("i,kij,j->k", w, self._sigma, w)
        top = float(exponents.max())
        return top + float(np.log(np.exp(exponents - top).sum()))

    def certainty_equivalent(self, weights: Vector, risk_aversion: float = 1.0) -> float:
        """The sure return worth as much as the portfolio under exponential utility.

        With utility ``1 - exp(-d x)`` and ``d = risk_aversion``, the certainty
        equivalent is ``-log E[exp(-d R)] / d``: for a single Gaussian it is
        ``mu' w - d w' S w / 2``. ``objective.MaximizeExpectedUtility`` maximises it.

        >>> from mofinopt import risk
        >>> covariances = [[[0.01, 0.0], [0.0, 0.02]], [[0.09, 0.0], [0.0, 0.04]]]
        >>> model = risk.GaussianMixture([0.9, 0.1], [[0.01, 0.01], [-0.10, -0.02]], covariances, assets=["a", "b"])
        >>> round(model.certainty_equivalent({"a": 0.5, "b": 0.5}, risk_aversion=4.0), 4)
        -0.0199
        """
        d = check_risk_aversion("certainty_equivalent", risk_aversion)
        return -self._cgf(self._weights(weights), d) / d

    def evar(self, weights: Vector, confidence: float = 0.95) -> float:
        """Entropic value at risk of the loss ``-r' w``: ``inf_{s > 0} (K(s) - log(1 - confidence)) / s``.

        ``K(s) = log E[exp(-s r' w)]`` is the cumulant generating function of the loss
        (Cookbook, eq. 8.30). EVaR bounds CVaR from above; for a single Gaussian it is
        ``-mu' w + sqrt(2 log(1 / (1 - confidence))) * sigma``. The one-dimensional
        minimisation is convex in ``t = 1/s`` and is solved by golden-section search.

        >>> from mofinopt import risk
        >>> covariances = [[[0.01, 0.0], [0.0, 0.02]], [[0.09, 0.0], [0.0, 0.04]]]
        >>> model = risk.GaussianMixture([0.9, 0.1], [[0.01, 0.01], [-0.10, -0.02]], covariances, assets=["a", "b"])
        >>> round(model.evar({"a": 0.5, "b": 0.5}, confidence=0.9), 3)
        0.296
        """
        level = check_confidence("evar", confidence)
        w = self._weights(weights)
        c = -float(np.log1p(-level))

        def objective(log_t: float) -> float:
            """``t K(1/t) + t c`` at ``t = exp(log_t)``: convex in ``t``, so unimodal in ``log_t``."""
            t = float(np.exp(log_t))
            return t * self._cgf(w, 1.0 / t) + t * c

        low, high = -40.0, 40.0
        ratio = (np.sqrt(5.0) - 1.0) / 2.0
        a, b = high - ratio * (high - low), low + ratio * (high - low)
        fa, fb = objective(a), objective(b)
        for _ in range(200):
            if fa <= fb:
                high, b, fb = b, a, fa
                a = high - ratio * (high - low)
                fa = objective(a)
            else:
                low, a, fa = a, b, fb
                b = low + ratio * (high - low)
                fb = objective(b)
        return min(fa, fb)

    def max_evar(self, limit: float, confidence: float = 0.95) -> Constraint:
        """Constraint: the portfolio's EVaR (see :meth:`evar`) is at most ``limit`` (Cookbook, eq. 8.34).

        >>> from mofinopt import risk
        >>> covariances = [[[0.01, 0.0], [0.0, 0.02]], [[0.09, 0.0], [0.0, 0.04]]]
        >>> model = risk.GaussianMixture([0.9, 0.1], [[0.01, 0.01], [-0.10, -0.02]], covariances, assets=["a", "b"])
        >>> model.max_evar(0.30, confidence=0.9)
        GaussianMixture.max_evar(0.3, confidence=0.9)
        >>> model.max_evar(0.30, confidence=90)
        Traceback (most recent call last):
            ...
        ValueError: max_evar: confidence must be between 0 and 1, got 90
        """
        return MaxEVaR(self, limit, confidence)

    def _utility(self, problem: Problem, risk_aversion: float) -> mf.Variable:
        """Upper bound on ``log E[exp(-d R)]``, built once per risk aversion."""
        return problem.mixture_cgf(self._mu, self._factors, self._p, risk_aversion)

    def _evar(self, problem: Problem, confidence: float) -> mf.Expression:
        """Upper bound on the EVaR at ``confidence``, built once per level."""
        return problem.mixture_evar(self._mu, self._factors, self._p, confidence)

    def _risk_vector(self, problem: Problem) -> mf.Expression:
        """``G' w`` with ``G G'`` the mixture covariance."""
        return mf.Expr.mul(mf.Matrix.dense(self._g.T), problem.weights)

    def _active_risk_vector(self, problem: Problem, benchmark: NDArray[np.float64]) -> mf.Expression:
        """``G' (w - w_bm)``."""
        return mf.Expr.mul(mf.Matrix.dense(self._g.T), mf.Expr.sub(problem.weights, benchmark))


def _mixture_probabilities(probabilities: ArrayLike) -> NDArray[np.float64]:
    """The component probabilities as a vector, checked to be positive and to add up to one."""
    p = np.asarray(probabilities, dtype=np.float64)
    if p.ndim != 1 or p.size == 0:
        msg = f"GaussianMixture: probabilities must be a non-empty vector, got shape {p.shape}"
        raise ValueError(msg)
    if not (np.isfinite(p).all() and (p > 0).all() and abs(p.sum() - 1.0) <= 1e-9):
        msg = "GaussianMixture: probabilities must be positive and add up to one"
        raise ValueError(msg)
    return p


def _mixture_moments(
    k: int, means: ArrayLike, covariances: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The ``K x n`` means and ``K x n x n`` covariances, checked for shape and finiteness."""
    mu = np.asarray(means, dtype=np.float64)
    if mu.ndim != 2 or mu.shape[0] != k or mu.shape[1] == 0:
        msg = f"GaussianMixture: means must be a K x n matrix with K = {k} components, got shape {mu.shape}"
        raise ValueError(msg)
    n = mu.shape[1]
    sigma = np.asarray(covariances, dtype=np.float64)
    if sigma.shape != (k, n, n):
        msg = f"GaussianMixture: covariances must have shape {(k, n, n)} (K x n x n), got {sigma.shape}"
        raise ValueError(msg)
    if not (np.isfinite(mu).all() and np.isfinite(sigma).all()):
        msg = "GaussianMixture: means and covariances must be finite"
        raise ValueError(msg)
    return mu, sigma
