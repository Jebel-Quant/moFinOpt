"""Long-only mean-variance portfolio optimisation with MOSEK Fusion.

The problem solved is the classic Markowitz trade-off

    maximise    mu' w - (gamma / 2) * w' Sigma w
    subject to  sum(w) = 1,  w >= 0

written as a conic program: with ``Sigma = G G'`` the variance ``w' Sigma w`` equals
``||G' w||^2``, which a rotated quadratic cone bounds exactly.
"""

from __future__ import annotations

import mosek.fusion as mf
import numpy as np
from numpy.typing import ArrayLike, NDArray


def _factor(covariance: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return ``G`` with ``G @ G.T == covariance`` for a symmetric PSD matrix.

    An eigendecomposition is used rather than a Cholesky factorisation so that
    singular (positive semi-definite) covariance matrices are accepted too.
    """
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)  # ascending order
    smallest, largest = float(eigenvalues[0]), float(eigenvalues[-1])
    if smallest < -1e-10 * max(1.0, abs(smallest), abs(largest)):
        msg = "covariance must be positive semi-definite"
        raise ValueError(msg)
    return eigenvectors * np.sqrt(np.clip(eigenvalues, 0.0, None))


def long_only_markowitz(
    mean: ArrayLike,
    covariance: ArrayLike,
    risk_aversion: float = 1.0,
) -> NDArray[np.float64]:
    """Compute fully invested long-only mean-variance weights.

    Args:
        mean: Expected returns, one per asset (length ``n``).
        covariance: Symmetric positive semi-definite ``n x n`` covariance matrix.
        risk_aversion: Risk-aversion coefficient ``gamma > 0``; larger values tilt the
            portfolio towards lower variance.

    Returns:
        The optimal weights: non-negative and summing to one.

    Raises:
        ValueError: If the inputs have inconsistent shapes, the covariance matrix is
            not symmetric positive semi-definite, or ``risk_aversion`` is not positive.
        mosek.fusion.SolutionError: If MOSEK does not return an optimal solution.

    """
    mu = np.asarray(mean, dtype=np.float64)
    sigma = np.asarray(covariance, dtype=np.float64)

    if mu.ndim != 1 or mu.size == 0:
        msg = "mean must be a non-empty 1-D array"
        raise ValueError(msg)
    n = mu.size
    if sigma.shape != (n, n):
        msg = f"covariance must have shape ({n}, {n}), got {sigma.shape}"
        raise ValueError(msg)
    if not np.allclose(sigma, sigma.T):
        msg = "covariance must be symmetric"
        raise ValueError(msg)
    if not risk_aversion > 0:
        msg = "risk_aversion must be positive"
        raise ValueError(msg)

    g = _factor(sigma)

    with mf.Model("long_only_markowitz") as model:
        weights = model.variable("w", n, mf.Domain.greaterThan(0.0))
        variance = model.variable("variance", 1, mf.Domain.greaterThan(0.0))

        model.constraint("budget", mf.Expr.sum(weights), mf.Domain.equalsTo(1.0))
        # (variance, 1/2, G' w) in Qr  <=>  variance >= ||G' w||^2 = w' Sigma w
        model.constraint(
            "risk",
            mf.Expr.vstack(variance, 0.5, mf.Expr.mul(mf.Matrix.dense(g.T), weights)),
            mf.Domain.inRotatedQCone(),
        )
        model.objective(
            "utility",
            mf.ObjectiveSense.Maximize,
            mf.Expr.sub(mf.Expr.dot(mu, weights), mf.Expr.mul(0.5 * risk_aversion, variance)),
        )

        model.acceptedSolutionStatus(mf.AccSolutionStatus.Optimal)
        model.solve()
        return np.asarray(weights.level(), dtype=np.float64)
