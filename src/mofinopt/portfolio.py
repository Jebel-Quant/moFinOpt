# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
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

from mofinopt._linalg import psd_factor

__all__ = ["long_only_markowitz"]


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

    Examples:
        With equal expected returns only risk matters, so the weights are the
        minimum-variance ones, proportional to ``1 / variance``:

        >>> import numpy as np
        >>> from mofinopt import long_only_markowitz
        >>> w = long_only_markowitz([0.05, 0.05], np.diag([0.04, 0.01]))
        >>> w.round(2).tolist()
        [0.2, 0.8]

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
    if not risk_aversion > 0:
        msg = "risk_aversion must be positive"
        raise ValueError(msg)

    g = psd_factor(sigma)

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
