"""Cash-neutral, volatility-capped portfolio under a factor risk model, with MOSEK Fusion.

The covariance is never formed. It is given by a factor model

    Sigma = B F B' + diag(d)

with exposures ``B`` (``n x k``), factor covariance ``F`` (``k x k``) and specific
variances ``d`` (``n``). The problem solved is

    maximise    mu' w
    subject to  sqrt(w' Sigma w) <= max_volatility   (risk budget)
                sum(w) = 0                           (cash-neutral)
                sum(|w|) <= max_leverage             (gross leverage)

The factor exposures get their own variable, ``y = B' w`` (a sparse linear
constraint), and with ``F = L L'`` the variance splits into a factor and a specific
part,

    w' Sigma w = y' F y + w' diag(d) w = ||L' y||^2 + ||sqrt(d) * w||^2,

so the risk budget is a single quadratic cone of dimension ``k + n + 1``,
``(max_volatility, L' y, sqrt(d) * w) in Q``. ``B`` only appears in the linear
constraint and the cone carries a ``k x k`` block, never a dense ``k x n`` or
``n x n`` one, which is the point of a factor model. The absolute values are
linearised with ``z >= |w|``.
"""

from __future__ import annotations

import mosek.fusion as mf
import numpy as np
from numpy.typing import ArrayLike, NDArray

from pymosek._linalg import psd_factor


def cash_neutral_factor_portfolio(
    mean: ArrayLike,
    exposures: ArrayLike,
    factor_covariance: ArrayLike,
    specific_variance: ArrayLike,
    max_volatility: float = 0.10,
    max_leverage: float = 5.0,
) -> NDArray[np.float64]:
    """Maximise expected return, cash-neutral, under a volatility and a leverage cap.

    Args:
        mean: Expected returns, one per asset (length ``n``).
        exposures: Factor exposures ``B``, shape ``(n, k)``.
        factor_covariance: Symmetric positive semi-definite factor covariance ``F``,
            shape ``(k, k)``.
        specific_variance: Non-negative idiosyncratic variances ``d`` (length ``n``).
        max_volatility: Cap on the portfolio's expected standard deviation
            ``sqrt(w' Sigma w)``, in the units of ``mean``; must be positive.
        max_leverage: Cap on gross leverage ``sum(|w|)``; must be positive.

    Returns:
        The optimal weights. They sum to zero, their volatility is at most
        ``max_volatility``, and their absolute values sum to at most ``max_leverage``.

    Raises:
        ValueError: If the inputs have inconsistent shapes, ``factor_covariance`` is
            not symmetric positive semi-definite, ``specific_variance`` has negative
            entries, or ``max_volatility``/``max_leverage`` are not positive.
        mosek.fusion.SolutionError: If MOSEK does not return an optimal solution.

    """
    mu = np.asarray(mean, dtype=np.float64)
    b = np.asarray(exposures, dtype=np.float64)
    f = np.asarray(factor_covariance, dtype=np.float64)
    d = np.asarray(specific_variance, dtype=np.float64)

    if mu.ndim != 1 or mu.size < 2:
        msg = "mean must be a 1-D array with at least two assets"
        raise ValueError(msg)
    n = mu.size
    if b.ndim != 2 or b.shape[0] != n or b.shape[1] == 0:
        msg = f"exposures must have shape ({n}, k) with k >= 1, got {b.shape}"
        raise ValueError(msg)
    k = b.shape[1]
    if f.shape != (k, k):
        msg = f"factor_covariance must have shape ({k}, {k}), got {f.shape}"
        raise ValueError(msg)
    if d.shape != (n,):
        msg = f"specific_variance must have shape ({n},), got {d.shape}"
        raise ValueError(msg)
    if not np.all(d >= 0):
        msg = "specific_variance must be non-negative"
        raise ValueError(msg)
    if not max_volatility > 0:
        msg = "max_volatility must be positive"
        raise ValueError(msg)
    if not max_leverage > 0:
        msg = "max_leverage must be positive"
        raise ValueError(msg)

    chol_t = psd_factor(f, "factor_covariance").T  # L', with F = L L'

    with mf.Model("cash_neutral_factor_portfolio") as model:
        weights = model.variable("w", n, mf.Domain.unbounded())
        gross = model.variable("z", n, mf.Domain.greaterThan(0.0))
        factor_exposure = model.variable("y", k, mf.Domain.unbounded())

        # y = B' w
        model.constraint(
            "factor_exposure",
            mf.Expr.sub(factor_exposure, mf.Expr.mul(mf.Matrix.dense(b.T), weights)),
            mf.Domain.equalsTo(0.0),
        )

        model.constraint("cash_neutral", mf.Expr.sum(weights), mf.Domain.equalsTo(0.0))

        # z >= |w|, and sum(z) <= max_leverage
        model.constraint("abs_upper", mf.Expr.sub(gross, weights), mf.Domain.greaterThan(0.0))
        model.constraint("abs_lower", mf.Expr.add(gross, weights), mf.Domain.greaterThan(0.0))
        model.constraint("leverage", mf.Expr.sum(gross), mf.Domain.lessThan(max_leverage))

        # (sigma_max, L'y, sqrt(d) w) in Q  <=>  sqrt(y'Fy + w'Dw) <= sigma_max
        model.constraint(
            "risk",
            mf.Expr.vstack(
                [
                    mf.Expr.constTerm(max_volatility),
                    mf.Expr.mul(mf.Matrix.dense(chol_t), factor_exposure),
                    mf.Expr.mulElm(np.sqrt(d), weights),
                ]
            ),
            mf.Domain.inQCone(),
        )

        model.objective(
            "expected_return",
            mf.ObjectiveSense.Maximize,
            mf.Expr.dot(mu, weights),
        )

        model.acceptedSolutionStatus(mf.AccSolutionStatus.Optimal)
        model.solve()
        return np.asarray(weights.level(), dtype=np.float64)
