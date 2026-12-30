# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Cash-neutral, volatility-capped portfolio under a factor risk model, with MOSEK Fusion.

The covariance is never formed. It is given by a factor model

    Sigma = B F B' + diag(d)

with exposures ``B`` (``n x k``), factor covariance ``F`` (``k x k``) and specific
variances ``d`` (``n``). The problem solved is

    maximise    mu' w
    subject to  sqrt(w' Sigma w) <= max_volatility   (risk budget)
                sum(w) = 0                           (cash-neutral)
                sum(|w|) <= max_leverage             (gross leverage)

With ``F = L L'`` the variance splits into a factor and a specific part,
``w' Sigma w = ||L' B' w||^2 + ||sqrt(d) * w||^2``, so the risk budget is one
quadratic cone of dimension ``k + n + 1``. Two equivalent formulations are offered:

``"exposure"`` (default)
    The factor exposures get their own variable via the linear constraint
    ``y = B' w``, and the cone is ``(max_volatility, L' y, sqrt(d) * w) in Q``.
    ``B`` sits in the constraint matrix; the cone carries only a ``k x k`` block.

``"direct"``
    No extra variable; the cone is ``(max_volatility, L' B' w, sqrt(d) * w) in Q``,
    so the dense ``k x n`` product ``L' B'`` is placed inside the cone.

Both give the same optimum. ``examples/compare_factor_formulations.py`` compares
their size and solve time. The absolute values are linearised with ``z >= |w|``.
"""

from __future__ import annotations

from typing import Literal

import mosek.fusion as mf
import numpy as np
from numpy.typing import ArrayLike, NDArray

from mofinopt._bounds import check_exposures, check_factor_covariance, check_specific_variance
from mofinopt._linalg import psd_factor

__all__ = ["FORMULATIONS", "Formulation", "build_model", "cash_neutral_factor_portfolio"]

Formulation = Literal["exposure", "direct"]
FORMULATIONS: tuple[Formulation, ...] = ("exposure", "direct")


def _validate(
    mean: ArrayLike,
    exposures: ArrayLike,
    factor_covariance: ArrayLike,
    specific_variance: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Convert the model inputs to float arrays and check their shapes and signs."""
    mu = np.asarray(mean, dtype=np.float64)
    b = np.asarray(exposures, dtype=np.float64)
    f = np.asarray(factor_covariance, dtype=np.float64)
    d = np.asarray(specific_variance, dtype=np.float64)

    if mu.ndim != 1 or mu.size < 2:
        msg = "mean must be a 1-D array with at least two assets"
        raise ValueError(msg)
    check_exposures(b, mu.size)
    check_factor_covariance(f, b.shape[1])
    check_specific_variance(d, mu.size)
    return mu, b, f, d


def build_model(
    mean: ArrayLike,
    exposures: ArrayLike,
    factor_covariance: ArrayLike,
    specific_variance: ArrayLike,
    max_volatility: float = 0.10,
    max_leverage: float = 5.0,
    formulation: Formulation = "exposure",
) -> tuple[mf.Model, mf.Variable]:
    """Build (but do not solve) the Fusion model; see :func:`cash_neutral_factor_portfolio`.

    Building needs no MOSEK license, which makes this useful for inspecting problem
    size. The caller owns the returned model and must ``dispose()`` it (or use it as a
    context manager).

    >>> from mofinopt.factor import build_model
    >>> model, weights = build_model([0.1, -0.1], [[0.0], [0.0]], [[0.01]], [0.01, 0.01])
    >>> int(weights.getSize())
    2
    >>> model.dispose()

    Returns:
        The model and its weight variable ``w``.

    Raises:
        ValueError: On invalid inputs, as for :func:`cash_neutral_factor_portfolio`.

    """
    mu, b, f, d = _validate(mean, exposures, factor_covariance, specific_variance)
    if not max_volatility > 0:
        msg = "max_volatility must be positive"
        raise ValueError(msg)
    if not max_leverage > 0:
        msg = "max_leverage must be positive"
        raise ValueError(msg)
    if formulation not in FORMULATIONS:
        msg = f"formulation must be one of {FORMULATIONS}, got {formulation!r}"
        raise ValueError(msg)

    n, k = b.shape
    chol_t = psd_factor(f, "factor_covariance").T  # L', with F = L L'

    model = mf.Model(f"cash_neutral_factor_portfolio_{formulation}")
    try:
        weights = model.variable("w", n, mf.Domain.unbounded())
        gross = model.variable("z", n, mf.Domain.greaterThan(0.0))

        model.constraint("cash_neutral", mf.Expr.sum(weights), mf.Domain.equalsTo(0.0))

        # z >= |w|, and sum(z) <= max_leverage
        model.constraint("abs_upper", mf.Expr.sub(gross, weights), mf.Domain.greaterThan(0.0))
        model.constraint("abs_lower", mf.Expr.add(gross, weights), mf.Domain.greaterThan(0.0))
        model.constraint("leverage", mf.Expr.sum(gross), mf.Domain.lessThan(max_leverage))

        if formulation == "exposure":
            # y = B' w; the cone then only needs the k x k block L'.
            factor_exposure = model.variable("y", k, mf.Domain.unbounded())
            model.constraint(
                "factor_exposure",
                mf.Expr.sub(factor_exposure, mf.Expr.mul(mf.Matrix.dense(b.T), weights)),
                mf.Domain.equalsTo(0.0),
            )
            factor_risk = mf.Expr.mul(mf.Matrix.dense(chol_t), factor_exposure)
        else:
            # The dense k x n product L'B' goes straight into the cone.
            factor_risk = mf.Expr.mul(mf.Matrix.dense(chol_t @ b.T), weights)

        # (sigma_max, factor part, sqrt(d) w) in Q  <=>  sqrt(w' Sigma w) <= sigma_max
        model.constraint(
            "risk",
            mf.Expr.vstack(
                [
                    mf.Expr.constTerm(max_volatility),
                    factor_risk,
                    mf.Expr.mulElm(np.sqrt(d), weights),
                ]
            ),
            mf.Domain.inQCone(),
        )

        model.objective("expected_return", mf.ObjectiveSense.Maximize, mf.Expr.dot(mu, weights))
        model.acceptedSolutionStatus(mf.AccSolutionStatus.Optimal)
    except BaseException:
        model.dispose()
        raise
    return model, weights


def cash_neutral_factor_portfolio(
    mean: ArrayLike,
    exposures: ArrayLike,
    factor_covariance: ArrayLike,
    specific_variance: ArrayLike,
    max_volatility: float = 0.10,
    max_leverage: float = 5.0,
    formulation: Formulation = "exposure",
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
        formulation: ``"exposure"`` (``y = B' w`` as a linear constraint, the
            default) or ``"direct"`` (``L' B' w`` inside the cone). Both give the same
            optimum; see the module docstring.

    Returns:
        The optimal weights. They sum to zero, their volatility is at most
        ``max_volatility``, and their absolute values sum to at most ``max_leverage``.

    Raises:
        ValueError: If the inputs have inconsistent shapes, ``factor_covariance`` is
            not symmetric positive semi-definite, ``specific_variance`` has negative
            entries, ``max_volatility``/``max_leverage`` are not positive, or
            ``formulation`` is unknown.
        mosek.fusion.SolutionError: If MOSEK does not return an optimal solution.

    Examples:
        Two assets with no factor risk: go long the one with positive expected return
        and short the other, until the 10% volatility cap binds at
        ``|w| = 0.10 / sqrt(2 * 0.01)``:

        >>> from mofinopt import cash_neutral_factor_portfolio
        >>> w = cash_neutral_factor_portfolio([0.1, -0.1], [[0.0], [0.0]], [[0.01]], [0.01, 0.01])
        >>> w.round(2).tolist()
        [0.71, -0.71]

    """
    model, weights = build_model(
        mean, exposures, factor_covariance, specific_variance, max_volatility, max_leverage, formulation
    )
    with model:
        model.solve()
        return np.asarray(weights.level(), dtype=np.float64)
