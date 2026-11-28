"""Shared checks for ``(lower, upper)`` bounds and factor-model inputs (internal).

Used by :mod:`pymosek.constraint`, :mod:`pymosek.risk` and :mod:`pymosek.factor`, so
each rule and its error message exist exactly once.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import mosek.fusion as mf
import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from pymosek._problem import Problem

Bound = tuple[float | None, float | None]


def check_bound(name: str, bound: Bound) -> None:
    """Validate a ``(lower, upper)`` pair where either side may be ``None``."""
    lower, upper = bound
    if lower is None and upper is None:
        msg = f"{name}: give a lower bound, an upper bound, or both"
        raise ValueError(msg)
    for side in (lower, upper):
        if side is not None and math.isnan(side):
            msg = f"{name}: bounds must not be NaN"
            raise ValueError(msg)
    if lower is not None and upper is not None and lower > upper:
        msg = f"{name}: lower bound {lower} exceeds upper bound {upper}"
        raise ValueError(msg)


def bounded(problem: Problem, expr: mf.Expression, bound: Bound) -> None:
    """Constrain a scalar expression to ``bound``."""
    lower, upper = bound
    if lower is not None and upper is not None and lower == upper:
        problem.model.constraint(expr, mf.Domain.equalsTo(lower))
        return
    if lower is not None:
        problem.model.constraint(expr, mf.Domain.greaterThan(lower))
    if upper is not None:
        problem.model.constraint(expr, mf.Domain.lessThan(upper))


def check_exposures(b: NDArray[np.float64], n_assets: int | None = None) -> None:
    """Require a non-empty ``(assets x factors)`` matrix, with ``n_assets`` rows if given."""
    if b.ndim != 2 or 0 in b.shape or (n_assets is not None and b.shape[0] != n_assets):
        rows = "" if n_assets is None else f" with {n_assets} rows"
        msg = f"exposures must be a non-empty (assets x factors) matrix{rows}, got shape {b.shape}"
        raise ValueError(msg)


def check_factor_covariance(f: NDArray[np.float64], n_factors: int) -> None:
    """Require a ``(factors x factors)`` matrix; symmetry and PSD are ``psd_factor``'s job."""
    if f.shape != (n_factors, n_factors):
        msg = f"factor_covariance must have shape ({n_factors}, {n_factors}), got {f.shape}"
        raise ValueError(msg)


def check_specific_variance(d: NDArray[np.float64], n_assets: int) -> None:
    """Require one non-negative specific variance per asset."""
    if d.shape != (n_assets,):
        msg = f"specific_variance must have shape ({n_assets},), got {d.shape}"
        raise ValueError(msg)
    if not np.all(d >= 0):
        msg = "specific_variance must be non-negative"
        raise ValueError(msg)
