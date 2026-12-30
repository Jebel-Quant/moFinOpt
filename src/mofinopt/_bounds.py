# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Shared checks for ``(lower, upper)`` bounds and factor-model inputs (internal).

Used by :mod:`mofinopt.constraint`, :mod:`mofinopt.risk` and :mod:`mofinopt.factor`, so
each rule and its error message exist exactly once.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Hashable
from typing import TYPE_CHECKING, TypeGuard

import mosek.fusion as mf
import numpy as np
from numpy.typing import NDArray

from mofinopt._problem import as_dict, is_mapping

if TYPE_CHECKING:
    from mofinopt._problem import Problem, Vector

Bound = tuple[float | None, float | None]


def is_real(value: object) -> TypeGuard[float]:
    """True for a plain real number (int, float, numpy scalar), False for arrays and mappings."""
    return isinstance(value, numbers.Real)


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


def check_non_negative(name: str, values: float | Vector | None, *, allow_scalar: bool = True) -> None:
    """Require ``values`` (a number, mapping or array; ``None`` passes) to be finite and non-negative.

    With ``allow_scalar=False`` a single number is rejected: the input must be per asset.
    """
    if values is None:
        return
    if isinstance(values, numbers.Real) and not allow_scalar:
        msg = f"{name} must be per asset (a mapping or an array), not a single number"
        raise ValueError(msg)
    raw = list(as_dict(values).values()) if is_mapping(values) else values
    array = np.asarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(array)) or np.any(array < 0):
        msg = f"{name} must be finite and non-negative"
        raise ValueError(msg)


def bounded(
    problem: Problem,
    expr: mf.Expression,
    bound: Bound,
    label: Hashable | None = None,
    gradient: NDArray[np.float64] | None = None,
) -> None:
    """Constrain a scalar expression to ``bound``, as limits labelled ``label``.

    ``gradient`` is the expression's (constant) gradient in the weights, when it is
    linear in them.
    """
    labels = None if label is None else (label,)
    rows = None if gradient is None else gradient[None, :]
    slope = None if rows is None else (lambda _: rows)
    lower, upper = bound
    if lower is not None and upper is not None and lower == upper:
        problem.constrain(expr, "==", float(lower), labels=labels, gradient=slope)
        return
    if lower is not None:
        problem.constrain(expr, ">=", float(lower), labels=labels, gradient=slope)
    if upper is not None:
        problem.constrain(expr, "<=", float(upper), labels=labels, gradient=slope)


def _check_finite(name: str, values: NDArray[np.float64]) -> None:
    """Refuse NaN and infinite entries, naming the input."""
    if not np.isfinite(values).all():
        msg = f"{name} must be finite (no NaN or infinity)"
        raise ValueError(msg)


def check_exposures(b: NDArray[np.float64], n_assets: int | None = None) -> None:
    """Require a non-empty, finite ``(assets x factors)`` matrix, with ``n_assets`` rows if given."""
    if b.ndim != 2 or 0 in b.shape or (n_assets is not None and b.shape[0] != n_assets):
        rows = "" if n_assets is None else f" with {n_assets} rows"
        msg = f"exposures must be a non-empty (assets x factors) matrix{rows}, got shape {b.shape}"
        raise ValueError(msg)
    _check_finite("exposures", b)


def check_factor_covariance(f: NDArray[np.float64], n_factors: int) -> None:
    """Require a finite ``(factors x factors)`` matrix; symmetry and PSD are ``psd_factor``'s job."""
    if f.shape != (n_factors, n_factors):
        msg = f"factor_covariance must have shape ({n_factors}, {n_factors}), got {f.shape}"
        raise ValueError(msg)
    _check_finite("factor_covariance", f)


def check_specific_variance(d: NDArray[np.float64], n_assets: int) -> None:
    """Require one finite, non-negative specific variance per asset."""
    if d.shape != (n_assets,):
        msg = f"specific_variance must have shape ({n_assets},), got {d.shape}"
        raise ValueError(msg)
    _check_finite("specific_variance", d)
    if not np.all(d >= 0):
        msg = "specific_variance must be non-negative"
        raise ValueError(msg)
