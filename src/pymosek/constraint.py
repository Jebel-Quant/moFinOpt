"""Generic portfolio constraints, used as ``constraint.CashNeutral()`` etc.

Each name is called like a function and returns a :class:`Constraint` to put in the
list passed to :func:`pymosek.optimize`. Arguments are checked immediately, so a bad
limit fails where it is written, not at solve time.

Risk limits are not here: they belong to the risk model
(``model.max_volatility(0.10)``, ``factor_model.exposure_bounds({...})``).

>>> from pymosek import constraint
>>> constraint.MaxLeverage(5)
MaxLeverage(limit=5)
"""

from __future__ import annotations

import math
import numbers
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, TypeGuard

import mosek.fusion as mf
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

if TYPE_CHECKING:
    from pymosek._problem import Problem

Bound = tuple[float | None, float | None]


def _check_bound(name: str, bound: Bound) -> None:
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


def _is_real(value: object) -> TypeGuard[float]:
    """True for a plain real number (int, float, numpy scalar), False for arrays/Series."""
    return isinstance(value, numbers.Real)


def _bounded(problem: Problem, expr: mf.Expression, bound: Bound) -> None:
    """Constrain a scalar expression to ``bound``."""
    lower, upper = bound
    if lower is not None and upper is not None and lower == upper:
        problem.model.constraint(expr, mf.Domain.equalsTo(lower))
        return
    if lower is not None:
        problem.model.constraint(expr, mf.Domain.greaterThan(lower))
    if upper is not None:
        problem.model.constraint(expr, mf.Domain.lessThan(upper))


class Constraint(ABC):
    """A portfolio constraint; build one with the names in this module (or a risk model)."""

    @abstractmethod
    def _apply(self, problem: Problem) -> None:
        """Add this constraint to ``problem``."""


@dataclass(frozen=True)
class LongOnly(Constraint):
    """No short positions: every weight is non-negative."""

    def _apply(self, problem: Problem) -> None:
        """Add ``w >= 0``."""
        problem.model.constraint(problem.weights, mf.Domain.greaterThan(0.0))


@dataclass(frozen=True)
class Budget(Constraint):
    """Weights sum to ``total`` (1 for fully invested, 0 for cash-neutral)."""

    total: float

    def __post_init__(self) -> None:
        """Reject a NaN total."""
        if math.isnan(self.total):
            msg = "Budget: total must not be NaN"
            raise ValueError(msg)

    def _apply(self, problem: Problem) -> None:
        """Add ``sum(w) = total``."""
        problem.model.constraint(mf.Expr.sum(problem.weights), mf.Domain.equalsTo(self.total))


@dataclass(frozen=True)
class FullyInvested(Constraint):
    """Weights sum to one."""

    def _apply(self, problem: Problem) -> None:
        """Add ``sum(w) = 1``."""
        Budget(1.0)._apply(problem)


@dataclass(frozen=True)
class CashNeutral(Constraint):
    """Weights sum to zero: longs are financed by shorts."""

    def _apply(self, problem: Problem) -> None:
        """Add ``sum(w) = 0``."""
        Budget(0.0)._apply(problem)


@dataclass(frozen=True)
class MaxLeverage(Constraint):
    """Gross leverage ``sum(|w|)`` is at most ``limit``."""

    limit: float

    def __post_init__(self) -> None:
        """Require a positive limit."""
        if not self.limit > 0:
            msg = "MaxLeverage: limit must be positive"
            raise ValueError(msg)

    def _apply(self, problem: Problem) -> None:
        """Add ``sum(z) <= limit`` with ``z >= |w|``."""
        problem.model.constraint(mf.Expr.sum(problem.gross()), mf.Domain.lessThan(self.limit))


@dataclass(frozen=True, eq=False)
class PositionBounds(Constraint):
    """Per-asset weight limits, e.g. ``PositionBounds(upper=0.05)`` or ``(-0.02, 0.02)``.

    Each bound is a scalar for all assets, or a per-asset ``pd.Series`` (matched by
    ticker) or array; ``None`` leaves that side open.
    """

    lower: float | ArrayLike | pd.Series | None = None
    upper: float | ArrayLike | pd.Series | None = None

    def __post_init__(self) -> None:
        """Require at least one side and, for scalars, ``lower <= upper``."""
        if self.lower is None and self.upper is None:
            msg = "PositionBounds: give lower, upper, or both"
            raise ValueError(msg)
        if _is_real(self.lower) and _is_real(self.upper):
            _check_bound("PositionBounds", (float(self.lower), float(self.upper)))

    def _side(self, problem: Problem, value: float | ArrayLike | pd.Series, name: str) -> np.ndarray:
        """Expand a scalar to all assets, or align a per-asset bound."""
        if _is_real(value):
            return np.full(len(problem.assets), float(value))
        return problem.align(value, f"PositionBounds.{name}")

    def _apply(self, problem: Problem) -> None:
        """Add ``lower <= w <= upper`` elementwise."""
        lower = None if self.lower is None else self._side(problem, self.lower, "lower")
        upper = None if self.upper is None else self._side(problem, self.upper, "upper")
        if lower is not None and upper is not None and np.any(lower > upper):
            msg = "PositionBounds: a lower bound exceeds its upper bound"
            raise ValueError(msg)
        if lower is not None:
            problem.model.constraint(problem.weights, mf.Domain.greaterThan(lower))
        if upper is not None:
            problem.model.constraint(problem.weights, mf.Domain.lessThan(upper))


@dataclass(frozen=True, eq=False)
class GroupLimits(Constraint):
    """Limits on the summed weight of asset groups (sectors, countries, ...).

    ``groups`` maps each asset to its group (a ``pd.Series`` indexed by ticker, or an
    array in asset order); assets may be left out. ``bounds`` maps a group to
    ``(lower, upper)``, either side ``None`` for open, e.g.
    ``GroupLimits(sectors, {"Tech": (None, 0.30), "Energy": (0, 0)})``.
    """

    groups: pd.Series | ArrayLike
    bounds: Mapping[object, Bound] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate every bound and that each bounded group exists."""
        if not self.bounds:
            msg = "GroupLimits: bounds must name at least one group"
            raise ValueError(msg)
        labels = pd.Series(self.groups) if not isinstance(self.groups, pd.Series) else self.groups
        known = set(labels.dropna().unique())
        for group, bound in self.bounds.items():
            if group not in known:
                msg = f"GroupLimits: group {group!r} has no assets"
                raise ValueError(msg)
            _check_bound(f"GroupLimits[{group!r}]", bound)

    def _membership(self, problem: Problem) -> pd.Series:
        """Return each asset's group, ordered like the problem's assets (NaN if none)."""
        if isinstance(self.groups, pd.Series):
            extra = self.groups.index.difference(problem.assets)
            if len(extra):
                msg = f"GroupLimits: groups name unknown assets {list(extra)}"
                raise ValueError(msg)
            return self.groups.reindex(problem.assets)
        labels = np.asarray(self.groups, dtype=object)
        if labels.shape != (len(problem.assets),):
            msg = f"GroupLimits: groups must have one entry per asset ({len(problem.assets)})"
            raise ValueError(msg)
        return pd.Series(labels, index=problem.assets)

    def _apply(self, problem: Problem) -> None:
        """Add ``lower <= sum(w[group]) <= upper`` for every bounded group."""
        membership = self._membership(problem).to_numpy()
        for group, bound in self.bounds.items():
            members = np.flatnonzero(membership == group)
            _bounded(problem, mf.Expr.sum(problem.weights.pick(members.tolist())), bound)
