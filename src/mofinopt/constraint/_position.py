# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Limits on single positions and on the largest ones."""

from __future__ import annotations

import numbers
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import mosek.fusion as mf
import numpy as np

from mofinopt._bounds import check_bound, is_real
from mofinopt._constraint import Constraint

if TYPE_CHECKING:
    from mofinopt._problem import Problem, Vector


@dataclass(frozen=True)
class LongOnly(Constraint):
    """No short positions: every weight is non-negative.

    >>> from mofinopt import constraint
    >>> constraint.LongOnly()
    LongOnly()
    """

    _homogeneous: ClassVar[bool] = True

    def _apply(self, problem: Problem) -> None:
        """Add ``w >= 0``."""
        n = len(problem.assets)
        identity = np.eye(n)
        problem.limit(
            problem.weights, mf.Domain.greaterThan(0.0), "lower", labels=problem.assets, gradient=lambda _: identity
        )
        problem.declare_bounds(np.zeros(n), np.full(n, np.inf))


@dataclass(frozen=True, eq=False)
class PositionBounds(Constraint):
    """Per-asset weight limits, e.g. ``PositionBounds(upper=0.05)`` or ``(-0.02, 0.02)``.

    Each bound is a scalar for all assets, or per asset: a mapping from asset to bound
    (matched by label, every asset required) or an array in asset order. ``None``
    leaves that side open.

    >>> from mofinopt import constraint
    >>> constraint.PositionBounds(upper=0.05)
    PositionBounds(lower=None, upper=0.05)
    >>> per_asset = constraint.PositionBounds(lower=0.0, upper={"AAPL": 0.10, "XOM": 0.05})
    >>> constraint.PositionBounds(lower=0.05, upper=0.02)
    Traceback (most recent call last):
        ...
    ValueError: PositionBounds: lower bound 0.05 exceeds upper bound 0.02
    """

    lower: float | Vector | None = None
    upper: float | Vector | None = None

    def __post_init__(self) -> None:
        """Require at least one side and, for scalars, ``lower <= upper``."""
        if self.lower is None and self.upper is None:
            msg = "PositionBounds: give lower, upper, or both"
            raise ValueError(msg)
        if is_real(self.lower) and is_real(self.upper):
            check_bound("PositionBounds", (float(self.lower), float(self.upper)))

    def _side(self, problem: Problem, value: float | Vector | None, name: str) -> np.ndarray:
        """Expand a scalar to all assets or align a per-asset bound; ``None`` is unbounded."""
        if value is None:
            return np.full(len(problem.assets), np.inf if name == "upper" else -np.inf)
        return problem.per_asset(value, f"PositionBounds.{name}")

    _homogeneous: ClassVar[bool] = True

    def _apply(self, problem: Problem) -> None:
        """Add ``lower <= w <= upper`` elementwise, skipping an open side."""
        lower = self._side(problem, self.lower, "lower")
        upper = self._side(problem, self.upper, "upper")
        if np.any(lower > upper):
            msg = "PositionBounds: a lower bound exceeds its upper bound"
            raise ValueError(msg)
        identity = np.eye(len(problem.assets))
        if self.lower is not None:
            problem.constrain(problem.weights, ">=", lower, labels=problem.assets, gradient=lambda _: identity)
        if self.upper is not None:
            problem.constrain(problem.weights, "<=", upper, labels=problem.assets, gradient=lambda _: identity)
        problem.declare_bounds(lower, upper)


@dataclass(frozen=True)
class MaxTopHoldings(Constraint):
    """The ``count`` largest weights sum to at most ``limit``.

    ``MaxTopHoldings(5, 0.4)`` keeps the five biggest positions at or below 40% of the
    portfolio together: a concentration limit that per-asset bounds cannot express.
    With ``absolute=True`` positions are ranked by size ``|w|``, so short positions
    count too, which is what a long/short book usually wants.
    """

    count: int
    limit: float
    absolute: bool = False

    def __post_init__(self) -> None:
        """Require a positive whole count and a positive limit."""
        if isinstance(self.count, bool) or not isinstance(self.count, numbers.Integral) or self.count < 1:
            msg = "MaxTopHoldings: count must be a positive whole number"
            raise ValueError(msg)
        if not self.limit > 0:
            msg = "MaxTopHoldings: limit must be positive"
            raise ValueError(msg)

    _homogeneous: ClassVar[bool] = True

    def _apply(self, problem: Problem) -> None:
        """Add ``count * t + sum(u) <= limit`` with ``u + t >= x``, ``u >= 0`` (sum of largest)."""
        n = len(problem.assets)
        if self.count > n:
            msg = f"MaxTopHoldings: count ({self.count}) exceeds the number of assets ({n})"
            raise ValueError(msg)
        x = problem.gross() if self.absolute else problem.weights
        t = problem.model.variable(1, mf.Domain.unbounded())
        u = problem.model.variable(n, mf.Domain.greaterThan(0.0))
        problem.model.constraint(mf.Expr.sub(mf.Expr.add(u, mf.Expr.repeat(t, n, 0)), x), mf.Domain.greaterThan(0.0))
        problem.constrain(mf.Expr.add(mf.Expr.mul(float(self.count), t), mf.Expr.sum(u)), "<=", float(self.limit))


@dataclass(frozen=True, eq=False)
class MaxConcentration(Constraint):
    """The sum of squared weights ``sum(w_i^2)`` is at most ``limit``.

    The sum of squared weights is the Herfindahl index of the portfolio; its inverse is
    the effective number of holdings. For a fully invested long-only portfolio,
    ``MaxConcentration(1 / 20)`` asks for at least 20 effective holdings, and
    ``1 / n_assets`` forces equal weights. Bounding it acts like shrinking the
    covariance towards the identity (MOSEK Portfolio Cookbook, section 4.3).

    With ``target`` the bound is on ``sum((w_i - target_i)^2)``: how far the
    portfolio may move from a reference such as a benchmark (mapping matched by label,
    or an array in asset order).
    """

    limit: float
    target: Vector | None = None

    def __post_init__(self) -> None:
        """Require a positive limit."""
        if not self.limit > 0:
            msg = "MaxConcentration: limit must be positive"
            raise ValueError(msg)

    def _apply(self, problem: Problem) -> None:
        """Add ``s <= limit`` with ``s >= ||w - target||^2``."""
        s = problem.squared_norm(problem.offset(self.target, "MaxConcentration.target"))
        problem.limit(s, mf.Domain.lessThan(self.limit), "upper")
