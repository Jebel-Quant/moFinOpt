# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Limits on the size of the book and of its trades: leverage, shorts, gross exposure and turnover."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import mosek.fusion as mf
import numpy as np

from mofinopt._bounds import bounded, check_non_negative
from mofinopt._constraint import Constraint

if TYPE_CHECKING:
    from mofinopt._problem import Problem, Vector


@dataclass(frozen=True, eq=False)
class MaxLeverage(Constraint):
    """Gross leverage ``sum(|w|)`` is at most ``limit``.

    With ``margins``, each position counts by its margin requirement instead:
    ``sum(margins_i * |w_i|) <= limit``. ``margins`` is a mapping from asset to
    margin (matched by label, every asset required) or an array in asset order.
    Regulation T, for example, is ``MaxLeverage(1, margins=...)`` with a margin of
    0.5 on every stock, the same as ``MaxLeverage(2)``; per-asset margins let
    riskier names use up more of the limit.
    """

    limit: float
    margins: Vector | None = None

    def __post_init__(self) -> None:
        """Require a positive limit and finite, non-negative per-asset margins."""
        if not self.limit > 0:
            msg = "MaxLeverage: limit must be positive"
            raise ValueError(msg)
        check_non_negative("MaxLeverage: margins", self.margins, allow_scalar=False)

    _homogeneous: ClassVar[bool] = True

    def _apply(self, problem: Problem) -> None:
        """Add ``sum(m * z) <= limit`` with ``z >= |w|`` (``m = 1`` without margins)."""
        gross = problem.gross()
        if self.margins is None:
            total = mf.Expr.sum(gross)
        else:
            total = mf.Expr.dot(problem.align(self.margins, "MaxLeverage.margins"), gross)
        problem.constrain(total, "<=", float(self.limit))


@dataclass(frozen=True)
class MaxShort(Constraint):
    """The total short position ``sum(max(-w_i, 0))`` is at most ``limit``.

    Per-asset short limits are ``PositionBounds(lower=...)``; this caps their sum.
    ``MaxShort(0)`` is :class:`LongOnly`; with :class:`FullyInvested`,
    ``MaxShort(0.3)`` gives a 130/30 portfolio (MOSEK Portfolio Cookbook, section
    2.2.3.2).

    >>> from mofinopt import constraint
    >>> long_short = [constraint.FullyInvested(), constraint.MaxShort(0.3)]  # 130/30
    >>> constraint.MaxShort(-0.3)
    Traceback (most recent call last):
        ...
    ValueError: MaxShort: limit must be finite and non-negative
    """

    limit: float

    def __post_init__(self) -> None:
        """Require a finite, non-negative limit."""
        if not (self.limit >= 0 and math.isfinite(self.limit)):
            msg = "MaxShort: limit must be finite and non-negative"
            raise ValueError(msg)

    _homogeneous: ClassVar[bool] = True

    def _apply(self, problem: Problem) -> None:
        """Add ``sum(t) <= limit`` with ``t >= max(-w, 0)``."""
        problem.constrain(mf.Expr.sum(problem.short_part()), "<=", float(self.limit))


@dataclass(frozen=True)
class Collateral(Constraint):
    """Short positions are at most ``ratio`` times the long ones: ``sum(w^-) <= ratio * sum(w^+)``.

    The long positions serve as collateral for the shorts (MOSEK Portfolio Cookbook,
    section 2.2.3.3). ``Collateral(0)`` is :class:`LongOnly`, and ``Collateral(1)``
    asks for a net exposure of at least zero.

    The ratio must lie in ``[0, 1]``: only then is the constraint convex. Per asset,
    ``max(-w, 0) - ratio * max(w, 0)`` equals ``max(-w, -ratio * w)``, a maximum of two
    linear functions, so it is written exactly as ``u >= -w``, ``u >= -ratio * w``,
    ``sum(u) <= 0``. For a ratio above one the set of allowed portfolios is not convex:
    at ratio 1.5, ``(-1, 0.7)`` and ``(0.7, -1)`` are allowed but their midpoint
    ``(-0.15, -0.15)``, all short, is not. No conic solver can enforce that.

    >>> from mofinopt import constraint
    >>> constraint.Collateral(0.5)
    Collateral(ratio=0.5)
    >>> constraint.Collateral(1.5)  # doctest: +ELLIPSIS
    Traceback (most recent call last):
        ...
    ValueError: Collateral: ratio must lie in [0, 1]; ...
    """

    ratio: float

    def __post_init__(self) -> None:
        """Require ``0 <= ratio <= 1``; larger ratios make the constraint non-convex."""
        if not 0 <= self.ratio <= 1:
            msg = (
                "Collateral: ratio must lie in [0, 1]; above one, shorts <= ratio * longs "
                "is not convex and cannot be solved by MOSEK"
            )
            raise ValueError(msg)

    _homogeneous: ClassVar[bool] = True

    def _apply(self, problem: Problem) -> None:
        """Add ``sum(u) <= 0`` with ``u >= -w`` and ``u >= -ratio * w``."""
        w = problem.weights
        u = problem.model.variable(len(problem.assets), mf.Domain.unbounded())
        problem.model.constraint(mf.Expr.add(u, w), mf.Domain.greaterThan(0.0))
        problem.model.constraint(mf.Expr.add(u, mf.Expr.mul(float(self.ratio), w)), mf.Domain.greaterThan(0.0))
        problem.limit(mf.Expr.sum(u), mf.Domain.lessThan(0.0), "upper")


@dataclass(frozen=True)
class GrossExposure(Constraint):
    """Gross exposure ``sum(|w|)`` equal to ``value``, or at least ``minimum``.

    ``GrossExposure(1.6)`` with ``FullyInvested`` is a 130/30 portfolio: 130% long,
    30% short. ``GrossExposure(minimum=1.6)`` asks for at least that much, and
    ``GrossExposure(minimum=1.5, maximum=1.7)`` for a band. An upper limit alone is
    :class:`MaxLeverage`, which is convex and needs none of the machinery below.

    A lower limit on ``sum(|w|)`` is not convex: split into long and short parts, the
    solver could meet it by holding both sides of one asset. So, as in the MOSEK
    Modeling Cookbook (section 9.1.7, exact 1-norm), each asset gets a long and a short
    binary of which at most one is on, shared with :class:`MaxPositions` and
    :class:`MinPosition`. Their big-M values are the position bounds, so every weight
    needs a finite lower and upper bound (``LongOnly`` and/or ``PositionBounds``, or
    implied by a budget).
    When the bounds already fix every weight's sign (lower >= 0 or upper <= 0), the
    gross exposure is linear and no binaries are added. Cash does not count.

    >>> from mofinopt import constraint
    >>> constraint.GrossExposure(1.6)
    GrossExposure(value=1.6, minimum=None, maximum=None)
    >>> constraint.GrossExposure(minimum=1.5, maximum=1.7)
    GrossExposure(value=None, minimum=1.5, maximum=1.7)
    >>> constraint.GrossExposure(maximum=1.7)
    Traceback (most recent call last):
        ...
    ValueError: GrossExposure: give value or minimum; for an upper limit alone use MaxLeverage
    """

    value: float | None = None
    minimum: float | None = None
    maximum: float | None = None
    _stage: ClassVar[int] = 2

    def __post_init__(self) -> None:
        """Require ``value`` alone, or ``minimum`` with an optional ``maximum``; all finite and positive."""
        self._check_given()
        for name in ("value", "minimum", "maximum"):
            limit = getattr(self, name)
            if limit is not None and not (0 < limit < float("inf")):
                msg = f"GrossExposure: {name} must be finite and positive, got {limit!r}"
                raise ValueError(msg)
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            msg = f"GrossExposure: minimum {self.minimum} is above maximum {self.maximum}"
            raise ValueError(msg)

    def _check_given(self) -> None:
        """Require ``value`` alone, or ``minimum`` with an optional ``maximum``."""
        if self.value is not None and (self.minimum is not None or self.maximum is not None):
            msg = "GrossExposure: give value, or minimum (and maximum), not both"
            raise ValueError(msg)
        if self.value is None and self.minimum is None:
            msg = (
                "GrossExposure: give value or minimum; for an upper limit alone use MaxLeverage"
                if self.maximum is not None
                else "GrossExposure: give value or minimum"
            )
            raise ValueError(msg)

    def _apply(self, problem: Problem) -> None:
        """Add ``minimum <= sum(long + short) <= maximum``, linear when every sign is fixed."""
        limits = (self.value, self.value) if self.value is not None else (self.minimum, self.maximum)
        lower, upper = problem.position_lower, problem.position_upper
        if np.all((lower >= 0) | (upper <= 0)):
            signs = np.where(lower >= 0, 1.0, -1.0)
            gross = mf.Expr.dot(signs, problem.weights)
        else:
            _, short, _, _ = problem.position_indicator("GrossExposure")
            # sum(long + short) written as 2 * sum(short) + sum(w), equal since w = long - short.
            # With the exact target as sum(long) + sum(short) (or as the Modeling Cookbook's
            # single-binary form, eq. 9.9-9.10), MOSEK 11.2.9's mixed-integer optimizer returned
            # solutions it called integer-optimal that broke this row by up to 0.6: in a sweep
            # of 216 random problems, 197 were wrong. This form was right in all of them and in
            # 360 more, exact, minimum and band (#113). MOSEK 11.2.11 fixed a presolve bug (#129),
            # but not confirmed this one, so the robust form stays: it costs nothing.
            gross = mf.Expr.add(mf.Expr.mul(2.0, mf.Expr.sum(short)), mf.Expr.sum(problem.weights))
        bounded(problem, gross, limits)


@dataclass(frozen=True)
class MaxTurnover(Constraint):
    """Turnover ``sum(|w - initial_weights|)`` is at most ``limit``.

    Needs the current holdings: pass ``initial_weights=`` to :func:`mofinopt.optimize`.
    Turnover counts buys and sells, so moving 10% from one asset to another is 0.2.
    ``MaxTurnover(0)`` keeps the current portfolio.

    >>> from mofinopt import constraint
    >>> constraint.MaxTurnover(0.2)
    MaxTurnover(limit=0.2)
    >>> constraint.MaxTurnover(-0.1)
    Traceback (most recent call last):
        ...
    ValueError: MaxTurnover: limit must be non-negative
    """

    limit: float

    def __post_init__(self) -> None:
        """Require a non-negative limit."""
        if not self.limit >= 0:
            msg = "MaxTurnover: limit must be non-negative"
            raise ValueError(msg)

    def _apply(self, problem: Problem) -> None:
        """Add ``sum(u) <= limit`` with ``u >= |w - initial_weights|``."""
        problem.limit(mf.Expr.sum(problem.trade_size("MaxTurnover")), mf.Domain.lessThan(self.limit), "upper")
