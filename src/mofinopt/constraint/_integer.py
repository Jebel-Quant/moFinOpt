# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Constraints with integer variables: how many positions and trades, their smallest size, round lots."""

from __future__ import annotations

import numbers
from collections.abc import Hashable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import mosek.fusion as mf
import numpy as np

from mofinopt._bounds import check_non_negative, is_real
from mofinopt._constraint import Constraint
from mofinopt._problem import align, as_dict, is_mapping

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from mofinopt._problem import Problem, Vector


@dataclass(frozen=True)
class MaxPositions(Constraint):
    """Hold at most ``count`` positions: every other weight is exactly zero (cardinality).

    Cardinality is not convex, so this adds one binary variable per asset and side
    (MOSEK Portfolio Cookbook, section 6.4) and MOSEK solves a mixed-integer problem,
    which can take much longer than a continuous one. Its big-M values are the
    position bounds, so every weight needs a finite lower and upper bound: from
    ``LongOnly`` and ``PositionBounds``, or implied by a budget (with ``LongOnly`` and
    ``FullyInvested`` every weight is at most 1). ``optimize`` raises ``ValueError`` if
    a bound is still missing. Tight bounds also make the problem easier to solve.

    >>> from mofinopt import constraint
    >>> constraint.MaxPositions(10)
    MaxPositions(count=10)
    >>> constraint.MaxPositions(0)
    Traceback (most recent call last):
        ...
    ValueError: MaxPositions: count must be a whole number of at least 1, got 0
    """

    count: int
    _stage: ClassVar[int] = 2

    def __post_init__(self) -> None:
        """Require a positive whole number of positions."""
        if isinstance(self.count, bool) or not isinstance(self.count, numbers.Integral) or self.count < 1:
            msg = f"MaxPositions: count must be a whole number of at least 1, got {self.count!r}"
            raise ValueError(msg)

    def _apply(self, problem: Problem) -> None:
        """Add ``sum(long_on + short_on) <= count``."""
        _, _, long_on, short_on = problem.position_indicator("MaxPositions")
        problem.model.constraint(
            mf.Expr.add(mf.Expr.sum(long_on), mf.Expr.sum(short_on)), mf.Domain.lessThan(float(self.count))
        )


@dataclass(frozen=True, eq=False)
class MinPosition(Constraint):
    """Buy-in threshold: each weight is zero or at least ``size`` in size, long or short.

    Small positions cost more to run than they add, so each asset is either not held
    or held with ``|w_i| >= size`` (a semi-continuous variable, MOSEK Portfolio
    Cookbook, section 6.5). ``size`` is one number for every asset, or per asset: a
    mapping from asset to size (matched by label, every asset required) or an array in
    asset order, where a size of zero sets no threshold. Like :class:`MaxPositions` it
    adds binary variables and needs a finite lower and upper bound on every weight
    (``LongOnly`` and ``PositionBounds``, or implied by a budget); the two constraints
    share the same binaries.
    An asset whose upper bound is below its size can't be held long, and one whose
    lower bound is above minus its size can't be held short.

    >>> from mofinopt import constraint
    >>> constraint.MinPosition(0.02)
    MinPosition(size=0.02)
    >>> per_asset = constraint.MinPosition({"AAPL": 0.02, "XOM": 0.0})
    >>> constraint.MinPosition(0.0)
    Traceback (most recent call last):
        ...
    ValueError: MinPosition: size must be finite and positive, got 0.0
    """

    size: float | Vector
    _stage: ClassVar[int] = 2

    def __post_init__(self) -> None:
        """Require a finite, positive size, or finite, non-negative sizes per asset."""
        if not is_real(self.size):
            check_non_negative("MinPosition: size", self.size)
            return
        if not (0 < self.size < float("inf")):
            msg = f"MinPosition: size must be finite and positive, got {self.size!r}"
            raise ValueError(msg)

    def _apply(self, problem: Problem) -> None:
        """Add ``long >= size * long_on`` and ``short >= size * short_on``, elementwise for per-asset sizes."""
        long, short, long_on, short_on = problem.position_indicator("MinPosition")
        if is_real(self.size):
            size = float(self.size)
            long_min, short_min = mf.Expr.mul(size, long_on), mf.Expr.mul(size, short_on)
        else:
            sizes = problem.align(self.size, "MinPosition.size")
            long_min, short_min = mf.Expr.mulElm(sizes, long_on), mf.Expr.mulElm(sizes, short_on)
        problem.model.constraint(mf.Expr.sub(long, long_min), mf.Domain.greaterThan(0.0))
        problem.model.constraint(mf.Expr.sub(short, short_min), mf.Domain.greaterThan(0.0))


@dataclass(frozen=True)
class MaxTrades(Constraint):
    """Trade at most ``count`` assets: every other weight stays at its current holding.

    The trade-based counterpart of :class:`MaxPositions` (MOSEK Portfolio Cookbook,
    section 6.4): it counts the assets with ``w_i != initial_weights_i``, so it needs
    ``initial_weights=`` in ``optimize``. ``MaxTrades(0)`` keeps the current portfolio.
    It adds one binary variable per asset and side, with the largest trades the
    position bounds allow as big-M values, so every weight needs a finite lower and
    upper bound (``LongOnly`` and ``PositionBounds``); ``optimize`` raises
    ``ValueError`` if a bound or the holdings are missing.

    >>> from mofinopt import constraint
    >>> constraint.MaxTrades(5)
    MaxTrades(count=5)
    >>> constraint.MaxTrades(-1)
    Traceback (most recent call last):
        ...
    ValueError: MaxTrades: count must be a whole number of at least 0, got -1
    """

    count: int
    _stage: ClassVar[int] = 2

    def __post_init__(self) -> None:
        """Require a non-negative whole number of trades."""
        if isinstance(self.count, bool) or not isinstance(self.count, numbers.Integral) or self.count < 0:
            msg = f"MaxTrades: count must be a whole number of at least 0, got {self.count!r}"
            raise ValueError(msg)

    def _apply(self, problem: Problem) -> None:
        """Add ``sum(buy_on + sell_on) <= count``."""
        _, _, buy_on, sell_on = problem.trade_indicator("MaxTrades")
        problem.model.constraint(
            mf.Expr.add(mf.Expr.sum(buy_on), mf.Expr.sum(sell_on)), mf.Domain.lessThan(float(self.count))
        )


@dataclass(frozen=True)
class MinTrade(Constraint):
    """Minimum ticket size: each trade is zero or at least ``size``, bought or sold.

    The trade-based counterpart of :class:`MinPosition` (MOSEK Portfolio Cookbook,
    section 6.5): ``|w_i - initial_weights_i|`` is 0 or at least ``size``, so tiny
    trades that cost more to execute than they add are ruled out. It needs
    ``initial_weights=`` and finite bounds on every weight like :class:`MaxTrades`,
    and shares its binaries. An asset whose bounds leave less than ``size`` of room
    above (below) its holding can't be bought (sold).

    >>> from mofinopt import constraint
    >>> constraint.MinTrade(0.005)
    MinTrade(size=0.005)
    >>> constraint.MinTrade(0.0)
    Traceback (most recent call last):
        ...
    ValueError: MinTrade: size must be finite and positive, got 0.0
    """

    size: float
    _stage: ClassVar[int] = 2

    def __post_init__(self) -> None:
        """Require a finite, positive size."""
        if not (0 < self.size < float("inf")):
            msg = f"MinTrade: size must be finite and positive, got {self.size!r}"
            raise ValueError(msg)

    def _apply(self, problem: Problem) -> None:
        """Add ``buys >= size * buy_on`` and ``sells >= size * sell_on``."""
        buys, sells, buy_on, sell_on = problem.trade_indicator("MinTrade")
        size = float(self.size)
        problem.model.constraint(mf.Expr.sub(buys, mf.Expr.mul(size, buy_on)), mf.Domain.greaterThan(0.0))
        problem.model.constraint(mf.Expr.sub(sells, mf.Expr.mul(size, sell_on)), mf.Domain.greaterThan(0.0))


def _check_positive(name: str, values: float | Vector) -> None:
    """Require a number, mapping or array of finite, strictly positive values."""
    raw = list(as_dict(values).values()) if is_mapping(values) else values
    array = np.asarray(raw, dtype=np.float64)
    if array.size == 0 or not np.all(np.isfinite(array)) or np.any(array <= 0):
        msg = f"{name} must be finite and positive"
        raise ValueError(msg)


@dataclass(frozen=True, eq=False)
class RoundLots(Constraint):
    """Trades (or holdings) in whole lots: ``w_i - initial_weights_i = k_i * lot_i * price_i / value``.

    Real orders come in whole shares or lots. With the portfolio worth ``value``, one
    lot of asset ``i`` (``lot_sizes`` shares at ``prices``) is a weight of
    ``lot_i * price_i / value``, and ``k_i`` must be a whole number (MOSEK Modeling
    Cookbook, section 9.1.10). ``on="trades"`` (the default) rounds the trade
    ``w - initial_weights``, so it needs ``initial_weights=`` in ``optimize``;
    ``on="holdings"`` rounds the weights themselves. In a multi-period plan each
    period's trade (or holding) is rounded. ``prices`` is per asset (a mapping matched
    by label, or an array in asset order); ``lot_sizes`` is a number for every asset
    or per asset. Turn a result into lot counts with :meth:`lots`.

    Rounded weights rarely add up to an exact budget: with ``FullyInvested`` (or any
    ``Budget``) the problem is then infeasible unless ``Cash`` absorbs the remainder,
    and the error says so. MOSEK rounds within its integrality tolerance, so a
    solved count can be off a whole number by about ``1e-5`` lots.

    With 10,000 to invest, 60% in ``a`` at a price of 100 is 60 shares, or 6 lots of 10:

    >>> from mofinopt import constraint
    >>> rounding = constraint.RoundLots({"a": 100.0, "b": 50.0}, value=10_000, lot_sizes=10, on="holdings")
    >>> rounding.lots({"a": 0.6, "b": 0.35})
    {'a': 6, 'b': 7}
    >>> constraint.RoundLots({"a": 100.0, "b": 50.0}, value=0)
    Traceback (most recent call last):
        ...
    ValueError: RoundLots: value must be a finite, positive number, got 0
    """

    prices: Vector
    value: float
    lot_sizes: float | Vector = 1
    on: str = "trades"
    _stage: ClassVar[int] = 2

    def __post_init__(self) -> None:
        """Require positive prices, value and lot sizes, and ``on`` in ``{"trades", "holdings"}``."""
        if is_real(self.prices):
            msg = "RoundLots: prices must be per asset (a mapping or an array), not a single number"
            raise ValueError(msg)
        _check_positive("RoundLots: prices", self.prices)
        if not (is_real(self.value) and 0 < self.value < float("inf")):
            msg = f"RoundLots: value must be a finite, positive number, got {self.value!r}"
            raise ValueError(msg)
        _check_positive("RoundLots: lot_sizes", self.lot_sizes)
        if self.on not in ("trades", "holdings"):
            msg = f"RoundLots: on must be 'trades' or 'holdings', got {self.on!r}"
            raise ValueError(msg)

    def _step(self, assets: tuple[Hashable, ...]) -> NDArray[np.float64]:
        """The weight of one lot of each asset, in the order of ``assets``."""
        prices = align(self.prices, assets, "RoundLots.prices")
        lots = (
            np.full(len(assets), float(self.lot_sizes))
            if is_real(self.lot_sizes)
            else align(self.lot_sizes, assets, "RoundLots.lot_sizes")
        )
        return lots * prices / float(self.value)

    def _apply(self, problem: Problem) -> None:
        """Add integer lot counts ``k`` with ``trade = lot_weight * k`` (or ``w = lot_weight * k``)."""
        problem.round_lots(self._step(problem.assets), self.on, "RoundLots")
        if problem.budget_kind == "budget" and problem.cash is None:
            problem.hint(
                "RoundLots rounds the weights, which then rarely meet an exact budget; "
                "add constraint.Cash() to hold the remainder"
            )

    def lots(self, weights: Mapping[Hashable, float], initial_weights: Vector | None = None) -> dict[Hashable, int]:
        """The whole number of lots per asset in ``weights`` (a result's ``weights``), rounded.

        With ``on="trades"`` it counts the lots traded from ``initial_weights``
        (required then): positive to buy, negative to sell.

        >>> from mofinopt import constraint
        >>> rounding = constraint.RoundLots({"a": 100.0, "b": 50.0}, value=10_000, lot_sizes=10)
        >>> rounding.lots({"a": 0.6, "b": 0.35}, initial_weights={"a": 0.4, "b": 0.45})
        {'a': 2, 'b': -2}
        """
        assets = tuple(weights)
        amount = np.array([weights[asset] for asset in assets], dtype=np.float64)
        if self.on == "trades":
            if initial_weights is None:
                msg = "RoundLots.lots: on='trades' counts lots traded, so it needs initial_weights"
                raise ValueError(msg)
            amount = amount - align(initial_weights, assets, "initial_weights")
        counts = np.rint(amount / self._step(assets))
        return {asset: int(count) for asset, count in zip(assets, counts, strict=True)}
