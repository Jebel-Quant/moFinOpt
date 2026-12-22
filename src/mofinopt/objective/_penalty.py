# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Penalty terms: L1 / L2 penalties, trading costs, fixed costs and market impact."""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeGuard, cast

import mosek.fusion as mf
import numpy as np

from mofinopt._bounds import check_non_negative
from mofinopt.objective._base import Penalty

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from mofinopt._problem import Problem, Vector


def _check_strength(name: str, strength: float) -> None:
    """Require a finite, non-negative penalty strength."""
    if not 0 <= strength < float("inf"):
        msg = f"{name}: strength must be finite and non-negative"
        raise ValueError(msg)


@dataclass(frozen=True, eq=False)
class L1Penalty(Penalty):
    """Cost ``strength * sum(|w_i - target_i|)``; ``target`` defaults to zero.

    Without a target it penalises gross leverage and pushes small positions to zero.
    With the current holdings as the target it is a linear transaction cost:
    ``strength`` is the cost per unit traded, on buys and sells alike. ``target`` is a
    mapping from asset to weight (matched by label, every asset required) or an array
    in asset order.

    >>> from mofinopt import objective
    >>> objective.L1Penalty(0.01)
    L1Penalty(strength=0.01, target=None)
    >>> objective.L1Penalty(-0.01)
    Traceback (most recent call last):
        ...
    ValueError: L1Penalty: strength must be finite and non-negative
    """

    strength: float
    target: Vector | None = None

    def __post_init__(self) -> None:
        """Require a finite, non-negative strength."""
        _check_strength("L1Penalty", self.strength)

    def _cost(self, problem: Problem) -> mf.Expression:
        """Return ``strength * sum(u)`` with ``u >= |w - target|``."""
        if self.target is None:
            size = problem.gross()
        else:
            size = problem.absolute(problem.offset(self.target, "L1Penalty.target"))
        return mf.Expr.mul(float(self.strength), mf.Expr.sum(size))


@dataclass(frozen=True, eq=False)
class L2Penalty(Penalty):
    """Cost ``strength * sum((w_i - target_i)^2)``; ``target`` defaults to zero.

    Without a target it spreads the portfolio out, much like shrinking the
    covariance towards the identity (ridge regularisation). With a target it pulls the
    portfolio towards it. ``target`` is a mapping from asset to weight (matched by
    label, every asset required) or an array in asset order.

    >>> from mofinopt import objective
    >>> objective.L2Penalty(0.5, target={"a": 0.6, "b": 0.4})
    L2Penalty(strength=0.5, target={'a': 0.6, 'b': 0.4})
    >>> objective.L2Penalty(-0.5)
    Traceback (most recent call last):
        ...
    ValueError: L2Penalty: strength must be finite and non-negative
    """

    strength: float
    target: Vector | None = None

    def __post_init__(self) -> None:
        """Require a finite, non-negative strength."""
        _check_strength("L2Penalty", self.strength)

    def _cost(self, problem: Problem) -> mf.Expression:
        """Return ``strength * s`` with ``s >= ||w - target||^2``."""
        s = problem.squared_norm(problem.offset(self.target, "L2Penalty.target"))
        return mf.Expr.mul(float(self.strength), s)


Tiers = tuple[tuple[float, float], ...]


def _is_tiers(values: object) -> bool:
    """Whether a ``TradingCost`` side is given as tiers: a list or tuple of ``(breakpoint, rate)`` pairs."""
    return (
        isinstance(values, list | tuple)
        and len(values) > 0
        and all(isinstance(tier, list | tuple) and len(tier) == 2 for tier in values)
    )


def _is_rates(values: float | Vector | Tiers) -> TypeGuard[float | Vector]:
    """Whether a ``TradingCost`` side is plain rates (a number or a vector), not tiers.

    A guard rather than a ``cast``: numpy's stubs disagree across versions on whether
    ``Tiers`` is already an ``ArrayLike``, so a cast is redundant on some of them.
    """
    return not _is_tiers(values)


def _check_tiers(name: str, values: object) -> Tiers:
    """Validate tiers and return them as a tuple of float pairs.

    Breakpoints must be positive and strictly increasing, the last one ``math.inf``;
    rates finite, non-negative and non-decreasing, so the cost is convex.
    """
    tiers = tuple((float(edge), float(rate)) for edge, rate in cast("Iterable[tuple[float, float]]", values))
    _check_breakpoints(name, [edge for edge, _ in tiers])
    _check_rates(name, [rate for _, rate in tiers])
    return tiers


def _check_breakpoints(name: str, breakpoints: list[float]) -> None:
    """Breakpoints must be positive, strictly increasing and end at ``math.inf``."""
    if breakpoints[-1] != math.inf or not all(0 < b < math.inf for b in breakpoints[:-1]):
        msg = f"{name}: breakpoints must be positive and finite, and the last one math.inf"
        raise ValueError(msg)
    if any(later <= earlier for earlier, later in itertools.pairwise(breakpoints)):
        msg = f"{name}: breakpoints must be strictly increasing"
        raise ValueError(msg)


def _check_rates(name: str, rates: list[float]) -> None:
    """Rates must be finite, non-negative and non-decreasing, so the cost is convex."""
    if not all(0 <= rate < math.inf for rate in rates):
        msg = f"{name}: rates must be finite and non-negative"
        raise ValueError(msg)
    if any(later < earlier for earlier, later in itertools.pairwise(rates)):
        msg = (
            f"{name}: rates must not decrease from one tier to the next (a convex cost); "
            "volume discounts are not supported"
        )
        raise ValueError(msg)


def _pieces(tiers: Tiers) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Slopes and intercepts of the affine pieces whose maximum is the tiered cost.

    The cost of a trade ``x >= 0`` is ``max_k (rate_k x - c_k)``, with ``c_1 = 0`` and
    ``c_k = c_(k-1) + (rate_k - rate_(k-1)) breakpoint_(k-1)`` (continuity at each breakpoint).
    """
    rates = np.array([rate for _, rate in tiers])
    breakpoints = np.array([edge for edge, _ in tiers[:-1]])
    intercepts = np.concatenate([[0.0], np.cumsum(np.diff(rates) * breakpoints)])
    return rates, intercepts


@dataclass(frozen=True, eq=False)
class TradingCost(Penalty):
    """Transaction cost on the trade ``w - initial_weights``: linear, or tiered by trade size.

    ``buy`` and ``sell`` are costs per unit of weight traded (``0.001`` is 10 basis
    points): one number for every asset, or per asset (a mapping matched by label,
    every asset required, or an array in asset order). ``sell`` defaults to ``buy``.
    Needs the current holdings: pass ``initial_weights=`` to :func:`mofinopt.optimize`.

    Either side can instead be tiered, as a list of ``(breakpoint, rate)`` pairs:
    ``rate`` applies to the part of an asset's trade up to ``breakpoint`` (in weight
    units) beyond the previous breakpoint, and the last breakpoint is ``math.inf``.
    ``TradingCost(buy=[(0.02, 0.001), (math.inf, 0.003)])`` charges 10 basis points on
    the first 2% of the portfolio traded in an asset and 30 above. The tiers apply to
    every asset alike. Rates must not decrease from one tier to the next: a convex
    cost, the maximum of its affine pieces (MOSEK Modeling Cookbook, section 2.2.1),
    so the problem stays linear. A single tier ``[(math.inf, r)]`` is the plain rate ``r``.

    As a penalty the cost is charged in the objective, in the same units as returns
    (MOSEK Portfolio Cookbook, section 6.1). To pay it out of the portfolio instead,
    pass it to ``constraint.SelfFinancing``.

    >>> import math
    >>> from mofinopt import objective
    >>> objective.TradingCost([(0.02, 0.001), (math.inf, 0.003)])
    TradingCost(buy=((0.02, 0.001), (inf, 0.003)), sell=None)
    >>> objective.TradingCost(-0.001)
    Traceback (most recent call last):
        ...
    ValueError: TradingCost: buy must be finite and non-negative
    """

    buy: float | Vector | Tiers
    sell: float | Vector | Tiers | None = None

    def __post_init__(self) -> None:
        """Require finite, non-negative rates, and well-formed convex tiers."""
        for side in ("buy", "sell"):
            values = getattr(self, side)
            if _is_tiers(values):
                object.__setattr__(self, side, _check_tiers(f"TradingCost: {side}", values))
            else:
                check_non_negative(f"TradingCost: {side}", values)

    def _side(self, side: str) -> float | Vector | Tiers:
        """The rates or tiers of one side; ``sell`` falls back to ``buy``."""
        values = getattr(self, side)
        return self.buy if values is None else values

    def _side_cost(self, problem: Problem, side: str, part: mf.Variable) -> mf.Expression:
        """The cost of one side's trades ``part >= 0``."""
        values = self._side(side)
        if _is_tiers(values) and len(cast("Tiers", values)) > 1:
            rates, intercepts = _pieces(cast("Tiers", values))
            return mf.Expr.sum(problem.max_affine(part, rates, intercepts))
        rate = values if _is_rates(values) else cast("Tiers", values)[0][1]
        return mf.Expr.dot(problem.per_asset(rate, f"TradingCost.{side}"), part)

    def _side_actual(self, problem: Problem, side: str, traded: NDArray[np.float64]) -> float:
        """The exact cost of one side's trades ``traded >= 0``."""
        values = self._side(side)
        if _is_rates(values):
            return float(problem.per_asset(values, f"TradingCost.{side}") @ traded)
        rates, intercepts = _pieces(cast("Tiers", values))
        return float(np.sum(np.max(np.outer(traded, rates) - intercepts, axis=1)))

    def _cost(self, problem: Problem) -> mf.Expression:
        """Return the cost of ``buys`` plus that of ``sells``, with ``buys - sells = w - initial_weights``."""
        buys, sells = problem.trade_parts("TradingCost")
        return mf.Expr.add(self._side_cost(problem, "buy", buys), self._side_cost(problem, "sell", sells))

    def _actual(self, problem: Problem, w: NDArray[np.float64]) -> float:
        """The exact cost of moving from the current holdings to the solved weights ``w``."""
        trade = w - problem.require_initial("TradingCost")
        return self._side_actual(problem, "buy", np.maximum(trade, 0.0)) + self._side_actual(
            problem, "sell", np.maximum(-trade, 0.0)
        )


@dataclass(frozen=True, eq=False)
class FixedTradingCost(Penalty):
    """Fixed transaction cost: ``buy_i`` whenever asset ``i`` is bought, ``sell_i`` whenever it is sold.

    The cost does not depend on the size of the trade, only on whether there is one
    (MOSEK Portfolio Cookbook, section 6.2), so it discourages many small trades.
    ``buy`` and ``sell`` are in the same units as returns (``0.0005`` is 5 basis points
    of the portfolio per trade): one number for every asset, or per asset (a mapping
    matched by label, every asset required, or an array in asset order). ``sell``
    defaults to ``buy``. Combine it with ``TradingCost`` for a fixed plus a variable
    cost: ``goal - objective.FixedTradingCost(0.0005) - objective.TradingCost(0.001)``.

    It adds one binary variable per asset and side (a mixed-integer problem), shared
    with ``constraint.MaxTrades`` and ``constraint.MinTrade``, whose big-M values are
    the largest trades the position bounds allow. So it needs ``initial_weights=`` in
    :func:`mofinopt.optimize` and a finite lower and upper bound on every weight
    (``constraint.LongOnly`` and ``constraint.PositionBounds``, or implied by a
    budget); ``optimize`` raises
    ``ValueError`` if either is missing. As a penalty it is charged in the objective;
    to pay it out of the portfolio instead, pass it to ``constraint.SelfFinancing``.

    >>> from mofinopt import objective
    >>> objective.FixedTradingCost(0.0005)
    FixedTradingCost(buy=0.0005, sell=None)
    >>> objective.FixedTradingCost(-0.0005)
    Traceback (most recent call last):
        ...
    ValueError: FixedTradingCost: buy must be finite and non-negative
    """

    buy: float | Vector
    sell: float | Vector | None = None

    def __post_init__(self) -> None:
        """Require finite, non-negative costs."""
        check_non_negative("FixedTradingCost: buy", self.buy)
        check_non_negative("FixedTradingCost: sell", self.sell)

    def _rates(self, problem: Problem) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """The per-asset buy and sell costs, in asset order."""
        buy = problem.per_asset(self.buy, "FixedTradingCost.buy")
        sell = buy if self.sell is None else problem.per_asset(self.sell, "FixedTradingCost.sell")
        return buy, sell

    def _cost(self, problem: Problem) -> mf.Expression:
        """Return ``buy' buy_on + sell' sell_on`` over the shared trade indicators."""
        _, _, buy_on, sell_on = problem.trade_indicator("FixedTradingCost")
        buy, sell = self._rates(problem)
        return mf.Expr.add(mf.Expr.dot(buy, buy_on), mf.Expr.dot(sell, sell_on))

    def _actual(self, problem: Problem, w: NDArray[np.float64]) -> float:
        """The fixed costs of the trades actually made from the current holdings to ``w``.

        An asset is charged when the solver switched its indicator on and it really
        moved: an indicator left on without a trade (the solver may overpay where cash
        earns nothing) is not charged, and a trade below the indicator's rounding is
        solver noise.
        """
        trade = w - problem.require_initial("FixedTradingCost")
        bought, sold = problem.traded("FixedTradingCost")
        buy, sell = self._rates(problem)
        moved = np.abs(trade) > _TRADE_TOLERANCE
        return float(buy @ (bought & moved) + sell @ (sold & moved))


#: Smallest change in a weight that counts as a trade when the fixed cost is charged.
_TRADE_TOLERANCE = 1e-9


@dataclass(frozen=True, eq=False)
class MarketImpact(Penalty):
    """Market impact cost ``sum(coefficient_i * |w_i - initial_i|^exponent)``.

    Large trades move the price against you, so their cost grows faster than the
    trade: with the default ``exponent=1.5`` (the square-root impact law), doubling a
    trade costs 2.8 times as much. ``coefficient`` is one number for every asset or
    per asset (a mapping matched by label, every asset required, or an array in asset
    order); the cookbook sets it to ``c * sigma_i / (daily volume_i / portfolio
    value)^(exponent - 1)``. Needs the current holdings: pass ``initial_weights=`` to
    :func:`mofinopt.optimize`.

    Each asset's cost is a power cone (MOSEK Portfolio Cookbook, section 6.3). As a
    penalty it is charged in the objective; to pay it out of the portfolio instead,
    pass it to ``constraint.SelfFinancing``.

    >>> from mofinopt import objective
    >>> objective.MarketImpact(0.1)
    MarketImpact(coefficient=0.1, exponent=1.5)
    >>> objective.MarketImpact(0.1, exponent=1)
    Traceback (most recent call last):
        ...
    ValueError: MarketImpact: exponent must be finite and above 1 (use TradingCost for a linear cost)
    """

    coefficient: float | Vector
    exponent: float = 1.5

    def __post_init__(self) -> None:
        """Require finite, non-negative coefficients and an exponent above one."""
        check_non_negative("MarketImpact: coefficient", self.coefficient)
        if not 1 < self.exponent < float("inf"):
            msg = "MarketImpact: exponent must be finite and above 1 (use TradingCost for a linear cost)"
            raise ValueError(msg)

    def _cost(self, problem: Problem) -> mf.Expression:
        """Return ``coefficient' s`` with ``s >= |w - initial_weights|^exponent``."""
        coefficient = problem.per_asset(self.coefficient, "MarketImpact.coefficient")
        s = problem.power_of_abs(problem.trades("MarketImpact"), float(self.exponent))
        return mf.Expr.dot(coefficient, s)

    def _actual(self, problem: Problem, w: NDArray[np.float64]) -> float:
        """The exact cost of moving from the current holdings to the solved weights ``w``."""
        trade = w - problem.require_initial("MarketImpact")
        coefficient = problem.per_asset(self.coefficient, "MarketImpact.coefficient")
        return float(coefficient @ np.abs(trade) ** float(self.exponent))
