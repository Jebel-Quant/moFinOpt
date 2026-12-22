# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Mixed-integer building blocks of :class:`Problem`: position and trade indicators, round lots."""

from __future__ import annotations

import mosek.fusion as mf
import numpy as np
from numpy.typing import NDArray

from mofinopt._problem._core import ProblemCore


class IntegerMixin(ProblemCore):
    """Position and trade indicators and round lots, mixed into :class:`Problem`."""

    def position_indicator(self, who: str) -> tuple[mf.Variable, mf.Variable, mf.Variable, mf.Variable]:
        """Binary indicators of a long and a short position, with the parts they switch on.

        Returns ``(long, short, long_on, short_on)``: ``w = long - short`` with
        ``0 <= long <= max(upper, 0) * long_on``, ``0 <= short <= max(-lower, 0) *
        short_on`` and ``long_on + short_on <= 1``, all elementwise, where
        ``lower``/``upper`` are the bounds declared by ``LongOnly`` and
        ``PositionBounds``. An asset holds a position only if one of its indicators is
        1 (MOSEK Portfolio Cookbook, sections 6.4 and 13.2). ``who`` names the caller in
        the error.

        Raises:
            ValueError: If some asset has no finite lower or upper bound.

        """

        def build() -> tuple[mf.Variable, mf.Variable, mf.Variable, mf.Variable]:
            """Create the binaries and their big-M links to the weights."""
            unbounded = [
                asset
                for asset, low, high in zip(self.assets, self.position_lower, self.position_upper, strict=True)
                if not (np.isfinite(low) and np.isfinite(high))
            ]
            if unbounded:
                msg = (
                    f"{who} needs a finite lower and upper bound on every weight (its big-M values); "
                    f"add LongOnly and/or PositionBounds (a budget implies the rest). Unbounded: {unbounded}"
                )
                raise ValueError(msg)
            n = len(self.assets)
            long_on = self.model.variable(self.name("long_on"), n, mf.Domain.binary())
            short_on = self.model.variable(self.name("short_on"), n, mf.Domain.binary())
            long = self.model.variable(self.name("long_part"), n, mf.Domain.greaterThan(0.0))
            short = self.model.variable(self.name("short_part"), n, mf.Domain.greaterThan(0.0))
            self.model.constraint(mf.Expr.sub(self.weights, mf.Expr.sub(long, short)), mf.Domain.equalsTo(0.0))
            long_cap = np.maximum(self.position_upper, 0.0)
            short_cap = np.maximum(-self.position_lower, 0.0)
            self.model.constraint(mf.Expr.sub(long, mf.Expr.mulElm(long_cap, long_on)), mf.Domain.lessThan(0.0))
            self.model.constraint(mf.Expr.sub(short, mf.Expr.mulElm(short_cap, short_on)), mf.Domain.lessThan(0.0))
            self.model.constraint(mf.Expr.add(long_on, short_on), mf.Domain.lessThan(1.0))
            return long, short, long_on, short_on

        return self.cached("position_indicator", build)

    def trade_indicator(self, who: str) -> tuple[mf.Variable, mf.Variable, mf.Variable, mf.Variable]:
        """Binary indicators of a buy and a sell, with the trade parts they switch on.

        Returns ``(buys, sells, buy_on, sell_on)``, where ``buys`` and ``sells`` are the
        parts from :meth:`trade_parts` (``buys - sells = w - initial_weights``) and
        ``0 <= buys <= max(upper - w0, 0) * buy_on``, ``0 <= sells <= max(w0 - lower, 0) *
        sell_on``, ``buy_on + sell_on <= 1``, all elementwise. ``lower``/``upper`` are the
        bounds declared by ``LongOnly`` and ``PositionBounds`` and ``w0`` the current
        holdings, so the big-M values are the largest trades the bounds allow. An asset
        is traded only if one of its indicators is 1 (MOSEK Portfolio Cookbook, sections
        6.2, 6.4 and 6.5). Built once and shared by every trade-based integer model, and
        tying it to :meth:`trade_parts` keeps variable trading costs on the same split.
        The big-M values are the largest trades the declared bounds allow: from the
        current holdings, or in a later period of a plan from anywhere within the
        previous period's bounds.
        ``who`` names the caller in the errors.

        Raises:
            ValueError: If ``optimize`` was not given ``initial_weights``, or some asset
                has no finite lower or upper bound.

        """

        def build() -> tuple[mf.Variable, mf.Variable, mf.Variable, mf.Variable]:
            """Create the binaries and their big-M links to the trade parts."""
            if self.previous is None:
                start_low = start_high = self.require_initial(who)
            else:
                # In a plan the trade starts from the previous period's weights, which lie
                # within that period's declared bounds.
                start_low, start_high = self.previous.position_lower, self.previous.position_upper
            bounds = (self.position_lower, self.position_upper, start_low, start_high)
            unbounded = [
                asset for asset, *limits in zip(self.assets, *bounds, strict=True) if not np.all(np.isfinite(limits))
            ]
            if unbounded:
                msg = (
                    f"{who} needs a finite lower and upper bound on every weight (its big-M values); "
                    f"add LongOnly and/or PositionBounds (a budget implies the rest). Unbounded: {unbounded}"
                )
                raise ValueError(msg)
            n = len(self.assets)
            buys, sells = self.trade_parts(who)
            buy_on = self.model.variable(self.name("buy_on"), n, mf.Domain.binary())
            sell_on = self.model.variable(self.name("sell_on"), n, mf.Domain.binary())
            buy_cap = np.maximum(self.position_upper - start_low, 0.0)
            sell_cap = np.maximum(start_high - self.position_lower, 0.0)
            self.model.constraint(mf.Expr.sub(buys, mf.Expr.mulElm(buy_cap, buy_on)), mf.Domain.lessThan(0.0))
            self.model.constraint(mf.Expr.sub(sells, mf.Expr.mulElm(sell_cap, sell_on)), mf.Domain.lessThan(0.0))
            self.model.constraint(mf.Expr.add(buy_on, sell_on), mf.Domain.lessThan(1.0))
            return buys, sells, buy_on, sell_on

        return self.cached("trade_indicator", build)

    def traded(self, who: str) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
        """Which assets the solved :meth:`trade_indicator` buys and sells (call after solving).

        The binaries are rounded, so an indicator within MOSEK's integrality tolerance
        of 0 or 1 reads as that value.
        """
        _, _, buy_on, sell_on = self.trade_indicator(who)
        return np.asarray(buy_on.level()) > 0.5, np.asarray(sell_on.level()) > 0.5

    def round_lots(self, step: NDArray[np.float64], on: str, who: str) -> mf.Variable:
        """Integer lot counts ``k`` with ``w = step * k`` (holdings) or ``w - w0 = step * k`` (trades).

        ``step`` is the weight of one lot per asset (lot size times price over the
        portfolio value). With ``on="trades"`` the trade is :meth:`trades`, so in a later
        period of a plan it is the change from the period before. Where the declared
        bounds are finite they bound ``k`` too, which helps the solver; the counts are
        otherwise unbounded. Modelling: MOSEK Modeling Cookbook, section 9.1.10. ``who``
        names the caller in the errors.

        Raises:
            ValueError: With ``on="trades"`` if ``optimize`` was not given ``initial_weights``.

        """
        if on == "holdings":
            amount: mf.Expression = self.weights
            low, high = self.position_lower, self.position_upper
        else:
            amount = self.trades(who)
            if self.previous is None:
                start_low = start_high = self.require_initial(who)
            else:
                start_low, start_high = self.previous.position_lower, self.previous.position_upper
            low, high = self.position_lower - start_high, self.position_upper - start_low
        # A small slack keeps a bound that is itself a whole number of lots from rounding away.
        slack = 1e-9
        counts = self.model.variable(len(self.assets), mf.Domain.integral(mf.Domain.unbounded()))
        self.model.constraint(mf.Expr.sub(amount, mf.Expr.mulElm(step, counts)), mf.Domain.equalsTo(0.0))
        # MOSEK takes no infinite bounds, so bound only the counts whose limit is finite.
        for limit, rounded, domain in (
            (low, np.ceil(low / step - slack), mf.Domain.greaterThan),
            (high, np.floor(high / step + slack), mf.Domain.lessThan),
        ):
            finite = np.flatnonzero(np.isfinite(limit))
            if finite.size:
                self.model.constraint(counts.pick(finite.astype(np.int32)), domain(rounded[finite]))
        return counts
