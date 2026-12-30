# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""What the portfolio adds up to: budgets, cash and the costs paid out of it."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar, cast

import mosek.fusion as mf
import numpy as np

from mofinopt._constraint import Constraint
from mofinopt.objective import FixedTradingCost, MarketImpact, TradingCost

if TYPE_CHECKING:
    from mofinopt._problem import Problem


@dataclass(frozen=True)
class Budget(Constraint):
    """Weights sum to ``total`` (1 for fully invested, 0 for cash-neutral).

    With a cash position (``constraint.Cash``), the weights plus cash sum to ``total``.

    >>> from mofinopt import constraint
    >>> constraint.Budget(0.8)
    Budget(total=0.8)
    >>> constraint.Budget(float("nan"))
    Traceback (most recent call last):
        ...
    ValueError: Budget: total must not be NaN
    """

    total: float

    def __post_init__(self) -> None:
        """Reject a NaN total."""
        if math.isnan(self.total):
            msg = "Budget: total must not be NaN"
            raise ValueError(msg)

    _homogeneous: ClassVar[bool] = True

    def _apply(self, problem: Problem) -> None:
        """Add ``sum(w) (+ cash) = total``."""
        problem.claim_budget("budget")
        if problem.budget_total is not None and problem.budget_total != float(self.total):
            msg = (
                f"{self!r} contradicts an earlier budget of {problem.budget_total:g}: "
                "the weights can't sum to both; give one budget"
            )
            raise ValueError(msg)
        problem.budget_total = float(self.total)
        ones = np.ones((1, len(problem.assets)))
        problem.constrain(problem.total_weight(), "==", float(self.total), gradient=lambda _: ones)


@dataclass(frozen=True)
class FullyInvested(Budget):
    """Weights sum to one (with ``constraint.Cash``, weights plus cash do).

    >>> from mofinopt import constraint
    >>> constraint.FullyInvested()
    FullyInvested()
    >>> constraint.FullyInvested().total
    1.0
    """

    total: float = field(default=1.0, init=False, repr=False)
    _homogeneous: ClassVar[bool] = True


@dataclass(frozen=True)
class CashNeutral(Budget):
    """Weights sum to zero: longs are financed by shorts.

    >>> from mofinopt import constraint
    >>> constraint.CashNeutral()
    CashNeutral()
    >>> constraint.CashNeutral().total
    0.0
    """

    total: float = field(default=0.0, init=False, repr=False)
    _homogeneous: ClassVar[bool] = True


@dataclass(frozen=True)
class Cash(Constraint):
    """Let the portfolio hold cash, between ``lower`` and ``upper``, earning ``rate``.

    Cash is a risk-free position next to the risky weights (MOSEK Portfolio Cookbook,
    section 2.2.1). Budget constraints count it, so with ``FullyInvested`` the risky
    weights plus cash sum to one; return objectives earn ``rate * cash``; it adds no
    risk. ``PortfolioResult.cash`` reports it, while ``weights`` stay the risky
    positions only.

    The default ``lower=0`` forbids borrowing. ``lower=None`` (or a negative bound)
    allows borrowing at the same ``rate``, which turns ``FullyInvested`` into a
    leveraged long position when the risky assets beat the rate.

    Put it anywhere in the constraint list; it is applied first. Expect the
    two-fund result: with a mean-variance objective and no other limits, the risky
    part has the same mix for every risk aversion, only scaled up or down against
    cash.

    >>> from mofinopt import constraint
    >>> constraint.Cash(rate=0.02)
    Cash(rate=0.02, lower=0.0, upper=None)
    >>> constraint.Cash(rate=0.02, lower=None, upper=0.5)
    Cash(rate=0.02, lower=None, upper=0.5)
    >>> constraint.Cash(lower=0.2, upper=0.1)
    Traceback (most recent call last):
        ...
    ValueError: Cash: lower bound 0.2 exceeds upper bound 0.1
    """

    rate: float = 0.0
    lower: float | None = 0.0
    upper: float | None = None
    _stage: ClassVar[int] = 0

    def __post_init__(self) -> None:
        """Require a finite rate and ordered, non-NaN bounds."""
        if not math.isfinite(self.rate):
            msg = "Cash: rate must be finite"
            raise ValueError(msg)
        for side in (self.lower, self.upper):
            if side is not None and math.isnan(side):
                msg = "Cash: bounds must not be NaN"
                raise ValueError(msg)
        if self.lower is not None and self.upper is not None and self.lower > self.upper:
            msg = f"Cash: lower bound {self.lower} exceeds upper bound {self.upper}"
            raise ValueError(msg)

    def _apply(self, problem: Problem) -> None:
        """Create the cash position on ``problem``."""
        problem.add_cash(float(self.rate), self.lower, self.upper)


#: The costs ``SelfFinancing`` can pay out of the portfolio.
_Cost = TradingCost | FixedTradingCost | MarketImpact

_COSTS = (TradingCost, FixedTradingCost, MarketImpact)


@dataclass(frozen=True, eq=False)
class SelfFinancing(Constraint):
    """Pay transaction costs out of the portfolio: ``sum(w) + cash + costs = total``.

    Use it instead of ``FullyInvested`` (or ``Budget``/``CashNeutral``) when trading
    costs should cost real money rather than only lower the objective: whatever is
    spent on ``costs`` is no longer invested (MOSEK Portfolio Cookbook, sections 6.1
    and 6.6). ``costs`` is one ``objective.TradingCost``, ``objective.FixedTradingCost``
    or ``objective.MarketImpact``, or a sequence of them; ``total`` is the portfolio's value as a fraction of the
    starting wealth (1 by default, 0 for a cash-neutral book).

    Needs ``constraint.Cash``, so that money not spent on positions or costs has
    somewhere to go, and the current holdings (``initial_weights=`` in
    :func:`mofinopt.optimize`). ``PortfolioResult.trading_cost`` reports the cost,
    computed exactly from the trades, and ``PortfolioResult.cash`` is what remains:
    ``sum(weights) + cash + trading_cost == total``.

    The model only bounds each cost from below, so the solver can pay more than the
    trades cost to get rid of money it would rather not invest, at high risk aversion
    say. The overpayment goes back to cash; when that would put cash above the cap of
    ``Cash(upper=...)``, :func:`mofinopt.optimize` raises ``OptimizationError`` instead
    of returning a portfolio that breaks it (#137).

    The same costs may also be charged in the objective (``objective - cost``) to
    discourage trading beyond what the budget effect alone does.

    It is applied with the integer constraints, after every position bound has been
    declared, because a ``FixedTradingCost`` takes its big-M values from those bounds.

    >>> from mofinopt import constraint, objective
    >>> rule = constraint.SelfFinancing(objective.TradingCost(0.001))
    >>> rule.total
    1.0
    >>> len(rule.costs)
    1
    >>> constraint.SelfFinancing(objective.TradingCost(0.001), total=float("inf"))
    Traceback (most recent call last):
        ...
    ValueError: SelfFinancing: total must be finite
    """

    costs: _Cost | Sequence[_Cost]
    total: float = 1.0
    _stage: ClassVar[int] = 2

    def __post_init__(self) -> None:
        """Store the costs as a tuple; require at least one and a finite total."""
        costs = (self.costs,) if isinstance(self.costs, _COSTS) else tuple(self.costs)
        if not costs or not all(isinstance(cost, _COSTS) for cost in costs):
            msg = (
                "SelfFinancing: costs must be one or more objective.TradingCost, objective.FixedTradingCost "
                "or objective.MarketImpact"
            )
            raise TypeError(msg)
        object.__setattr__(self, "costs", costs)
        if not math.isfinite(self.total):
            msg = "SelfFinancing: total must be finite"
            raise ValueError(msg)

    def _apply(self, problem: Problem) -> None:
        """Add ``sum(w) + cash + sum(costs) = total``."""
        if problem.cash is None:
            msg = (
                "SelfFinancing needs constraint.Cash: money not spent on positions or costs has to go somewhere "
                "(constraint.Cash() holds it at a zero rate)"
            )
            raise ValueError(msg)
        problem.claim_budget("self-financing")
        costs = cast("tuple[_Cost, ...]", self.costs)
        spent = mf.Expr.add([problem.total_weight(), *(cost._cost(problem) for cost in costs)])
        problem.limit(spent, mf.Domain.equalsTo(float(self.total)), "equal")
        problem.financing_costs = costs
        problem.financing_total = float(self.total)
