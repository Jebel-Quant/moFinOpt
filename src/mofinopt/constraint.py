# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Generic portfolio constraints, used as ``constraint.CashNeutral()`` etc.

Each name is called like a function and returns a :class:`Constraint` to put in the
list passed to :func:`mofinopt.optimize`. Arguments are checked immediately, so a bad
limit fails where it is written, not at solve time.

Risk limits are not here: they belong to the risk model
(``model.max_volatility(0.10)``, ``factor_model.exposure_bounds({...})``).

For a constraint moFinOpt does not offer, :class:`Custom` hands you the MOSEK Fusion
model and the weights variable while the problem is built.

>>> from mofinopt import constraint
>>> constraint.MaxTurnover(0.2)
MaxTurnover(limit=0.2)
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, TypeGuard, cast

import mosek.fusion as mf
import numpy as np

from mofinopt._bounds import Bound, bounded, check_bound, check_non_negative
from mofinopt._constraint import Constraint, FusionContext
from mofinopt._problem import align, as_dict, check_labels, is_mapping, labels
from mofinopt.objective import FixedTradingCost, MarketImpact, TradingCost
from mofinopt.uncertainty import _check_uncertainty, _repr, _worst_case_return

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

    from mofinopt._problem import Labels, Problem, Vector
    from mofinopt.uncertainty import UncertaintySet


def _is_real(value: object) -> TypeGuard[float]:
    """True for a plain real number (int, float, numpy scalar), False for arrays and mappings."""
    return isinstance(value, numbers.Real)


@dataclass(frozen=True)
class LongOnly(Constraint):
    """No short positions: every weight is non-negative."""

    _homogeneous: ClassVar[bool] = True

    def _apply(self, problem: Problem) -> None:
        """Add ``w >= 0``."""
        n = len(problem.assets)
        identity = np.eye(n)
        problem.limit(
            problem.weights, mf.Domain.greaterThan(0.0), "lower", labels=problem.assets, gradient=lambda _: identity
        )
        problem.declare_bounds(np.zeros(n), np.full(n, np.inf))


@dataclass(frozen=True)
class Budget(Constraint):
    """Weights sum to ``total`` (1 for fully invested, 0 for cash-neutral).

    With a cash position (``constraint.Cash``), the weights plus cash sum to ``total``.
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
    """Weights sum to one (with ``constraint.Cash``, weights plus cash do)."""

    total: float = field(default=1.0, init=False, repr=False)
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


@dataclass(frozen=True)
class CashNeutral(Budget):
    """Weights sum to zero: longs are financed by shorts."""

    total: float = field(default=0.0, init=False, repr=False)
    _homogeneous: ClassVar[bool] = True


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


@dataclass(frozen=True, eq=False, repr=False)
class MinReturn(Constraint):
    """Expected return ``mu' w`` is at least ``target``.

    ``expected_returns`` is a mapping from asset to expected return (matched by label),
    or an array in asset order. With :class:`~mofinopt.constraint.Cash` the cash earns
    its rate here too. Paired with ``objective.MinimizeRisk()`` it gives the
    minimum-risk portfolio for a target return (MOSEK Portfolio Cookbook, eq. 2.1).

    With ``uncertainty=`` (a set from :mod:`mofinopt.uncertainty`) the worst-case
    return over that set must reach the target (Cookbook, eq. 10.9).
    """

    expected_returns: Vector
    target: float
    uncertainty: UncertaintySet | None = None

    __repr__ = _repr

    def __post_init__(self) -> None:
        """Require a finite target and an uncertainty set or ``None``."""
        if not math.isfinite(self.target):
            msg = "MinReturn: target must be finite"
            raise ValueError(msg)
        _check_uncertainty("MinReturn", self.uncertainty)

    _homogeneous: ClassVar[bool] = True

    def _apply(self, problem: Problem) -> None:
        """Add ``mu' w (+ rate * cash) - shortfall >= target``."""
        mu = problem.align(self.expected_returns, "MinReturn.expected_returns", finite=True)
        wc_return = _worst_case_return(problem, mu, self.uncertainty)
        # Without uncertainty the return is linear in the weights, with gradient mu.
        rows = mu[None, :]
        gradient = None if self.uncertainty is not None else (lambda _: rows)
        problem.constrain(wc_return, ">=", float(self.target), gradient=gradient)


@dataclass(frozen=True, eq=False)
class BetaBounds(Constraint):
    """Bounds on the portfolio beta ``beta' w``, either side ``None`` for open.

    ``beta`` holds each asset's beta to the benchmark: a mapping from asset to beta
    (every asset required) or an array in asset order. The cookbook's active beta
    bounds ``l <= beta' w - 1 <= u`` (section 7.3, eq. 7.7) are
    ``BetaBounds(beta, lower=1 + l, upper=1 + u)``. With a cash position the cash has
    beta zero.
    """

    beta: Vector
    lower: float | None = None
    upper: float | None = None

    def __post_init__(self) -> None:
        """Require finite betas and a valid ``(lower, upper)`` pair."""
        check_bound("BetaBounds", (self.lower, self.upper))
        raw = list(as_dict(self.beta).values()) if is_mapping(self.beta) else self.beta
        array = np.asarray(raw, dtype=np.float64)
        if array.ndim != 1 or array.size == 0 or not np.isfinite(array).all():
            msg = "BetaBounds: beta must be a non-empty, finite vector"
            raise ValueError(msg)

    _homogeneous: ClassVar[bool] = True

    def _apply(self, problem: Problem) -> None:
        """Add ``lower <= beta' w <= upper``."""
        beta = problem.align(self.beta, "BetaBounds.beta")
        bounded(problem, mf.Expr.dot(beta, problem.weights), (self.lower, self.upper), gradient=beta)


def _row_bound(value: object, rows: int, name: str) -> float | tuple[float, ...] | None:
    """A ``LinearConstraints`` bound as ``None``, a float, or one float per row; NaN is refused."""
    if value is None:
        return None
    if _is_real(value):
        bound = float(value)
        if math.isnan(bound):
            msg = f"LinearConstraints: {name} must not be NaN"
            raise ValueError(msg)
        return bound
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (rows,):
        msg = f"LinearConstraints: {name} must be a number or have one entry per row ({rows}), got shape {array.shape}"
        raise ValueError(msg)
    if np.isnan(array).any():
        msg = f"LinearConstraints: {name} must not be NaN"
        raise ValueError(msg)
    return tuple(float(entry) for entry in array)


@dataclass(frozen=True, eq=False)
class LinearConstraints(Constraint):
    """General linear rows on the weights: ``lower <= A w <= upper``.

    ``A`` is a ``k x n`` matrix, one row per constraint (a 1-D array is a single row),
    with its columns labelled by ``assets`` and matched against the risk model's assets
    (every asset required); without labels the columns are taken in the risk model's
    order. A ``pd.DataFrame`` lends its columns as ``assets`` and its index as ``names``.
    ``lower`` and ``upper`` are a number for every row or one entry per row; ``None``
    or an infinite entry leaves that side open, and ``lower == upper`` makes the row an
    equality. ``names`` label the rows (default ``0 .. k-1``): shadow prices are a
    ``{name: price}`` dict. With a cash position the cash is not in ``A w``.

    Regulatory ratios, a carbon budget ``q' w <= Q``, or dense overlapping groups:
    ``LinearConstraints([[1, 1, 0], [0, 1, 1]], upper=0.6, names=["ab", "bc"])``.
    :class:`GroupLimits` and :class:`BetaBounds` are special cases.

    >>> from mofinopt import constraint
    >>> carbon = [[120.0, 40.0, 300.0]]
    >>> constraint.LinearConstraints(carbon, upper=150.0, names=["carbon"])
    LinearConstraints(lower=None, upper=150.0, names=('carbon',))
    >>> constraint.LinearConstraints(carbon, lower=200.0, upper=150.0)
    Traceback (most recent call last):
        ...
    ValueError: LinearConstraints: row 0: lower bound 200.0 exceeds upper bound 150.0
    """

    A: ArrayLike = field(repr=False)
    lower: float | ArrayLike | None = None
    upper: float | ArrayLike | None = None
    names: Iterable[Hashable] | None = None
    assets: Iterable[Hashable] | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        """Require a finite, non-empty ``A``, bounds per row with ``lower <= upper``, and unique labels."""
        matrix = np.asarray(self.A, dtype=np.float64)
        if matrix.ndim == 1:
            matrix = matrix[None, :]
        if matrix.ndim != 2 or 0 in matrix.shape:
            msg = f"LinearConstraints: A must be a non-empty k x n matrix, got shape {matrix.shape}"
            raise ValueError(msg)
        if not np.isfinite(matrix).all():
            msg = "LinearConstraints: A must be finite"
            raise ValueError(msg)
        if self.lower is None and self.upper is None:
            msg = "LinearConstraints: give lower, upper, or both"
            raise ValueError(msg)
        rows, columns = matrix.shape
        lower = _row_bound(self.lower, rows, "lower")
        upper = _row_bound(self.upper, rows, "upper")
        low = np.full(rows, -np.inf if lower is None else lower)
        high = np.full(rows, np.inf if upper is None else upper)
        if np.any(low == np.inf) or np.any(high == -np.inf):
            msg = "LinearConstraints: a lower bound of +inf or an upper bound of -inf can never hold"
            raise ValueError(msg)
        if np.any(low > high):
            row = int(np.argmax(low > high))
            msg = f"LinearConstraints: row {row}: lower bound {low[row]} exceeds upper bound {high[row]}"
            raise ValueError(msg)
        names, assets = self.names, self.assets
        if hasattr(self.A, "columns"):  # a DataFrame: columns are the assets, the index names the rows
            frame = cast("Any", self.A)
            names = list(frame.index) if names is None else names
            assets = list(frame.columns) if assets is None else assets
        object.__setattr__(self, "A", matrix)
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)
        object.__setattr__(self, "names", labels(names, rows, "LinearConstraints: row"))
        if assets is not None:
            object.__setattr__(self, "assets", labels(assets, columns, "LinearConstraints: asset"))

    def _matrix(self, problem: Problem) -> NDArray[np.float64]:
        """``A`` with its columns in the risk model's asset order."""
        matrix = cast("NDArray[np.float64]", self.A)
        n = len(problem.assets)
        if self.assets is None:
            if matrix.shape[1] != n:
                msg = f"LinearConstraints: A must have one column per asset ({n}), got {matrix.shape[1]}"
                raise ValueError(msg)
            return matrix
        given = cast("Labels", self.assets)
        check_labels(given, problem.assets, "LinearConstraints.assets")
        column = {label: index for index, label in enumerate(given)}
        return matrix[:, [column[asset] for asset in problem.assets]]

    _homogeneous: ClassVar[bool] = True

    def _apply(self, problem: Problem) -> None:
        """Add ``A w == lower`` on the equal rows, ``A w >= lower`` and ``A w <= upper`` on the others."""
        matrix = self._matrix(problem)
        rows = matrix.shape[0]
        low = np.full(rows, -np.inf if self.lower is None else self.lower)
        high = np.full(rows, np.inf if self.upper is None else self.upper)
        equal = low == high
        expr = mf.Expr.mul(mf.Matrix.dense(matrix), problem.weights)
        names = cast("Labels", self.names)

        def gradient(_: NDArray[np.float64]) -> NDArray[np.float64]:
            """The rows of ``A``: the rows are linear in the weights."""
            return matrix

        problem.constrain(expr, "==", np.where(equal, low, np.inf), labels=names, gradient=gradient)
        problem.constrain(expr, ">=", np.where(equal, -np.inf, low), labels=names, gradient=gradient)
        problem.constrain(expr, "<=", np.where(equal, np.inf, high), labels=names, gradient=gradient)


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
        if _is_real(self.lower) and _is_real(self.upper):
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


def _is_missing(group: object) -> bool:
    """True for "no group": ``None`` or a float NaN."""
    return group is None or (isinstance(group, float) and math.isnan(group))


@dataclass(frozen=True, eq=False)
class GroupLimits(Constraint):
    """Limits on the summed weight of asset groups (sectors, countries, ...).

    ``groups`` maps each asset to its group: a mapping ``{asset: group}``, or a
    sequence in asset order. Assets may be left out of the mapping, or given ``None``
    in the sequence. ``bounds`` maps a group to ``(lower, upper)``, either side
    ``None`` for open, e.g.
    ``GroupLimits({"AAPL": "Tech", "XOM": "Energy"}, {"Tech": (None, 0.30), "Energy": (0, 0)})``.

    >>> from mofinopt import constraint
    >>> sectors = {"AAPL": "Tech", "MSFT": "Tech", "XOM": "Energy"}
    >>> limits = constraint.GroupLimits(sectors, {"Tech": (None, 0.30), "Energy": (0.05, 0.20)})
    >>> constraint.GroupLimits(sectors, {"Utilities": (None, 0.10)})
    Traceback (most recent call last):
        ...
    ValueError: GroupLimits: group 'Utilities' has no assets
    """

    groups: Mapping[Hashable, Hashable] | Sequence[Hashable]
    bounds: Mapping[Hashable, Bound] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate every bound and that each bounded group exists."""
        if not self.bounds:
            msg = "GroupLimits: bounds must name at least one group"
            raise ValueError(msg)
        values = as_dict(self.groups).values() if is_mapping(self.groups) else self.groups
        known = {group for group in values if not _is_missing(group)}
        for group, bound in self.bounds.items():
            if group not in known:
                msg = f"GroupLimits: group {group!r} has no assets"
                raise ValueError(msg)
            check_bound(f"GroupLimits[{group!r}]", bound)

    def _membership(self, problem: Problem) -> list[Hashable]:
        """Return each asset's group, ordered like the problem's assets (``None`` if none)."""
        if is_mapping(self.groups):
            mapping = as_dict(self.groups)
            known = set(problem.assets)
            extra = [asset for asset in mapping if asset not in known]
            if extra:
                msg = f"GroupLimits: groups name unknown assets {extra}"
                raise ValueError(msg)
            return [mapping.get(asset) for asset in problem.assets]
        membership = list(self.groups)
        if len(membership) != len(problem.assets):
            msg = f"GroupLimits: groups must have one entry per asset ({len(problem.assets)})"
            raise ValueError(msg)
        return membership

    _homogeneous: ClassVar[bool] = True

    def _apply(self, problem: Problem) -> None:
        """Add ``lower <= sum(w[group]) <= upper`` for every bounded group."""
        membership = self._membership(problem)
        for group, bound in self.bounds.items():
            members = [i for i, member in enumerate(membership) if not _is_missing(member) and member == group]
            indicator = np.zeros(len(problem.assets))
            indicator[members] = 1.0
            bounded(problem, mf.Expr.sum(problem.weights.pick(members)), bound, label=group, gradient=indicator)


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
    """

    size: float | Vector
    _stage: ClassVar[int] = 2

    def __post_init__(self) -> None:
        """Require a finite, positive size, or finite, non-negative sizes per asset."""
        if not _is_real(self.size):
            check_non_negative("MinPosition: size", self.size)
            return
        if not (0 < self.size < float("inf")):
            msg = f"MinPosition: size must be finite and positive, got {self.size!r}"
            raise ValueError(msg)

    def _apply(self, problem: Problem) -> None:
        """Add ``long >= size * long_on`` and ``short >= size * short_on``, elementwise for per-asset sizes."""
        long, short, long_on, short_on = problem.position_indicator("MinPosition")
        if _is_real(self.size):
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
    """

    prices: Vector
    value: float
    lot_sizes: float | Vector = 1
    on: str = "trades"
    _stage: ClassVar[int] = 2

    def __post_init__(self) -> None:
        """Require positive prices, value and lot sizes, and ``on`` in ``{"trades", "holdings"}``."""
        if _is_real(self.prices):
            msg = "RoundLots: prices must be per asset (a mapping or an array), not a single number"
            raise ValueError(msg)
        _check_positive("RoundLots: prices", self.prices)
        if not (_is_real(self.value) and 0 < self.value < float("inf")):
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
            if _is_real(self.lot_sizes)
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
class Custom(Constraint):
    """Add your own MOSEK Fusion constraints: ``function(context)`` runs once while the model is built.

    ``context`` is a :class:`FusionContext` with the Fusion ``model``, the ``weights``
    variable, the ``assets``, the ``cash`` position and the ``initial_weights`` (when
    given), and ``align`` to put a per-asset mapping into asset order. For example, a
    floor on the portfolio's average ESG score::

        import mosek.fusion as mf

        def esg_floor(context):
            scores = context.align(esg_scores, "esg_scores")
            context.model.constraint(mf.Expr.dot(scores, context.weights), mf.Domain.greaterThan(0.6))

        optimize(risk_model, objective.MeanVariance(mu), [*long_only, constraint.Custom(esg_floor)])

    With :func:`mofinopt.frontier` the function runs once and every point satisfies it.
    Add constraints (and any variables they need) only: don't solve the model or set its
    objective (for your own objective, use ``objective.Custom``). ``PortfolioResult``
    reports the usual statistics, not your own variables.
    Exceptions raised by ``function`` propagate unchanged.

    >>> from mofinopt import constraint
    >>> def nothing(context):
    ...     pass
    >>> constraint.Custom(nothing).function.__name__
    'nothing'
    """

    function: Callable[[FusionContext], object]

    def __post_init__(self) -> None:
        """Require a callable."""
        if not callable(self.function):
            msg = f"Custom: function must be callable, got {type(self.function).__name__}"
            raise TypeError(msg)

    def _apply(self, problem: Problem) -> None:
        """Call ``function`` with a public view of ``problem``."""
        self.function(FusionContext(problem))
