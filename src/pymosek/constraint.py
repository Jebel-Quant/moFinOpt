"""Generic portfolio constraints, used as ``constraint.CashNeutral()`` etc.

Each name is called like a function and returns a :class:`Constraint` to put in the
list passed to :func:`pymosek.optimize`. Arguments are checked immediately, so a bad
limit fails where it is written, not at solve time.

Risk limits are not here: they belong to the risk model
(``model.max_volatility(0.10)``, ``factor_model.exposure_bounds({...})``).

>>> from pymosek import constraint
>>> constraint.MaxTurnover(0.2)
MaxTurnover(limit=0.2)
"""

from __future__ import annotations

import math
import numbers
from abc import ABC, abstractmethod
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, TypeGuard

import mosek.fusion as mf
import numpy as np

from pymosek._bounds import Bound, bounded, check_bound
from pymosek._problem import as_dict, is_mapping

if TYPE_CHECKING:
    from pymosek._problem import Problem, Vector


def _is_real(value: object) -> TypeGuard[float]:
    """True for a plain real number (int, float, numpy scalar), False for arrays and mappings."""
    return isinstance(value, numbers.Real)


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
    """Weights sum to ``total`` (1 for fully invested, 0 for cash-neutral).

    With a cash position (``constraint.Cash``), the weights plus cash sum to ``total``.
    """

    total: float

    def __post_init__(self) -> None:
        """Reject a NaN total."""
        if math.isnan(self.total):
            msg = "Budget: total must not be NaN"
            raise ValueError(msg)

    def _apply(self, problem: Problem) -> None:
        """Add ``sum(w) (+ cash) = total``."""
        problem.model.constraint(problem.total_weight(), mf.Domain.equalsTo(self.total))


@dataclass(frozen=True)
class FullyInvested(Budget):
    """Weights sum to one (with ``constraint.Cash``, weights plus cash do)."""

    total: float = field(default=1.0, init=False, repr=False)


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


@dataclass(frozen=True)
class CashNeutral(Budget):
    """Weights sum to zero: longs are financed by shorts."""

    total: float = field(default=0.0, init=False, repr=False)


def _check_per_asset(name: str, values: Vector | None) -> None:
    """Require per-asset ``values`` (mapping or array, not a scalar) to be finite and non-negative."""
    if values is None:
        return
    if _is_real(values):
        msg = f"{name} must be per asset (a mapping or an array), not a single number"
        raise ValueError(msg)
    raw = list(as_dict(values).values()) if is_mapping(values) else values
    array = np.asarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(array)) or np.any(array < 0):
        msg = f"{name} must be finite and non-negative"
        raise ValueError(msg)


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
        _check_per_asset("MaxLeverage: margins", self.margins)

    def _apply(self, problem: Problem) -> None:
        """Add ``sum(m * z) <= limit`` with ``z >= |w|`` (``m = 1`` without margins)."""
        gross = problem.gross()
        if self.margins is None:
            total = mf.Expr.sum(gross)
        else:
            total = mf.Expr.dot(problem.align(self.margins, "MaxLeverage.margins"), gross)
        problem.model.constraint(total, mf.Domain.lessThan(self.limit))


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

    def _apply(self, problem: Problem) -> None:
        """Add ``count * t + sum(u) <= limit`` with ``u + t >= x``, ``u >= 0`` (sum of largest)."""
        n = len(problem.assets)
        if self.count > n:
            msg = f"MaxTopHoldings: count ({self.count}) exceeds the number of assets ({n})"
            raise ValueError(msg)
        x = problem.gross() if self.absolute else problem.weights
        t = problem.model.variable(1, mf.Domain.unbounded())
        u = problem.model.variable(n, mf.Domain.greaterThan(0.0))
        problem.model.constraint(mf.Expr.sub(mf.Expr.add(u, mf.Var.repeat(t, n)), x), mf.Domain.greaterThan(0.0))
        problem.model.constraint(
            mf.Expr.add(mf.Expr.mul(float(self.count), t), mf.Expr.sum(u)),
            mf.Domain.lessThan(self.limit),
        )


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
        problem.model.constraint(s, mf.Domain.lessThan(self.limit))


@dataclass(frozen=True)
class MaxTurnover(Constraint):
    """Turnover ``sum(|w - initial_weights|)`` is at most ``limit``.

    Needs the current holdings: pass ``initial_weights=`` to :func:`pymosek.optimize`.
    Turnover counts buys and sells, so moving 10% from one asset to another is 0.2.
    ``MaxTurnover(0)`` keeps the current portfolio.
    """

    limit: float

    def __post_init__(self) -> None:
        """Require a non-negative limit."""
        if not self.limit >= 0:
            msg = "MaxTurnover: limit must be non-negative"
            raise ValueError(msg)

    def _apply(self, problem: Problem) -> None:
        """Add ``sum(u) <= limit`` with ``u >= |w - initial_weights|``."""
        problem.model.constraint(mf.Expr.sum(problem.trade_size("MaxTurnover")), mf.Domain.lessThan(self.limit))


@dataclass(frozen=True, eq=False)
class PositionBounds(Constraint):
    """Per-asset weight limits, e.g. ``PositionBounds(upper=0.05)`` or ``(-0.02, 0.02)``.

    Each bound is a scalar for all assets, or per asset: a mapping from asset to bound
    (matched by label, every asset required) or an array in asset order. ``None``
    leaves that side open.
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
        if _is_real(value):
            return np.full(len(problem.assets), float(value))
        return problem.align(value, f"PositionBounds.{name}")

    def _apply(self, problem: Problem) -> None:
        """Add ``lower <= w <= upper`` elementwise, skipping an open side."""
        lower = self._side(problem, self.lower, "lower")
        upper = self._side(problem, self.upper, "upper")
        if np.any(lower > upper):
            msg = "PositionBounds: a lower bound exceeds its upper bound"
            raise ValueError(msg)
        for given, domain in ((self.lower, mf.Domain.greaterThan(lower)), (self.upper, mf.Domain.lessThan(upper))):
            if given is not None:
                problem.model.constraint(problem.weights, domain)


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

    def _apply(self, problem: Problem) -> None:
        """Add ``lower <= sum(w[group]) <= upper`` for every bounded group."""
        membership = self._membership(problem)
        for group, bound in self.bounds.items():
            members = [i for i, member in enumerate(membership) if not _is_missing(member) and member == group]
            bounded(problem, mf.Expr.sum(problem.weights.pick(members)), bound)
