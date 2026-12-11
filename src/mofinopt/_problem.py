"""Internal optimisation context shared by risk models, objectives and constraints.

This module and ``RiskModel._risk_vector`` are the only places that know about cones.
Everything a user touches (``risk``, ``objective``, ``constraint``, ``optimize``) is
expressed in portfolio terms.
"""

from __future__ import annotations

import logging
import math
import numbers
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

import mosek.fusion as mf
import numpy as np
from numpy.typing import ArrayLike, NDArray

from mofinopt._logging import fields, model_size

if TYPE_CHECKING:
    from mofinopt.risk import RiskModel

#: Asset (or factor) labels, in model order.
Labels = tuple[Hashable, ...]

#: A per-asset vector: a mapping from asset label to value, or an array in asset order.
Vector = Mapping[Hashable, float] | ArrayLike

_log = logging.getLogger(__name__)


def is_mapping(values: object) -> bool:
    """True for a ``Mapping``, or anything mapping-like with ``keys()`` (a ``pd.Series``, say)."""
    return isinstance(values, Mapping) or (hasattr(values, "keys") and hasattr(values, "__getitem__"))


def as_dict(values: object) -> dict[Hashable, Any]:
    """Copy a mapping-like object (see :func:`is_mapping`) into a plain dict, keeping its order."""
    return dict(cast("Mapping[Hashable, Any]", values))


def labels(given: Iterable[Hashable] | None, size: int, name: str) -> Labels:
    """Return ``given`` as a tuple of ``size`` unique labels, or ``0 .. size-1`` if ``None``.

    Raises:
        ValueError: If the count is wrong or a label repeats.

    """
    if given is None:
        return tuple(range(size))
    result = tuple(item.item() if isinstance(item, np.generic) else item for item in given)
    if len(result) != size:
        msg = f"{name} must have {size} labels, got {len(result)}"
        raise ValueError(msg)
    if len(set(result)) != len(result):
        msg = f"{name} labels must be unique"
        raise ValueError(msg)
    return result


def check_labels(given: Iterable[Hashable], assets: Labels, name: str) -> None:
    """Raise if ``given`` is not exactly the set ``assets``, naming what is missing or extra."""
    given = list(given)
    given_set, asset_set = set(given), set(assets)
    missing = [asset for asset in assets if asset not in given_set]
    extra = [label for label in given if label not in asset_set]
    if missing or extra:
        parts = []
        if missing:
            parts.append(f"missing {missing}")
        if extra:
            parts.append(f"unexpected {extra}")
        msg = f"{name} does not match the risk model's assets: {', '.join(parts)}"
        raise ValueError(msg)


def align(values: Vector, assets: Labels, name: str) -> NDArray[np.float64]:
    """Return ``values`` as a float array ordered like ``assets``.

    A mapping (``{"AAPL": 0.05, ...}``, or anything with ``keys()`` such as a
    ``pd.Series``) is matched by label and must cover exactly the same assets; an
    array is taken positionally and must have one entry per asset.

    Raises:
        ValueError: If labels are missing or unexpected, or the length is wrong.

    """
    if is_mapping(values):
        mapping = as_dict(values)
        check_labels(mapping, assets, name)
        return np.array([mapping[asset] for asset in assets], dtype=np.float64)

    array = np.asarray(values, dtype=np.float64)
    if array.shape != (len(assets),):
        msg = f"{name} must have one entry per asset ({len(assets)}), got shape {array.shape}"
        raise ValueError(msg)
    return array


def labelled(values: NDArray[np.float64], labels: Labels) -> dict[Hashable, float]:
    """Pair ``values`` with ``labels`` as a plain ``{label: float}`` dict, in model order."""
    return {label: float(value) for label, value in zip(labels, values, strict=True)}


#: How a limit row bounds its expression: from above, from below, exactly, or as the
#: constant first entry of a quadratic cone (``(limit, x) in Q``, i.e. ``||x|| <= limit``).
Side = Literal["upper", "lower", "equal", "cone"]

#: The gradient, at the solved weights, of a limit's rows as functions of the weights
#: alone (one row per constraint row, one column per asset); see :class:`Limit`.
Gradient = Callable[[NDArray[np.float64]], NDArray[np.float64]]


def _picked_rows(gradient: Gradient, rows: NDArray[np.intp]) -> Gradient:
    """``gradient`` restricted to ``rows``."""

    def picked(w: NDArray[np.float64]) -> NDArray[np.float64]:
        """The kept rows of the full gradient."""
        return gradient(w)[rows]

    return picked


@dataclass(frozen=True, eq=False)
class Limit:
    """A constraint row whose right-hand side is a user's limit, and who set it.

    Only these rows get shadow prices. The rows that merely define helper variables
    (``z >= |w|``, a risk vector's cone) bound nothing a user chose, so they are not
    recorded.

    Attributes:
        owner: The ``constraint.Constraint`` (or risk limit) being applied, or a string
            naming a limit the library adds itself (``frontier``'s volatility cap, the
            plan's terminal weights).
        constraint: The Fusion constraint.
        side: See :data:`Side`.
        labels: One label per row (assets, groups, factors), or ``None`` for one row.
        gradient: The rows' gradient with respect to the weights, when the limit is
            a function of the weights alone; ``None`` otherwise (it then can't be
            attributed, see ``optimizer.Attribution``).

    """

    owner: object
    constraint: mf.Constraint
    side: Side
    labels: Labels | None = None
    gradient: Gradient | None = None

    def sensitivity(self) -> NDArray[np.float64]:
        """``d(optimal objective) / d(right-hand side)`` per row, from the solved duals.

        Fusion's dual of a linear row is that derivative under either objective sense.
        For ``(limit, x) in Q`` the limit is the cone's constant first entry, and the
        derivative is minus the first entry of the cone's dual.
        """
        dual = np.asarray(self.constraint.dual(), dtype=np.float64)
        return -dual[:1] if self.side == "cone" else dual

    def improvement(self, maximizes: bool) -> NDArray[np.float64]:
        """Gain in the objective per unit of relaxing each row (per unit increase for an equality).

        Relaxing an upper limit (or a cone's limit) raises it, a lower one lowers it;
        the gain is the objective's increase when maximising and its decrease when
        minimising. A row that does not bind gains nothing.
        """
        sense = 1.0 if maximizes else -1.0
        derivative = sense * self.sensitivity()
        return -derivative if self.side == "lower" else derivative


class Problem:
    """A Fusion model under construction, plus lazily created shared building blocks."""

    def __init__(
        self,
        model: mf.Model,
        risk_model: RiskModel,
        initial_weights: Vector | None = None,
        *,
        previous: Problem | None = None,
        suffix: str = "",
    ) -> None:
        """Create the weight variable for ``risk_model``'s assets inside ``model``.

        ``initial_weights`` are the current holdings, aligned onto the assets; trade-based
        constraints and penalties measure ``w - initial_weights``. In a multi-period
        plan, ``previous`` is the period before, sharing ``model``: trades are then
        measured from its weights, which are variables too. ``suffix`` tells the named
        Fusion variables of each period apart.
        """
        self.model = model
        self.previous = previous
        self.suffix = suffix
        self.risk_model = risk_model
        self.assets = risk_model.assets
        self.initial: NDArray[np.float64] | None = None
        if initial_weights is not None:
            self.initial = self.align(initial_weights, "initial_weights")
        self.weights = model.variable(self.name("w"), len(self.assets), mf.Domain.unbounded())
        #: Fusion parameters swept by ``frontier``, by name (``"risk_aversion"``, ``"max_volatility"``).
        self.parameters: dict[str, mf.Parameter] = {}
        #: The cash position, if ``constraint.Cash`` allows one, and the rate it earns.
        self.cash: mf.Variable | None = None
        self.cash_rate = 0.0
        #: The cash position's upper bound, ``None`` when open; checked again by the result (#137).
        self.cash_upper: float | None = None
        #: Which kind of budget constraint was applied (``"budget"`` or ``"self-financing"``).
        self.budget_kind: str | None = None
        #: Costs paid out of the portfolio by ``constraint.SelfFinancing``, and its total.
        self.financing_costs: tuple[Any, ...] = ()
        self.financing_total = 0.0
        #: Per-asset weight bounds declared by ``LongOnly`` and ``PositionBounds`` (the
        #: big-M values of the integer constraints); infinite where none was given.
        self.position_lower = np.full(len(self.assets), -np.inf)
        self.position_upper = np.full(len(self.assets), np.inf)
        #: The total a ``Budget`` fixed ``sum(w) (+ cash)`` to, if one was applied.
        self.budget_total: float | None = None
        #: In a homogenised problem (see :meth:`homogenise`), the scale ``z`` with
        #: ``weights = z * w``; ``None`` otherwise.
        self.scale: mf.Variable | None = None
        #: Replaces the generic message when the solver proves the problem infeasible.
        self.infeasible_reason: str | None = None
        self._cache: dict[str, Any] = {}
        #: The limit rows added so far, with their owners; see :meth:`limit`.
        self.limits: list[Limit] = []
        #: Who is adding constraints right now; see :meth:`owned_by`.
        self.owner: object | None = None
        #: The constraints applied so far, in order; see :meth:`apply`.
        self.applied: list[Any] = []
        #: Whether the objective is maximised, once it is set (``None`` before).
        self.maximizes: bool | None = None

    def name(self, base: str) -> str:
        """The Fusion name for the variable ``base`` of this period (``base`` itself outside a plan)."""
        return base + self.suffix

    def homogenise(self) -> None:
        """Turn ``weights`` into the scaled weights ``y = z * w`` of a ratio objective.

        ``objective.MaximizeSharpe`` maximises ``(mu' w - r_f) / sigma(w)``, which is
        not concave in ``w``. Substituting ``y = z w`` with ``z >= 0`` makes it a conic
        problem (MOSEK Modeling Cookbook, sections 2.2.5 and 3.3.4): every constraint
        that is positively homogeneous apart from its constant keeps its form with the
        constant multiplied by ``z``. Constraints write their constants through
        :meth:`constrain` and :meth:`cap_norm`, which do that once ``scale`` exists;
        the solved portfolio is ``y / z``.
        """
        self.scale = self.model.variable(self.name("scale"), 1, mf.Domain.greaterThan(0.0))

    def constrain(
        self,
        expr: mf.Expression,
        relation: Literal["<=", ">=", "=="],
        value: float | NDArray[np.float64],
        *,
        labels: Labels | None = None,
        gradient: Gradient | None = None,
    ) -> None:
        """Add the limit ``expr <relation> value``, elementwise for a vector ``value``.

        The rows are recorded as limits of the current owner (see :meth:`limit`), with
        ``labels`` and ``gradient`` as there. An infinite entry of a vector ``value``
        constrains nothing and is left out (MOSEK rejects infinite bounds), along with
        its label and gradient row. In a homogenised problem the right-hand side is
        ``value * z`` (see :meth:`homogenise`).
        """
        domain = {"<=": mf.Domain.lessThan, ">=": mf.Domain.greaterThan, "==": mf.Domain.equalsTo}[relation]
        sides: dict[str, Side] = {"<=": "upper", ">=": "lower", "==": "equal"}
        side = sides[relation]
        if isinstance(value, numbers.Real):
            if self.scale is not None:
                expr, value = mf.Expr.sub(expr, mf.Expr.mul(float(value), self.scale)), 0.0
            self.limit(expr, domain(float(value)), side, labels=labels, gradient=gradient)
            return
        bounds = np.asarray(value, dtype=np.float64)
        rows = np.flatnonzero(np.isfinite(bounds))
        if rows.size == 0:
            return
        if rows.size < bounds.size:
            expr = expr.pick(rows.tolist())
            labels = None if labels is None else tuple(labels[i] for i in rows)
            gradient = None if gradient is None else _picked_rows(gradient, rows)
        if self.scale is None:
            self.limit(expr, domain(bounds[rows]), side, labels=labels, gradient=gradient)
            return
        scaled = mf.Expr.mulElm(bounds[rows], mf.Expr.repeat(self.scale, int(rows.size), 0))
        self.limit(mf.Expr.sub(expr, scaled), domain(0.0), side, labels=labels, gradient=gradient)

    def declare_bounds(self, lower: NDArray[np.float64], upper: NDArray[np.float64]) -> None:
        """Record per-asset bounds ``lower <= w <= upper``, keeping the tightest seen so far."""
        self.position_lower = np.maximum(self.position_lower, lower)
        self.position_upper = np.minimum(self.position_upper, upper)

    @contextmanager
    def owned_by(self, owner: object) -> Iterator[None]:
        """Attribute the limit rows added inside the ``with`` block to ``owner``."""
        previous, self.owner = self.owner, owner
        try:
            yield
        finally:
            self.owner = previous

    def apply(self, constraints: Iterable[Any]) -> None:
        """Apply ``constraints``, each as the owner of the limits it adds.

        Cash comes first, so budgets can count it, and the integer constraints last,
        once ``LongOnly`` and ``PositionBounds`` have declared their bounds (the order
        of ``Constraint._stage``).
        """
        for item in sorted(constraints, key=lambda item: item._stage):
            self.applied.append(item)
            before = model_size(self.model) if _log.isEnabledFor(logging.DEBUG) else None
            with self.owned_by(item):
                item._apply(self)
            if before is not None:
                added = {key: value - before[key] for key, value in model_size(self.model).items()}
                _log.debug(
                    "applied %r: +%d variables, +%d rows, +%d cones, +%d integer variables",
                    item,
                    *added.values(),
                    extra=fields("apply", constraint=type(item).__name__, **added),
                )

    def limit(
        self,
        expression: mf.Expression,
        domain: Any,
        side: Side,
        *,
        labels: Labels | None = None,
        gradient: Gradient | None = None,
    ) -> mf.Constraint:
        """Add the constraint ``expression in domain`` as a limit of the current owner.

        Use this, not ``model.constraint``, for every row whose right-hand side is a
        limit the user set, so the result can report its shadow price.
        """
        if self.owner is None:
            msg = "internal error: a limit was added outside Problem.owned_by"
            raise RuntimeError(msg)
        constraint = self.model.constraint(expression, domain)
        self.limits.append(Limit(self.owner, constraint, side, labels, gradient))
        return constraint

    def cached(self, key: str, build: Callable[[], Any]) -> Any:
        """Return the building block ``key``, creating it with ``build`` on first use."""
        if key not in self._cache:
            self._cache[key] = build()
        return self._cache[key]

    def align(self, values: Vector, name: str) -> NDArray[np.float64]:
        """Align ``values`` onto this problem's assets; see :func:`align`."""
        return align(values, self.assets, name)

    def add_cash(self, rate: float, lower: float | None, upper: float | None) -> None:
        """Create the cash position, ``lower <= cash <= upper`` (``None`` leaves a side open), earning ``rate``."""
        if self.cash is not None:
            msg = "constraint.Cash: give at most one cash position"
            raise ValueError(msg)
        self.cash = self.model.variable(self.name("cash"), 1, mf.Domain.unbounded())
        self.cash_rate = rate
        self.cash_upper = upper

        # The cash bounds constrain no weight: a zero gradient in the weights.
        def no_gradient(w: NDArray[np.float64]) -> NDArray[np.float64]:
            """One zero row: the cash bound does not depend on the weights."""
            return np.zeros((1, w.size))

        if lower is not None:
            self.limit(self.cash, mf.Domain.greaterThan(lower), "lower", gradient=no_gradient)
        if upper is not None:
            self.limit(self.cash, mf.Domain.lessThan(upper), "upper", gradient=no_gradient)

    def claim_budget(self, kind: str) -> None:
        """Record a budget constraint of ``kind``; ``SelfFinancing`` cannot be mixed with ``Budget``.

        ``SelfFinancing`` already fixes ``sum(w) + cash + costs``, so a ``Budget``
        (``FullyInvested``, ``CashNeutral``) on top would force the costs to zero.
        """
        if self.budget_kind is not None and self.budget_kind != kind:
            msg = (
                "constraint.SelfFinancing replaces Budget, FullyInvested and CashNeutral (it fixes "
                "weights + cash + costs); use one or the other"
            )
            raise ValueError(msg)
        self.budget_kind = kind

    def total_weight(self) -> mf.Expression:
        """``sum(w)``, plus the cash position if there is one: what budget constraints fix."""
        total = mf.Expr.sum(self.weights)
        return total if self.cash is None else mf.Expr.add(total, mf.Expr.sum(self.cash))

    def expected_return(self, mu: NDArray[np.float64]) -> mf.Expression:
        """``mu' w``, plus ``rate * cash`` if there is a cash position."""
        risky = mf.Expr.dot(mu, self.weights)
        return risky if self.cash is None else mf.Expr.add(risky, mf.Expr.mul(self.cash_rate, mf.Expr.sum(self.cash)))

    def scenario_returns(self, returns: NDArray[np.float64]) -> mf.Expression:
        """``R w`` for a ``T x n`` scenario matrix ``R``; a cash position adds ``rate * cash`` in every scenario."""
        risky = mf.Expr.mul(mf.Matrix.dense(returns), self.weights)
        if self.cash is None:
            return risky
        return mf.Expr.add(risky, mf.Expr.mul(self.cash_rate, mf.Expr.repeat(self.cash, returns.shape[0], 0)))

    def cash_level(self) -> float | None:
        """The solved cash position, or ``None`` without one (call after solving)."""
        return None if self.cash is None else float(self.cash.level()[0])

    def per_asset(self, values: float | Vector, name: str) -> NDArray[np.float64]:
        """Expand a single number to every asset, or align a per-asset ``values``; see :func:`align`."""
        if isinstance(values, numbers.Real):
            return np.full(len(self.assets), float(values))
        return self.align(values, name)

    def gross(self) -> mf.Variable:
        """Variable ``z`` with ``z >= |w|`` elementwise (so ``sum(z)`` is gross leverage)."""

        def build() -> mf.Variable:
            """Create ``z`` and its two linear bounds."""
            z = self.model.variable(self.name("gross"), len(self.assets), mf.Domain.greaterThan(0.0))
            self.model.constraint(mf.Expr.sub(z, self.weights), mf.Domain.greaterThan(0.0))
            self.model.constraint(mf.Expr.add(z, self.weights), mf.Domain.greaterThan(0.0))
            return z

        return self.cached("gross", build)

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
                    f"add LongOnly and/or PositionBounds. Unbounded: {unbounded}"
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
                    f"add LongOnly and/or PositionBounds. Unbounded: {unbounded}"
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

    def short_part(self) -> mf.Variable:
        """Variable ``t`` with ``t >= max(-w, 0)`` elementwise (so ``sum(t)`` bounds the total short)."""

        def build() -> mf.Variable:
            """Create ``t >= 0`` and ``t >= -w``."""
            t = self.model.variable(self.name("short"), len(self.assets), mf.Domain.greaterThan(0.0))
            self.model.constraint(mf.Expr.add(t, self.weights), mf.Domain.greaterThan(0.0))
            return t

        return self.cached("short", build)

    def absolute(self, expr: mf.Expression) -> mf.Variable:
        """New variable ``u`` with ``u >= |expr|`` elementwise, for a per-asset ``expr``."""
        u = self.model.variable(len(self.assets), mf.Domain.greaterThan(0.0))
        self.model.constraint(mf.Expr.sub(u, expr), mf.Domain.greaterThan(0.0))
        self.model.constraint(mf.Expr.add(u, expr), mf.Domain.greaterThan(0.0))
        return u

    def offset(self, target: Vector | None, name: str) -> mf.Expression:
        """The weights minus ``target`` (aligned onto the assets), or the weights if ``None``."""
        if target is None:
            return self.weights
        return mf.Expr.sub(self.weights, self.align(target, name))

    # -- Round lots (constraint.RoundLots) ---------------------------------------------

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

    def hint(self, text: str) -> None:
        """Record ``text`` for the error message, should the problem turn out infeasible.

        In a multi-period plan the hint goes to the first period, whose problem reports the plan's errors.
        """
        if self.previous is not None:
            self.previous.hint(text)
            return
        hints: list[str] = self.cached("infeasibility_hints", list)
        if text not in hints:
            hints.append(text)

    def hints(self) -> tuple[str, ...]:
        """The hints recorded by :meth:`hint`, in order."""
        return tuple(self.cached("infeasibility_hints", list))

    # ----------------------------------------------------------------------------------

    def require_initial(self, who: str) -> NDArray[np.float64]:
        """The current holdings; ``who`` names the caller in the error.

        Raises:
            ValueError: If ``optimize`` was not given ``initial_weights``.

        """
        if self.initial is None:
            msg = f"{who} needs the current holdings: pass initial_weights= to optimize"
            raise ValueError(msg)
        return self.initial

    def trades(self, who: str) -> mf.Expression:
        """The trade ``w - initial_weights``; ``who`` names the caller in the error (see :meth:`require_initial`).

        In a later period of a multi-period plan the trade is ``w - w_previous``, the
        change from the period before.
        """
        if self.previous is not None:
            return mf.Expr.sub(self.weights, self.previous.weights)
        return mf.Expr.sub(self.weights, self.require_initial(who))

    def trade_size(self, who: str) -> mf.Variable:
        """Variable ``u`` with ``u >= |w - initial_weights|`` (so ``sum(u)`` is turnover)."""
        return self.cached("trade_size", lambda: self.absolute(self.trades(who)))

    def trade_parts(self, who: str) -> tuple[mf.Variable, mf.Variable]:
        """Variables ``(buys, sells) >= 0`` with ``buys - sells = w - initial_weights``.

        The split is not unique, but any cost with positive rates on both parts is
        smallest when an asset is only bought or only sold, so minimising it recovers
        the real trades.
        """

        def build() -> tuple[mf.Variable, mf.Variable]:
            """Create the two parts and tie them to the trade."""
            n = len(self.assets)
            buys = self.model.variable(self.name("buys"), n, mf.Domain.greaterThan(0.0))
            sells = self.model.variable(self.name("sells"), n, mf.Domain.greaterThan(0.0))
            self.model.constraint(mf.Expr.sub(mf.Expr.sub(buys, sells), self.trades(who)), mf.Domain.equalsTo(0.0))
            return buys, sells

        return self.cached("trade_parts", build)

    def max_affine(
        self, expr: mf.Expression, slopes: NDArray[np.float64], intercepts: NDArray[np.float64]
    ) -> mf.Variable:
        """New variable ``t`` with ``t_i >= slopes_k * expr_i - intercepts_k`` for every piece ``k``, per asset.

        The epigraph of a convex piecewise-linear function, the maximum of its affine
        pieces (MOSEK Modeling Cookbook, section 2.2.1): one variable per asset and one
        inequality per asset and piece. Minimising ``sum(t)`` makes it exact.
        """
        n = len(self.assets)
        t = self.model.variable(n, mf.Domain.unbounded())
        for slope, intercept in zip(slopes, intercepts, strict=True):
            self.model.constraint(
                mf.Expr.sub(t, mf.Expr.mul(float(slope), expr)), mf.Domain.greaterThan(-float(intercept))
            )
        return t

    def power_of_abs(self, expr: mf.Expression, exponent: float) -> mf.Variable:
        """New variable ``s`` with ``s_i >= |expr_i|^exponent`` (``exponent > 1``), per asset.

        Each row ``(s_i, 1, expr_i)`` is in the power cone ``s^(1/p) * 1^(1 - 1/p) >= |x|``.
        """
        n = len(self.assets)
        s = self.model.variable(n, mf.Domain.greaterThan(0.0))
        self.model.constraint(
            mf.Expr.hstack(s, mf.Expr.constTerm(n, 1.0), expr),
            mf.Domain.inPPowerCone(1.0 / exponent),
        )
        return s

    def squared_norm(self, expr: mf.Expression) -> mf.Variable:
        """New variable ``s`` with ``s >= ||expr||^2``: ``(s, 1/2, expr) in Qr``."""
        s = self.model.variable(1, mf.Domain.greaterThan(0.0))
        self.model.constraint(mf.Expr.vstack([s, mf.Expr.constTerm(0.5), expr]), mf.Domain.inRotatedQCone())
        return s

    def norm(self, expr: mf.Expression) -> mf.Variable:
        """New variable ``t`` with ``t >= ||expr||``: ``(t, expr) in Q``."""
        t = self.model.variable(1, mf.Domain.greaterThan(0.0))
        self.model.constraint(mf.Expr.vstack(t, expr), mf.Domain.inQCone())
        return t

    def worst_case_factor_norm(
        self,
        exposure: mf.Expression,
        radius: mf.Expression,
        transform: NDArray[np.float64],
        eigenvalues: NDArray[np.float64],
    ) -> mf.Variable:
        """Variable ``phi >= max ||Q^(1/2) (y + delta)||`` over ``||delta||_G <= radius``, with ``y = exposure``.

        The worst-case factor volatility of a robust factor model (MOSEK Portfolio
        Cookbook, section 10.3, Goldfarb and Iyengar 2003): ``eigenvalues`` are those of
        ``H = G^(-1/2) Q G^(-1/2) = V diag(lambda) V'`` and ``transform`` is
        ``diag(sqrt(lambda)) V' G^(1/2)``, so ``w = transform @ y``. Eq. 10.13 bounds the
        worst-case *variance* ``t1`` with ``s <= 1/lambda_max``, ``(s, tau, radius) in Qr``
        and ``(1 - s lambda_i, u_i, w_i) in Qr``; scaling ``s = sigma/phi``, ``tau =
        phi tau'``, ``u = phi u'`` and ``t1 = phi^2`` makes it homogeneous in ``phi``:

        - ``tau' + sum(u') <= phi`` and ``lambda_max sigma <= phi``;
        - ``sigma tau' >= radius^2`` and ``(phi - lambda_i sigma) u'_i >= w_i^2``.
        """
        k = len(eigenvalues)
        phi = self.model.variable(1, mf.Domain.greaterThan(0.0))
        sigma = self.model.variable(1, mf.Domain.greaterThan(0.0))
        tau = self.model.variable(1, mf.Domain.greaterThan(0.0))
        u = self.model.variable(k, mf.Domain.greaterThan(0.0))
        w = mf.Expr.mul(mf.Matrix.dense(transform), exposure)
        self.model.constraint(mf.Expr.sub(phi, mf.Expr.add(tau, mf.Expr.sum(u))), mf.Domain.greaterThan(0.0))
        self.model.constraint(
            mf.Expr.sub(phi, mf.Expr.mul(float(np.max(eigenvalues)), sigma)), mf.Domain.greaterThan(0.0)
        )
        self.model.constraint(mf.Expr.vstack([mf.Expr.mul(0.5, sigma), tau, radius]), mf.Domain.inRotatedQCone())
        slack = mf.Expr.mul(
            0.5, mf.Expr.sub(mf.Expr.repeat(phi, k, 0), mf.Expr.mulElm(eigenvalues, mf.Expr.repeat(sigma, k, 0)))
        )
        self.model.constraint(mf.Expr.hstack([slack, u, w]), mf.Domain.inRotatedQCone())
        return phi

    def risk_vector(self) -> mf.Expression:
        """Expression whose Euclidean norm is the portfolio volatility (see ``RiskModel._risk_vector``)."""
        return self.cached("risk_vector", lambda: self.risk_model._risk_vector(self))

    def volatility(self) -> mf.Variable:
        """Variable ``t`` with ``t >= volatility``: ``(t, risk_vector) in Q``."""

        def build() -> mf.Variable:
            """Create ``t`` and its quadratic cone."""
            t = self.model.variable(self.name("volatility"), 1, mf.Domain.greaterThan(0.0))
            self.model.constraint(mf.Expr.vstack(t, self.risk_vector()), mf.Domain.inQCone())
            return t

        return self.cached("volatility", build)

    def variance(self) -> mf.Variable:
        """Variable ``v`` with ``v >= variance``: ``(v, 1/2, risk_vector) in Qr``."""

        def build() -> mf.Variable:
            """Create ``v`` and its rotated quadratic cone."""
            v = self.model.variable(self.name("variance"), 1, mf.Domain.greaterThan(0.0))
            self.model.constraint(
                mf.Expr.vstack([v, mf.Expr.constTerm(0.5), self.risk_vector()]),
                mf.Domain.inRotatedQCone(),
            )
            return v

        return self.cached("variance", build)

    def log_weights(self) -> mf.Variable:
        """Variable ``t`` with ``t_i <= log(w_i)``: ``(w_i, 1, t_i) in Kexp``, so ``w > 0``."""
        return self._log_of(self.weights, "log_weights")

    def log_abs_weights(self, signs: NDArray[np.float64] | None) -> mf.Variable:
        """Variable ``t`` with ``t_i <= log|w_i|``, for weights of the given or of any signs.

        - ``signs`` an array of ``+1``/``-1``: ``(s_i w_i, 1, t_i) in Kexp``, which keeps
          every weight in that orthant (MOSEK Portfolio Cookbook, eq. 9.8).
        - ``signs`` is ``None``: ``|w_i| = long_i + short_i`` through
          :meth:`position_indicator`, so each asset is long or short and the binaries
          choose which (eq. 9.9). Needs bounds declared by :meth:`declare_bounds`.
        """
        if signs is not None:
            oriented = mf.Expr.mulElm(signs, self.weights)
            return self._log_of(oriented, "log_abs_weights:" + ",".join(f"{s:+.0f}" for s in signs))
        long, short, _, _ = self.position_indicator("risk_budgeting(signs='auto')")
        return self._log_of(mf.Expr.add(long, short), "log_abs_weights:auto")

    def _log_of(self, magnitude: mf.Expression, key: str) -> mf.Variable:
        """Variable ``t`` with ``t_i <= log(magnitude_i)``: one exponential cone per asset, cached by ``key``."""

        def build() -> mf.Variable:
            """Create ``t`` and one exponential cone per asset."""
            n = len(self.assets)
            t = self.model.variable(n, mf.Domain.unbounded())
            ones = mf.Expr.constTerm(n, 1.0)
            self.model.constraint(mf.Expr.hstack(magnitude, ones, t), mf.Domain.inPExpCone())
            return t

        return self.cached(key, build)

    def mixture_cgf(
        self,
        means: NDArray[np.float64],
        factors: list[NDArray[np.float64]],
        probabilities: NDArray[np.float64],
        risk_aversion: float,
    ) -> mf.Variable:
        """Variable ``z`` bounding the cumulant generating function of a Gaussian-mixture return.

        ``z >= log sum_k p_k exp(-d mu_k' w + d^2 w' S_k w / 2)`` with ``S_k = G_k G_k'``
        and ``d = risk_aversion`` (MOSEK Portfolio Cookbook, eq. 8.29): ``sum_k p_k u_k <= 1``,
        ``(u_k, 1, -d mu_k' w + d^2 q_k - z) in Kexp`` and ``(q_k, 1, G_k' w) in Qr``, so
        ``q_k >= w' S_k w / 2``. Built once per risk aversion; the ``q_k`` are shared.
        """

        def build() -> mf.Variable:
            """Create ``z``, the ``u_k`` and one exponential cone per component."""
            z = self.model.variable(1, mf.Domain.unbounded())
            u = self.model.variable(len(probabilities), mf.Domain.greaterThan(0.0))
            self.model.constraint(mf.Expr.dot(probabilities, u), mf.Domain.lessThan(1.0))
            for k, (mu, g) in enumerate(zip(means, factors, strict=True)):
                q = self.cached(f"mixture_quadratic:{k}", lambda g=g: self._half_square(g))
                exponent = mf.Expr.sub(
                    mf.Expr.add(
                        mf.Expr.mul(-risk_aversion, self.expected_return(mu)),
                        mf.Expr.mul(risk_aversion**2, q),
                    ),
                    z,
                )
                self.model.constraint(
                    mf.Expr.vstack([u.index(k), mf.Expr.constTerm(1.0), exponent]), mf.Domain.inPExpCone()
                )
            return z

        return self.cached(f"mixture_cgf:{risk_aversion!r}", build)

    def _half_square(self, g: NDArray[np.float64]) -> mf.Variable:
        """New variable ``q >= ||G' w||^2 / 2``: ``(q, 1, G' w) in Qr``."""
        q = self.model.variable(1, mf.Domain.greaterThan(0.0))
        quad = mf.Expr.mul(mf.Matrix.dense(g.T), self.weights)
        self.model.constraint(mf.Expr.vstack([q, mf.Expr.constTerm(1.0), quad]), mf.Domain.inRotatedQCone())
        return q

    def mixture_evar(
        self,
        means: NDArray[np.float64],
        factors: list[NDArray[np.float64]],
        probabilities: NDArray[np.float64],
        confidence: float,
    ) -> mf.Expression:
        """Scalar expression bounding the EVaR of a Gaussian-mixture return from above.

        ``EVaR = inf_{t > 0} t K(-1/t) - t log(1 - confidence)``, with ``K`` the cumulant
        generating function of the portfolio return (MOSEK Portfolio Cookbook, eq. 8.34):
        ``sum_k p_k u_k <= t``, ``(u_k, t, -mu_k' w + q_k - z) in Kexp`` and
        ``(q_k, t, G_k' w) in Qr``. The last is the perspective ``q_k >= w' S_k w / (2 t)``
        that eq. 8.33 needs (the cookbook prints ``(q_k, 1, G_k' w)``). Minimised over
        ``z``, ``t``, ``u`` and ``q`` it equals the EVaR; as an upper bound it caps it.
        Built once per confidence level.
        """

        def build() -> mf.Expression:
            """Create ``z``, ``t``, the ``u_k`` and ``q_k`` and their cones."""
            z = self.model.variable(1, mf.Domain.unbounded())
            t = self.model.variable(1, mf.Domain.greaterThan(0.0))
            u = self.model.variable(len(probabilities), mf.Domain.greaterThan(0.0))
            self.model.constraint(mf.Expr.sub(mf.Expr.dot(probabilities, u), t), mf.Domain.lessThan(0.0))
            for k, (mu, g) in enumerate(zip(means, factors, strict=True)):
                q = self.model.variable(1, mf.Domain.greaterThan(0.0))
                quad = mf.Expr.mul(mf.Matrix.dense(g.T), self.weights)
                self.model.constraint(mf.Expr.vstack([q, t, quad]), mf.Domain.inRotatedQCone())
                exponent = mf.Expr.sub(mf.Expr.sub(q, self.expected_return(mu)), z)
                self.model.constraint(mf.Expr.vstack([u.index(k), t, exponent]), mf.Domain.inPExpCone())
            return mf.Expr.add(z, mf.Expr.mul(-np.log1p(-confidence), t))

        return self.cached(f"mixture_evar:{confidence!r}", build)

    def cap_volatility(self, limit: float | mf.Parameter) -> None:
        """Add ``volatility <= limit``: ``(limit, risk_vector) in Q``; ``limit`` may be a parameter."""
        risk_model = self.risk_model

        def gradient(w: NDArray[np.float64]) -> NDArray[np.float64]:
            """``Sigma w / sigma(w)``, the volatility's gradient (under the nominal covariance)."""
            return (risk_model.covariance() @ w / risk_model.volatility(w))[None, :]

        self.cap_norm(self.risk_vector(), limit, gradient)

    def active_risk_vector(self, benchmark: NDArray[np.float64]) -> mf.Expression:
        """Affine expression whose norm is the tracking error against ``benchmark`` (aligned weights)."""
        key = f"active_risk_vector:{benchmark.tobytes().hex()}"
        return self.cached(key, lambda: self.risk_model._active_risk_vector(self, benchmark))

    def tracking_error(self, benchmark: NDArray[np.float64]) -> mf.Variable:
        """Variable ``t`` with ``t >= sigma(w - w_bm)``: ``(t, active_risk_vector) in Q``."""

        def build() -> mf.Variable:
            """Create ``t`` and its quadratic cone."""
            t = self.model.variable(1, mf.Domain.greaterThan(0.0))
            self.model.constraint(mf.Expr.vstack(t, self.active_risk_vector(benchmark)), mf.Domain.inQCone())
            return t

        return self.cached(f"tracking_error:{benchmark.tobytes().hex()}", build)

    def cap_tracking_error(self, benchmark: NDArray[np.float64], limit: float) -> None:
        """Add ``sigma(w - w_bm) <= limit``: ``(limit, active_risk_vector) in Q``."""
        risk_model = self.risk_model

        def gradient(w: NDArray[np.float64]) -> NDArray[np.float64]:
            """``Sigma (w - w_bm) / sigma(w - w_bm)``, the tracking error's gradient."""
            return (risk_model.covariance() @ (w - benchmark) / risk_model.tracking_error(w, benchmark))[None, :]

        self.cap_norm(self.active_risk_vector(benchmark), limit, gradient)

    def cap_norm(self, expr: mf.Expression, limit: float | mf.Parameter, gradient: Gradient | None = None) -> None:
        """Add ``||expr|| <= limit``: ``(limit, expr) in Q``; ``limit`` may be a parameter.

        In a homogenised problem the bound is ``limit * z`` (see :meth:`homogenise`).
        """
        if isinstance(limit, mf.Parameter):
            bound: mf.Expression = limit
        elif self.scale is not None:
            bound = mf.Expr.mul(float(limit), self.scale)
        else:
            bound = mf.Expr.constTerm(limit)
        self.limit(mf.Expr.vstack([bound, expr]), mf.Domain.inQCone(), "cone", gradient=gradient)

    def cvar(
        self, returns: NDArray[np.float64], probabilities: NDArray[np.float64], confidence: float
    ) -> mf.Expression:
        """Scalar expression bounding the conditional value at risk of the loss ``-R w`` from above.

        Rockafellar and Uryasev's linear form (MOSEK Portfolio Cookbook, eq. 8.14):
        ``t + p' u / (1 - confidence)`` with ``u >= 0`` and ``u >= -R w - t``. Minimised
        over ``t`` and ``u`` it equals the CVaR; as an upper bound it caps the CVaR. One
        set of variables per confidence level, shared by objectives and limits.
        """

        def build() -> mf.Expression:
            """The tail mean of the scenario losses ``-R w``."""
            return self._tail_mean(mf.Expr.neg(self.scenario_returns(returns)), probabilities, confidence)

        return self.cached(f"cvar:{confidence!r}", build)

    def dual_norm(self, norm: str) -> mf.Expression:
        """Scalar bound on the dual of ``norm`` applied to the weights, built once per norm.

        The dual of ``"l1"`` is the largest ``|w_i|`` (linear, from :meth:`gross`), of
        ``"linf"`` the sum ``sum |w_i|`` and of ``"l2"`` the Euclidean norm (a quadratic
        cone). A Wasserstein ball in ``norm`` around the scenarios moves the CVaR by the
        radius times this (see :meth:`robust_cvar`).
        """

        def build() -> mf.Expression:
            """The dual norm's bound for ``norm``."""
            if norm == "linf":
                return mf.Expr.sum(self.gross())
            if norm == "l2":
                return self.norm(self.weights)
            largest = self.model.variable(1, mf.Domain.greaterThan(0.0))
            size = len(self.assets)
            self.model.constraint(
                mf.Expr.sub(mf.Expr.repeat(largest, size, 0), self.gross()), mf.Domain.greaterThan(0.0)
            )
            return largest

        return self.cached(f"dual_norm:{norm}", build)

    def robust_cvar(
        self,
        returns: NDArray[np.float64],
        probabilities: NDArray[np.float64],
        confidence: float,
        radius: float,
        norm: str,
    ) -> mf.Expression:
        """Scalar bound on the worst CVaR over a Wasserstein ball of ``radius`` around the scenarios.

        With the asset returns unbounded, the worst case is the scenarios' CVaR plus
        ``radius * ||w||_* / (1 - confidence)``, ``||.||_*`` the dual of the ball's
        ``norm`` (Mohajerin Esfahani and Kuhn 2018, the CVaR loss being piecewise linear
        with slopes ``0`` and ``-w / (1 - confidence)``). Built from :meth:`cvar` and
        :meth:`dual_norm`, so it shares their variables.
        """
        nominal = self.cvar(returns, probabilities, confidence)
        if radius == 0.0:
            return nominal
        return mf.Expr.add(nominal, mf.Expr.mul(radius / (1.0 - confidence), self.dual_norm(norm)))

    def _tail_mean(self, losses: mf.Expression, probabilities: NDArray[np.float64], confidence: float) -> mf.Expression:
        """Rockafellar-Uryasev bound ``t + p' u / (1 - confidence)``, ``u >= 0``, ``u >= losses - t``.

        Minimised over ``t`` and ``u`` it is the mean of ``losses`` over their worst
        ``1 - confidence`` of probability; it is increasing in every loss.
        """
        size = probabilities.size
        t = self.model.variable(1)
        u = self.model.variable(size, mf.Domain.greaterThan(0.0))
        excess = mf.Expr.sub(losses, mf.Expr.repeat(t, size, 0))
        self.model.constraint(mf.Expr.sub(u, excess), mf.Domain.greaterThan(0.0))
        tail = mf.Expr.mul(1.0 / (1.0 - confidence), mf.Expr.dot(probabilities, u))
        return mf.Expr.add(t, tail)

    def semi_deviation(
        self, returns: NDArray[np.float64], probabilities: NDArray[np.float64], target: float | None
    ) -> mf.Variable:
        """Variable ``s`` with ``s >= sqrt(sum_k p_k max(tau - r_k' w, 0)^2)``: the downside deviation.

        ``tau`` is ``target``, or the portfolio's mean ``p' R w`` when ``target`` is
        ``None`` (MOSEK Portfolio Cookbook, section 8.1.2, lower partial moment of order
        two). The shortfalls ``u >= tau - R w``, ``u >= 0`` enter a quadratic cone
        ``(s, diag(sqrt(p)) u) in Q``. One set of variables per target, shared by
        objectives and limits.

        Below the mean, ``tau - R w = -(R - 1 m') w`` with ``m = R' p`` a constant, as in
        :meth:`mad`: ``T x n`` nonzeros rather than ``T^2 x n`` from repeating ``p' R w``
        in every row, and a cash position, the same in every scenario, cancels (#138).
        """

        def build() -> mf.Variable:
            """Create the bound ``s`` and the cone over the shared shortfalls."""
            u = self._shortfalls(returns, probabilities, target)
            s = self.model.variable(1, mf.Domain.greaterThan(0.0))
            weighted = mf.Expr.mulElm(np.sqrt(probabilities), u)
            self.model.constraint(mf.Expr.vstack(s, weighted), mf.Domain.inQCone())
            return s

        return self.cached(f"semi_deviation:{target!r}", build)

    def _shortfalls(
        self, returns: NDArray[np.float64], probabilities: NDArray[np.float64], target: float | None
    ) -> mf.Variable:
        """Variables ``u >= tau - R w``, ``u >= 0``: the scenario shortfalls below ``target`` (or the mean).

        Shared by :meth:`semi_deviation` and :meth:`lower_partial_moment`, one set per
        target. Below the mean, ``tau - R w = -(R - 1 m') w`` with ``m = R' p`` a constant
        (#138): ``T x n`` nonzeros, and a cash position cancels.
        """

        def build() -> mf.Variable:
            """Create ``u`` and its linear constraint."""
            t = returns.shape[0]
            if target is None:
                centred = returns - probabilities @ returns
                shortfall = mf.Expr.neg(mf.Expr.mul(mf.Matrix.dense(centred), self.weights))
            else:
                shortfall = mf.Expr.sub(mf.Expr.constTerm(t, target), self.scenario_returns(returns))
            u = self.model.variable(t, mf.Domain.greaterThan(0.0))
            self.model.constraint(mf.Expr.sub(u, shortfall), mf.Domain.greaterThan(0.0))
            return u

        return self.cached(f"shortfalls:{target!r}", build)

    def lower_partial_moment(
        self, returns: NDArray[np.float64], probabilities: NDArray[np.float64], target: float | None
    ) -> mf.Expression:
        """Scalar expression ``p' u`` bounding the expected shortfall ``sum_s p_s max(tau - r_s' w, 0)`` from above.

        The first lower partial moment (MOSEK Portfolio Cookbook, section 8.1.2), on the
        shortfalls of :meth:`_shortfalls`. Linear; one per target.
        """

        def build() -> mf.Expression:
            """The probability-weighted shortfalls."""
            return mf.Expr.dot(probabilities, self._shortfalls(returns, probabilities, target))

        return self.cached(f"lower_partial_moment:{target!r}", build)

    def worst_realization(self, returns: NDArray[np.float64]) -> mf.Variable:
        """Variable ``v >= -r_s' w`` for every scenario: the worst loss (minimax). Linear; built once."""

        def build() -> mf.Variable:
            """Create ``v`` above every scenario's loss."""
            v = self.model.variable(1, mf.Domain.unbounded())
            losses = mf.Expr.neg(self.scenario_returns(returns))
            above = mf.Expr.sub(mf.Expr.repeat(v, returns.shape[0], 0), losses)
            self.model.constraint(above, mf.Domain.greaterThan(0.0))
            return v

        return self.cached("worst_realization", build)

    def gini(self, returns: NDArray[np.float64]) -> mf.Expression:
        """Scalar expression bounding the Gini mean difference of equally likely scenarios from above.

        With probabilities ``1/T`` the measure ``sum_{s,k} |(r_s - r_k)' w| / T^2`` is the
        ordered weighted average ``sum_i c_i x_(i)`` of the sorted scenario returns,
        ``c_i = 2 (2 i - T - 1) / T^2``, built by :meth:`_sorted_gini` in
        ``O(T log^2 T)`` rows. A cash position, the same in every scenario, cancels.
        Linear; built once.
        """
        return self.cached("gini", lambda: self._sorted_gini(returns))

    def _sorted_gini(self, returns: NDArray[np.float64]) -> mf.Expression:
        """The ordered weighted average of the scenario returns through a relaxed sorting network.

        Batcher's merge-exchange network (:func:`_sorting_network`) sorts ``x = R w``
        ascending. Each comparator ``(i, j)`` is relaxed to ``hi >= x_i``, ``hi >= x_j``,
        ``lo + hi = x_i + x_j``, with ``hi`` going to the upper position ``j``. The
        weights ``c_i`` increase with the position, so for any fixed ``x`` the smallest
        ``sum_i c_i y_i`` over the relaxation is attained with ``hi = max`` (exact
        sorting) and equals the ordered weighted average: minimising or capping the
        expression makes it exact. ``3`` rows and ``2`` variables per comparator, plus
        ``T`` rows for ``x = R w``.
        """
        t = returns.shape[0]
        network = _sorting_network(t)
        size = t + 2 * len(network)
        values = self.model.variable(size, mf.Domain.unbounded())  # x, then (lo, hi) per comparator
        self.model.constraint(
            mf.Expr.sub(values.slice(0, t), mf.Expr.mul(mf.Matrix.dense(returns), self.weights)),
            mf.Domain.equalsTo(0.0),
        )
        position = list(range(t))  # where each position's current value lives in ``values``
        upper_rows: list[tuple[int, int]] = []  # hi - a >= 0, as (hi, a)
        sum_rows: list[tuple[int, int, int, int]] = []  # lo + hi - a - b = 0
        for c, (i, j) in enumerate(network):
            lo, hi = t + 2 * c, t + 2 * c + 1
            a, b = position[i], position[j]
            upper_rows += [(hi, a), (hi, b)]
            sum_rows.append((lo, hi, a, b))
            position[i], position[j] = lo, hi
        if network:
            self.model.constraint(_difference_rows(upper_rows, size, values), mf.Domain.greaterThan(0.0))
            self.model.constraint(_sum_rows(sum_rows, size, values), mf.Domain.equalsTo(0.0))
        weights = 2.0 * (2.0 * np.arange(1, t + 1) - t - 1) / t**2
        return mf.Expr.dot(weights, values.pick(position))

    def _scenario_absolute(self, expr: mf.Expression, size: int) -> mf.Variable:
        """New variable ``a`` with ``a >= |expr|`` elementwise, for a per-scenario ``expr``."""
        a = self.model.variable(size, mf.Domain.greaterThan(0.0))
        self.model.constraint(mf.Expr.sub(a, expr), mf.Domain.greaterThan(0.0))
        self.model.constraint(mf.Expr.add(a, expr), mf.Domain.greaterThan(0.0))
        return a

    def mad(self, centred: NDArray[np.float64], probabilities: NDArray[np.float64]) -> mf.Expression:
        """Scalar expression bounding the mean absolute deviation ``sum_s p_s |(r_s - m)' w|`` from above.

        ``centred`` is the scenario matrix minus its probability-weighted mean ``m``, so
        a cash position, the same in every scenario, cancels. Linear: ``p' a`` with
        ``a >= |(R - m) w|`` (MOSEK Portfolio Cookbook, section 8.1.1.3, with ``q`` the mean).
        """

        def build() -> mf.Expression:
            """Create the absolute deviations and their two linear constraints."""
            deviation = mf.Expr.mul(mf.Matrix.dense(centred), self.weights)
            return mf.Expr.dot(probabilities, self._scenario_absolute(deviation, centred.shape[0]))

        return self.cached("mad", build)

    def _active_returns(self, returns: NDArray[np.float64], benchmark: NDArray[np.float64]) -> mf.Expression:
        """The active return ``R w - R w_bm`` in every scenario (a cash position earns its rate)."""
        return mf.Expr.sub(self.scenario_returns(returns), returns @ benchmark)

    def absolute_tracking_error(
        self, returns: NDArray[np.float64], probabilities: NDArray[np.float64], benchmark: NDArray[np.float64]
    ) -> mf.Expression:
        """Scalar expression bounding ``sum_s p_s |r_s' (w - w_bm)|`` from above.

        The mean absolute active return (MOSEK Portfolio Cookbook, section 7.4.3, eq.
        7.3): ``p' a`` with ``a >= |R w - R w_bm|``. Linear; one set of variables per
        benchmark, shared by objectives and limits.
        """

        def build() -> mf.Expression:
            """Create the absolute active returns and their two linear constraints."""
            active = self._active_returns(returns, benchmark)
            return mf.Expr.dot(probabilities, self._scenario_absolute(active, returns.shape[0]))

        return self.cached(f"absolute_tracking_error:{benchmark.tobytes().hex()}", build)

    def downside_tracking_error(
        self, returns: NDArray[np.float64], probabilities: NDArray[np.float64], benchmark: NDArray[np.float64]
    ) -> mf.Expression:
        """Scalar expression bounding ``sum_s p_s max(-r_s' (w - w_bm), 0)`` from above.

        The first lower partial moment of the active return (MOSEK Portfolio Cookbook,
        section 7.4.3, eq. 7.4): ``p' u`` with ``u >= R w_bm - R w`` and ``u >= 0``.
        Linear; one set of variables per benchmark, shared by objectives and limits.
        """

        def build() -> mf.Expression:
            """Create the shortfalls below the benchmark and their linear constraint."""
            u = self.model.variable(returns.shape[0], mf.Domain.greaterThan(0.0))
            self.model.constraint(mf.Expr.add(u, self._active_returns(returns, benchmark)), mf.Domain.greaterThan(0.0))
            return mf.Expr.dot(probabilities, u)

        return self.cached(f"downside_tracking_error:{benchmark.tobytes().hex()}", build)

    def drawdowns(self, returns: NDArray[np.float64]) -> mf.Expression:
        """Expression ``u - x`` bounding the drawdown of every period of the cumulative return path from above.

        The rows of ``returns`` are periods in time order. The path is
        ``x_k = sum_{s <= k} r_s' w`` (summed, not compounded), starting from
        ``x_0 = 0``, and a cash position earns ``rate * cash`` each period. MOSEK
        Modeling Cookbook, section 2.2.7, eq. 2.13: running maxima ``u`` with
        ``u_1 >= 0``, ``u_k >= u_{k-1}`` and ``u_k >= x_k``. Any feasible ``u`` lies
        above the true running maximum, so ``u_k - x_k`` is at least the drawdown in
        period ``k``; every measure built on it (maximum, mean, tail mean, root mean
        square, entropic) increases with each entry, so minimising or capping it makes
        the bound exact. Linear; built once and shared by all drawdown measures.
        """

        def build() -> mf.Expression:
            """Create the running maxima ``u`` and their linear constraints."""
            t = returns.shape[0]
            path = mf.Expr.mul(mf.Matrix.dense(np.cumsum(returns, axis=0)), self.weights)
            if self.cash is not None:
                periods = self.cash_rate * np.arange(1.0, t + 1.0)
                path = mf.Expr.add(path, mf.Expr.mulElm(periods, mf.Expr.repeat(self.cash, t, 0)))
            u = self.model.variable(t, mf.Domain.unbounded())
            self.model.constraint(u.index(0), mf.Domain.greaterThan(0.0))
            if t > 1:
                self.model.constraint(mf.Expr.sub(u.slice(1, t), u.slice(0, t - 1)), mf.Domain.greaterThan(0.0))
            gaps = mf.Expr.sub(u, path)
            self.model.constraint(gaps, mf.Domain.greaterThan(0.0))
            return gaps

        return self.cached("drawdowns", build)

    def drawdown(self, returns: NDArray[np.float64]) -> mf.Variable:
        """Variable ``d`` bounding the maximum drawdown from above: ``d >= u_k - x_k`` (see :meth:`drawdowns`)."""

        def build() -> mf.Variable:
            """Create ``d`` above every period's drawdown."""
            d = self.model.variable(1, mf.Domain.greaterThan(0.0))
            excess = mf.Expr.sub(self.drawdowns(returns), mf.Expr.repeat(d, returns.shape[0], 0))
            self.model.constraint(excess, mf.Domain.lessThan(0.0))
            return d

        return self.cached("drawdown", build)

    def average_drawdown(self, returns: NDArray[np.float64]) -> mf.Expression:
        """Scalar expression bounding the mean drawdown over the periods from above (linear)."""

        def build() -> mf.Expression:
            """The mean of the per-period drawdown bounds."""
            return mf.Expr.mul(1.0 / returns.shape[0], mf.Expr.sum(self.drawdowns(returns)))

        return self.cached("average_drawdown", build)

    def cdar(self, returns: NDArray[np.float64], confidence: float) -> mf.Expression:
        """Scalar expression bounding the conditional drawdown at risk from above.

        The mean of the worst ``1 - confidence`` of the periods' drawdowns, each period
        weighted ``1 / T``: Rockafellar-Uryasev on the drawdowns (Chekhlov, Uryasev and
        Zabarankin 2005). Linear; one set of variables per confidence level.
        """

        def build() -> mf.Expression:
            """The tail mean of the drawdowns."""
            t = returns.shape[0]
            return self._tail_mean(self.drawdowns(returns), np.full(t, 1.0 / t), confidence)

        return self.cached(f"cdar:{confidence!r}", build)

    def ulcer_index(self, returns: NDArray[np.float64]) -> mf.Variable:
        """Variable ``s >= sqrt(sum_k d_k^2 / T)``: the root mean square drawdown, one quadratic cone."""

        def build() -> mf.Variable:
            """Create ``s`` and the cone ``(s, d / sqrt(T)) in Q``."""
            t = returns.shape[0]
            s = self.model.variable(1, mf.Domain.greaterThan(0.0))
            scaled = mf.Expr.mul(1.0 / math.sqrt(t), self.drawdowns(returns))
            self.model.constraint(mf.Expr.vstack(s, scaled), mf.Domain.inQCone())
            return s

        return self.cached("ulcer_index", build)

    def edar(self, returns: NDArray[np.float64], confidence: float) -> mf.Expression:
        """Scalar expression bounding the entropic drawdown at risk from above.

        The EVaR of the periods' drawdowns, each weighted ``1 / T`` (one exponential
        cone per period; see :meth:`evar`). One set of variables per confidence level.
        """

        def build() -> mf.Expression:
            """The entropic bound on the drawdowns."""
            t = returns.shape[0]
            return self._entropic(self.drawdowns(returns), np.full(t, 1.0 / t), confidence)

        return self.cached(f"edar:{confidence!r}", build)

    def alpha_shortfall(
        self, returns: NDArray[np.float64], probabilities: NDArray[np.float64], alpha: float
    ) -> mf.Expression:
        """Scalar expression bounding the alpha-shortfall of the return ``R w`` from above.

        ``min_q alpha (p' R w - q) + p' max(q - R w, 0)`` (MOSEK Portfolio Cookbook,
        eq. 8.4): linear, with ``q`` free and ``s >= q - R w``, ``s >= 0``. Minimised over
        ``q`` and ``s`` it equals the alpha-shortfall; one set of variables per ``alpha``.
        """

        def build() -> mf.Expression:
            """Create ``q``, the shortfalls ``s`` and their linear constraints."""
            t = returns.shape[0]
            q = self.model.variable(1)
            s = self.model.variable(t, mf.Domain.greaterThan(0.0))
            portfolio = self.scenario_returns(returns)
            below = mf.Expr.sub(mf.Expr.repeat(q, t, 0), portfolio)
            self.model.constraint(mf.Expr.sub(s, below), mf.Domain.greaterThan(0.0))
            mean_excess = mf.Expr.sub(mf.Expr.dot(probabilities, portfolio), q)
            return mf.Expr.add(mf.Expr.mul(alpha, mean_excess), mf.Expr.dot(probabilities, s))

        return self.cached(f"alpha_shortfall:{alpha!r}", build)

    def huber(
        self, returns: NDArray[np.float64], probabilities: NDArray[np.float64], threshold: float
    ) -> mf.Expression:
        """Scalar expression bounding the Huber risk of the return ``R w`` from above.

        ``min_q sum_s p_s h(r_s' w - q)`` with ``h(y) = min_u u^2 + 2 c |y - u|`` (MOSEK
        Portfolio Cookbook, eq. 8.8): ``||diag(sqrt(p)) u||^2`` through a rotated
        quadratic cone plus ``2 c p' a`` with ``a >= |R w - q - u|``. One set of
        variables per threshold ``c``.
        """

        def build() -> mf.Expression:
            """Create ``q``, the quadratic parts ``u``, the linear parts ``a`` and the cone."""
            t = returns.shape[0]
            q = self.model.variable(1)
            u = self.model.variable(t)
            residual = mf.Expr.sub(mf.Expr.sub(self.scenario_returns(returns), mf.Expr.repeat(q, t, 0)), u)
            a = self._scenario_absolute(residual, t)
            quadratic = self.squared_norm(mf.Expr.mulElm(np.sqrt(probabilities), u))
            return mf.Expr.add(quadratic, mf.Expr.mul(2.0 * threshold, mf.Expr.dot(probabilities, a)))

        return self.cached(f"huber:{threshold!r}", build)

    def evar(
        self, returns: NDArray[np.float64], probabilities: NDArray[np.float64], confidence: float
    ) -> mf.Expression:
        """Scalar expression bounding the entropic value at risk of the loss ``-R w`` from above.

        The EVaR is ``inf_{z > 0} z (log sum_s p_s exp(L_s / z) - log(1 - confidence))``
        (MOSEK Portfolio Cookbook, section 8.2.3). Its conic form is ``t + z log(1 / (1 -
        confidence))`` with ``sum_s p_s u_s <= z`` and ``(u_s, z, L_s - t) in Kexp``, one
        exponential cone per scenario. Minimised over ``t``, ``z`` and ``u`` it equals the
        EVaR; as an upper bound it caps the EVaR. Scenarios of probability zero are left
        out. One set of variables per confidence level, shared by objectives and limits.
        """

        def build() -> mf.Expression:
            """The entropic bound on the losses of the scenarios with positive probability."""
            keep = probabilities > 0
            losses = mf.Expr.neg(self.scenario_returns(returns[keep]))
            return self._entropic(losses, probabilities[keep], confidence)

        return self.cached(f"evar:{confidence!r}", build)

    def _entropic(self, losses: mf.Expression, probabilities: NDArray[np.float64], confidence: float) -> mf.Expression:
        """Conic entropic bound ``t + z log(1 / (1 - confidence))`` on ``losses`` (positive probabilities).

        ``sum_s p_s u_s <= z`` and ``(u_s, z, L_s - t) in Kexp``, one exponential cone per
        entry (MOSEK Portfolio Cookbook, section 8.2.3); increasing in every loss.
        """
        size = probabilities.size
        t = self.model.variable(1)
        z = self.model.variable(1, mf.Domain.greaterThan(0.0))
        u = self.model.variable(size, mf.Domain.greaterThan(0.0))
        shifted = mf.Expr.sub(losses, mf.Expr.repeat(t, size, 0))
        self.model.constraint(mf.Expr.hstack(u, mf.Expr.repeat(z, size, 0), shifted), mf.Domain.inPExpCone())
        self.model.constraint(mf.Expr.sub(z, mf.Expr.dot(probabilities, u)), mf.Domain.greaterThan(0.0))
        return mf.Expr.add(t, mf.Expr.mul(-math.log(1.0 - confidence), z))


def _sorting_network(n: int) -> list[tuple[int, int]]:
    """Comparators ``(i, j)``, ``i < j``, of Batcher's merge exchange sort of ``n`` items (ascending).

    Knuth, *The Art of Computer Programming* 3, section 5.2.2, Algorithm M: about
    ``n log2(n)^2 / 4`` comparators, for any ``n``.
    """
    comparators: list[tuple[int, int]] = []
    if n < 2:
        return comparators
    t = math.ceil(math.log2(n))
    p = 1 << (t - 1)
    while p > 0:
        q, r, d = 1 << (t - 1), 0, p
        while True:
            comparators += [(i, i + d) for i in range(n - d) if i & p == r]
            if q == p:
                break
            d, q, r = q - p, q >> 1, p
        p >>= 1
    return comparators


def _difference_rows(rows: list[tuple[int, int]], size: int, values: mf.Variable) -> mf.Expression:
    """The expressions ``values[hi] - values[a]``, one per ``(hi, a)``."""
    index = np.array(rows, dtype=np.int64)
    count = index.shape[0]
    subi = np.repeat(np.arange(count), 2)
    subj = index.ravel()
    val = np.tile([1.0, -1.0], count)
    return mf.Expr.mul(mf.Matrix.sparse(count, size, subi.tolist(), subj.tolist(), val.tolist()), values)


def _sum_rows(rows: list[tuple[int, int, int, int]], size: int, values: mf.Variable) -> mf.Expression:
    """The expressions ``lo + hi - a - b``, one per comparator."""
    index = np.array(rows, dtype=np.int64)
    count = index.shape[0]
    subi = np.repeat(np.arange(count), 4)
    subj = index.ravel()
    val = np.tile([1.0, 1.0, -1.0, -1.0], count)
    return mf.Expr.mul(mf.Matrix.sparse(count, size, subi.tolist(), subj.tolist(), val.tolist()), values)


def relative_entropy(model: mf.Model, posterior: mf.Variable, prior: NDArray[np.float64]) -> mf.Expression:
    """Scalar bound on ``sum_s q_s log(q_s / p_s)`` for the variable ``q`` and positive constants ``p``.

    One exponential cone per entry: ``(p_s, q_s, -t_s) in Kexp`` means ``p_s >= q_s
    exp(-t_s / q_s)``, that is ``t_s >= q_s log(q_s / p_s)`` (MOSEK Modeling Cookbook,
    section 5.2.6); the bound is ``sum_s t_s``. Used by ``estimate.entropy_pooling``,
    which is not a portfolio problem and so builds its own ``model``.
    """
    size = prior.size
    t = model.variable(size)
    model.constraint(
        mf.Expr.hstack(mf.Expr.constTerm(prior), posterior, mf.Expr.neg(t)),
        mf.Domain.inPExpCone(),
    )
    return mf.Expr.sum(t)
