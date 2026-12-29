# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Internal optimisation context shared by risk models, objectives and constraints.

This module and ``RiskModel._risk_vector`` are the only places that know about cones.
Everything a user touches (``risk``, ``objective``, ``constraint``, ``optimize``) is
expressed in portfolio terms.
"""

from __future__ import annotations

import logging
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
    from mofinopt._problem import Problem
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


def align(values: Vector, assets: Labels, name: str, *, finite: bool = False) -> NDArray[np.float64]:
    """Return ``values`` as a float array ordered like ``assets``.

    A mapping (``{"AAPL": 0.05, ...}``, or anything with ``keys()`` such as a
    ``pd.Series``) is matched by label and must cover exactly the same assets; an
    array is taken positionally and must have one entry per asset. ``finite`` refuses
    NaN and infinite entries; leave it off where infinity is meaningful (open bounds).

    Raises:
        ValueError: If labels are missing or unexpected, the length is wrong, or an
            entry is not finite although ``finite`` asks for it.

    """
    if is_mapping(values):
        mapping = as_dict(values)
        check_labels(mapping, assets, name)
        array = np.array([mapping[asset] for asset in assets], dtype=np.float64)
    else:
        array = np.asarray(values, dtype=np.float64)
        if array.shape != (len(assets),):
            msg = f"{name} must have one entry per asset ({len(assets)}), got shape {array.shape}"
            raise ValueError(msg)
    if finite and not np.isfinite(array).all():
        first = int(np.flatnonzero(~np.isfinite(array))[0])
        msg = f"{name} must be finite, got {array[first]} for {assets[first]!r}"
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


class ProblemCore:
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
            self.initial = self.align(initial_weights, "initial_weights", finite=True)
        self.weights = model.variable(self.name("w"), len(self.assets), mf.Domain.unbounded())
        #: Fusion parameters swept by ``frontier``, by name (``"risk_aversion"``, ``"max_volatility"``).
        self.parameters: dict[str, mf.Parameter] = {}
        #: The cash position, if ``constraint.Cash`` allows one, and the rate it earns.
        self.cash: mf.Variable | None = None
        self.cash_rate = 0.0
        #: The cash position's lower bound, ``None`` when open (see :meth:`complete_bounds`).
        self.cash_lower: float | None = None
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

    def complete_bounds(self) -> None:
        """Fill in the position bounds a budget implies where none was declared.

        With ``sum(w) (+ cash) = total`` and every other weight (and the cash) bounded
        below, ``w_i <= total - sum_{j != i} lower_j - cash_lower``; likewise from the
        upper bounds for ``w_i``'s lower bound. So ``LongOnly`` with ``FullyInvested``
        bounds every weight by 1, and the integer constraints need no ``PositionBounds``
        to get their big-M values. The implied bounds follow from rows already in the
        model, so they cut off no feasible portfolio; declared bounds are kept as they
        are, and no row is added. Only an exact ``Budget`` counts (``SelfFinancing``
        also pays costs out of the total), and not in a homogenised problem.
        """
        if self.budget_kind != "budget" or self.budget_total is None or self.scale is not None:
            return
        if self.cash is None:
            cash_lower, cash_upper = 0.0, 0.0
        else:
            cash_lower = -np.inf if self.cash_lower is None else self.cash_lower
            cash_upper = np.inf if self.cash_upper is None else self.cash_upper
        upper = self.budget_total - _sum_of_others(self.position_lower) - cash_lower
        lower = self.budget_total - _sum_of_others(self.position_upper) - cash_upper
        upper = np.where(np.isnan(upper), np.inf, upper)
        lower = np.where(np.isnan(lower), -np.inf, lower)
        self.declare_bounds(
            np.where(np.isfinite(self.position_lower), self.position_lower, lower),
            np.where(np.isfinite(self.position_upper), self.position_upper, upper),
        )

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
        once ``LongOnly`` and ``PositionBounds`` have declared their bounds and
        :meth:`complete_bounds` has added those a budget implies (the order of
        ``Constraint._stage``).
        """
        completed = False
        for item in sorted(constraints, key=lambda item: item._stage):
            if item._stage >= 2 and not completed:
                self.complete_bounds()
                completed = True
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
        if not completed:
            # The objective comes next, and FixedTradingCost needs the bounds as well (#266).
            self.complete_bounds()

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

    def align(self, values: Vector, name: str, *, finite: bool = False) -> NDArray[np.float64]:
        """Align ``values`` onto this problem's assets; see :func:`align`."""
        return align(values, self.assets, name, finite=finite)

    def add_cash(self, rate: float, lower: float | None, upper: float | None) -> None:
        """Create the cash position, ``lower <= cash <= upper`` (``None`` leaves a side open), earning ``rate``."""
        if self.cash is not None:
            msg = "constraint.Cash: give at most one cash position"
            raise ValueError(msg)
        self.cash = self.model.variable(self.name("cash"), 1, mf.Domain.unbounded())
        self.cash_rate = rate
        self.cash_lower = lower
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


def _sum_of_others(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """``sum_{j != i} values_j`` for each ``i``; ``nan`` where another entry is infinite."""
    finite = np.isfinite(values)
    others_infinite = (~finite).sum() - (~finite)
    sums = values[finite].sum() - np.where(finite, values, 0.0)
    return np.where(others_infinite > 0, np.nan, sums)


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
