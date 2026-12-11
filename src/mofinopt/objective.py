"""Portfolio objectives, used as ``objective.MaximizeReturn(mu)`` etc.

An objective can carry penalty terms: subtract a penalty from an objective that is
maximised, or add it to one that is minimised.

>>> from mofinopt import objective
>>> objective.MinimizeRisk()
MinimizeRisk()
>>> objective.MinimizeRisk() + objective.L1Penalty(0.01)
Penalized(objective=MinimizeRisk(), penalties=(L1Penalty(strength=0.01, target=None),))
"""

from __future__ import annotations

import itertools
import math
from abc import ABC, abstractmethod
from collections.abc import Hashable, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeGuard, cast

import mosek.fusion as mf
import numpy as np

from mofinopt._bounds import check_non_negative
from mofinopt._problem import as_dict, check_labels, is_mapping, labels
from mofinopt.risk import GaussianMixture, ScenarioRiskModel
from mofinopt.risk._scenario import _norm, _radius
from mofinopt.uncertainty import _check_uncertainty, _repr, _worst_case_return

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

    from mofinopt._problem import Labels, Problem, Vector
    from mofinopt.risk import RiskModel
    from mofinopt.uncertainty import UncertaintySet


class Penalty(ABC):
    """A cost term for an objective; build one with the penalty names in this module.

    Penalties are non-negative costs. ``objective - penalty`` charges the cost to an
    objective that is maximised (such as ``MeanVariance``), ``objective + penalty`` to
    one that is minimised (``MinimizeRisk``).
    """

    @abstractmethod
    def _cost(self, problem: Problem) -> mf.Expression:
        """Return the cost as a scalar Fusion expression (adding variables to ``problem`` as needed)."""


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
    (``constraint.LongOnly`` and ``constraint.PositionBounds``); ``optimize`` raises
    ``ValueError`` if either is missing. As a penalty it is charged in the objective;
    to pay it out of the portfolio instead, pass it to ``constraint.SelfFinancing``.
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


class Objective(ABC):
    """What the optimiser aims for; build one with the names in this module."""

    #: Expected returns, if the objective uses them (reported back in the result).
    expected_returns: Vector | None = None

    def _maximizes(self) -> bool:
        """True if the objective is maximised (the default), False if minimised."""
        return True

    @abstractmethod
    def _expression(self, problem: Problem) -> mf.Expression:
        """Return the quantity to maximise or minimise (adding variables to ``problem`` as needed)."""

    def _apply(self, problem: Problem) -> None:
        """Set this objective on ``problem``."""
        problem.maximizes = self._maximizes()
        sense = mf.ObjectiveSense.Maximize if problem.maximizes else mf.ObjectiveSense.Minimize
        problem.model.objective(sense, self._expression(problem))

    def _with_penalty(self, penalty: Penalty) -> Penalized:
        """Return this objective with ``penalty`` charged as well."""
        return Penalized(self, (penalty,))

    def __sub__(self, other: object) -> Objective:
        """``objective - penalty``: charge a penalty to an objective that is maximised."""
        if not isinstance(other, Penalty):
            return NotImplemented
        if not self._maximizes():
            msg = f"{type(self).__name__} is minimised: add a penalty with +, not -"
            raise TypeError(msg)
        return self._with_penalty(other)

    def __add__(self, other: object) -> Objective:
        """``objective + penalty``: charge a penalty to an objective that is minimised."""
        if not isinstance(other, Penalty):
            return NotImplemented
        if self._maximizes():
            msg = f"{type(self).__name__} is maximised: subtract a penalty with -, not +"
            raise TypeError(msg)
        return self._with_penalty(other)


@dataclass(frozen=True, eq=False, repr=False)
class MaximizeReturn(Objective):
    """Maximise expected return ``mu' w``.

    ``expected_returns`` is a mapping from asset to expected return (matched by
    label), or an array in the risk model's asset order.

    Pair it with a risk or leverage limit (e.g. ``model.max_volatility(0.10)``),
    otherwise the optimum is unbounded.

    With ``uncertainty=`` (a set from :mod:`mofinopt.uncertainty`) it maximises the
    worst-case return over that set instead (MOSEK Portfolio Cookbook, chapter 10).
    """

    expected_returns: Vector
    uncertainty: UncertaintySet | None = None

    __repr__ = _repr

    def __post_init__(self) -> None:
        """Require ``uncertainty`` to be an uncertainty set or ``None``."""
        _check_uncertainty("MaximizeReturn", self.uncertainty)

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return ``mu' w`` (plus ``rate * cash`` with a cash position), less the worst-case shortfall."""
        mu = problem.align(self.expected_returns, "expected_returns")
        return _worst_case_return(problem, mu, self.uncertainty)


@dataclass(frozen=True)
class MinimizeRisk(Objective):
    """Minimise portfolio volatility (equivalently, variance).

    Penalties added to it (``MinimizeRisk() + objective.L1Penalty(0.01)``) are added to
    the volatility, so their strength is in units of volatility.
    """

    def _maximizes(self) -> bool:
        """Risk is minimised."""
        return False

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return the volatility bound ``t``."""
        return problem.volatility()


def _check_benchmark(who: str, values: Vector) -> None:
    """Require a non-empty, finite vector of benchmark weights (aligned to the assets when solving)."""
    raw = list(as_dict(values).values()) if is_mapping(values) else values
    array = np.asarray(raw, dtype=np.float64)
    if array.ndim != 1 or array.size == 0 or not np.isfinite(array).all():
        msg = f"{who}: benchmark_weights must be a non-empty, finite vector"
        raise ValueError(msg)


@dataclass(frozen=True, eq=False)
class MinimizeActiveRisk(Objective):
    """Minimise the ex-ante tracking error ``sqrt((w - w_bm)' Sigma (w - w_bm))``.

    Passive management against a benchmark (MOSEK Portfolio Cookbook, section 7.4.2):
    the volatility of the active weights under the risk model being optimised, so a
    factor model keeps its factor structure (eq. 7.6). ``benchmark_weights`` is a
    mapping from asset to benchmark weight (every asset required) or an array in
    asset order. With no other constraints the optimum is the benchmark itself.

    Not to be confused with :class:`MinimizeTrackingError`, which fits a benchmark's
    return history by least squares over scenarios (chapter 12). Cap the tracking
    error instead with ``model.max_tracking_error(benchmark_weights, limit)``.
    """

    benchmark_weights: Vector

    def __post_init__(self) -> None:
        """Require finite benchmark weights, one per asset."""
        _check_benchmark("MinimizeActiveRisk", self.benchmark_weights)

    def _maximizes(self) -> bool:
        """Tracking error is minimised."""
        return False

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return ``t`` with ``t >= sigma(w - w_bm)``."""
        return problem.tracking_error(problem.align(self.benchmark_weights, "MinimizeActiveRisk.benchmark_weights"))


@dataclass(frozen=True, eq=False)
class MinimizeTrackingError(Objective):
    """Track a benchmark over return scenarios: minimise ``||R w - r_bm||^2``.

    Index tracking as constrained least squares (MOSEK Portfolio Cookbook, section
    12.1.3, eq. 12.9). ``scenarios`` is a ``T x n`` array of asset returns, one row
    per scenario (a date, say) and one column per asset; ``benchmark`` holds the
    benchmark's return in each of the ``T`` scenarios. ``assets`` labels the columns
    and is matched against the risk model's assets (every asset required); without
    it the columns are taken in the risk model's order. A cash position earns its
    rate in every scenario.

    The objective is the plain sum of squares, as in the cookbook. Divide both
    ``scenarios`` and ``benchmark`` by ``sqrt(T - 1)`` to make it a sample tracking
    variance, which keeps penalty strengths comparable across sample sizes. Add
    penalties with ``+``: ``MinimizeTrackingError(R, r) + L1Penalty(lam, target=x0) +
    MarketImpact(lam)`` is the cookbook's eq. 12.18 (with ``initial_weights=x0``).

    The risk model only defines the assets and reports the volatility: the scenarios
    alone decide the portfolio.
    """

    scenarios: ArrayLike
    benchmark: ArrayLike
    assets: Iterable[Hashable] | None = None

    def __post_init__(self) -> None:
        """Require a finite ``T x n`` scenario matrix, a matching benchmark and unique labels."""
        scenarios = np.asarray(self.scenarios, dtype=np.float64)
        if scenarios.ndim != 2 or 0 in scenarios.shape:
            msg = f"MinimizeTrackingError: scenarios must be a non-empty T x n matrix, got shape {scenarios.shape}"
            raise ValueError(msg)
        benchmark = np.asarray(self.benchmark, dtype=np.float64)
        if benchmark.shape != (scenarios.shape[0],):
            msg = (
                f"MinimizeTrackingError: benchmark must have one return per scenario ({scenarios.shape[0]}), "
                f"got shape {benchmark.shape}"
            )
            raise ValueError(msg)
        if not (np.isfinite(scenarios).all() and np.isfinite(benchmark).all()):
            msg = "MinimizeTrackingError: scenarios and benchmark must be finite"
            raise ValueError(msg)
        object.__setattr__(self, "scenarios", scenarios)
        object.__setattr__(self, "benchmark", benchmark)
        if self.assets is not None:
            object.__setattr__(self, "assets", labels(self.assets, scenarios.shape[1], "MinimizeTrackingError: asset"))

    def _maximizes(self) -> bool:
        """Tracking error is minimised."""
        return False

    def _columns(self, problem: Problem) -> NDArray[np.float64]:
        """The scenario matrix with its columns in the risk model's asset order."""
        scenarios = cast("NDArray[np.float64]", self.scenarios)
        n = len(problem.assets)
        if self.assets is None:
            if scenarios.shape[1] != n:
                msg = f"MinimizeTrackingError: scenarios must have one column per asset ({n}), got {scenarios.shape[1]}"
                raise ValueError(msg)
            return scenarios
        given = cast("Labels", self.assets)
        check_labels(given, problem.assets, "MinimizeTrackingError.assets")
        column = {label: index for index, label in enumerate(given)}
        return scenarios[:, [column[asset] for asset in problem.assets]]

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return ``s`` with ``s >= ||R w - r_bm||^2`` (a rotated quadratic cone)."""
        benchmark = cast("NDArray[np.float64]", self.benchmark)
        residual = mf.Expr.sub(problem.scenario_returns(self._columns(problem)), benchmark)
        return problem.squared_norm(residual)


def _scenario_model(problem: Problem, who: str) -> ScenarioRiskModel:
    """``problem``'s risk model, which must be a ``risk.ScenarioRiskModel``."""
    model = problem.risk_model
    if not isinstance(model, ScenarioRiskModel):
        msg = f"{who} needs a risk.ScenarioRiskModel, got {type(model).__name__}"
        raise TypeError(msg)
    return model


def _scenario_cvar(problem: Problem, confidence: float, who: str) -> mf.Expression:
    """The CVaR bound of ``problem``'s scenario risk model; refuse any other risk model."""
    return _scenario_model(problem, who)._cvar(problem, confidence)


def _check_alpha(who: str, alpha: float) -> None:
    """Require an alpha-shortfall level strictly between 0 and 1."""
    if not 0 < alpha < 1:
        msg = f"{who}: alpha must be between 0 and 1, got {alpha!r}"
        raise ValueError(msg)


def _check_risk_aversion(who: str, risk_aversion: float) -> None:
    """Require a finite, non-negative risk aversion."""
    if not (risk_aversion >= 0 and math.isfinite(risk_aversion)):
        msg = f"{who}: risk_aversion must be finite and non-negative"
        raise ValueError(msg)


@dataclass(frozen=True, eq=False)
class MinimizeAbsoluteTrackingError(Objective):
    """Minimise the mean absolute active return ``sum_s p_s |r_s' (w - w_bm)|``.

    The linear tracking-error measure of MOSEK Portfolio Cookbook section 7.4.3 (eq.
    7.3), over the scenarios of a ``risk.ScenarioRiskModel`` (see its
    ``absolute_tracking_error``). ``benchmark_weights`` is a mapping from asset to
    benchmark weight (every asset required) or an array in asset order. With no other
    constraints the optimum is the benchmark itself. Cap it instead with
    ``model.max_absolute_tracking_error(benchmark_weights, limit)``.
    """

    benchmark_weights: Vector

    def __post_init__(self) -> None:
        """Require finite benchmark weights, one per asset."""
        _check_benchmark("MinimizeAbsoluteTrackingError", self.benchmark_weights)

    def _maximizes(self) -> bool:
        """Tracking error is minimised."""
        return False

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return the bound, which the minimisation makes exact."""
        model = _scenario_model(problem, "MinimizeAbsoluteTrackingError")
        benchmark = problem.align(self.benchmark_weights, "MinimizeAbsoluteTrackingError.benchmark_weights")
        return model._absolute_tracking_error(problem, benchmark)


@dataclass(frozen=True, eq=False)
class MinimizeDownsideTrackingError(Objective):
    """Minimise the expected shortfall below the benchmark ``sum_s p_s max(-r_s' (w - w_bm), 0)``.

    The lower-partial-moment tracking error of MOSEK Portfolio Cookbook section 7.4.3
    (eq. 7.4): only scenarios in which the portfolio trails the benchmark count. Needs
    a ``risk.ScenarioRiskModel`` (see its ``downside_tracking_error``); benchmark
    weights as for :class:`MinimizeAbsoluteTrackingError`. Cap it instead with
    ``model.max_downside_tracking_error(benchmark_weights, limit)``.
    """

    benchmark_weights: Vector

    def __post_init__(self) -> None:
        """Require finite benchmark weights, one per asset."""
        _check_benchmark("MinimizeDownsideTrackingError", self.benchmark_weights)

    def _maximizes(self) -> bool:
        """Tracking error is minimised."""
        return False

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return the bound, which the minimisation makes exact."""
        model = _scenario_model(problem, "MinimizeDownsideTrackingError")
        benchmark = problem.align(self.benchmark_weights, "MinimizeDownsideTrackingError.benchmark_weights")
        return model._downside_tracking_error(problem, benchmark)


@dataclass(frozen=True)
class MinimizeMAD(Objective):
    """Minimise the mean absolute deviation of the portfolio return (MOSEK Portfolio Cookbook, 8.1.1.3).

    The deviation is from the mean, over the scenarios of a ``risk.ScenarioRiskModel``
    (see its ``mad``). The problem is linear. Pair it with a budget, as with
    ``MinimizeRisk``.
    """

    def _maximizes(self) -> bool:
        """MAD is minimised."""
        return False

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return the MAD bound, which the minimisation makes exact."""
        return _scenario_model(problem, "MinimizeMAD")._mad(problem)


@dataclass(frozen=True, eq=False)
class MeanMAD(Objective):
    """Maximise ``mu' w - risk_aversion * MAD`` on a ``risk.ScenarioRiskModel``.

    Konno and Yamazaki's mean-absolute-deviation model. Both terms scale linearly
    with the weights, so pair it with a budget or leverage limit.
    """

    expected_returns: Vector
    risk_aversion: float = 1.0

    def __post_init__(self) -> None:
        """Require a finite, non-negative risk aversion."""
        _check_risk_aversion("MeanMAD", self.risk_aversion)

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return ``mu' w - delta * mad_bound``; maximising makes the bound exact."""
        mu = problem.align(self.expected_returns, "expected_returns")
        mad = _scenario_model(problem, "MeanMAD")._mad(problem)
        return mf.Expr.sub(problem.expected_return(mu), mf.Expr.mul(float(self.risk_aversion), mad))


@dataclass(frozen=True)
class MinimizeMaxDrawdown(Objective):
    """Minimise the maximum drawdown of the cumulative return path (MOSEK Modeling Cookbook, 2.2.7).

    The scenarios of a ``risk.ScenarioRiskModel`` are read as consecutive periods (see
    its ``drawdown``). The problem is linear. Pair it with a budget, as with
    ``MinimizeRisk``, and usually with ``constraint.MinReturn``: holding nothing has no
    drawdown.
    """

    def _maximizes(self) -> bool:
        """The drawdown is minimised."""
        return False

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return the drawdown bound, which the minimisation makes exact."""
        return _scenario_model(problem, "MinimizeMaxDrawdown")._drawdown(problem)


@dataclass(frozen=True)
class MinimizeAverageDrawdown(Objective):
    """Minimise the mean drawdown over the periods of the cumulative return path.

    Reads the scenarios of a ``risk.ScenarioRiskModel`` as a path, like
    ``MinimizeMaxDrawdown`` (see the model's ``average_drawdown``). Linear.
    """

    def _maximizes(self) -> bool:
        """The drawdown is minimised."""
        return False

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return the mean-drawdown bound, which the minimisation makes exact."""
        return _scenario_model(problem, "MinimizeAverageDrawdown")._average_drawdown(problem)


@dataclass(frozen=True)
class MinimizeCDaR(Objective):
    """Minimise the conditional drawdown at risk: the mean of the worst ``1 - confidence`` of the drawdowns.

    Reads the scenarios of a ``risk.ScenarioRiskModel`` as a path (see the model's
    ``cdar``). Linear (Rockafellar-Uryasev on the drawdowns).
    """

    confidence: float = 0.95

    def __post_init__(self) -> None:
        """Require a confidence level in (0, 1)."""
        _check_confidence("MinimizeCDaR", self.confidence)

    def _maximizes(self) -> bool:
        """CDaR is minimised."""
        return False

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return the CDaR bound, which the minimisation makes exact."""
        return _scenario_model(problem, "MinimizeCDaR")._cdar(problem, self.confidence)


@dataclass(frozen=True)
class MinimizeUlcerIndex(Objective):
    """Minimise the ulcer index: the root mean square of the drawdowns (one quadratic cone).

    Reads the scenarios of a ``risk.ScenarioRiskModel`` as a path (see the model's
    ``ulcer_index``).
    """

    def _maximizes(self) -> bool:
        """The ulcer index is minimised."""
        return False

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return the ulcer-index bound, which the minimisation makes exact."""
        return _scenario_model(problem, "MinimizeUlcerIndex")._ulcer_index(problem)


@dataclass(frozen=True)
class MinimizeEDaR(Objective):
    """Minimise the entropic drawdown at risk: the EVaR of the drawdowns (one exponential cone per period).

    Reads the scenarios of a ``risk.ScenarioRiskModel`` as a path (see the model's ``edar``).
    """

    confidence: float = 0.95

    def __post_init__(self) -> None:
        """Require a confidence level in (0, 1)."""
        _check_confidence("MinimizeEDaR", self.confidence)

    def _maximizes(self) -> bool:
        """EDaR is minimised."""
        return False

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return the EDaR bound, which the minimisation makes exact."""
        return _scenario_model(problem, "MinimizeEDaR")._edar(problem, self.confidence)


@dataclass(frozen=True)
class MinimizeAlphaShortfall(Objective):
    """Minimise the alpha-shortfall of the portfolio return (MOSEK Portfolio Cookbook, eq. 8.4).

    Needs a ``risk.ScenarioRiskModel`` (see its ``alpha_shortfall``). The problem is
    linear. ``alpha = 0.5`` minimises the mean absolute deviation from the median.
    """

    alpha: float = 0.05

    def __post_init__(self) -> None:
        """Require ``alpha`` in (0, 1)."""
        _check_alpha("MinimizeAlphaShortfall", self.alpha)

    def _maximizes(self) -> bool:
        """The shortfall is minimised."""
        return False

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return the alpha-shortfall bound, which the minimisation makes exact."""
        return _scenario_model(problem, "MinimizeAlphaShortfall")._alpha_shortfall(problem, self.alpha)


@dataclass(frozen=True, eq=False)
class MeanAlphaShortfall(Objective):
    """Maximise ``mu' w - risk_aversion * alpha-shortfall`` on a ``risk.ScenarioRiskModel``.

    Both terms scale linearly with the weights, so pair it with a budget or leverage
    limit.
    """

    expected_returns: Vector
    risk_aversion: float = 1.0
    alpha: float = 0.05

    def __post_init__(self) -> None:
        """Require a finite, non-negative risk aversion and ``alpha`` in (0, 1)."""
        _check_risk_aversion("MeanAlphaShortfall", self.risk_aversion)
        _check_alpha("MeanAlphaShortfall", self.alpha)

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return ``mu' w - delta * shortfall_bound``; maximising makes the bound exact."""
        mu = problem.align(self.expected_returns, "expected_returns")
        shortfall = _scenario_model(problem, "MeanAlphaShortfall")._alpha_shortfall(problem, self.alpha)
        return mf.Expr.sub(problem.expected_return(mu), mf.Expr.mul(float(self.risk_aversion), shortfall))


@dataclass(frozen=True)
class MinimizeHuber(Objective):
    """Minimise the Huber risk of the portfolio return (MOSEK Portfolio Cookbook, eq. 8.8).

    Needs a ``risk.ScenarioRiskModel`` (see its ``huber``): squared deviations up to
    ``threshold``, linear beyond, so outlying scenarios weigh less than in the
    variance. A rotated quadratic cone plus linear constraints.
    """

    threshold: float

    def __post_init__(self) -> None:
        """Require a positive, finite threshold."""
        if not 0 < self.threshold < float("inf"):
            msg = f"MinimizeHuber: threshold must be positive and finite, got {self.threshold!r}"
            raise ValueError(msg)

    def _maximizes(self) -> bool:
        """Huber risk is minimised."""
        return False

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return the Huber bound, which the minimisation makes exact."""
        return _scenario_model(problem, "MinimizeHuber")._huber(problem, float(self.threshold))


def _evar_bound(problem: Problem, confidence: float, who: str) -> mf.Expression:
    """The EVaR bound of ``problem``'s risk model (scenarios or a Gaussian mixture); refuse any other."""
    model = problem.risk_model
    if not isinstance(model, ScenarioRiskModel | GaussianMixture):
        msg = f"{who} needs a risk.ScenarioRiskModel or a risk.GaussianMixture, got {type(model).__name__}"
        raise TypeError(msg)
    return model._evar(problem, confidence)


def _check_confidence(who: str, confidence: float) -> None:
    """Require a confidence level strictly between 0 and 1."""
    if not 0 < confidence < 1:
        msg = f"{who}: confidence must be between 0 and 1, got {confidence!r}"
        raise ValueError(msg)


@dataclass(frozen=True)
class MinimizeCVaR(Objective):
    """Minimise the conditional value at risk (MOSEK Portfolio Cookbook, eq. 8.14).

    The CVaR at ``confidence`` is the expected loss in the worst ``1 - confidence`` of
    the scenarios of a ``risk.ScenarioRiskModel``, which ``optimize`` must be given.
    The problem is linear (Rockafellar and Uryasev). Penalties added with ``+`` are in
    units of return.
    """

    confidence: float = 0.95

    def __post_init__(self) -> None:
        """Require a confidence level in (0, 1)."""
        _check_confidence("MinimizeCVaR", self.confidence)

    def _maximizes(self) -> bool:
        """CVaR is minimised."""
        return False

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return the Rockafellar-Uryasev bound, which the minimisation makes exact."""
        return _scenario_cvar(problem, self.confidence, "MinimizeCVaR")


@dataclass(frozen=True)
class MinimizeRobustCVaR(Objective):
    """Minimise the worst CVaR over a Wasserstein ball of ``radius`` around the scenarios.

    Distributionally robust CVaR (Mohajerin Esfahani and Kuhn 2018): the scenarios of a
    ``risk.ScenarioRiskModel`` are an estimate, and the portfolio is judged by the worst
    distribution within Wasserstein distance ``radius``, measured in ``norm`` (``"l1"``,
    ``"linf"`` or ``"l2"``). With unbounded returns that is the CVaR plus ``radius *
    ||w||_* / (1 - confidence)``, so the ball regularises the weights: in the dual norm
    ``max |w_i|`` for ``"l1"`` (an LP), ``sum |w_i|`` for ``"linf"`` (an LP), ``||w||``
    for ``"l2"`` (one quadratic cone). See ``ScenarioRiskModel.robust_cvar``.
    Penalties added with ``+`` are in units of return.
    """

    radius: float
    confidence: float = 0.95
    norm: str = "l1"

    def __post_init__(self) -> None:
        """Require a non-negative radius, a confidence level in (0, 1) and a known norm."""
        _radius("MinimizeRobustCVaR", self.radius)
        _check_confidence("MinimizeRobustCVaR", self.confidence)
        _norm("MinimizeRobustCVaR", self.norm)

    def _maximizes(self) -> bool:
        """The worst-case CVaR is minimised."""
        return False

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return the CVaR bound plus the scaled dual norm of the weights."""
        model = _scenario_model(problem, "MinimizeRobustCVaR")
        return model._robust_cvar(problem, self.confidence, float(self.radius), self.norm)


@dataclass(frozen=True)
class MinimizeEVaR(Objective):
    """Minimise the entropic value at risk (MOSEK Portfolio Cookbook, sections 8.2.3 and 8.3.2).

    The EVaR at ``confidence`` bounds the CVaR from above. It needs a risk model that
    knows its EVaR: a ``risk.ScenarioRiskModel`` (one exponential cone per scenario) or
    a ``risk.GaussianMixture`` (size grows with the number of components only, eq. 8.34).
    Penalties added with ``+`` are in units of return.
    """

    confidence: float = 0.95

    def __post_init__(self) -> None:
        """Require a confidence level in (0, 1)."""
        _check_confidence("MinimizeEVaR", self.confidence)

    def _maximizes(self) -> bool:
        """EVaR is minimised."""
        return False

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return the conic EVaR bound, which the minimisation makes exact."""
        return _evar_bound(problem, self.confidence, "MinimizeEVaR")


@dataclass(frozen=True, eq=False)
class MeanCVaR(Objective):
    """Maximise ``mu' w - risk_aversion * CVaR`` (MOSEK Portfolio Cookbook, eq. 8.37).

    Needs a ``risk.ScenarioRiskModel``. ``expected_returns`` is a mapping from asset
    to expected return or an array in asset order; ``model.expected_returns()`` gives
    the scenario means. As with :class:`MeanVolatility`, both terms scale linearly
    with the weights, so pair it with a budget or leverage limit.
    """

    expected_returns: Vector
    risk_aversion: float = 1.0
    confidence: float = 0.95

    def __post_init__(self) -> None:
        """Require a finite, non-negative risk aversion and a confidence level in (0, 1)."""
        _check_risk_aversion("MeanCVaR", self.risk_aversion)
        _check_confidence("MeanCVaR", self.confidence)

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return ``mu' w - delta * cvar_bound``; maximising makes the bound exact."""
        mu = problem.align(self.expected_returns, "expected_returns")
        cvar = _scenario_cvar(problem, self.confidence, "MeanCVaR")
        return mf.Expr.sub(problem.expected_return(mu), mf.Expr.mul(float(self.risk_aversion), cvar))


def _scenario_semi_deviation(problem: Problem, target: float | None, who: str) -> mf.Expression:
    """The downside-deviation bound of ``problem``'s scenario risk model; refuse any other risk model."""
    model = problem.risk_model
    if not isinstance(model, ScenarioRiskModel):
        msg = f"{who} needs a risk.ScenarioRiskModel, got {type(model).__name__}"
        raise TypeError(msg)
    return model._semi_deviation(problem, target)


def _check_target(who: str, target: float | None) -> None:
    """Require a finite target return, or ``None`` for the portfolio's mean."""
    if target is not None and not math.isfinite(target):
        msg = f"{who}: target must be a finite return or None (the portfolio mean), got {target!r}"
        raise ValueError(msg)


@dataclass(frozen=True)
class MinimizeSemiDeviation(Objective):
    """Minimise the downside deviation below ``target`` (MOSEK Portfolio Cookbook, section 8.1.2).

    Only scenario returns below ``target`` count, or below the portfolio's mean return
    when ``target`` is ``None``. Needs a ``risk.ScenarioRiskModel``; its
    ``semi_deviation(w, target)`` evaluates the result. A quadratic cone over the
    scenario shortfalls. Penalties added with ``+`` are in units of return.
    """

    target: float | None = None

    def __post_init__(self) -> None:
        """Require a finite target or ``None``."""
        _check_target("MinimizeSemiDeviation", self.target)

    def _maximizes(self) -> bool:
        """The downside deviation is minimised."""
        return False

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return the bound on the downside deviation, which the minimisation makes exact."""
        return _scenario_semi_deviation(problem, self.target, "MinimizeSemiDeviation")


@dataclass(frozen=True, eq=False)
class MeanSemiDeviation(Objective):
    """Maximise ``mu' w - risk_aversion * downside deviation`` (MOSEK Portfolio Cookbook, section 8.1.2).

    The downside analogue of :class:`MeanVolatility`, with the same caveat: both terms
    scale linearly with the weights, so pair it with a budget or leverage limit.
    Needs a ``risk.ScenarioRiskModel``; ``target=None`` measures the shortfall below
    the portfolio's mean return.
    """

    expected_returns: Vector
    risk_aversion: float = 1.0
    target: float | None = None

    def __post_init__(self) -> None:
        """Require a finite, non-negative risk aversion and a finite target or ``None``."""
        if not (self.risk_aversion >= 0 and math.isfinite(self.risk_aversion)):
            msg = "MeanSemiDeviation: risk_aversion must be finite and non-negative"
            raise ValueError(msg)
        _check_target("MeanSemiDeviation", self.target)

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return ``mu' w - delta * s``; maximising makes the bound ``s`` exact."""
        mu = problem.align(self.expected_returns, "expected_returns")
        bound = _scenario_semi_deviation(problem, self.target, "MeanSemiDeviation")
        return mf.Expr.sub(problem.expected_return(mu), mf.Expr.mul(float(self.risk_aversion), bound))


@dataclass(frozen=True)
class MinimizeWorstRealization(Objective):
    """Minimise the worst scenario loss ``max_s -r_s' w`` (minimax; Young 1998).

    Needs a ``risk.ScenarioRiskModel``; its ``worst_realization(w)`` evaluates the
    result. Linear: one row per scenario. Pair it with a budget, as with ``MinimizeRisk``.
    """

    def _maximizes(self) -> bool:
        """The worst loss is minimised."""
        return False

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return the worst-loss bound, which the minimisation makes exact."""
        return _scenario_model(problem, "MinimizeWorstRealization")._worst_realization(problem)


@dataclass(frozen=True)
class MinimizeLowerPartialMoment(Objective):
    """Minimise the expected shortfall below ``target`` (first lower partial moment; Cookbook, 8.1.2).

    ``sum_s p_s max(tau - r_s' w, 0)`` with ``tau = target``, or the portfolio's mean
    return when ``target`` is ``None``. Needs a ``risk.ScenarioRiskModel``; its
    ``lower_partial_moment(w, target)`` evaluates the result. Linear.
    """

    target: float | None = None

    def __post_init__(self) -> None:
        """Require a finite target or ``None``."""
        _check_target("MinimizeLowerPartialMoment", self.target)

    def _maximizes(self) -> bool:
        """The expected shortfall is minimised."""
        return False

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return the expected-shortfall bound, which the minimisation makes exact."""
        model = _scenario_model(problem, "MinimizeLowerPartialMoment")
        return model._lower_partial_moment(problem, self.target)


@dataclass(frozen=True, eq=False)
class MeanLowerPartialMoment(Objective):
    """Maximise ``mu' w - risk_aversion * lower partial moment`` (Cookbook, section 8.1.2).

    The linear analogue of :class:`MeanSemiDeviation`, with the same caveat: both terms
    scale linearly with the weights, so pair it with a budget or leverage limit.
    Needs a ``risk.ScenarioRiskModel``; ``target=None`` measures the shortfall below
    the portfolio's mean return.
    """

    expected_returns: Vector
    risk_aversion: float = 1.0
    target: float | None = None

    def __post_init__(self) -> None:
        """Require a finite, non-negative risk aversion and a finite target or ``None``."""
        _check_risk_aversion("MeanLowerPartialMoment", self.risk_aversion)
        _check_target("MeanLowerPartialMoment", self.target)

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return ``mu' w - delta * lpm``; maximising makes the bound exact."""
        mu = problem.align(self.expected_returns, "expected_returns")
        model = _scenario_model(problem, "MeanLowerPartialMoment")
        bound = model._lower_partial_moment(problem, self.target)
        return mf.Expr.sub(problem.expected_return(mu), mf.Expr.mul(float(self.risk_aversion), bound))


@dataclass(frozen=True)
class MinimizeGini(Objective):
    """Minimise the Gini mean difference ``sum_{s,k} p_s p_k |r_s' w - r_k' w|`` of the portfolio return.

    Needs a ``risk.ScenarioRiskModel`` with equally likely scenarios (``ValueError``
    otherwise); its ``gini(w)`` evaluates the result. Linear: the sorted scenario returns
    through a relaxed sorting network, ``O(T log^2 T)`` rows. Pair it with a budget.
    """

    def _maximizes(self) -> bool:
        """The Gini mean difference is minimised."""
        return False

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return the Gini bound, which the minimisation makes exact."""
        return _scenario_model(problem, "MinimizeGini")._gini(problem)


def _gaussian_mixture(problem: Problem, who: str) -> GaussianMixture:
    """``problem``'s risk model if it is a ``risk.GaussianMixture``; refuse any other."""
    model = problem.risk_model
    if not isinstance(model, GaussianMixture):
        msg = f"{who} needs a risk.GaussianMixture, got {type(model).__name__}"
        raise TypeError(msg)
    return model


@dataclass(frozen=True)
class MaximizeExpectedUtility(Objective):
    """Maximise expected exponential utility ``E[1 - exp(-risk_aversion * R)]`` (Cookbook, section 8.3.1).

    Needs a ``risk.GaussianMixture``: the problem is then conic (eq. 8.29), with one
    exponential cone per mixture component. The objective is the certainty equivalent
    ``-log E[exp(-d R)] / d``, which ``model.certainty_equivalent`` evaluates and which
    ranks portfolios exactly as the expected utility does; it is in units of return, so
    penalties subtract as usual. For a single Gaussian it is mean-variance with the same
    risk aversion. Pair it with a budget: like ``MeanVariance`` it scales quadratically.
    """

    risk_aversion: float = 1.0

    def __post_init__(self) -> None:
        """Require a positive, finite risk aversion."""
        if not (0 < self.risk_aversion < math.inf):
            msg = f"MaximizeExpectedUtility: risk_aversion must be positive and finite, got {self.risk_aversion!r}"
            raise ValueError(msg)

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return ``-z / d`` with ``z`` bounding the cumulant generating function from above."""
        model = _gaussian_mixture(problem, "MaximizeExpectedUtility")
        d = float(self.risk_aversion)
        return mf.Expr.mul(-1.0 / d, model._utility(problem, d))


@dataclass(frozen=True, eq=False, repr=False)
class MeanVariance(Objective):
    """Maximise ``mu' w - (risk_aversion / 2) * variance``.

    With ``uncertainty=`` (a set from :mod:`mofinopt.uncertainty`) the worst-case
    return over that set replaces ``mu' w``: with ``uncertainty.Ellipsoid(Q, gamma)``
    this is robust mean-variance, ``mu' w - gamma * sqrt(w' Q w) - (risk_aversion / 2)
    * variance`` (MOSEK Portfolio Cookbook, eq. 10.3).
    """

    expected_returns: Vector
    risk_aversion: float = 1.0
    uncertainty: UncertaintySet | None = None

    __repr__ = _repr

    def __post_init__(self) -> None:
        """Require positive risk aversion and an uncertainty set or ``None``."""
        if not self.risk_aversion > 0:
            msg = "MeanVariance: risk_aversion must be positive"
            raise ValueError(msg)
        _check_uncertainty("MeanVariance", self.uncertainty)

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return ``mu' w - (gamma / 2) v`` with ``v >= variance``.

        Inside ``frontier(..., risk_aversions=...)``, ``gamma`` is the swept parameter
        instead of ``risk_aversion``.
        """
        mu = problem.align(self.expected_returns, "expected_returns")
        swept = problem.parameters.get("risk_aversion")
        if swept is None:
            penalty = mf.Expr.mul(0.5 * self.risk_aversion, problem.variance())
        else:
            penalty = mf.Expr.mul(0.5, mf.Expr.mul(swept, problem.variance()))
        return mf.Expr.sub(_worst_case_return(problem, mu, self.uncertainty), penalty)


@dataclass(frozen=True, eq=False, repr=False)
class MeanVolatility(Objective):
    """Maximise ``mu' w - risk_aversion * volatility``.

    The penalty is on volatility, not variance (MOSEK Portfolio Cookbook, eq. 2.4 and its
    conic form 2.9). For normally distributed returns with ``risk_aversion`` a z-score
    (1.645 for 95%), the objective is a return quantile, minus the value at risk.

    Every optimum is also a :class:`MeanVariance` optimum, with risk aversion
    ``risk_aversion / volatility``. Both terms scale linearly with the weights, though,
    which has two consequences. If some allowed direction earns more than
    ``risk_aversion`` per unit of volatility, the optimum is unbounded unless a
    leverage, position or risk limit stops it. And with
    :class:`~mofinopt.constraint.Cash` the optimum is at an end: all cash, or as much in
    risky assets as the other constraints allow (Cookbook, section 13.3). Use
    :class:`MeanVariance` to trade off cash against risky assets.
    ``risk_aversion=0`` is :class:`MaximizeReturn`. With ``uncertainty=`` (a set from
    :mod:`mofinopt.uncertainty`) the worst-case return over that set replaces ``mu' w``.
    """

    expected_returns: Vector
    risk_aversion: float = 1.0
    uncertainty: UncertaintySet | None = None

    __repr__ = _repr

    def __post_init__(self) -> None:
        """Require a finite, non-negative risk aversion and an uncertainty set or ``None``."""
        if not (self.risk_aversion >= 0 and math.isfinite(self.risk_aversion)):
            msg = "MeanVolatility: risk_aversion must be finite and non-negative"
            raise ValueError(msg)
        _check_uncertainty("MeanVolatility", self.uncertainty)

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return the (worst-case) return ``mu' w`` less ``delta t``, with ``t >= volatility``."""
        mu = problem.align(self.expected_returns, "expected_returns")
        wc_return = _worst_case_return(problem, mu, self.uncertainty)
        return mf.Expr.sub(wc_return, mf.Expr.mul(float(self.risk_aversion), problem.volatility()))


class _Ratio(Objective):
    """A ratio ``numerator' w / volatility``, maximised through the substitution ``y = z w``.

    ``optimize`` homogenises the problem first (``Problem.homogenise``); the ratio then
    fixes ``numerator' y = 1`` and minimises the volatility of ``y`` (MOSEK Modeling
    Cookbook, section 3.3.4). Shared by :class:`MaximizeSharpe` and
    :class:`MaximizeDiversification`, which ``optimize``, ``frontier``,
    ``multiperiod.Period`` and penalties treat alike.
    """

    #: Why ``constraint.Cash`` makes no sense with this ratio.
    _cash_reason = ""

    @abstractmethod
    def _numerator(self, problem: Problem) -> NDArray[np.float64]:
        """The per-asset coefficients ``a`` of the numerator ``a' w``."""

    @abstractmethod
    def _infeasible_reason(self) -> str:
        """Why the homogenised problem can be infeasible, for ``OptimizationError``."""

    def _apply(self, problem: Problem) -> None:
        """Minimise the volatility of the scaled weights (the reciprocal of the ratio)."""
        problem.model.objective(mf.ObjectiveSense.Minimize, self._expression(problem))

    def _expression(self, problem: Problem) -> mf.Expression:
        """Add ``a' y = 1`` and return the volatility bound of ``y``.

        ``optimize`` has already homogenised ``problem``, so ``problem.weights`` is ``y``.
        """
        name = type(self).__name__
        total = problem.budget_total
        if total is None or not total > 0:
            msg = (
                f"{name} needs a budget with a positive total, constraint.FullyInvested() or "
                f"constraint.Budget(total): the ratio doesn't change with the portfolio's scale, "
                "so the budget has to fix it"
            )
            raise ValueError(msg)
        problem.model.constraint(mf.Expr.dot(self._numerator(problem), problem.weights), mf.Domain.equalsTo(1.0))
        return problem.volatility()

    def __sub__(self, other: object) -> Objective:
        """Refuse penalties: a cost subtracted from a ratio has no conic form."""
        return self._refuse_penalty(other)

    def __add__(self, other: object) -> Objective:
        """Refuse penalties, as for ``-``."""
        return self._refuse_penalty(other)

    def _refuse_penalty(self, other: object) -> Objective:
        """Raise ``TypeError`` for a penalty; leave other operands to Python."""
        if not isinstance(other, Penalty):
            return NotImplemented
        msg = (
            f"{type(self).__name__} takes no penalties: a ratio less a cost is not a conic problem; "
            "use MeanVolatility or MeanVariance with the penalty instead"
        )
        raise TypeError(msg)


@dataclass(frozen=True, eq=False)
class MaximizeSharpe(_Ratio):
    """Maximise the Sharpe ratio ``(mu - risk_free)' w / volatility``: the tangency portfolio.

    With ``constraint.FullyInvested()`` the excess return ``(mu - risk_free)' w`` is
    ``mu' w - risk_free``. The ratio is not concave in the weights, but substituting
    ``y = z w`` with ``z >= 0`` turns it into a conic problem (MOSEK Modeling Cookbook,
    section 3.3.4): minimise the volatility of ``y`` subject to ``(mu - risk_free)' y =
    1``, with every constraint's constants multiplied by ``z``. The result reports ``w =
    y / z`` and its ``sharpe_ratio``.

    Rules that follow from the substitution:

    - It needs a budget with a positive total, ``constraint.FullyInvested()`` or
      ``constraint.Budget(total)``: the ratio doesn't change when the portfolio is
      scaled, so the budget fixes the scale. ``Budget(100)`` gives 100 times the
      ``FullyInvested`` portfolio.
    - Only constraints that scale with the portfolio can be used: ``LongOnly``,
      ``FullyInvested``, ``Budget``, ``PositionBounds``, ``GroupLimits``,
      ``MaxLeverage``, ``MaxShort``, ``Collateral``, ``MaxTopHoldings``, ``MinReturn``,
      ``BetaBounds``, and the risk model's ``max_volatility``,
      ``max_factor_volatility``, ``max_specific_volatility`` and ``exposure_bounds``.
      ``optimize`` refuses the others by name (integer constraints, trades against
      ``initial_weights``, squared or scenario measures, ``Cash``, ``Custom``).
    - No penalties, no ``frontier`` (there is a single optimum) and no multi-period plans.
    - The risk model's volatility must scale with the weights, as it does for every
      built-in model; a user-defined ``_risk_vector`` has to be positively homogeneous too.

    ``optimize`` raises :class:`~mofinopt.errors.OptimizationError` when no allowed
    portfolio earns more than ``risk_free``, and when the ratio only approaches its
    supremum as positions grow without bound (add a leverage or position limit).
    """

    expected_returns: Vector
    risk_free: float = 0.0

    def __post_init__(self) -> None:
        """Require a finite risk-free rate."""
        if not math.isfinite(self.risk_free):
            msg = "MaximizeSharpe: risk_free must be finite"
            raise ValueError(msg)

    _cash_reason = (
        "risk_free is the cash rate, and mixing the tangency portfolio with cash leaves its Sharpe ratio unchanged"
    )

    def _numerator(self, problem: Problem) -> NDArray[np.float64]:
        """The excess returns ``mu - risk_free``."""
        return problem.align(self.expected_returns, "expected_returns") - self.risk_free

    def _infeasible_reason(self) -> str:
        """No allowed portfolio beats the risk-free rate."""
        return (
            f"no portfolio that satisfies the constraints earns more than risk_free={self.risk_free:g}, "
            "or the constraints are infeasible"
        )


@dataclass(frozen=True, eq=False)
class MaximizeDiversification(_Ratio):
    """Maximise the diversification ratio ``w' sigma / volatility(w)``, ``sigma = sqrt(diag Sigma)``.

    The most-diversified portfolio (Choueifaty and Coignard 2008): the weighted average
    of the asset volatilities over the portfolio's volatility, at least 1 for a long-only
    portfolio and 1 for a single asset. It is :class:`MaximizeSharpe` with the asset
    volatilities as expected returns and no risk-free rate, solved by the same
    substitution ``y = z w`` (MOSEK Modeling Cookbook, section 3.3.4), with the same
    rules: a budget with a positive total, only constraints that scale with the
    portfolio, no ``constraint.Cash``, no penalties, no ``frontier`` and no multi-period
    plans. The result reports its ``diversification_ratio``.

    ``sigma`` is taken from the risk model's ``covariance()``.
    """

    _cash_reason = "cash has no volatility, so it adds nothing to the ratio's numerator or denominator"

    def _numerator(self, problem: Problem) -> NDArray[np.float64]:
        """The asset volatilities ``sqrt(diag Sigma)``."""
        return _asset_volatilities(problem.risk_model)

    def _infeasible_reason(self) -> str:
        """No allowed portfolio has a positive weighted volatility."""
        return "no portfolio that satisfies the constraints has a positive w' sigma, or the constraints are infeasible"


def _asset_volatilities(risk_model: RiskModel) -> NDArray[np.float64]:
    """``sqrt(diag Sigma)`` of ``risk_model``'s covariance (negative rounding clipped to 0)."""
    return np.sqrt(np.clip(np.diag(risk_model.covariance()), 0.0, None))


@dataclass(frozen=True, eq=False)
class Penalized(Objective):
    """An objective with penalty terms charged to it.

    Made by ``objective - penalty`` (for an objective that is maximised) or
    ``objective + penalty`` (minimised); further penalties chain:
    ``objective.MeanVariance(mu, 2.0) - objective.L1Penalty(0.002, target=x0) -
    objective.L2Penalty(0.1)``.
    """

    objective: Objective
    penalties: tuple[Penalty, ...]

    def __post_init__(self) -> None:
        """Check the parts and report the inner objective's expected returns."""
        if not isinstance(self.objective, Objective):
            msg = f"Penalized: objective must come from mofinopt.objective, got {type(self.objective).__name__}"
            raise TypeError(msg)
        if not self.penalties or not all(isinstance(penalty, Penalty) for penalty in self.penalties):
            msg = "Penalized: penalties must be a non-empty tuple of penalties from mofinopt.objective"
            raise TypeError(msg)
        if isinstance(self.objective, _Ratio):
            self.objective._refuse_penalty(self.penalties[0])
        object.__setattr__(self, "expected_returns", self.objective.expected_returns)

    def _maximizes(self) -> bool:
        """Same direction as the inner objective."""
        return self.objective._maximizes()

    def _with_penalty(self, penalty: Penalty) -> Penalized:
        """Append ``penalty`` rather than nesting."""
        return Penalized(self.objective, (*self.penalties, penalty))

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return the inner objective minus (maximised) or plus (minimised) the costs."""
        cost = mf.Expr.add([penalty._cost(problem) for penalty in self.penalties])
        base = self.objective._expression(problem)
        return mf.Expr.sub(base, cost) if self._maximizes() else mf.Expr.add(base, cost)
