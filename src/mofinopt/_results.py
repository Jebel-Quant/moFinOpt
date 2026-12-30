# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Results: a portfolio's statistics, the shadow prices of its limits and their attribution."""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass
from typing import cast

import numpy as np
from numpy.typing import NDArray

from mofinopt._logging import current_run_id, fields
from mofinopt._logging import optimizer_logger as _log
from mofinopt._problem import Gradient, Limit, Problem, align, labelled
from mofinopt._solver import _Solution
from mofinopt.constraint import Custom
from mofinopt.errors import OptimizationError
from mofinopt.objective import MaximizeDiversification, MaximizeSharpe, MeanVariance, Objective
from mofinopt.objective._ratio import _asset_volatilities
from mofinopt.risk import FactorRiskModel, RiskModel, RobustFactorRiskModel

#: Cash above its cap, after returning overpaid costs, that counts as an overpayment (#137).
#: Correct solves in the notebooks reach 7e-7 (the solver's tolerance on the cost bounds);
#: the overpayments of #137 are of order 0.1 to 1. Matches ``_VIOLATION_TOLERANCE``.
_OVERPAYMENT_TOLERANCE = 1e-4

#: Constraints whose limits are differentiable functions of the weights: their
#: ``Limit.gradient`` is set. ``Custom`` adds rows the library cannot see.
_UNATTRIBUTABLE = (Custom,)


@dataclass(frozen=True)
class PortfolioResult:
    """An optimal portfolio and its key statistics.

    >>> from mofinopt import constraint, objective, optimize, risk
    >>> model = risk.SampleCovariance([[0.04, 0.01], [0.01, 0.09]], assets=["a", "b"])
    >>> goal = objective.MeanVariance({"a": 0.06, "b": 0.10}, risk_aversion=4.0)
    >>> result = optimize(model, goal, [constraint.LongOnly(), constraint.FullyInvested()])
    >>> round(result.expected_return, 2), round(result.volatility, 2)
    (0.07, 0.18)
    >>> round(result.net_exposure, 3)
    1.0
    >>> result.status
    'optimal'

    Attributes:
        weights: Optimal weights as ``{asset: weight}``, in the risk model's asset order.
        expected_return: ``mu' w`` if the objective used expected returns, else ``None``.
        volatility: Expected standard deviation under the risk model.
        gross_leverage: ``sum(|w|)``.
        net_exposure: ``sum(w)``.
        factor_exposures: ``B' w`` as ``{factor: exposure}``, for factor risk models; else ``None``.
        turnover: ``sum(|w - initial_weights|)`` if ``optimize`` was given current
            holdings, else ``None``.
        cash: The cash position if ``constraint.Cash`` allowed one, else ``None``.
            ``expected_return`` includes the interest it earns.
        trading_cost: The transaction costs paid out of the portfolio under
            ``constraint.SelfFinancing``, computed exactly from the trades; else ``None``.
        status: ``"optimal"``, or ``"feasible"`` for an integer solution the solver did
            not prove optimal (only with ``accept_feasible=True``).
        mip_gap: MOSEK's relative optimality gap for problems with integer variables
            (``constraint.MaxPositions``, ``constraint.MinPosition``); ``None`` otherwise.
        sharpe_ratio: ``(mu - risk_free)' w / volatility`` for ``objective.MaximizeSharpe``;
            ``None`` otherwise.
        diversification_ratio: ``w' sigma / volatility`` with ``sigma = sqrt(diag Sigma)``
            for ``objective.MaximizeDiversification``; ``None`` otherwise.
        shadow_prices: What each limit costs: the gain in the optimal objective per unit
            of relaxing it, ``{constraint: price}`` keyed by the constraint's repr (a
            repeated repr gets `` (2)``, `` (3)``, ...). A limit is relaxed by raising
            an upper bound and lowering a lower one; for an equality (a budget) the price
            is per unit increase of its total and may be negative. The gain is in the
            objective's own units (volatility for ``MinimizeRisk``, ``mu'w - (gamma/2)
            w' Sigma w`` for ``MeanVariance``) and zero for a limit that does not bind.
            The price is a float for a single limit, or ``{label: float}`` for one per
            asset, group or factor (``LongOnly``, ``PositionBounds``, ``GroupLimits``,
            ``exposure_bounds``). ``frontier``'s swept volatility cap appears as
            ``"frontier max_volatility"``, a plan's ``terminal_weights`` in its last
            period. Constraints without a limit of their own (``Cash`` without bounds,
            ``Custom``) have no entry. ``None`` for problems with integer variables,
            which have no duals, for ``risk_budgeting``, and for
            ``objective.MaximizeSharpe`` and ``objective.MaximizeDiversification``, whose
            rows are rescaled by the homogenisation.
        attribution: For a plain ``MeanVariance`` objective, how each constraint moved
            the portfolio away from the unconstrained optimum; see :class:`Attribution`.
            ``None`` otherwise.
        run_id: The id of the call that produced this result, as on its log records
            (see ``docs/logging.md``); shared by every result of one ``frontier`` call
            or plan.

    """

    weights: dict[Hashable, float]
    expected_return: float | None
    volatility: float
    gross_leverage: float
    net_exposure: float
    factor_exposures: dict[Hashable, float] | None
    turnover: float | None = None
    cash: float | None = None
    trading_cost: float | None = None
    status: str = "optimal"
    mip_gap: float | None = None
    sharpe_ratio: float | None = None
    diversification_ratio: float | None = None
    shadow_prices: dict[str, float | dict[Hashable, float]] | None = None
    attribution: Attribution | None = None
    run_id: str | None = None


@dataclass(frozen=True)
class Attribution:
    """How each constraint moved a ``MeanVariance`` portfolio (MOSEK Modeling Cookbook, section 8.5.2).

    Without constraints, ``mu'w - (gamma/2) w' Sigma w`` is maximised by
    ``w_hat = Sigma^-1 mu / gamma``. With them, the optimality conditions give
    ``w* = w_hat - Sigma^-1 sum_k y_k grad g_k(w*) / gamma``, where ``g_k(w) <= b_k``
    (or ``>=``, ``=``) are the limits and ``y_k = d(objective) / d(b_k)`` their duals.
    Each constraint's term is its contribution: ``unconstrained`` plus every
    contribution plus ``residual`` is the optimal portfolio, and a limit that does not
    bind contributes zero. ``residual`` is what the solver's tolerances leave over: at
    MOSEK's default interior-point tolerances it is of order ``1e-5`` (the weights are
    only that accurate), and it shrinks as they are tightened.

    Reported only when every constraint is a function of the weights alone that the
    library can differentiate: ``LongOnly``, the budgets (``Budget``,
    ``FullyInvested``, ``CashNeutral``), ``Cash``, ``PositionBounds``, ``GroupLimits``,
    ``BetaBounds``, ``MinReturn`` without uncertainty, ``max_volatility``,
    ``max_tracking_error`` and ``exposure_bounds``; for the plain ``MeanVariance``
    objective (no penalties, no uncertainty) of a single-period problem whose risk model
    has a positive definite covariance and is not a ``RobustFactorRiskModel``.

    Being fully invested adds to both of the unconstrained weights:

    >>> from mofinopt import constraint, objective, optimize, risk
    >>> model = risk.SampleCovariance([[0.04, 0.01], [0.01, 0.09]], assets=["a", "b"])
    >>> goal = objective.MeanVariance({"a": 0.06, "b": 0.10}, risk_aversion=4.0)
    >>> attribution = optimize(model, goal, [constraint.FullyInvested()]).attribution
    >>> {asset: round(weight, 3) for asset, weight in attribution.unconstrained.items()}
    {'a': 0.314, 'b': 0.243}
    >>> {asset: round(move, 3) for asset, move in attribution.contributions["FullyInvested()"].items()}
    {'a': 0.322, 'b': 0.121}

    Attributes:
        unconstrained: ``w_hat`` as ``{asset: weight}``.
        contributions: ``{constraint: {asset: weight}}``, keyed like
            ``PortfolioResult.shadow_prices``.
        residual: ``w* - unconstrained - sum(contributions)`` as ``{asset: weight}``.

    """

    unconstrained: dict[Hashable, float]
    contributions: dict[str, dict[Hashable, float]]
    residual: dict[Hashable, float]


def _result(
    risk_model: RiskModel, objective: Objective | None, solution: _Solution, problem: Problem
) -> PortfolioResult:
    """Summarise the solved weights (and ``problem``'s cash) as a :class:`PortfolioResult`."""
    w = solution.weights
    initial = problem.initial
    cash, trading_cost = _cash_and_costs(problem, w)
    expected_return = _expected_return(risk_model, objective, problem, w, cash)
    volatility = risk_model.volatility(w)
    sharpe_ratio = None
    if isinstance(objective, MaximizeSharpe) and expected_return is not None:
        sharpe_ratio = (expected_return - objective.risk_free * float(w.sum())) / volatility
    diversification_ratio = None
    if isinstance(objective, MaximizeDiversification):
        diversification_ratio = float(_asset_volatilities(risk_model) @ w) / volatility
    return PortfolioResult(
        weights=labelled(w, risk_model.assets),
        expected_return=expected_return,
        volatility=volatility,
        gross_leverage=float(np.abs(w).sum()),
        net_exposure=float(w.sum()),
        factor_exposures=risk_model.factor_exposures(w) if isinstance(risk_model, FactorRiskModel) else None,
        turnover=None if initial is None else float(np.abs(w - initial).sum()),
        cash=cash,
        trading_cost=trading_cost,
        status=solution.status,
        mip_gap=solution.mip_gap,
        sharpe_ratio=sharpe_ratio,
        diversification_ratio=diversification_ratio,
        shadow_prices=_shadow_prices(problem, solution) if objective is not None and problem.scale is None else None,
        attribution=_attribution(risk_model, objective, solution, problem),
        run_id=current_run_id(),
    )


def _check_overpayment(problem: Problem, cash: float, trading_cost: float) -> None:
    """Refuse a self-financed solution whose costs were overpaid past the cash cap (#137).

    The model bounds each cost from below by its true value, so the solver may pay more
    than the trades cost: with cash capped, that is how it disposes of budget it would
    rather not invest (say, at high risk aversion). Returning the overpayment to cash
    keeps the budget identity but breaks the cap, so no portfolio within the
    constraints pays exactly its costs, and :func:`optimize` raises rather than return one.
    """
    upper = problem.cash_upper
    if upper is None or cash <= upper + _OVERPAYMENT_TOLERANCE:
        return
    overpaid = cash - (problem.cash_level() or 0.0)  # a cap implies a cash position
    msg = (
        f"No portfolio within Cash(upper={upper:g}): the optimum overpays its trading costs "
        f"by {overpaid:.3g} (it charges {trading_cost + overpaid:.3g} "
        f"for trades costing {trading_cost:.3g}) to dispose of budget it would not invest, and "
        f"returning that to cash gives {cash:.3g}. Raise Cash(upper=...), lower the "
        "SelfFinancing total, or lower the risk aversion."
    )
    raise OptimizationError(msg)


def _cash_and_costs(problem: Problem, w: NDArray[np.float64]) -> tuple[float | None, float | None]:
    """The cash position and, when ``SelfFinancing`` pays costs, the exact trading cost."""
    if not problem.financing_costs:
        return problem.cash_level(), None
    # The solver bounds each cost from above; where holding cash and overpaying cost
    # it nothing (a zero cash rate, say), it may overpay. Charge the exact cost and
    # return the rest to cash, so the budget identity holds exactly.
    trading_cost = sum(cost._actual(problem, w) for cost in problem.financing_costs)
    cash = problem.financing_total - float(w.sum()) - trading_cost
    _check_overpayment(problem, cash, trading_cost)
    overpaid = cash - (problem.cash_level() or 0.0)
    if overpaid > _OVERPAYMENT_TOLERANCE:
        _log.warning(
            "the solver overpaid trading costs by %.3g; returned to cash",
            overpaid,
            extra=fields("overpayment_returned", overpaid=overpaid),
        )
    return cash, trading_cost


def _expected_return(
    risk_model: RiskModel, objective: Objective | None, problem: Problem, w: NDArray[np.float64], cash: float | None
) -> float | None:
    """``mu'w`` plus the cash return, or ``None`` when the objective has no expected returns."""
    if objective is None or objective.expected_returns is None:
        return None
    expected_return = float(align(objective.expected_returns, risk_model.assets, "expected_returns") @ w)
    if cash is not None:
        expected_return += problem.cash_rate * cash
    return expected_return


def _owner_keys(limits: list[Limit]) -> dict[int, str]:
    """A unique name per owner of ``limits`` (by ``id``): its repr, numbered if repeated."""
    keys: dict[int, str] = {}
    seen: dict[str, int] = {}
    for limit in limits:
        if id(limit.owner) in keys:
            continue
        name = limit.owner if isinstance(limit.owner, str) else repr(limit.owner)
        seen[name] = seen.get(name, 0) + 1
        keys[id(limit.owner)] = name if seen[name] == 1 else f"{name} ({seen[name]})"
    return keys


def _shadow_prices(problem: Problem, solution: _Solution) -> dict[str, float | dict[Hashable, float]] | None:
    """Each owner's gain per unit relaxation, summed over its rows by label; ``None`` with integers."""
    if solution.mip_gap is not None or problem.maximizes is None:
        return None
    keys = _owner_keys(problem.limits)
    scalars: dict[str, float] = {}
    labelled_prices: dict[str, dict[Hashable, float]] = {}
    for limit in problem.limits:
        key = keys[id(limit.owner)]
        gain = limit.improvement(problem.maximizes)
        if limit.labels is None:
            scalars[key] = scalars.get(key, 0.0) + float(gain.sum())
        else:
            prices = labelled_prices.setdefault(key, {})
            for label, value in zip(limit.labels, gain, strict=True):
                prices[label] = prices.get(label, 0.0) + float(value)
    return {
        key: labelled_prices[key] if key in labelled_prices else scalars[key] for key in dict.fromkeys(keys.values())
    }


def _attributable(risk_model: RiskModel, objective: Objective | None, solution: _Solution, problem: Problem) -> bool:
    """Whether :func:`_attribution` applies: a plain continuous ``MeanVariance`` with every limit differentiable."""
    return not (
        type(objective) is not MeanVariance
        or objective.uncertainty is not None
        or solution.mip_gap is not None
        or problem.suffix
        or isinstance(risk_model, RobustFactorRiskModel)
        or any(isinstance(item, _UNATTRIBUTABLE) for item in problem.applied)
        or any(limit.gradient is None for limit in problem.limits)
    )


def _pulls(problem: Problem, w: NDArray[np.float64]) -> dict[str, NDArray[np.float64]]:
    """Each owner's pull on the optimum: its limits' gradients weighted by their sensitivities."""
    keys = _owner_keys(problem.limits)
    pulls: dict[str, NDArray[np.float64]] = {}
    for limit in problem.limits:
        gradient = cast(Gradient, limit.gradient)(w)
        key = keys[id(limit.owner)]
        pulls[key] = pulls.get(key, np.zeros_like(w)) + gradient.T @ limit.sensitivity()
    return pulls


def _attribution(
    risk_model: RiskModel, objective: Objective | None, solution: _Solution, problem: Problem
) -> Attribution | None:
    """The :class:`Attribution` of a plain ``MeanVariance`` portfolio, or ``None`` where it does not apply."""
    if not _attributable(risk_model, objective, solution, problem):
        return None
    objective = cast("MeanVariance", objective)
    covariance = risk_model.covariance()
    try:
        np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError:
        return None
    swept = problem.parameters.get("risk_aversion")
    gamma = float(objective.risk_aversion) if swept is None else float(np.asarray(swept.getValue()).ravel()[0])
    mu = align(objective.expected_returns, risk_model.assets, "expected_returns")
    w = solution.weights
    pulls = _pulls(problem, w)
    unconstrained = np.asarray(np.linalg.solve(covariance, mu), dtype=np.float64) / gamma
    moves = {
        key: -np.asarray(np.linalg.solve(covariance, pull), dtype=np.float64) / gamma for key, pull in pulls.items()
    }
    residual = w - unconstrained - sum(moves.values(), np.zeros_like(w))
    assets = risk_model.assets
    contributions = {key: labelled(move, assets) for key, move in moves.items()}
    return Attribution(labelled(unconstrained, assets), contributions, labelled(residual, assets))
