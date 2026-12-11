"""The entry points: ``optimize(risk_model, objective, constraints)``, ``frontier(...)`` and ``risk_budgeting(...)``."""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from dataclasses import dataclass

import mosek
import mosek.fusion as mf
import numpy as np
from numpy.typing import NDArray

from pymosek._problem import Problem, Vector, align, labelled
from pymosek.constraint import Constraint
from pymosek.errors import LicenseError, OptimizationError
from pymosek.objective import MeanVariance, Objective, Penalized
from pymosek.risk import FactorRiskModel, RiskModel

_STATUS_MESSAGES = {
    mf.ProblemStatus.PrimalInfeasible: "the constraints are infeasible (no portfolio satisfies all of them)",
    mf.ProblemStatus.DualInfeasible: (
        "the problem is unbounded; add a risk, leverage or position limit to the constraints"
    ),
    mf.ProblemStatus.PrimalInfeasibleOrUnbounded: "the constraints are infeasible or the problem is unbounded",
    mf.ProblemStatus.PrimalAndDualInfeasible: "the constraints are infeasible",
    mf.ProblemStatus.IllPosed: "the problem is ill-posed (check the inputs for extreme values)",
}

_LICENSE_HELP = "point MOSEKLM_LICENSE_FILE at your mosek.lic, or place the file at ~/mosek/mosek.lic"


def _license_failure(error: mf.OptimizeError) -> bool:
    """True if ``error`` was caused by MOSEK failing to check out a license."""
    cause = error.__context__
    return isinstance(cause, mosek.Error) and "licens" in str(cause.errno).lower()


def _solve(model: mf.Model) -> None:
    """Solve ``model``, turning a license failure into :class:`LicenseError`."""
    try:
        model.solve()
    except mf.OptimizeError as error:
        if not _license_failure(error):
            raise
        msg = f"MOSEK could not check out a license ({str(error).strip()}); {_LICENSE_HELP}."
        raise LicenseError(msg) from error


@dataclass(frozen=True)
class PortfolioResult:
    """An optimal portfolio and its key statistics.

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


def optimize(
    risk_model: RiskModel,
    objective: Objective,
    constraints: Iterable[Constraint] = (),
    *,
    initial_weights: Vector | None = None,
) -> PortfolioResult:
    """Find the optimal portfolio for ``objective`` under ``constraints``.

    Args:
        risk_model: A model from :mod:`pymosek.risk`; it defines the assets.
        objective: An objective from :mod:`pymosek.objective`.
        constraints: Constraints from :mod:`pymosek.constraint`, or risk limits made by
            ``risk_model`` (``max_volatility``, ``exposure_bounds``).
        initial_weights: The current holdings, as ``{asset: weight}`` (every asset
            required) or an array in asset order. Trade-based constraints such as
            ``constraint.MaxTurnover`` measure ``w - initial_weights``, and the result
            reports the turnover.

    Returns:
        The optimal portfolio and its statistics.

    Raises:
        TypeError: If an argument is not a risk model, objective or constraint.
        ValueError: If labelled inputs do not match the risk model's assets.
        OptimizationError: If no optimal portfolio exists (e.g. infeasible constraints).
        LicenseError: If MOSEK cannot check out a license (a subclass of
            ``OptimizationError``).

    """
    constraints = _check_arguments(risk_model, objective, constraints)
    with mf.Model("pymosek") as model:
        problem = _build(model, risk_model, objective, constraints, initial_weights)
        w = _solved_weights(model, problem)
        return _result(risk_model, objective, w, problem)


def frontier(
    risk_model: RiskModel,
    objective: Objective,
    constraints: Iterable[Constraint] = (),
    *,
    risk_aversions: Iterable[float] | None = None,
    max_volatilities: Iterable[float] | None = None,
    initial_weights: Vector | None = None,
) -> list[PortfolioResult]:
    """Solve one problem for a sequence of risk aversions or volatility limits.

    The model is built once, with the swept value as a MOSEK Fusion parameter, and
    re-solved for each value (MOSEK Portfolio Cookbook, section 2.4.2). That gives the
    same portfolios as calling :func:`optimize` once per value, without rebuilding the
    model every time. Give exactly one of:

    - ``risk_aversions``: ``objective`` must be ``objective.MeanVariance`` (penalties
      allowed); each value replaces its ``risk_aversion``.
    - ``max_volatilities``: each value caps the volatility, as
      ``risk_model.max_volatility(value)`` would; pair it with an objective such as
      ``objective.MaximizeReturn``.

    Args:
        risk_model: A model from :mod:`pymosek.risk`; it defines the assets.
        objective: An objective from :mod:`pymosek.objective`.
        constraints: As for :func:`optimize`.
        risk_aversions: Positive risk aversions to sweep.
        max_volatilities: Positive volatility limits to sweep.
        initial_weights: As for :func:`optimize`.

    Returns:
        One result per value, in the order given.

    Raises:
        TypeError: If an argument has the wrong type, or ``risk_aversions`` is given
            without a ``MeanVariance`` objective.
        ValueError: If not exactly one sweep is given, or a value is not positive.
        OptimizationError: If some value has no optimal portfolio; the message names
            the value.
        LicenseError: If MOSEK cannot check out a license.

    """
    constraints = _check_arguments(risk_model, objective, constraints)
    name, values = _sweep(risk_aversions, max_volatilities)
    if name == "risk_aversion":
        inner = objective.objective if isinstance(objective, Penalized) else objective
        if not isinstance(inner, MeanVariance):
            msg = f"risk_aversions needs an objective.MeanVariance objective, got {type(inner).__name__}"
            raise TypeError(msg)

    with mf.Model("pymosek") as model:
        parameter = model.parameter(name)
        parameter.setValue(values[0])
        problem = _build(model, risk_model, objective, constraints, initial_weights, {name: parameter})
        results = []
        for value in values:
            parameter.setValue(value)
            w = _solved_weights(model, problem, f" at {name}={value:g}")
            results.append(_result(risk_model, objective, w, problem))
        return results


def risk_budgeting(risk_model: RiskModel, budgets: Vector | None = None) -> PortfolioResult:
    """The long-only, fully invested portfolio whose risk contributions match ``budgets``.

    Asset ``i`` contributes ``w_i (Sigma w)_i`` to the variance; the result's
    contributions are in proportion to ``budgets``. With no budgets every asset
    contributes equally (risk parity). This is the exponential-cone formulation of the
    MOSEK Portfolio Cookbook, section 9.3.2: minimise ``w' Sigma w / 2 - sum_i b_i log w_i``
    and rescale the minimiser to sum to one. Its optimality condition is exactly
    ``w_i (Sigma w)_i = b_i``, so the problem has a unique solution and no constraints
    to add: a further constraint would break the budgets, which is why this is a
    function of its own and not an objective for :func:`optimize`.

    MOSEK solves the conic problem; a few Newton steps on the same objective then
    refine its solution, so the contributions match the budgets to about machine
    precision rather than the solver's tolerance. Every weight is positive.
    :meth:`RiskModel.risk_contributions` reports the contributions of the result.

    Args:
        risk_model: A model from :mod:`pymosek.risk`; it defines the assets.
        budgets: Positive risk budgets as ``{asset: budget}`` (every asset required) or
            an array in asset order. Only their proportions matter. ``None`` means
            equal budgets.

    Returns:
        The portfolio and its statistics (``expected_return`` is ``None``).

    Raises:
        TypeError: If ``risk_model`` is not a risk model.
        ValueError: If ``budgets`` do not match the assets or are not all positive and finite.
        OptimizationError: If the solver finds no optimal solution, e.g. for a
            covariance with a zero-variance asset.
        LicenseError: If MOSEK cannot check out a license.

    """
    if not isinstance(risk_model, RiskModel):
        msg = f"risk_model must be a pymosek.risk model, got {type(risk_model).__name__}"
        raise TypeError(msg)
    if budgets is None:
        b = np.full(risk_model.n_assets, 1.0 / risk_model.n_assets)
    else:
        b = align(budgets, risk_model.assets, "budgets")
        if not np.all(np.isfinite(b) & (b > 0)):
            msg = "risk_budgeting: every budget must be positive and finite"
            raise ValueError(msg)
        b = b / b.sum()
    # Scaling the variance by kappa scales the minimiser by 1/sqrt(kappa) and leaves the
    # normalised result unchanged. Pick kappa so the raw weights already sum to about one
    # (exactly so for equal, uncorrelated assets): the solver's accuracy is relative to
    # the weights, and daily-return variances would otherwise make them large.
    n = risk_model.n_assets
    trace = float(np.trace(risk_model.covariance()))
    scale = n * n / trace if trace > 0 else 1.0
    with mf.Model("pymosek-risk-budgeting") as model:
        problem = Problem(model, risk_model)
        objective = mf.Expr.sub(
            mf.Expr.mul(0.5 * scale, problem.variance()),
            mf.Expr.dot(b, problem.log_weights()),
        )
        model.objective("risk_budgeting", mf.ObjectiveSense.Minimize, objective)
        w = _solved_weights(model, problem)
    w = _polish(scale * risk_model.covariance(), b, w)
    return _result(risk_model, None, w / w.sum(), problem)


def _polish(
    covariance: NDArray[np.float64], budgets: NDArray[np.float64], w: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Newton steps on ``w' C w / 2 - b' log w`` from the solver's ``w``.

    A relative gap of ``1e-8`` in the objective pins the minimiser down only to about
    ``1e-4``, the square root, which shows in the risk contributions. The objective is
    strongly convex and the start is close, so a few full Newton steps reach the exact
    condition ``w_i (C w)_i = b_i``. A step that would leave ``w > 0`` is not taken.
    """
    for _ in range(5):
        gradient = covariance @ w - budgets / w
        hessian = covariance + np.diag(budgets / w**2)
        step = np.linalg.solve(hessian, gradient)
        if np.any(step >= w):
            break
        w = w - step
    return w


def _sweep(risk_aversions: Iterable[float] | None, max_volatilities: Iterable[float] | None) -> tuple[str, list[float]]:
    """Return the swept parameter's name and its values, checking exactly one sweep was given."""
    if risk_aversions is not None and max_volatilities is None:
        name, given = "risk_aversion", risk_aversions
    elif max_volatilities is not None and risk_aversions is None:
        name, given = "max_volatility", max_volatilities
    else:
        msg = "frontier: give exactly one of risk_aversions= or max_volatilities="
        raise ValueError(msg)
    values = [float(value) for value in given]
    if not values:
        msg = f"frontier: no {name} values given"
        raise ValueError(msg)
    if not all(0 < value < float("inf") for value in values):
        msg = f"frontier: every {name} must be positive and finite"
        raise ValueError(msg)
    return name, values


def _check_arguments(risk_model: object, objective: object, constraints: Iterable[object]) -> list[Constraint]:
    """Type-check the arguments of :func:`optimize` and :func:`frontier`; return the constraints as a list."""
    if not isinstance(risk_model, RiskModel):
        msg = f"risk_model must be a pymosek.risk model, got {type(risk_model).__name__}"
        raise TypeError(msg)
    if not isinstance(objective, Objective):
        msg = f"objective must come from pymosek.objective, got {type(objective).__name__}"
        raise TypeError(msg)
    checked = []
    for item in constraints:
        if not isinstance(item, Constraint):
            msg = f"constraints must come from pymosek.constraint or the risk model, got {item!r}"
            raise TypeError(msg)
        checked.append(item)
    return checked


def _build(
    model: mf.Model,
    risk_model: RiskModel,
    objective: Objective,
    constraints: list[Constraint],
    initial_weights: Vector | None,
    parameters: dict[str, mf.Parameter] | None = None,
) -> Problem:
    """Add the weights, the constraints and the objective to ``model``."""
    problem = Problem(model, risk_model, initial_weights)
    problem.parameters.update(parameters or {})
    if "max_volatility" in problem.parameters:
        problem.cap_volatility(problem.parameters["max_volatility"])
    # The cash position must exist before any budget constraint counts it, and the integer
    # constraints come last, once LongOnly and PositionBounds have declared their bounds.
    for item in sorted(constraints, key=lambda item: item._stage):
        item._apply(problem)
    objective._apply(problem)
    return problem


def _solved_weights(model: mf.Model, problem: Problem, where: str = "") -> NDArray[np.float64]:
    """Solve ``model`` and return the optimal weights, or raise :class:`OptimizationError`."""
    _solve(model)
    if model.getPrimalSolutionStatus() != mf.SolutionStatus.Optimal:
        status = model.getProblemStatus()
        reason = _STATUS_MESSAGES.get(status, f"the solver stopped without an optimal solution ({status})")
        msg = f"No optimal portfolio{where}: {reason}."
        raise OptimizationError(msg)
    return np.asarray(problem.weights.level(), dtype=np.float64)


def _result(
    risk_model: RiskModel, objective: Objective | None, w: NDArray[np.float64], problem: Problem
) -> PortfolioResult:
    """Summarise the solved weights ``w`` (and ``problem``'s cash) as a :class:`PortfolioResult`."""
    initial = problem.initial
    cash = problem.cash_level()
    trading_cost = None
    if problem.financing_costs:
        # The solver bounds each cost from above; where holding cash and overpaying cost
        # it nothing (a zero cash rate, say), it may overpay. Charge the exact cost and
        # return the rest to cash, so the budget identity holds exactly.
        trading_cost = sum(cost._actual(problem, w) for cost in problem.financing_costs)
        cash = problem.financing_total - float(w.sum()) - trading_cost
    expected_return = None
    if objective is not None and objective.expected_returns is not None:
        expected_return = float(align(objective.expected_returns, risk_model.assets, "expected_returns") @ w)
        if cash is not None:
            expected_return += problem.cash_rate * cash
    return PortfolioResult(
        weights=labelled(w, risk_model.assets),
        expected_return=expected_return,
        volatility=risk_model.volatility(w),
        gross_leverage=float(np.abs(w).sum()),
        net_exposure=float(w.sum()),
        factor_exposures=risk_model.factor_exposures(w) if isinstance(risk_model, FactorRiskModel) else None,
        turnover=None if initial is None else float(np.abs(w - initial).sum()),
        cash=cash,
        trading_cost=trading_cost,
    )
