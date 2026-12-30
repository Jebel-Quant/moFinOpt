# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""The entry points: ``optimize(risk_model, objective, constraints)``, ``frontier(...)`` and ``risk_budgeting(...)``."""

from __future__ import annotations

import logging
from collections.abc import Callable, Hashable, Iterable, Sequence
from dataclasses import dataclass
from typing import Literal, cast

import mosek
import mosek.fusion as mf
import numpy as np
from numpy.typing import NDArray

from mofinopt._constraint import Constraint, _homogeneous
from mofinopt._logging import attach_solver_log, current_run_id, fields, model_size, run
from mofinopt._problem import Gradient, Limit, Problem, Vector, align, labelled
from mofinopt.constraint import Cash, Custom
from mofinopt.errors import LicenseError, OptimizationError
from mofinopt.objective import (
    MaximizeDiversification,
    MaximizeSharpe,
    MeanVariance,
    Objective,
    Penalized,
)
from mofinopt.objective._base import _Ratio
from mofinopt.objective._ratio import _asset_volatilities
from mofinopt.risk import FactorRiskModel, RiskModel, RobustFactorRiskModel

_STATUS_MESSAGES = {
    mf.ProblemStatus.PrimalInfeasible: "the constraints are infeasible (no portfolio satisfies all of them)",
    mf.ProblemStatus.DualInfeasible: (
        "the problem is unbounded; add a risk, leverage or position limit to the constraints"
    ),
    mf.ProblemStatus.PrimalInfeasibleOrUnbounded: "the constraints are infeasible or the problem is unbounded",
    mf.ProblemStatus.PrimalAndDualInfeasible: "the constraints are infeasible",
    mf.ProblemStatus.IllPosed: "the problem is ill-posed (check the inputs for extreme values)",
}

#: Statuses in which the solver proved that no portfolio satisfies the constraints.
_INFEASIBLE = frozenset(
    {
        mf.ProblemStatus.PrimalInfeasible,
        mf.ProblemStatus.PrimalInfeasibleOrUnbounded,
        mf.ProblemStatus.PrimalAndDualInfeasible,
    }
)

#: Below this relative size the scale ``z`` of a homogenised problem counts as zero.
_SCALE_TOLERANCE = 1e-7

#: A certificate entry counts if it is at least this fraction of the largest one.
_CERTIFICATE_SHARE = 1e-6

#: ``(period, position in Problem.applied)``: one applied constraint of one period.
_Key = tuple[int, int]

#: Called once a continuous solve proved infeasibility: the reason and the conflicting constraints.
_Diagnose = Callable[[], tuple[str, tuple[Constraint, ...]]]

_log = logging.getLogger(__name__)

_LICENSE_HELP = "point MOSEKLM_LICENSE_FILE at your mosek.lic, or place the file at ~/mosek/mosek.lic"


def _license_failure(error: mf.OptimizeError) -> bool:
    """True if ``error`` was caused by MOSEK failing to check out a license."""
    cause = error.__context__
    return isinstance(cause, mosek.Error) and "licens" in str(cause.errno).lower()


def _run(model: mf.Model) -> None:
    """Run the solver on ``model``, turning a license failure into :class:`LicenseError`."""
    attach_solver_log(model)
    try:
        model.solve()
    except mf.OptimizeError as error:
        if not _license_failure(error):
            raise
        msg = f"MOSEK could not check out a license ({str(error).strip()}); {_LICENSE_HELP}."
        raise LicenseError(msg) from error


def _solve(model: mf.Model) -> None:
    """Solve ``model``, and make sure a solution it reports satisfies the constraints.

    A reported solution that violates a row, bound or cone by more than
    :data:`_VIOLATION_TOLERANCE` raises :class:`OptimizationError` rather than being
    returned. MOSEK 11.2.9's conic presolve once called two contradictory parallel
    equality rows optimal (#129, fixed in 11.2.11); the check stays as a safety net.
    """
    _run(model)
    violation = _primal_violation(model)
    if violation > _VIOLATION_TOLERANCE:
        msg = f"No optimal portfolio: the solver's solution violates the constraints by {violation:.3g}."
        raise OptimizationError(msg)


def _primal_violation(model: mf.Model) -> float:
    """The largest violation of any constraint, bound or cone by the solution MOSEK reports, or 0 without one."""
    task = model.getTask()
    for soltype in (mosek.soltype.itg, mosek.soltype.bas, mosek.soltype.itr):
        if task.solutiondef(soltype):
            break
    else:
        return 0.0
    if task.getsolsta(soltype) not in _PRIMAL_SOLUTION:
        return 0.0
    queries = [
        (task.getnumcon(), task.getpviolcon),
        (task.getnumvar(), task.getpviolvar),
        (task.getnumacc(), task.getpviolacc),
    ]
    worst = 0.0
    for count, query in queries:
        if count:
            violations = [0.0] * count
            query(soltype, list(range(count)), violations)
            worst = max(worst, max(violations))
    return worst


#: The largest violation of a constraint row, bound or cone accepted in a reported
#: solution. Correct solves in the test suite stay below ``3e-6`` (mixed-integer ones
#: at MOSEK's integrality tolerance); the contradictions of #129 are of order ``0.1``.
_VIOLATION_TOLERANCE = 1e-4
#: Cash above its cap, after returning overpaid costs, that counts as an overpayment (#137).
#: Correct solves in the notebooks reach 7e-7 (the solver's tolerance on the cost bounds);
#: the overpayments of #137 are of order 0.1 to 1. Matches ``_VIOLATION_TOLERANCE``.
_OVERPAYMENT_TOLERANCE = 1e-4

#: MOSEK solution statuses that carry a primal solution worth checking.
_PRIMAL_SOLUTION = frozenset(
    {
        mosek.solsta.optimal,
        mosek.solsta.integer_optimal,
        mosek.solsta.prim_feas,
        mosek.solsta.prim_and_dual_feas,
    }
)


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

    Attributes:
        unconstrained: ``w_hat`` as ``{asset: weight}``.
        contributions: ``{constraint: {asset: weight}}``, keyed like
            ``PortfolioResult.shadow_prices``.
        residual: ``w* - unconstrained - sum(contributions)`` as ``{asset: weight}``.

    """

    unconstrained: dict[Hashable, float]
    contributions: dict[str, dict[Hashable, float]]
    residual: dict[Hashable, float]


#: The owner of ``frontier``'s swept volatility cap, as shadow prices name it.
_FRONTIER_CAP = "frontier max_volatility"

#: Constraints whose limits are differentiable functions of the weights: their
#: ``Limit.gradient`` is set. ``Custom`` adds rows the library cannot see.
_UNATTRIBUTABLE = (Custom,)


@dataclass(frozen=True)
class _SolverOptions:
    """Validated solver settings shared by :func:`optimize` and :func:`frontier`."""

    time_limit: float | None = None
    mip_gap: float | None = None
    accept_feasible: bool = False

    def __post_init__(self) -> None:
        """Require a positive time limit, a non-negative gap and a boolean flag."""
        if self.time_limit is not None and not (0 < self.time_limit < float("inf")):
            msg = f"time_limit must be a positive, finite number of seconds, got {self.time_limit!r}"
            raise ValueError(msg)
        if self.mip_gap is not None and not (0 <= self.mip_gap < float("inf")):
            msg = f"mip_gap must be a non-negative, finite relative gap, got {self.mip_gap!r}"
            raise ValueError(msg)
        if not isinstance(self.accept_feasible, bool):
            msg = f"accept_feasible must be True or False, got {self.accept_feasible!r}"
            raise TypeError(msg)

    def apply(self, model: mf.Model) -> None:
        """Pass the limits to MOSEK: a wall-clock limit on the whole solve and the MIO gap."""
        if self.time_limit is not None:
            model.setSolverParam("optimizerMaxTime", float(self.time_limit))
        if self.mip_gap is not None:
            model.setSolverParam("mioTolRelGap", float(self.mip_gap))


def optimize(
    risk_model: RiskModel,
    objective: Objective,
    constraints: Iterable[Constraint] = (),
    *,
    initial_weights: Vector | None = None,
    time_limit: float | None = None,
    mip_gap: float | None = None,
    accept_feasible: bool = False,
) -> PortfolioResult:
    """Find the optimal portfolio for ``objective`` under ``constraints``.

    >>> from mofinopt import constraint, objective, optimize, risk
    >>> model = risk.SampleCovariance([[0.04, 0.01], [0.01, 0.09]], assets=["a", "b"])
    >>> long_only = [constraint.LongOnly(), constraint.FullyInvested()]
    >>> goal = objective.MeanVariance({"a": 0.06, "b": 0.10}, risk_aversion=4.0)
    >>> result = optimize(model, goal, long_only)
    >>> {asset: round(weight, 2) for asset, weight in result.weights.items()}
    {'a': 0.64, 'b': 0.36}
    >>> round(result.volatility, 2)
    0.18

    Args:
        risk_model: A model from :mod:`mofinopt.risk`; it defines the assets.
        objective: An objective from :mod:`mofinopt.objective`.
        constraints: Constraints from :mod:`mofinopt.constraint`, or risk limits made by
            ``risk_model`` (``max_volatility``, ``exposure_bounds``).
        initial_weights: The current holdings, as ``{asset: weight}`` (every asset
            required) or an array in asset order. Trade-based constraints such as
            ``constraint.MaxTurnover`` measure ``w - initial_weights``, and the result
            reports the turnover.
        time_limit: Stop the solver after this many seconds (wall clock). The limit applies
            to each solve: explaining an infeasible problem solves it several more times,
            so the whole call can take longer.
        mip_gap: Relative optimality gap at which a problem with integer variables
            (``constraint.MaxPositions``, ``constraint.MinPosition``) counts as solved;
            MOSEK's default is ``1e-4``.
        accept_feasible: Return the best integer solution found when the solver stops
            (at ``time_limit``, say) before proving it optimal. The result's ``status``
            is then ``"feasible"`` and its ``mip_gap`` says how far from proven it is.
            By default such a stop raises :class:`OptimizationError`.

    Returns:
        The optimal portfolio and its statistics.

    Raises:
        TypeError: If an argument is not a risk model, objective or constraint.
        ValueError: If labelled inputs do not match the risk model's assets, or a
            solver setting is out of range.
        OptimizationError: If no optimal portfolio exists (e.g. infeasible constraints),
            or the solver stops before proving one optimal and ``accept_feasible`` is off.
        LicenseError: If MOSEK cannot check out a license (a subclass of
            ``OptimizationError``).

    """
    constraints = _check_arguments(risk_model, objective, constraints)
    options = _SolverOptions(time_limit, mip_gap, accept_feasible)
    with run(), mf.Model("mofinopt") as model:
        problem = _build(model, risk_model, objective, constraints, initial_weights)
        options.apply(model)
        check = _rebuilt(risk_model, objective, initial_weights, options)
        diagnose = _diagnosis(model, [problem], lambda keys: check([problem.applied[i] for _, i in keys]))
        solution = _solved_weights(model, problem, options=options, diagnose=diagnose)
        return _result(risk_model, objective, solution, problem)


def frontier(
    risk_model: RiskModel,
    objective: Objective,
    constraints: Iterable[Constraint] = (),
    *,
    risk_aversions: Iterable[float] | None = None,
    max_volatilities: Iterable[float] | None = None,
    initial_weights: Vector | None = None,
    time_limit: float | None = None,
    mip_gap: float | None = None,
    accept_feasible: bool = False,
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

    >>> from mofinopt import constraint, frontier, objective, risk
    >>> model = risk.SampleCovariance([[0.04, 0.01], [0.01, 0.09]], assets=["a", "b"])
    >>> long_only = [constraint.LongOnly(), constraint.FullyInvested()]
    >>> goal = objective.MeanVariance({"a": 0.06, "b": 0.10})
    >>> results = frontier(model, goal, long_only, risk_aversions=[1.0, 4.0])
    >>> [round(result.weights["b"], 2) for result in results]
    [0.64, 0.36]

    Args:
        risk_model: A model from :mod:`mofinopt.risk`; it defines the assets.
        objective: An objective from :mod:`mofinopt.objective`.
        constraints: As for :func:`optimize`.
        risk_aversions: Positive risk aversions to sweep.
        max_volatilities: Positive volatility limits to sweep.
        initial_weights: As for :func:`optimize`.
        time_limit: As for :func:`optimize`; the limit applies to each solve.
        mip_gap: As for :func:`optimize`.
        accept_feasible: As for :func:`optimize`; each result reports its own ``status``.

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
    if isinstance(objective, _Ratio):
        msg = f"frontier does not take objective.{type(objective).__name__}: it has a single optimum; use optimize"
        raise TypeError(msg)
    options = _SolverOptions(time_limit, mip_gap, accept_feasible)
    name, values = _sweep(risk_aversions, max_volatilities)
    if name == "risk_aversion":
        inner = objective.objective if isinstance(objective, Penalized) else objective
        if not isinstance(inner, MeanVariance):
            msg = f"risk_aversions needs an objective.MeanVariance objective, got {type(inner).__name__}"
            raise TypeError(msg)

    with run(), mf.Model("mofinopt") as model:
        parameter = model.parameter(name)
        parameter.setValue(values[0])
        problem = _build(model, risk_model, objective, constraints, initial_weights, {name: parameter})
        options.apply(model)
        results = []
        for value in values:
            parameter.setValue(value)
            check = _rebuilt(risk_model, objective, initial_weights, options, (name, value))
            diagnose = _diagnosis(
                model, [problem], lambda keys, check=check: check([problem.applied[i] for _, i in keys])
            )
            solution = _solved_weights(model, problem, f" at {name}={value:g}", options, diagnose)
            results.append(_result(risk_model, objective, solution, problem))
        return results


def risk_budgeting(
    risk_model: RiskModel,
    budgets: Vector | None = None,
    *,
    signs: Vector | Literal["auto"] | None = None,
) -> PortfolioResult:
    """The portfolio whose risk contributions match ``budgets``.

    Asset ``i`` contributes ``w_i (Sigma w)_i`` to the variance; the result's
    contributions are in proportion to ``budgets``. With no budgets every asset
    contributes equally (risk parity). This is the exponential-cone formulation of the
    MOSEK Portfolio Cookbook, section 9.3.2: minimise
    ``w' Sigma w / 2 - sum_i b_i log(s_i w_i)`` over the orthant ``s_i w_i > 0`` and
    rescale the minimiser. Its optimality condition is exactly ``w_i (Sigma w)_i = b_i``,
    so in each orthant the problem has a unique solution and no constraints to add: a
    further constraint would break the budgets, which is why this is a function of its
    own and not an objective for :func:`optimize`.

    - ``signs=None`` (the default): long only, every weight positive, weights sum to one.
    - ``signs`` given (``+1`` long, ``-1`` short per asset): the solution in that orthant
      (section 9.3.2), scaled to gross exposure ``sum_i |w_i| = 1``. All ``+1`` gives
      the long-only portfolio.
    - ``signs="auto"``: binaries choose the orthant too, the mixed-integer problem of
      section 9.3.3, scaled to gross exposure one. The first asset is taken long, since
      ``w`` and ``-w`` have the same contributions. Each orthant holds a solution and
      the chosen one has the largest ``sum_i b_i log|w_i|`` at the common variance,
      which tends to, but need not, mean the lowest risk. The search is exponential in
      the worst case. Big-M is the bound ``|w_i| <= sqrt(w' Sigma w / lambda_min)``
      every orthant's solution meets, so the covariance must be positive definite.

    MOSEK solves the conic problem; a few Newton steps on the same objective then
    refine its solution, so the contributions match the budgets to about machine
    precision rather than the solver's tolerance. Each contribution ``w_i (Sigma w)_i``
    is positive, also for short positions.
    :meth:`RiskModel.risk_contributions` reports the contributions of the result.

    >>> from mofinopt import risk, risk_budgeting
    >>> model = risk.SampleCovariance([[0.04, 0.0], [0.0, 0.16]], assets=["a", "b"])
    >>> result = risk_budgeting(model)
    >>> {asset: round(weight, 3) for asset, weight in result.weights.items()}
    {'a': 0.667, 'b': 0.333}
    >>> {asset: round(part, 3) for asset, part in model.risk_contributions(result.weights).items()}
    {'a': 0.094, 'b': 0.094}

    Args:
        risk_model: A model from :mod:`mofinopt.risk`; it defines the assets.
        budgets: Positive risk budgets as ``{asset: budget}`` (every asset required) or
            an array in asset order. Only their proportions matter. ``None`` means
            equal budgets.
        signs: ``None``, ``"auto"``, or ``+1``/``-1`` per asset as ``{asset: sign}`` or
            an array in asset order.

    Returns:
        The portfolio and its statistics (``expected_return`` is ``None``).

    Raises:
        TypeError: If ``risk_model`` is not a risk model, or is a
            :class:`~mofinopt.risk.RobustFactorRiskModel` (its worst case has no budgets).
        ValueError: If ``budgets`` or ``signs`` do not match the assets, a budget is not
            positive and finite, a sign is not ``+1`` or ``-1``, or ``signs="auto"`` meets
            a covariance that is not positive definite.
        OptimizationError: If the solver finds no optimal solution, e.g. for a
            covariance with a zero-variance asset.
        LicenseError: If MOSEK cannot check out a license.

    """
    if not isinstance(risk_model, RiskModel):
        msg = f"risk_model must be a mofinopt.risk model, got {type(risk_model).__name__}"
        raise TypeError(msg)
    if isinstance(risk_model, RobustFactorRiskModel):
        msg = "risk_budgeting needs a variance that is a quadratic form; RobustFactorRiskModel's worst case is not"
        raise TypeError(msg)
    if budgets is None:
        b = np.full(risk_model.n_assets, 1.0 / risk_model.n_assets)
    else:
        b = align(budgets, risk_model.assets, "budgets")
        if not np.all(np.isfinite(b) & (b > 0)):
            msg = "risk_budgeting: every budget must be positive and finite"
            raise ValueError(msg)
        b = b / b.sum()
    orientation = _orientation(risk_model, signs)
    covariance = risk_model.covariance()
    # Scaling the variance by kappa scales the minimiser by 1/sqrt(kappa) and leaves the
    # normalised result unchanged. Pick kappa so the raw weights already sum to about one
    # (exactly so for equal, uncorrelated assets): the solver's accuracy is relative to
    # the weights, and daily-return variances would otherwise make them large.
    n = risk_model.n_assets
    trace = float(np.trace(covariance))
    scale = n * n / trace if trace > 0 else 1.0
    with run(), mf.Model("mofinopt-risk-budgeting") as model:
        problem = Problem(model, risk_model)
        if orientation is None:
            logs = problem.log_weights()
        elif isinstance(orientation, np.ndarray):
            logs = problem.log_abs_weights(orientation)
        else:
            # At every orthant's solution scale * w' Sigma w = sum(b) = 1, which bounds
            # each |w_i|; 1% headroom keeps the bound from touching the solution.
            bound = 1.01 * np.sqrt(1.0 / (scale * orientation))
            problem.declare_bounds(np.full(n, -bound), np.full(n, bound))
            logs = problem.log_abs_weights(None)
            model.constraint(problem.weights.index(0), mf.Domain.greaterThan(0.0))
        objective = mf.Expr.sub(mf.Expr.mul(0.5 * scale, problem.variance()), mf.Expr.dot(b, logs))
        model.objective("risk_budgeting", mf.ObjectiveSense.Minimize, objective)
        solution = _solved_weights(model, problem)
        w = solution.weights
        if orientation is None:
            w = _polish(scale * covariance, b, w)
            return _result(risk_model, None, _Solution(w / w.sum()), problem)
        s = orientation if isinstance(orientation, np.ndarray) else np.where(w < 0, -1.0, 1.0)
        w = s * _polish(scale * (s[:, None] * covariance * s[None, :]), b, s * w)
        return _result(risk_model, None, _Solution(w / np.sum(np.abs(w)), solution.status, solution.mip_gap), problem)


def _orientation(risk_model: RiskModel, signs: Vector | str | None) -> NDArray[np.float64] | float | None:
    """Check ``signs``: ``None``, the aligned array of signs, or for ``"auto"`` the covariance's smallest eigenvalue."""
    if signs is None:
        return None
    if isinstance(signs, str):
        if signs != "auto":
            msg = f"risk_budgeting: signs must be None, 'auto' or +1/-1 per asset, got {signs!r}"
            raise ValueError(msg)
        smallest = float(np.linalg.eigvalsh(risk_model.covariance())[0])
        if not smallest > 0:
            msg = "risk_budgeting: signs='auto' needs a positive definite covariance (its big-M bound)"
            raise ValueError(msg)
        return smallest
    s = align(signs, risk_model.assets, "signs")
    if not np.all((s == 1.0) | (s == -1.0)):
        msg = "risk_budgeting: every sign must be +1 or -1"
        raise ValueError(msg)
    return s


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
        msg = f"risk_model must be a mofinopt.risk model, got {type(risk_model).__name__}"
        raise TypeError(msg)
    if not isinstance(objective, Objective):
        msg = f"objective must come from mofinopt.objective, got {type(objective).__name__}"
        raise TypeError(msg)
    checked = []
    for item in constraints:
        if not isinstance(item, Constraint):
            msg = f"constraints must come from mofinopt.constraint or the risk model, got {item!r}"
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
    if isinstance(objective, _Ratio):
        _homogenise(problem, objective, constraints)
    if "max_volatility" in problem.parameters:
        with problem.owned_by(_FRONTIER_CAP):
            problem.cap_volatility(problem.parameters["max_volatility"])
    problem.apply(constraints)
    objective._apply(problem)
    if _log.isEnabledFor(logging.DEBUG):
        size = model_size(model)
        _log.debug(
            "built %s for %d assets with %d constraints: %d variables, %d rows, %d cones, %d integer variables",
            type(objective).__name__,
            risk_model.n_assets,
            len(constraints),
            *size.values(),
            extra=fields("build", objective=type(objective).__name__, assets=risk_model.n_assets, **size),
        )
    return problem


def _homogenise(problem: Problem, objective: _Ratio, constraints: list[Constraint]) -> None:
    """Prepare ``problem`` for a ratio objective (``MaximizeSharpe``, ``MaximizeDiversification``).

    Constraints that don't scale with the portfolio are refused.

    See ``Problem.homogenise``: the weights become ``y = z w`` and every constraint must
    be positively homogeneous apart from its constants (``Constraint._homogeneous``).
    """
    name = f"objective.{type(objective).__name__}"
    if any(isinstance(item, Cash) for item in constraints):
        msg = f"{name} does not take constraint.Cash: {objective._cash_reason}"
        raise TypeError(msg)
    refused = [repr(item) for item in constraints if not _homogeneous(item)]
    if refused:
        msg = (
            f"{name} cannot use {', '.join(refused)}: its constraints must scale with the "
            "portfolio (see objective.MaximizeSharpe for the ones that do)"
        )
        raise TypeError(msg)
    problem.homogenise()
    problem.infeasible_reason = objective._infeasible_reason()


def _weight_levels(problem: Problem, where: str) -> NDArray[np.float64]:
    """The solved weights; ``y / z`` in a homogenised problem (see ``Problem.homogenise``)."""
    levels = np.asarray(problem.weights.level(), dtype=np.float64)
    if problem.scale is None:
        return levels
    scale = float(problem.scale.level()[0])
    if not scale > _SCALE_TOLERANCE * max(1.0, float(np.abs(levels).sum())):
        msg = (
            f"No optimal portfolio{where}: the Sharpe ratio only approaches its best value as the positions "
            "grow without bound; add a leverage or position limit (MaxLeverage, PositionBounds)."
        )
        raise OptimizationError(msg)
    return levels / scale


@dataclass(frozen=True)
class _Solution:
    """Solved weights, whether they are proven optimal, and the integer gap if any."""

    weights: NDArray[np.float64]
    status: str = "optimal"
    mip_gap: float | None = None


_DEFAULT_OPTIONS = _SolverOptions()


def _rebuilt(
    risk_model: RiskModel,
    objective: Objective,
    initial_weights: Vector | None,
    options: _SolverOptions,
    sweep: tuple[str, float] | None = None,
) -> Callable[[list[Constraint]], bool]:
    """A test whether the problem with only the given constraints is still infeasible.

    It builds and solves a fresh model (with ``frontier``'s swept value fixed, if any).
    A subset that can't even be built (``SelfFinancing`` without its ``Cash``, say)
    does not count as infeasible.
    """

    def infeasible(constraints: list[Constraint]) -> bool:
        """Solve with only ``constraints``; True if MOSEK proves them infeasible."""
        _log.debug(
            "diagnosis: solving with %d of the constraints",
            len(constraints),
            extra=fields("diagnosis_solve", constraints=len(constraints)),
        )
        with mf.Model("mofinopt-diagnosis") as model:
            parameters = {}
            if sweep is not None:
                parameters[sweep[0]] = model.parameter(sweep[0])
                parameters[sweep[0]].setValue(sweep[1])
            try:
                _build(model, risk_model, objective, constraints, initial_weights, parameters)
            except (TypeError, ValueError):
                return False
            options.apply(model)
            _solve(model)
            return model.getProblemStatus() in _INFEASIBLE

    return infeasible


def _certificate_owners(model: mf.Model, problems: Sequence[Problem]) -> list[tuple[int, object]]:
    """``(period, owner)`` of every limit with a material entry in MOSEK's infeasibility certificate.

    The certificate is a combination of the constraints that proves they can't all
    hold (Farkas' lemma; MOSEK Modeling Cookbook, sections 2.3 and 8.2); the limits it
    uses are the candidates. Only limit rows count: the rows that define helper
    variables can always be satisfied on their own.
    """
    if model.getDualSolutionStatus() != mf.SolutionStatus.Certificate:
        return []
    model.acceptedSolutionStatus(mf.AccSolutionStatus.Certificate)
    sizes = [
        (t, limit.owner, float(np.max(np.abs(limit.constraint.dual()), initial=0.0)))
        for t, problem in enumerate(problems)
        for limit in problem.limits
    ]
    largest = max((size for *_, size in sizes), default=0.0)
    owners: list[tuple[int, object]] = []
    for t, owner, size in sizes:
        if size > _CERTIFICATE_SHARE * largest and not any(t == u and owner is other for u, other in owners):
            owners.append((t, owner))
    return owners


def _irreducible(keys: list[_Key], candidates: list[_Key], infeasible: Callable[[list[_Key]], bool]) -> list[_Key]:
    """Shrink ``candidates`` to a conflicting set from which no constraint can be dropped.

    A deletion filter: drop each constraint in turn and keep it out if the rest stays
    infeasible. If the candidates are not infeasible on their own (the certificate also
    used rows the library cannot see, a ``Custom`` constraint's), start from ``keys``.
    """
    chosen = candidates
    if not infeasible(chosen):
        chosen = keys
        if not infeasible(chosen):
            return []
    for key in list(chosen):
        rest = [other for other in chosen if other != key]
        if infeasible(rest):
            chosen = rest
    return chosen


def _diagnosis(model: mf.Model, problems: Sequence[Problem], infeasible: Callable[[list[_Key]], bool]) -> _Diagnose:
    """Explain an infeasible ``model``: which constraints (of which period) conflict.

    Returns a function, called only once the solve has failed, that gives the reason
    for the error message and the conflicting constraints.
    """

    def diagnose() -> tuple[str, tuple[Constraint, ...]]:
        """Name the conflicting constraints, from the certificate and re-solves without each."""
        _log.info("infeasible: looking for the conflicting constraints", extra=fields("diagnosis"))
        owners = _certificate_owners(model, problems)
        keys = [(t, i) for t, problem in enumerate(problems) for i in range(len(problem.applied))]
        candidates = [(t, i) for t, owner in owners for i, item in enumerate(problems[t].applied) if item is owner]
        internal = list(dict.fromkeys(owner for _, owner in owners if isinstance(owner, str)))
        chosen = _irreducible(keys, candidates, infeasible)
        period = len(problems) > 1
        names = [f"{f'period {t}: ' if period else ''}{problems[t].applied[i]!r}" for t, i in chosen]
        # By identity: constraints with dict or array fields are not hashable. A plan may
        # name the same constraint object in several periods; report it once.
        unique = {id(problems[t].applied[i]): problems[t].applied[i] for t, i in chosen}
        conflicting = tuple(unique.values())
        if not names and not internal:
            return _STATUS_MESSAGES[mf.ProblemStatus.PrimalInfeasible], ()
        parts = names + [f"the {name}" for name in internal]
        listed = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
        verb = "cannot be met" if len(parts) == 1 else "conflict"
        return f"the constraints are infeasible: {listed} {verb}", conflicting

    return diagnose


def _solved_weights(
    model: mf.Model,
    problem: Problem,
    where: str = "",
    options: _SolverOptions = _DEFAULT_OPTIONS,
    diagnose: _Diagnose | None = None,
) -> _Solution:
    """Solve ``model`` and return its solution, or raise :class:`OptimizationError`.

    A problem with integer variables that stops (at a time limit, say) with a feasible
    but unproven solution is accepted only with ``options.accept_feasible``. When a
    continuous problem is proven infeasible, ``diagnose`` names the conflicting
    constraints.
    """
    _solve(model)
    integer = model.getTask().getnumintvar() > 0
    gap = float(model.getSolverDoubleInfo("mioObjRelGap")) if integer else None
    solution_status = model.getPrimalSolutionStatus()
    _log_solve(model, where, solution_status, gap)
    if solution_status == mf.SolutionStatus.Optimal:
        return _Solution(_weight_levels(problem, where), "optimal", gap)
    if integer and solution_status == mf.SolutionStatus.Feasible:
        return _feasible_solution(model, problem, where, options, cast("float", gap))
    reason, conflicting = _failure(model, problem, options, integer=integer, diagnose=diagnose)
    msg = f"No optimal portfolio{where}: {reason}."
    raise OptimizationError(msg, conflicting)


def _status_name(model: mf.Model, solution_status: mf.SolutionStatus) -> str:
    """``"optimal"`` or ``"feasible"`` for a solution, else MOSEK's problem status (``"PrimalInfeasible"``, ...)."""
    if solution_status == mf.SolutionStatus.Optimal:
        return "optimal"
    if solution_status == mf.SolutionStatus.Feasible:
        return "feasible"
    return str(model.getProblemStatus()).removeprefix("ProblemStatus.")


def _log_solve(model: mf.Model, where: str, solution_status: mf.SolutionStatus, gap: float | None) -> None:
    """Log one ``INFO`` record per solve: its status, time and size (no results)."""
    if not _log.isEnabledFor(logging.INFO):
        return
    status = _status_name(model, solution_status)
    seconds = float(model.getSolverDoubleInfo("optimizerTime"))
    size = model_size(model)
    _log.info(
        "solve%s: %s in %.3fs (%d variables, %d rows, %d cones, %d integer variables)",
        where,
        status,
        seconds,
        *size.values(),
        extra=fields("solve", status=status, solve_seconds=seconds, mip_gap=gap, **size),
    )


def _feasible_solution(model: mf.Model, problem: Problem, where: str, options: _SolverOptions, gap: float) -> _Solution:
    """Accept an integer solution not proven optimal, if ``options.accept_feasible`` allows it."""
    if options.accept_feasible:
        _log.warning(
            "accepting an integer solution%s not proven optimal (relative gap %.3g)",
            where,
            gap,
            extra=fields("accept_feasible", mip_gap=gap),
        )
        model.acceptedSolutionStatus(mf.AccSolutionStatus.Feasible)
        return _Solution(np.asarray(problem.weights.level(), dtype=np.float64), "feasible", gap)
    msg = (
        f"No optimal portfolio{where}: the solver stopped before proving its best integer solution "
        f"optimal (relative gap {gap:.3g}); raise time_limit, loosen mip_gap, or pass "
        "accept_feasible=True to take that solution."
    )
    raise OptimizationError(msg)


def _status_reason(status: mf.ProblemStatus, problem: Problem, options: _SolverOptions) -> str:
    """The reason to report for a solve that ended in ``status``, before any diagnosis."""
    if status == mf.ProblemStatus.Unknown and options.time_limit is not None:
        return f"the solver found no solution within time_limit={options.time_limit:g}s; raise time_limit"
    if problem.infeasible_reason is not None and status in _INFEASIBLE:
        return problem.infeasible_reason
    return _STATUS_MESSAGES.get(status, f"the solver stopped without an optimal solution ({status})")


def _failure(
    model: mf.Model, problem: Problem, options: _SolverOptions, *, integer: bool, diagnose: _Diagnose | None
) -> tuple[str, tuple[Constraint, ...]]:
    """Why the solve found no solution, and the conflicting constraints when they can be named."""
    status = model.getProblemStatus()
    reason = _status_reason(status, problem, options)
    conflicting: tuple[Constraint, ...] = ()
    # A homogenised (Sharpe) problem sets its own reason: there, "infeasible" may also
    # mean that no portfolio beats the risk-free rate, so no conflict is named.
    if status in _INFEASIBLE and not integer and diagnose is not None and problem.infeasible_reason is None:
        reason, conflicting = diagnose()
    if status in _INFEASIBLE and problem.hints():
        reason = "; ".join((reason, *problem.hints()))
    return reason, conflicting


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
        gradient = cast("Gradient", limit.gradient)(w)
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
