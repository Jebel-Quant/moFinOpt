# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Running MOSEK: solver settings, one checked solve, and the reason when it finds no solution.

Everything that solves a model goes through here: the optimiser, the multi-period and
scenario-tree plans and ``estimate.entropy_pooling``. So this module imports none of them,
nor any risk model, objective or constraint.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

import mosek
import mosek.fusion as mf
import numpy as np
from numpy.typing import NDArray

from mofinopt._constraint import Constraint
from mofinopt._logging import attach_solver_log, fields, model_size
from mofinopt._logging import optimizer_logger as _log
from mofinopt._problem import Problem
from mofinopt.errors import LicenseError, OptimizationError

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

#: The largest violation of a constraint row, bound or cone accepted in a reported
#: solution. Correct solves in the test suite stay below ``3e-6`` (mixed-integer ones
#: at MOSEK's integrality tolerance); the contradictions of #129 are of order ``0.1``.
_VIOLATION_TOLERANCE = 1e-4

#: MOSEK solution statuses that carry a primal solution worth checking.
_PRIMAL_SOLUTION = frozenset(
    {
        mosek.solsta.optimal,
        mosek.solsta.integer_optimal,
        mosek.solsta.prim_feas,
        mosek.solsta.prim_and_dual_feas,
    }
)

_LICENSE_HELP = "point MOSEKLM_LICENSE_FILE at your mosek.lic, or place the file at ~/mosek/mosek.lic"

#: Called once a continuous solve proved infeasibility: the reason and the conflicting constraints.
_Diagnose = Callable[[], tuple[str, tuple[Constraint, ...]]]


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


_DEFAULT_OPTIONS = _SolverOptions()


@dataclass(frozen=True)
class _Solution:
    """Solved weights, whether they are proven optimal, and the integer gap if any."""

    weights: NDArray[np.float64]
    status: str = "optimal"
    mip_gap: float | None = None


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


def _status_reason(status: mf.ProblemStatus, problem: Problem, options: _SolverOptions) -> str:
    """The reason to report for a solve that ended in ``status``, before any diagnosis."""
    if status == mf.ProblemStatus.Unknown and options.time_limit is not None:
        return f"the solver found no solution within time_limit={options.time_limit:g}s; raise time_limit"
    if problem.infeasible_reason is not None and status in _INFEASIBLE:
        return problem.infeasible_reason
    return _STATUS_MESSAGES.get(status, f"the solver stopped without an optimal solution ({status})")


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
