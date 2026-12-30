# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Explaining an infeasible problem: which constraints conflict."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import mosek.fusion as mf
import numpy as np

from mofinopt._build import _build
from mofinopt._constraint import Constraint
from mofinopt._logging import fields
from mofinopt._logging import optimizer_logger as _log
from mofinopt._problem import Problem, Vector
from mofinopt._solver import _INFEASIBLE, _STATUS_MESSAGES, _Diagnose, _solve, _SolverOptions
from mofinopt.objective import Objective
from mofinopt.risk import RiskModel

#: A certificate entry counts if it is at least this fraction of the largest one.
_CERTIFICATE_SHARE = 1e-6

#: ``(period, position in Problem.applied)``: one applied constraint of one period.
_Key = tuple[int, int]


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
