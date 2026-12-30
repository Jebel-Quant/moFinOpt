# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Building the Fusion model of one optimisation from its risk model, objective and constraints."""

from __future__ import annotations

import logging
from collections.abc import Iterable

import mosek.fusion as mf

from mofinopt._constraint import Constraint, _homogeneous
from mofinopt._logging import fields, model_size
from mofinopt._logging import optimizer_logger as _log
from mofinopt._problem import Problem, Vector
from mofinopt.constraint import Cash
from mofinopt.objective import Objective
from mofinopt.objective._base import _Ratio
from mofinopt.risk import RiskModel

#: The owner of ``frontier``'s swept volatility cap, as shadow prices name it.
_FRONTIER_CAP = "frontier max_volatility"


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
