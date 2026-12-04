"""The entry point: ``optimize(risk_model, objective, constraints)``."""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from dataclasses import dataclass

import mosek
import mosek.fusion as mf
import numpy as np

from pymosek._problem import Problem, Vector, align, labelled
from pymosek.constraint import Constraint
from pymosek.errors import LicenseError, OptimizationError
from pymosek.objective import Objective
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

    """

    weights: dict[Hashable, float]
    expected_return: float | None
    volatility: float
    gross_leverage: float
    net_exposure: float
    factor_exposures: dict[Hashable, float] | None
    turnover: float | None = None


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
    if not isinstance(risk_model, RiskModel):
        msg = f"risk_model must be a pymosek.risk model, got {type(risk_model).__name__}"
        raise TypeError(msg)
    if not isinstance(objective, Objective):
        msg = f"objective must come from pymosek.objective, got {type(objective).__name__}"
        raise TypeError(msg)
    constraints = list(constraints)
    for item in constraints:
        if not isinstance(item, Constraint):
            msg = f"constraints must come from pymosek.constraint or the risk model, got {item!r}"
            raise TypeError(msg)

    with mf.Model("pymosek") as model:
        problem = Problem(model, risk_model, initial_weights)
        for item in constraints:
            item._apply(problem)
        objective._apply(problem)
        _solve(model)
        if model.getPrimalSolutionStatus() != mf.SolutionStatus.Optimal:
            status = model.getProblemStatus()
            reason = _STATUS_MESSAGES.get(status, f"the solver stopped without an optimal solution ({status})")
            msg = f"No optimal portfolio: {reason}."
            raise OptimizationError(msg)
        w = np.asarray(problem.weights.level(), dtype=np.float64)
        initial = problem.initial

    weights = labelled(w, risk_model.assets)
    expected_return = None
    if objective.expected_returns is not None:
        expected_return = float(align(objective.expected_returns, risk_model.assets, "expected_returns") @ w)
    return PortfolioResult(
        weights=weights,
        expected_return=expected_return,
        volatility=risk_model.volatility(w),
        gross_leverage=float(np.abs(w).sum()),
        net_exposure=float(w.sum()),
        factor_exposures=risk_model.factor_exposures(w) if isinstance(risk_model, FactorRiskModel) else None,
        turnover=None if initial is None else float(np.abs(w - initial).sum()),
    )
