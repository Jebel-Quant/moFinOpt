# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""The entry points: ``optimize(risk_model, objective, constraints)``, ``frontier(...)`` and ``risk_budgeting(...)``."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

import mosek.fusion as mf
import numpy as np
from numpy.typing import NDArray

from mofinopt._build import _build, _check_arguments
from mofinopt._constraint import Constraint
from mofinopt._diagnosis import _diagnosis, _rebuilt
from mofinopt._logging import run
from mofinopt._problem import Problem, Vector, align
from mofinopt._results import Attribution, PortfolioResult, _result
from mofinopt._solver import _Solution, _solved_weights, _SolverOptions
from mofinopt.objective import MeanVariance, Objective, Penalized
from mofinopt.objective._base import _Ratio
from mofinopt.risk import RiskModel, RobustFactorRiskModel

__all__ = ["Attribution", "PortfolioResult", "frontier", "optimize", "risk_budgeting"]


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
