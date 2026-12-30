# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Multi-period planning: one portfolio per period, traded off against the cost of getting there.

The MOSEK Portfolio Cookbook's simplified multi-period model (chapter 11, eq. 11.5)
plans the holdings ``w_1, ..., w_H`` over ``H`` periods at once. It maximises the sum
of each period's objective, with the trades ``w_t - w_{t-1}`` (``w_0`` the current
holdings) charged by that period's cost penalties::

    from mofinopt import constraint, multiperiod, objective

    periods = [
        multiperiod.Period(
            risk_models[t],
            objective.MeanVariance(mu[t], 2 * delta) - objective.TradingCost(a) - objective.MarketImpact(b),
            [constraint.LongOnly(), constraint.FullyInvested()],
        )
        for t in range(H)
    ]
    plan = multiperiod.optimize(periods, initial_weights=x0)
    plan.first.weights  # the portfolio to trade into now

Each :class:`Period` is the single-period problem :func:`mofinopt.optimize` would
solve: a risk model, an objective and constraints, all applied to that period's
weights. Penalties and constraints that measure trades (``TradingCost``,
``MarketImpact``, ``MaxTurnover``) measure them from the period before. Only the
first period's trade is executed (a receding horizon): the later periods are there so
it does not move into positions that are expensive to leave.

On a scenario tree, :func:`optimize_tree` goes further: it chooses a portfolio at every
node, so later decisions react to the returns realised so far (stochastic programming
with recourse). Positions there are money, every node invests exactly its wealth, and
the objectives (:class:`ExpectedWealth`, :class:`MeanCVaR`, :class:`MinimizeCVaR`,
:class:`ExpectedLogWealth`) and limits (:class:`MaxCVaR`, :class:`MinWealth`) score
terminal wealth::

    tree = multiperiod.ScenarioTree.from_stages([outcomes] * 3)
    plan = multiperiod.optimize_tree(tree, multiperiod.MeanCVaR(2.0), [constraint.LongOnly()])
    plan.root.weights  # the portfolio to trade into now

>>> from mofinopt import multiperiod, objective, risk
>>> model = risk.SampleCovariance([[0.04]])
>>> multiperiod.Period(model, objective.MinimizeRisk()).constraints
()
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import mosek.fusion as mf
import numpy as np
from numpy.typing import NDArray

from mofinopt._build import _check_arguments
from mofinopt._diagnosis import _diagnosis, _Key
from mofinopt._logging import fields, run
from mofinopt._problem import Problem, Vector, align
from mofinopt._results import PortfolioResult, _result
from mofinopt._solver import _INFEASIBLE, _Solution, _solve, _solved_weights
from mofinopt._tree import ScenarioTree
from mofinopt._tree_goals import (
    ExpectedLogWealth,
    ExpectedWealth,
    MaxCVaR,
    MeanCVaR,
    MinimizeCVaR,
    MinWealth,
    TreeLimit,
    TreeObjective,
)
from mofinopt._tree_solve import NodeResult, TreePlan, optimize_tree
from mofinopt.constraint import Constraint, SelfFinancing
from mofinopt.objective import Objective
from mofinopt.objective._base import _Ratio
from mofinopt.risk import RiskModel

_log = logging.getLogger(__name__)

__all__ = [
    "ExpectedLogWealth",
    "ExpectedWealth",
    "MaxCVaR",
    "MeanCVaR",
    "MinWealth",
    "MinimizeCVaR",
    "NodeResult",
    "Period",
    "Plan",
    "ScenarioTree",
    "TreeLimit",
    "TreeObjective",
    "TreePlan",
    "optimize",
    "optimize_tree",
]


@dataclass(frozen=True, eq=False)
class Period:
    """One period of a plan: what :func:`mofinopt.optimize` would take, for that period's weights.

    >>> from mofinopt import constraint, multiperiod, objective, risk
    >>> model = risk.SampleCovariance([[0.04, 0.01], [0.01, 0.09]], assets=["a", "b"])
    >>> period = multiperiod.Period(model, objective.MinimizeRisk(), [constraint.LongOnly()])
    >>> period.constraints
    (LongOnly(),)

    Args:
        risk_model: The period's risk model; every period must have the same assets.
        objective: The period's objective. All periods are maximised, or all minimised.
        constraints: The period's holding and trading constraints, or risk limits made
            by ``risk_model`` (CVaR caps may come from any scenario model with the same
            assets). ``constraint.SelfFinancing`` is not supported: charge
            costs in the objective (the cookbook's simplification, section 11.1.4).

    """

    risk_model: RiskModel
    objective: Objective
    constraints: Iterable[Constraint] = ()

    def __post_init__(self) -> None:
        """Type-check the parts and store the constraints as a tuple."""
        checked = tuple(_check_arguments(self.risk_model, self.objective, self.constraints))
        if isinstance(self.objective, _Ratio):
            msg = (
                f"multiperiod.Period does not support objective.{type(self.objective).__name__}: a plan adds "
                "the periods' objectives, and a sum of ratios has no conic form; use MeanVolatility or MeanVariance"
            )
            raise TypeError(msg)
        if any(isinstance(item, SelfFinancing) for item in checked):
            msg = (
                "multiperiod.Period does not support constraint.SelfFinancing: charge the costs in the "
                "objective instead (MOSEK Portfolio Cookbook, section 11.1.4)"
            )
            raise ValueError(msg)
        object.__setattr__(self, "constraints", checked)


@dataclass(frozen=True)
class Plan:
    """The optimal holdings for every period of a plan.

    >>> from mofinopt import constraint, multiperiod, objective, risk
    >>> model = risk.SampleCovariance([[0.04, 0.01], [0.01, 0.09]], assets=["a", "b"])
    >>> period = multiperiod.Period(model, objective.MinimizeRisk(), [constraint.FullyInvested()])
    >>> plan = multiperiod.optimize([period, period])
    >>> len(plan.periods)
    2
    >>> {asset: round(weight, 3) for asset, weight in plan.first.weights.items()}
    {'a': 0.727, 'b': 0.273}

    Attributes:
        periods: One result per period, in order. Period ``t``'s ``turnover`` is
            measured from period ``t - 1`` (from ``initial_weights`` for the first).

    """

    periods: tuple[PortfolioResult, ...]

    @property
    def first(self) -> PortfolioResult:
        """The first period's portfolio: the one to trade into now."""
        return self.periods[0]


def optimize(
    periods: Sequence[Period],
    *,
    initial_weights: Vector | None = None,
    terminal_weights: Vector | None = None,
) -> Plan:
    """Plan the portfolio over several periods at once (MOSEK Portfolio Cookbook, eq. 11.5).

    Builds one model with a weight vector per period and maximises (or minimises) the
    sum of the periods' objectives. Trade-based penalties and constraints in period
    ``t`` measure ``w_t - w_{t-1}``, so costs couple the periods: without them each
    period is solved as on its own. With one period this is :func:`mofinopt.optimize`.

    Trading costs hold the plan closer to the current holdings; without them ``b``
    would get 0.36 in both periods:

    >>> from mofinopt import constraint, multiperiod, objective, risk
    >>> model = risk.SampleCovariance([[0.04, 0.01], [0.01, 0.09]], assets=["a", "b"])
    >>> long_only = [constraint.LongOnly(), constraint.FullyInvested()]
    >>> goal = objective.MeanVariance({"a": 0.06, "b": 0.10}, risk_aversion=4.0) - objective.TradingCost(0.02)
    >>> periods = [multiperiod.Period(model, goal, long_only)] * 2
    >>> plan = multiperiod.optimize(periods, initial_weights={"a": 1.0, "b": 0.0})
    >>> [round(period.weights["b"], 2) for period in plan.periods]
    [0.32, 0.32]

    Args:
        periods: The periods, in order; at least one.
        initial_weights: The current holdings, as ``{asset: weight}`` (every asset
            required) or an array in asset order. The first period's trades are measured
            from them; needed if that period charges or limits trades.
        terminal_weights: If given, the last period's portfolio must equal it (eq. 11.6):
            a benchmark, say, or all zero to plan for liquidation.

    Returns:
        The planned portfolio of every period; ``plan.first`` is the one to trade into now.

    Raises:
        TypeError: If ``periods`` holds something other than :class:`Period`.
        ValueError: If there are no periods, the periods' assets differ, some periods
            are maximised and others minimised, or a labelled input does not match the assets.
        OptimizationError: If no optimal plan exists (e.g. infeasible constraints).
        LicenseError: If MOSEK cannot check out a license.

    """
    periods = _checked_periods(periods)
    assets = periods[0].risk_model.assets
    terminal = None if terminal_weights is None else align(terminal_weights, assets, "terminal_weights")

    with run(), mf.Model("mofinopt-multiperiod") as model:
        lists = [list(period.constraints) for period in periods]
        problems = _build_plan(model, periods, lists, initial_weights, terminal)

        def infeasible(keys: list[_Key]) -> bool:
            """Rebuild the plan with only the constraints ``keys`` names; True if still infeasible."""
            # Unlike optimize, no subset fails to build here: SelfFinancing (whose Cash can't
            # be dropped) is refused in plans, and integer problems are not diagnosed.
            kept = [[problems[t].applied[i] for u, i in keys if u == t] for t in range(len(periods))]
            _log.debug(
                "diagnosis: solving the plan with %d of the constraints",
                len(keys),
                extra=fields("diagnosis_solve", constraints=len(keys)),
            )
            with mf.Model("mofinopt-multiperiod-diagnosis") as trial:
                _build_plan(trial, periods, kept, initial_weights, terminal)
                _solve(trial)
                return trial.getProblemStatus() in _INFEASIBLE

        diagnose = _diagnosis(model, problems, infeasible)
        solution = _solved_weights(model, problems[0], " in the plan", diagnose=diagnose)
        results = []
        for period, problem in zip(periods, problems, strict=True):
            w = np.asarray(problem.weights.level(), dtype=np.float64)
            if problem.previous is not None:
                # Report turnover (and exact costs) against the period before.
                problem.initial = np.asarray(problem.previous.weights.level(), dtype=np.float64)
            plan_solution = _Solution(w, solution.status, solution.mip_gap)
            results.append(_result(period.risk_model, period.objective, plan_solution, problem))
    return Plan(tuple(results))


def _checked_periods(periods: Sequence[Period]) -> list[Period]:
    """The periods as a list, checked to be non-empty, on the same assets and optimised the same way."""
    periods = list(periods)
    if not periods:
        msg = "multiperiod.optimize: give at least one period"
        raise ValueError(msg)
    for period in periods:
        if not isinstance(period, Period):
            msg = f"multiperiod.optimize: periods must be multiperiod.Period, got {type(period).__name__}"
            raise TypeError(msg)
    assets = periods[0].risk_model.assets
    if any(period.risk_model.assets != assets for period in periods):
        msg = "multiperiod.optimize: every period's risk model must have the same assets, in the same order"
        raise ValueError(msg)
    maximizes = periods[0].objective._maximizes()
    if any(period.objective._maximizes() != maximizes for period in periods):
        msg = "multiperiod.optimize: the periods' objectives must all be maximised or all be minimised"
        raise ValueError(msg)
    return periods


def _build_plan(
    model: mf.Model,
    periods: list[Period],
    constraints: list[list[Constraint]],
    initial_weights: Vector | None,
    terminal: NDArray[np.float64] | None,
) -> list[Problem]:
    """Add one :class:`Problem` per period to ``model``, with ``constraints[t]`` in period ``t``, and the objective."""
    maximizes = periods[0].objective._maximizes()
    problems: list[Problem] = []
    expressions = []
    for t, (period, items) in enumerate(zip(periods, constraints, strict=True)):
        previous = problems[-1] if problems else None
        problem = Problem(
            model,
            period.risk_model,
            initial_weights if previous is None else None,
            previous=previous,
            suffix=f"_{t}",
        )
        # As in mofinopt.optimize: cash first, the integer constraints last.
        problem.apply(items)
        problem.maximizes = maximizes
        expressions.append(period.objective._expression(problem))
        problems.append(problem)
    if terminal is not None:
        last = problems[-1]
        with last.owned_by("terminal_weights"):
            last.limit(last.weights, mf.Domain.equalsTo(terminal), "equal", labels=last.assets)
    sense = mf.ObjectiveSense.Maximize if maximizes else mf.ObjectiveSense.Minimize
    model.objective(sense, mf.Expr.add(expressions))
    return problems
