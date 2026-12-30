# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Scenario-tree planning: stochastic programming with recourse (#189).

``multiperiod.optimize`` plans one path of portfolios, fixed in advance. On a
scenario tree, each node gets its own portfolio, decided knowing the returns along
the path to it but not those after it. Non-anticipativity holds by construction,
since every scenario through a node shares that node's decision. This is the
node-based form of the multi-stage stochastic programs used in asset-liability
management (Zenios et al. 2021; Aro and Pennanen; Consigli and Dempster).

Positions are money amounts, not fractions: a node's wealth is its parent's
holdings grown by the node's returns, plus its cash flow, less its trading costs.
That keeps the dynamics linear. The constraints given for every node are the
homogeneous ones from :mod:`mofinopt.constraint`, applied with the node's wealth as
the scale ``z`` that ``objective.MaximizeSharpe`` uses (see ``Problem.homogenise``).
So ``PositionBounds(upper=0.4)`` caps each position at 40% of the node's wealth, and
the budget ``sum(holdings) = wealth`` is implied. Users reach these names through
:mod:`mofinopt.multiperiod`.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from dataclasses import dataclass
from typing import cast

import mosek.fusion as mf
import numpy as np
from numpy.typing import NDArray

from mofinopt._constraint import Constraint, _homogeneous
from mofinopt._logging import run
from mofinopt._problem import Labels, Problem, Vector, align, labelled
from mofinopt._solver import _DEFAULT_OPTIONS, _log_solve, _solve, _status_reason
from mofinopt._tree import ScenarioTree
from mofinopt._tree_goals import TreeLimit, TreeObjective, _confidence, _TreeBuild
from mofinopt.constraint import Budget
from mofinopt.errors import OptimizationError
from mofinopt.risk import SampleCovariance


@dataclass(frozen=True)
class NodeResult:
    """The plan at one decision node.

    >>> from mofinopt import constraint, multiperiod
    >>> tree = multiperiod.ScenarioTree.from_stages([[[0.20, 0.01], [-0.10, 0.01]]], assets=["stock", "bond"])
    >>> plan = multiperiod.optimize_tree(tree, multiperiod.ExpectedWealth(), [constraint.PositionBounds(0.0, 0.6)])
    >>> node = plan.nodes[0]
    >>> node.node, node.probability
    (0, 1.0)
    >>> {asset: round(weight, 2) for asset, weight in node.weights.items()}
    {'stock': 0.6, 'bond': 0.4}

    Attributes:
        node: The node's index in the tree.
        probability: Its unconditional probability.
        wealth: What it holds after rebalancing and paying its trading costs.
        holdings: The money in each asset, ``{asset: amount}``.
        weights: The holdings as fractions of ``wealth``.
        trading_cost: The costs paid to get there from the holdings it arrived with.

    """

    node: int
    probability: float
    wealth: float
    holdings: dict[Hashable, float]
    weights: dict[Hashable, float]
    trading_cost: float


@dataclass(frozen=True)
class TreePlan:
    """The optimal plan on a scenario tree.

    >>> from mofinopt import constraint, multiperiod
    >>> tree = multiperiod.ScenarioTree.from_stages([[[0.20, 0.01], [-0.10, 0.01]]], assets=["stock", "bond"])
    >>> plan = multiperiod.optimize_tree(tree, multiperiod.ExpectedWealth(), [constraint.LongOnly()])
    >>> {leaf: round(wealth, 3) for leaf, wealth in plan.terminal_wealth.items()}
    {1: 1.2, 2: 0.9}
    >>> round(plan.cvar(0.5), 3)
    0.1

    Attributes:
        nodes: The plan at every decision node, by node index.
        terminal_wealth: Wealth at every leaf, by node index.
        leaf_probabilities: Every leaf's unconditional probability, by node index.
        initial_wealth: The root's wealth before it trades (the ``W_0`` of the losses).
        objective_value: The optimal value of the objective.
        run_id: The id of the call that produced this plan, as on its log records.

    """

    nodes: dict[int, NodeResult]
    terminal_wealth: dict[int, float]
    leaf_probabilities: dict[int, float]
    initial_wealth: float
    objective_value: float
    run_id: str | None = None

    @property
    def root(self) -> NodeResult:
        """The decision to take now."""
        return self.nodes[0]

    @property
    def expected_wealth(self) -> float:
        """The expected terminal wealth."""
        return float(sum(self.leaf_probabilities[k] * w for k, w in self.terminal_wealth.items()))

    def cvar(self, confidence: float = 0.95) -> float:
        """The CVaR of the terminal loss ``initial_wealth - W`` at ``confidence``, computed from the solution.

        >>> from mofinopt import constraint, multiperiod
        >>> tree = multiperiod.ScenarioTree.from_stages([[[0.20, 0.01], [-0.10, 0.01]]], assets=["stock", "bond"])
        >>> plan = multiperiod.optimize_tree(tree, multiperiod.ExpectedWealth(), [constraint.PositionBounds(0.0, 0.6)])
        >>> round(plan.cvar(0.5), 3)
        0.056
        """
        _confidence(confidence, "TreePlan.cvar")
        losses = np.array([self.initial_wealth - w for w in self.terminal_wealth.values()])
        p = np.array(list(self.leaf_probabilities.values()))
        order = np.argsort(-losses)
        losses, p = losses[order], p[order]
        tail = 1.0 - confidence
        taken = np.minimum(p, np.maximum(tail - (np.cumsum(p) - p), 0.0))
        return float(taken @ losses / tail)


def _is_library_constraint(item: Constraint) -> bool:
    """Whether ``item``'s class comes from :mod:`mofinopt.constraint` (not a risk limit, not a user's own class)."""
    return type(item).__module__.startswith("mofinopt.constraint.")


def _checked_constraints(constraints: Iterable[object]) -> list[Constraint]:
    """The node constraints, without an implied full budget; refuse the ones that can't apply to money."""
    kept = []
    refused = []
    for item in constraints:
        if not isinstance(item, Constraint):
            msg = f"multiperiod.optimize_tree: constraints must come from mofinopt.constraint, got {item!r}"
            raise TypeError(msg)
        if isinstance(item, Budget) and type(item).__name__ in {"Budget", "FullyInvested"} and float(item.total) == 1.0:
            continue  # each node already invests exactly its wealth
        if isinstance(item, Budget) or not _homogeneous(item) or not _is_library_constraint(item):
            refused.append(repr(item))
            continue
        kept.append(item)
    if refused:
        msg = (
            f"multiperiod.optimize_tree cannot use {', '.join(refused)}: on a tree every node invests exactly "
            "its wealth, and its constraints must scale with that wealth (the ones objective.MaximizeSharpe "
            "accepts, from mofinopt.constraint; risk-model limits, trade limits, Cash and the integer "
            "constraints are not supported)"
        )
        raise TypeError(msg)
    return kept


def _check_plan_arguments(tree: object, objective: object, limits: list[TreeLimit]) -> None:
    """Type-check the tree, the objective and the terminal limits of :func:`optimize_tree`."""
    if not isinstance(tree, ScenarioTree):
        msg = f"multiperiod.optimize_tree: tree must be a multiperiod.ScenarioTree, got {type(tree).__name__}"
        raise TypeError(msg)
    if not isinstance(objective, TreeObjective):
        msg = (
            "multiperiod.optimize_tree: objective must be multiperiod.ExpectedWealth, MeanCVaR, MinimizeCVaR or "
            f"ExpectedLogWealth, got {type(objective).__name__}"
        )
        raise TypeError(msg)
    for limit in limits:
        if not isinstance(limit, TreeLimit):
            msg = (
                "multiperiod.optimize_tree: terminal_constraints must be multiperiod.MaxCVaR or MinWealth, "
                f"got {limit!r}"
            )
            raise TypeError(msg)


def _starting_position(
    assets: Labels, initial_wealth: float | None, initial_holdings: Vector | None
) -> tuple[NDArray[np.float64], float]:
    """The money held in each asset before the root trades, and the root's wealth (1 by default)."""
    if initial_holdings is None:
        return np.zeros(len(assets)), 1.0 if initial_wealth is None else float(initial_wealth)
    if initial_wealth is not None:
        msg = "multiperiod.optimize_tree: give initial_wealth or initial_holdings, not both"
        raise ValueError(msg)
    start = align(initial_holdings, assets, "initial_holdings")
    return start, float(start.sum())


def _trading_rates(assets: Labels, trading_cost: float | Vector) -> NDArray[np.float64]:
    """The proportional cost of each asset, from one rate or one per asset."""
    if isinstance(trading_cost, (int, float)):
        rates = np.full(len(assets), float(trading_cost))
    else:
        rates = align(trading_cost, assets, "trading_cost")
    if not (np.isfinite(rates).all() and (rates >= 0).all()):
        msg = "multiperiod.optimize_tree: trading_cost must be finite and >= 0"
        raise ValueError(msg)
    return rates


def _build_tree(
    model: mf.Model,
    tree: ScenarioTree,
    objective: TreeObjective,
    constraints: list[Constraint],
    limits: list[TreeLimit],
    start: NDArray[np.float64],
    start_wealth: float,
    rates: NDArray[np.float64],
) -> _TreeBuild:
    """Add a Problem per decision node, the wealth dynamics, the limits and the objective to ``model``."""
    assets = tree.asset_labels
    n = len(assets)
    placeholder = SampleCovariance(np.eye(n), assets=assets)
    gross = 1.0 + np.asarray(tree.returns, dtype=np.float64)
    flows = np.asarray(tree.cash_flows, dtype=np.float64)
    problems: dict[int, Problem] = {}
    costs: dict[int, mf.Expression] = {}

    def arriving(node: int) -> tuple[mf.Expression, mf.Expression]:
        """The holdings ``node`` arrives with, and their value plus its cash flow."""
        if node == 0:
            return mf.Expr.constTerm(start), mf.Expr.constTerm(start_wealth + flows[0])
        held = mf.Expr.mulElm(gross[node], problems[tree.parents[node]].weights)
        return held, mf.Expr.add(mf.Expr.sum(held), mf.Expr.constTerm(float(flows[node])))

    for node in tree.decisions:
        problem = Problem(model, placeholder, suffix=f"_n{node}")
        problem.homogenise()  # scale = the node's wealth after costs
        held, value = arriving(node)
        trade = mf.Expr.sub(problem.weights, held)
        if np.any(rates > 0):
            size = model.variable(f"trade_size_n{node}", n, mf.Domain.greaterThan(0.0))
            model.constraint(mf.Expr.sub(size, trade), mf.Domain.greaterThan(0.0))
            model.constraint(mf.Expr.add(size, trade), mf.Domain.greaterThan(0.0))
            cost = mf.Expr.dot(rates, size)
        else:
            cost = mf.Expr.constTerm(0.0)
        costs[node] = cost
        # wealth after costs = value arriving - costs, all of it invested
        model.constraint(
            f"wealth_n{node}", mf.Expr.sub(mf.Expr.add(problem.scale, cost), value), mf.Domain.equalsTo(0.0)
        )
        model.constraint(
            f"budget_n{node}", mf.Expr.sub(mf.Expr.sum(problem.weights), problem.scale), mf.Domain.equalsTo(0.0)
        )
        problem.apply(constraints)
        problems[node] = problem

    leaves = tree.leaves
    terminal = mf.Expr.reshape(mf.Expr.vstack([arriving(leaf)[1] for leaf in leaves]), len(leaves))
    probabilities = tree.path_probabilities()[list(leaves)]
    build = _TreeBuild(tree, model, problems, costs, terminal, probabilities, start_wealth + float(flows[0]))
    for limit in limits:
        with build.root.owned_by(limit):
            limit._apply(build)
    root = build.root
    root.maximizes = objective._maximizes()
    sense = mf.ObjectiveSense.Maximize if root.maximizes else mf.ObjectiveSense.Minimize
    model.objective(sense, objective._expression(build))
    return build


def optimize_tree(
    tree: ScenarioTree,
    objective: TreeObjective,
    constraints: Iterable[Constraint] = (),
    *,
    terminal_constraints: Iterable[TreeLimit] = (),
    initial_wealth: float | None = None,
    initial_holdings: Vector | None = None,
    trading_cost: float | Vector = 0.0,
) -> TreePlan:
    """Plan a portfolio for every node of a scenario tree at once (stochastic programming with recourse).

    Each decision node invests exactly its wealth: what it arrives with (its parent's
    holdings grown by its returns), plus its cash flow, less the proportional costs of
    trading to its new holdings. ``constraints`` apply at every decision node, scaled
    by its wealth; ``terminal_constraints`` limit the wealth at the leaves, which
    ``objective`` scores. Every node's wealth stays non-negative: the constraints are
    written for a non-negative scale, so a plan that can't avoid ruin after a large
    outflow is infeasible.

    A stock gains 20% or loses 10% in each of two periods, and a bond earns 1%. With no
    loss allowed in the worst quarter of outcomes, the plan holds more of the stock after
    a gain (node 1) and none after a loss (node 2):

    >>> from mofinopt import constraint, multiperiod
    >>> outcomes = [[0.20, 0.01], [-0.10, 0.01]]
    >>> tree = multiperiod.ScenarioTree.from_stages([outcomes] * 2, assets=["stock", "bond"])
    >>> plan = multiperiod.optimize_tree(
    ...     tree,
    ...     multiperiod.ExpectedWealth(),
    ...     [constraint.LongOnly()],
    ...     terminal_constraints=[multiperiod.MaxCVaR(0.0, 0.75)],
    ... )
    >>> [abs(round(plan.nodes[k].weights["stock"], 2)) for k in tree.decisions]
    [0.18, 0.48, 0.0]

    Args:
        tree: The scenario tree.
        objective: ``multiperiod.ExpectedWealth()``, ``MeanCVaR(risk_aversion, confidence)``,
            ``MinimizeCVaR(confidence)`` or ``ExpectedLogWealth()``.
        constraints: Homogeneous constraints from :mod:`mofinopt.constraint`
            (``LongOnly``, ``PositionBounds``, ``GroupLimits``, ``LinearConstraints``,
            ``MaxLeverage``, ...), applied at every decision node. ``FullyInvested`` is
            implied and may be left out.
        terminal_constraints: ``multiperiod.MaxCVaR(limit, confidence)`` and
            ``MinWealth(floor)`` on terminal wealth.
        initial_wealth: The cash the root invests, default 1. Not with ``initial_holdings``.
        initial_holdings: The money held in each asset now, as ``{asset: amount}``
            (every asset required) or an array; the root's trades are measured from it.
        trading_cost: Proportional cost per unit of money traded, one rate or one per
            asset, paid out of the node's wealth. Starting from ``initial_wealth``, the
            root pays it on everything it buys.

    Returns:
        The plan at every decision node and the terminal wealth at every leaf.

    Raises:
        TypeError: If the objective, a limit or a constraint is of the wrong kind.
        ValueError: If both ``initial_wealth`` and ``initial_holdings`` are given, a
            rate is negative, or a labelled input does not match the assets.
        OptimizationError: If no optimal plan exists (e.g. the limits are infeasible).
        LicenseError: If MOSEK cannot check out a license.

    """
    limits = list(terminal_constraints)
    _check_plan_arguments(tree, objective, limits)
    checked = _checked_constraints(constraints)
    start, start_wealth = _starting_position(tree.asset_labels, initial_wealth, initial_holdings)
    rates = _trading_rates(tree.asset_labels, trading_cost)

    with run() as run_id, mf.Model("mofinopt-tree") as model:
        build = _build_tree(model, tree, objective, checked, limits, start, start_wealth, rates)
        _solve(model)
        status = model.getPrimalSolutionStatus()
        _log_solve(model, " on the tree", status, None)
        if status != mf.SolutionStatus.Optimal:
            reason = _status_reason(model.getProblemStatus(), build.root, _DEFAULT_OPTIONS)
            msg = f"No optimal plan on the tree: {reason}."
            raise OptimizationError(msg)
        value = float(model.primalObjValue())
        levels = {
            node: np.asarray(problem.weights.level(), dtype=np.float64) for node, problem in build.problems.items()
        }
        wealth = {
            node: float(cast("mf.Variable", problem.scale).level()[0]) for node, problem in build.problems.items()
        }
    return _plan(tree, levels, wealth, start, start_wealth, rates, value, run_id)


def _plan(
    tree: ScenarioTree,
    levels: dict[int, NDArray[np.float64]],
    wealth: dict[int, float],
    start: NDArray[np.float64],
    start_wealth: float,
    rates: NDArray[np.float64],
    value: float,
    run_id: str | None,
) -> TreePlan:
    """The plan from the solved holdings; costs and terminal wealth recomputed from them."""
    gross = 1.0 + np.asarray(tree.returns, dtype=np.float64)
    flows = np.asarray(tree.cash_flows, dtype=np.float64)
    probabilities = tree.path_probabilities()
    nodes = {}
    for node, holdings in levels.items():
        held = start if node == 0 else gross[node] * levels[tree.parents[node]]
        share = holdings / wealth[node] if wealth[node] != 0 else np.full(holdings.size, np.nan)
        nodes[node] = NodeResult(
            node,
            float(probabilities[node]),
            wealth[node],
            labelled(holdings, tree.asset_labels),
            labelled(share, tree.asset_labels),
            float(rates @ np.abs(holdings - held)),
        )
    terminal = {leaf: float(gross[leaf] @ levels[tree.parents[leaf]] + flows[leaf]) for leaf in tree.leaves}
    leaf_probabilities = {leaf: float(probabilities[leaf]) for leaf in tree.leaves}
    return TreePlan(nodes, terminal, leaf_probabilities, start_wealth + float(flows[0]), value, run_id)
