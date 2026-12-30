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

from abc import ABC, abstractmethod
from collections.abc import Hashable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import cast

import mosek.fusion as mf
import numpy as np
from numpy.typing import ArrayLike, NDArray

from mofinopt._constraint import Constraint, _homogeneous
from mofinopt._logging import run
from mofinopt._problem import Labels, Problem, Vector, align, labelled, labels
from mofinopt.constraint import Budget
from mofinopt.errors import OptimizationError
from mofinopt.optimizer import _DEFAULT_OPTIONS, _log_solve, _solve, _status_reason
from mofinopt.risk import SampleCovariance

#: Tolerance on the children's conditional probabilities summing to one.
_PROBABILITY_TOLERANCE = 1e-9


@dataclass(frozen=True, eq=False)
class ScenarioTree:
    """A scenario tree: nodes with parents, the returns that lead to them and their probabilities.

    Node 0 is the root (now). Every other node ``k`` has a parent ``parents[k] < k``
    and is reached with the simple returns ``returns[k]`` over the period from its
    parent, with conditional probability ``probabilities[k]`` given the parent. A
    portfolio is chosen at every node that has children. The nodes without children
    are the leaves, where the plan ends and terminal wealth is measured. Leaves may
    sit at different depths.

    Args:
        parents: One entry per node: ``-1`` for the root (node 0), else the parent's
            index, smaller than the node's own.
        returns: ``N x n`` simple returns, row ``k`` over the period ending at node
            ``k``. Row 0 is not used (no period ends at the root) and must be zero.
        probabilities: One conditional probability per node, given its parent; the
            root's is 1 and each node's children sum to 1.
        cash_flows: Money added (positive) or paid out (negative, e.g. a liability) at
            each node, before it rebalances; zero if not given.
        assets: Asset labels, default ``0 .. n-1``.

    Raises:
        ValueError: If the tree is malformed: a parent out of order, a wrong shape,
            non-finite values, probabilities that don't sum to one, or a nonzero root
            row.

    """

    parents: Sequence[int]
    returns: ArrayLike
    probabilities: ArrayLike
    cash_flows: ArrayLike | None = None
    assets: Iterable[Hashable] | None = None
    children: tuple[tuple[int, ...], ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Validate the tree and store its arrays."""
        parents = _checked_parents(self.parents)
        size = len(parents)
        returns = _checked_returns(self.returns, size)
        probabilities = _checked_probabilities(self.probabilities, size)
        children = _children(parents)
        _check_branches(children, probabilities)
        cash_flows = _checked_cash_flows(self.cash_flows, size)
        object.__setattr__(self, "parents", parents)
        object.__setattr__(self, "returns", returns)
        object.__setattr__(self, "probabilities", probabilities)
        object.__setattr__(self, "cash_flows", cash_flows)
        object.__setattr__(self, "assets", labels(self.assets, returns.shape[1], "ScenarioTree assets"))
        object.__setattr__(self, "children", children)

    @property
    def asset_labels(self) -> Labels:
        """The asset labels as a tuple (``assets`` after validation)."""
        return cast("Labels", self.assets)

    @property
    def size(self) -> int:
        """The number of nodes."""
        return len(self.parents)

    @property
    def leaves(self) -> tuple[int, ...]:
        """The nodes without children, where the plan ends."""
        return tuple(k for k in range(self.size) if not self.children[k])

    @property
    def decisions(self) -> tuple[int, ...]:
        """The nodes with children, where a portfolio is chosen."""
        return tuple(k for k in range(self.size) if self.children[k])

    def path_probabilities(self) -> NDArray[np.float64]:
        """Each node's unconditional probability: the product of the conditional ones along its path."""
        result = np.asarray(self.probabilities, dtype=np.float64).copy()
        for k in range(1, self.size):
            result[k] *= result[self.parents[k]]
        return result

    @classmethod
    def from_stages(
        cls,
        stages: Sequence[ArrayLike],
        probabilities: Sequence[ArrayLike] | None = None,
        *,
        cash_flows: Sequence[float] | None = None,
        assets: Iterable[Hashable] | None = None,
    ) -> ScenarioTree:
        """A tree with the same branching at every node: stage ``t``'s outcomes follow each node of stage ``t - 1``.

        Args:
            stages: One ``b_t x n`` array of simple returns per stage: every node of
                stage ``t - 1`` gets ``b_t`` children with these returns.
            probabilities: One array of ``b_t`` conditional probabilities per stage,
                default uniform.
            cash_flows: One cash flow per stage, paid at every node of that stage
                (the root's is stage 0, so one more entry than ``stages``); zero if not given.
            assets: Asset labels, default ``0 .. n-1``.

        """
        outcomes = [np.atleast_2d(np.asarray(stage, dtype=np.float64)) for stage in stages]
        if not outcomes:
            msg = "ScenarioTree.from_stages: give at least one stage"
            raise ValueError(msg)
        weights = _stage_probabilities(outcomes, probabilities)
        flows_by_stage = np.zeros(len(outcomes) + 1) if cash_flows is None else np.asarray(cash_flows, dtype=np.float64)
        if flows_by_stage.shape != (len(outcomes) + 1,):
            msg = "ScenarioTree.from_stages: give one cash flow per stage plus one for the root"
            raise ValueError(msg)
        _check_stage_sizes(outcomes, weights)
        parents, rows, probs, flows = [-1], [np.zeros(outcomes[0].shape[1])], [1.0], [float(flows_by_stage[0])]
        layer = [0]
        for t, (stage, p) in enumerate(zip(outcomes, weights, strict=True), start=1):
            next_layer = []
            for parent in layer:
                for row, prob in zip(stage, p, strict=True):
                    next_layer.append(len(parents))
                    parents.append(parent)
                    rows.append(row)
                    probs.append(float(prob))
                    flows.append(float(flows_by_stage[t]))
            layer = next_layer
        return cls(parents, np.vstack(rows), probs, flows, assets)


def _checked_parents(parents: Sequence[int]) -> tuple[int, ...]:
    """The parents as integers: the root first, then every node after its parent."""
    checked = tuple(int(p) for p in parents)
    if len(checked) < 2 or checked[0] != -1:
        msg = "ScenarioTree: give the root (parent -1) as node 0 and at least one other node"
        raise ValueError(msg)
    bad = [k for k in range(1, len(checked)) if not 0 <= checked[k] < k]
    if bad:
        msg = f"ScenarioTree: every node's parent must come before it; not so for nodes {bad}"
        raise ValueError(msg)
    return checked


def _checked_returns(returns: ArrayLike, size: int) -> NDArray[np.float64]:
    """The returns as a finite ``size x n`` array whose root row is zero."""
    checked = np.asarray(returns, dtype=np.float64)
    if checked.ndim != 2 or checked.shape[0] != size:
        msg = f"ScenarioTree: returns must be {size} x n (one row per node), got shape {checked.shape}"
        raise ValueError(msg)
    if not np.isfinite(checked).all():
        msg = "ScenarioTree: returns must be finite"
        raise ValueError(msg)
    if np.any(checked[0] != 0):
        msg = "ScenarioTree: row 0 of returns (the root, where no period ends) must be zero"
        raise ValueError(msg)
    return checked


def _checked_probabilities(probabilities: ArrayLike, size: int) -> NDArray[np.float64]:
    """The conditional probabilities: one finite, non-negative number per node, 1 at the root."""
    checked = np.asarray(probabilities, dtype=np.float64)
    if checked.shape != (size,) or not np.isfinite(checked).all() or (checked < 0).any():
        msg = f"ScenarioTree: probabilities must be {size} finite non-negative numbers, one per node"
        raise ValueError(msg)
    if checked[0] != 1.0:
        msg = "ScenarioTree: the root's probability must be 1"
        raise ValueError(msg)
    return checked


def _checked_cash_flows(cash_flows: ArrayLike | None, size: int) -> NDArray[np.float64]:
    """One finite cash flow per node, zero if not given."""
    checked = np.zeros(size) if cash_flows is None else np.asarray(cash_flows, dtype=np.float64)
    if checked.shape != (size,) or not np.isfinite(checked).all():
        msg = f"ScenarioTree: cash_flows must be {size} finite numbers, one per node"
        raise ValueError(msg)
    return checked


def _children(parents: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
    """Each node's children, in order."""
    children: list[list[int]] = [[] for _ in parents]
    for k in range(1, len(parents)):
        children[parents[k]].append(k)
    return tuple(tuple(c) for c in children)


def _check_branches(children: tuple[tuple[int, ...], ...], probabilities: NDArray[np.float64]) -> None:
    """Require each node's children to have probabilities summing to one."""
    off = [
        k
        for k, branch in enumerate(children)
        if branch and abs(probabilities[list(branch)].sum() - 1.0) > _PROBABILITY_TOLERANCE
    ]
    if off:
        msg = f"ScenarioTree: the children's probabilities must sum to 1 at nodes {off}"
        raise ValueError(msg)


def _stage_probabilities(
    outcomes: list[NDArray[np.float64]], probabilities: Sequence[ArrayLike] | None
) -> list[NDArray[np.float64]]:
    """One array of conditional probabilities per stage, uniform if not given."""
    if probabilities is None:
        return [np.full(stage.shape[0], 1.0 / stage.shape[0]) for stage in outcomes]
    weights = [np.asarray(p, dtype=np.float64) for p in probabilities]
    if len(weights) != len(outcomes):
        msg = "ScenarioTree.from_stages: give one probability array per stage"
        raise ValueError(msg)
    return weights


def _check_stage_sizes(outcomes: list[NDArray[np.float64]], weights: list[NDArray[np.float64]]) -> None:
    """Require one probability per outcome in every stage."""
    for t, (stage, p) in enumerate(zip(outcomes, weights, strict=True), start=1):
        if p.shape != (stage.shape[0],):
            msg = f"ScenarioTree.from_stages: stage {t} has {stage.shape[0]} outcomes but {p.size} probabilities"
            raise ValueError(msg)


class TreeObjective(ABC):
    """What a scenario-tree plan optimises: a function of terminal wealth."""

    @abstractmethod
    def _maximizes(self) -> bool:
        """True if the expression is maximised."""

    @abstractmethod
    def _expression(self, build: _TreeBuild) -> mf.Expression:
        """The scalar Fusion expression to optimise."""


class TreeLimit(ABC):
    """A limit on terminal wealth in a scenario-tree plan."""

    @abstractmethod
    def _apply(self, build: _TreeBuild) -> None:
        """Add the limit's rows."""


def _confidence(value: float, who: str) -> float:
    """Return ``value`` if it is a confidence level in (0, 1), else raise."""
    if not 0.0 < value < 1.0:
        msg = f"{who}: confidence must be in (0, 1), got {value!r}"
        raise ValueError(msg)
    return float(value)


@dataclass(frozen=True)
class ExpectedWealth(TreeObjective):
    """Maximise the expected terminal wealth ``sum_l pi_l W_l``."""

    def _maximizes(self) -> bool:
        """Maximised."""
        return True

    def _expression(self, build: _TreeBuild) -> mf.Expression:
        """``pi' W``."""
        return mf.Expr.dot(build.leaf_probabilities, build.terminal)


@dataclass(frozen=True)
class MeanCVaR(TreeObjective):
    """Maximise ``E[W] - risk_aversion * CVaR`` of the terminal loss ``W_0 - W``.

    ``W_0`` is the root's wealth before it trades. The CVaR is Rockafellar and
    Uryasev's linear form over the leaves (MOSEK Portfolio Cookbook, eq. 8.14), so the
    plan is a linear program.
    """

    risk_aversion: float
    confidence: float = 0.95

    def __post_init__(self) -> None:
        """Check the risk aversion and the confidence level."""
        if not (np.isfinite(self.risk_aversion) and self.risk_aversion >= 0):
            msg = f"multiperiod.MeanCVaR: risk_aversion must be finite and >= 0, got {self.risk_aversion!r}"
            raise ValueError(msg)
        _confidence(self.confidence, "multiperiod.MeanCVaR")

    def _maximizes(self) -> bool:
        """Maximised."""
        return True

    def _expression(self, build: _TreeBuild) -> mf.Expression:
        """``pi' W - delta * CVaR(W_0 - W)``."""
        mean = mf.Expr.dot(build.leaf_probabilities, build.terminal)
        return mf.Expr.sub(mean, mf.Expr.mul(float(self.risk_aversion), build.cvar(self.confidence)))


@dataclass(frozen=True)
class MinimizeCVaR(TreeObjective):
    """Minimise the CVaR of the terminal loss ``W_0 - W`` over the leaves."""

    confidence: float = 0.95

    def __post_init__(self) -> None:
        """Check the confidence level."""
        _confidence(self.confidence, "multiperiod.MinimizeCVaR")

    def _maximizes(self) -> bool:
        """Minimised."""
        return False

    def _expression(self, build: _TreeBuild) -> mf.Expression:
        """``CVaR(W_0 - W)``."""
        return build.cvar(self.confidence)


@dataclass(frozen=True)
class ExpectedLogWealth(TreeObjective):
    """Maximise the expected log of terminal wealth ``sum_l pi_l log W_l``: growth-optimal (Kelly) over the tree.

    One exponential cone per leaf of positive probability, which also keeps its
    terminal wealth non-negative.
    """

    def _maximizes(self) -> bool:
        """Maximised."""
        return True

    def _expression(self, build: _TreeBuild) -> mf.Expression:
        """``pi' log W`` over the leaves of positive probability."""
        keep = np.flatnonzero(build.leaf_probabilities > 0).astype(np.int32)
        return build.root.expected_log(build.terminal.pick(keep), build.leaf_probabilities[keep])


@dataclass(frozen=True)
class MaxCVaR(TreeLimit):
    """Cap the CVaR of the terminal loss ``W_0 - W`` at ``limit`` (money, like the wealth)."""

    limit: float
    confidence: float = 0.95

    def __post_init__(self) -> None:
        """Check the limit and the confidence level."""
        if not np.isfinite(self.limit):
            msg = f"multiperiod.MaxCVaR: limit must be finite, got {self.limit!r}"
            raise ValueError(msg)
        _confidence(self.confidence, "multiperiod.MaxCVaR")

    def _apply(self, build: _TreeBuild) -> None:
        """``CVaR(W_0 - W) <= limit``."""
        build.root.limit(build.cvar(self.confidence), mf.Domain.lessThan(float(self.limit)), "upper")


@dataclass(frozen=True)
class MinWealth(TreeLimit):
    """Require terminal wealth of at least ``floor`` at every leaf (a guaranteed minimum, or a liability)."""

    floor: float

    def __post_init__(self) -> None:
        """Check the floor."""
        if not np.isfinite(self.floor):
            msg = f"multiperiod.MinWealth: floor must be finite, got {self.floor!r}"
            raise ValueError(msg)

    def _apply(self, build: _TreeBuild) -> None:
        """``W_l >= floor`` for every leaf."""
        build.root.limit(build.terminal, mf.Domain.greaterThan(float(self.floor)), "lower", labels=build.tree.leaves)


@dataclass(frozen=True)
class NodeResult:
    """The plan at one decision node.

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
        """The CVaR of the terminal loss ``initial_wealth - W`` at ``confidence``, computed from the solution."""
        _confidence(confidence, "TreePlan.cvar")
        losses = np.array([self.initial_wealth - w for w in self.terminal_wealth.values()])
        p = np.array(list(self.leaf_probabilities.values()))
        order = np.argsort(-losses)
        losses, p = losses[order], p[order]
        tail = 1.0 - confidence
        taken = np.minimum(p, np.maximum(tail - (np.cumsum(p) - p), 0.0))
        return float(taken @ losses / tail)


@dataclass
class _TreeBuild:
    """The model under construction: one Problem per decision node, and the terminal wealth."""

    tree: ScenarioTree
    model: mf.Model
    problems: dict[int, Problem]
    costs: dict[int, mf.Expression]
    terminal: mf.Expression
    leaf_probabilities: NDArray[np.float64]
    initial_wealth: float

    @property
    def root(self) -> Problem:
        """The root's problem, which hosts the rows over the leaves."""
        return self.problems[0]

    def cvar(self, confidence: float) -> mf.Expression:
        """Upper bound on the CVaR of ``W_0 - W`` over the leaves, one set of variables per level."""
        losses = mf.Expr.sub(mf.Expr.constTerm(len(self.tree.leaves), self.initial_wealth), self.terminal)
        return self.root.cached(
            f"tree_cvar:{confidence!r}", lambda: self.root._tail_mean(losses, self.leaf_probabilities, confidence)
        )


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
