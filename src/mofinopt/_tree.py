# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""The scenario tree a plan is made on: its nodes, returns and probabilities (#189).

:mod:`mofinopt._tree_solve` describes the model that is built on it. Users reach
:class:`ScenarioTree` through :mod:`mofinopt.multiperiod`.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from mofinopt._problem import Labels, labels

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

    One period with two outcomes, the first with probability 0.6:

    >>> from mofinopt import multiperiod
    >>> returns = [[0.0, 0.0], [0.20, 0.01], [-0.10, 0.01]]
    >>> tree = multiperiod.ScenarioTree([-1, 0, 0], returns, [1.0, 0.6, 0.4], assets=["stock", "bond"])
    >>> tree.decisions, tree.leaves
    ((0,), (1, 2))
    >>> multiperiod.ScenarioTree([-1, 0, 0], returns, [1.0, 0.6, 0.6])
    Traceback (most recent call last):
        ...
    ValueError: ScenarioTree: the children's probabilities must sum to 1 at nodes [0]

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
        """Each node's unconditional probability: the product of the conditional ones along its path.

        >>> from mofinopt import multiperiod
        >>> stage = [[0.20, 0.01], [-0.10, 0.01]]
        >>> tree = multiperiod.ScenarioTree.from_stages([stage, stage], [[0.6, 0.4], [0.5, 0.5]])
        >>> tree.path_probabilities().round(2).tolist()
        [1.0, 0.6, 0.4, 0.3, 0.3, 0.2, 0.2]
        """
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

        >>> from mofinopt import multiperiod
        >>> stage = [[0.20, 0.01], [-0.10, 0.01]]
        >>> tree = multiperiod.ScenarioTree.from_stages([stage, stage], assets=["stock", "bond"])
        >>> tree.parents
        (-1, 0, 0, 1, 1, 2, 2)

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
