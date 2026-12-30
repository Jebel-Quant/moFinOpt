# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""What a scenario-tree plan optimises and what limits it: functions of terminal wealth (#189).

They add their rows to a :class:`TreeBuild`, the model that
:mod:`mofinopt._tree_solve` builds. Users reach them through :mod:`mofinopt.multiperiod`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import mosek.fusion as mf
import numpy as np
from numpy.typing import NDArray

from mofinopt._problem import Problem
from mofinopt._tree import ScenarioTree


@dataclass
class TreeBuild:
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


class TreeObjective(ABC):
    """What a scenario-tree plan optimises: a function of terminal wealth.

    >>> from mofinopt import multiperiod
    >>> isinstance(multiperiod.ExpectedWealth(), multiperiod.TreeObjective)
    True
    >>> isinstance(multiperiod.MinimizeCVaR(), multiperiod.TreeObjective)
    True
    """

    @abstractmethod
    def _maximizes(self) -> bool:
        """True if the expression is maximised."""

    @abstractmethod
    def _expression(self, build: TreeBuild) -> mf.Expression:
        """The scalar Fusion expression to optimise."""


class TreeLimit(ABC):
    """A limit on terminal wealth in a scenario-tree plan.

    >>> from mofinopt import multiperiod
    >>> isinstance(multiperiod.MaxCVaR(0.05), multiperiod.TreeLimit)
    True
    >>> isinstance(multiperiod.MinWealth(0.9), multiperiod.TreeLimit)
    True
    """

    @abstractmethod
    def _apply(self, build: TreeBuild) -> None:
        """Add the limit's rows."""


def check_confidence(value: float, who: str) -> float:
    """Return ``value`` if it is a confidence level in (0, 1), else raise."""
    if not 0.0 < value < 1.0:
        msg = f"{who}: confidence must be in (0, 1), got {value!r}"
        raise ValueError(msg)
    return float(value)


@dataclass(frozen=True)
class ExpectedWealth(TreeObjective):
    """Maximise the expected terminal wealth ``sum_l pi_l W_l``.

    The stock's expected return is 5%, so a long-only plan puts everything in it:

    >>> from mofinopt import constraint, multiperiod
    >>> tree = multiperiod.ScenarioTree.from_stages([[[0.20, 0.01], [-0.10, 0.01]]], assets=["stock", "bond"])
    >>> plan = multiperiod.optimize_tree(tree, multiperiod.ExpectedWealth(), [constraint.LongOnly()])
    >>> round(plan.expected_wealth, 3)
    1.05
    """

    def _maximizes(self) -> bool:
        """Maximised."""
        return True

    def _expression(self, build: TreeBuild) -> mf.Expression:
        """``pi' W``."""
        return mf.Expr.dot(build.leaf_probabilities, build.terminal)


@dataclass(frozen=True)
class MeanCVaR(TreeObjective):
    """Maximise ``E[W] - risk_aversion * CVaR`` of the terminal loss ``W_0 - W``.

    ``W_0`` is the root's wealth before it trades. The CVaR is Rockafellar and
    Uryasev's linear form over the leaves (MOSEK Portfolio Cookbook, eq. 8.14), so the
    plan is a linear program.

    >>> from mofinopt import multiperiod
    >>> multiperiod.MeanCVaR(risk_aversion=2.0, confidence=0.9)
    MeanCVaR(risk_aversion=2.0, confidence=0.9)
    >>> multiperiod.MeanCVaR(risk_aversion=-1.0)
    Traceback (most recent call last):
        ...
    ValueError: multiperiod.MeanCVaR: risk_aversion must be finite and >= 0, got -1.0
    """

    risk_aversion: float
    confidence: float = 0.95

    def __post_init__(self) -> None:
        """Check the risk aversion and the confidence level."""
        if not (np.isfinite(self.risk_aversion) and self.risk_aversion >= 0):
            msg = f"multiperiod.MeanCVaR: risk_aversion must be finite and >= 0, got {self.risk_aversion!r}"
            raise ValueError(msg)
        check_confidence(self.confidence, "multiperiod.MeanCVaR")

    def _maximizes(self) -> bool:
        """Maximised."""
        return True

    def _expression(self, build: TreeBuild) -> mf.Expression:
        """``pi' W - delta * CVaR(W_0 - W)``."""
        mean = mf.Expr.dot(build.leaf_probabilities, build.terminal)
        return mf.Expr.sub(mean, mf.Expr.mul(float(self.risk_aversion), build.cvar(self.confidence)))


@dataclass(frozen=True)
class MinimizeCVaR(TreeObjective):
    """Minimise the CVaR of the terminal loss ``W_0 - W`` over the leaves.

    >>> from mofinopt import multiperiod
    >>> multiperiod.MinimizeCVaR()
    MinimizeCVaR(confidence=0.95)
    >>> multiperiod.MinimizeCVaR(confidence=0.9)
    MinimizeCVaR(confidence=0.9)
    """

    confidence: float = 0.95

    def __post_init__(self) -> None:
        """Check the confidence level."""
        check_confidence(self.confidence, "multiperiod.MinimizeCVaR")

    def _maximizes(self) -> bool:
        """Minimised."""
        return False

    def _expression(self, build: TreeBuild) -> mf.Expression:
        """``CVaR(W_0 - W)``."""
        return build.cvar(self.confidence)


@dataclass(frozen=True)
class ExpectedLogWealth(TreeObjective):
    """Maximise the expected log of terminal wealth ``sum_l pi_l log W_l``: growth-optimal (Kelly) over the tree.

    One exponential cone per leaf of positive probability, which also keeps its
    terminal wealth non-negative.

    An asset gains 20% or loses 10% with equal probability; with no limit on borrowing,
    the growth-optimal plan holds 2.5 times the wealth in it:

    >>> from mofinopt import multiperiod
    >>> tree = multiperiod.ScenarioTree.from_stages([[[0.20, 0.0], [-0.10, 0.0]]], assets=["stock", "cash"])
    >>> plan = multiperiod.optimize_tree(tree, multiperiod.ExpectedLogWealth())
    >>> round(plan.root.weights["stock"], 2)
    2.5
    """

    def _maximizes(self) -> bool:
        """Maximised."""
        return True

    def _expression(self, build: TreeBuild) -> mf.Expression:
        """``pi' log W`` over the leaves of positive probability."""
        keep = np.flatnonzero(build.leaf_probabilities > 0).astype(np.int32)
        return build.root.expected_log(build.terminal.pick(keep), build.leaf_probabilities[keep])


@dataclass(frozen=True)
class MaxCVaR(TreeLimit):
    """Cap the CVaR of the terminal loss ``W_0 - W`` at ``limit`` (money, like the wealth).

    >>> from mofinopt import multiperiod
    >>> multiperiod.MaxCVaR(0.05)
    MaxCVaR(limit=0.05, confidence=0.95)
    >>> multiperiod.MaxCVaR(float("inf"))
    Traceback (most recent call last):
        ...
    ValueError: multiperiod.MaxCVaR: limit must be finite, got inf
    """

    limit: float
    confidence: float = 0.95

    def __post_init__(self) -> None:
        """Check the limit and the confidence level."""
        if not np.isfinite(self.limit):
            msg = f"multiperiod.MaxCVaR: limit must be finite, got {self.limit!r}"
            raise ValueError(msg)
        check_confidence(self.confidence, "multiperiod.MaxCVaR")

    def _apply(self, build: TreeBuild) -> None:
        """``CVaR(W_0 - W) <= limit``."""
        build.root.limit(build.cvar(self.confidence), mf.Domain.lessThan(float(self.limit)), "upper")


@dataclass(frozen=True)
class MinWealth(TreeLimit):
    """Require terminal wealth of at least ``floor`` at every leaf (a guaranteed minimum, or a liability).

    >>> from mofinopt import multiperiod
    >>> multiperiod.MinWealth(0.9)
    MinWealth(floor=0.9)
    >>> multiperiod.MinWealth(float("nan"))
    Traceback (most recent call last):
        ...
    ValueError: multiperiod.MinWealth: floor must be finite, got nan
    """

    floor: float

    def __post_init__(self) -> None:
        """Check the floor."""
        if not np.isfinite(self.floor):
            msg = f"multiperiod.MinWealth: floor must be finite, got {self.floor!r}"
            raise ValueError(msg)

    def _apply(self, build: TreeBuild) -> None:
        """``W_l >= floor`` for every leaf."""
        build.root.limit(build.terminal, mf.Domain.greaterThan(float(self.floor)), "lower", labels=build.tree.leaves)
