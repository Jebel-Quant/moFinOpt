"""Portfolio objectives, used as ``objective.MaximizeReturn(mu)`` etc.

>>> from pymosek import objective
>>> objective.MinimizeRisk()
MinimizeRisk()
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

import mosek.fusion as mf

if TYPE_CHECKING:
    from pymosek._problem import Problem, Vector


class Objective(ABC):
    """What the optimiser aims for; build one with the names in this module."""

    #: Expected returns, if the objective uses them (reported back in the result).
    expected_returns: Vector | None = None

    @abstractmethod
    def _apply(self, problem: Problem) -> None:
        """Set this objective on ``problem``."""


@dataclass(frozen=True, eq=False)
class MaximizeReturn(Objective):
    """Maximise expected return ``mu' w``.

    ``expected_returns`` is a mapping from asset to expected return (matched by
    label), or an array in the risk model's asset order.

    Pair it with a risk or leverage limit (e.g. ``model.max_volatility(0.10)``),
    otherwise the optimum is unbounded.
    """

    expected_returns: Vector

    def _apply(self, problem: Problem) -> None:
        """Maximise ``mu' w``."""
        mu = problem.align(self.expected_returns, "expected_returns")
        problem.model.objective(mf.ObjectiveSense.Maximize, mf.Expr.dot(mu, problem.weights))


@dataclass(frozen=True)
class MinimizeRisk(Objective):
    """Minimise portfolio volatility (equivalently, variance)."""

    def _apply(self, problem: Problem) -> None:
        """Minimise the volatility bound ``t``."""
        problem.model.objective(mf.ObjectiveSense.Minimize, problem.volatility())


@dataclass(frozen=True, eq=False)
class MeanVariance(Objective):
    """Maximise ``mu' w - (risk_aversion / 2) * variance``."""

    expected_returns: Vector
    risk_aversion: float = 1.0

    def __post_init__(self) -> None:
        """Require positive risk aversion."""
        if not self.risk_aversion > 0:
            msg = "MeanVariance: risk_aversion must be positive"
            raise ValueError(msg)

    def _apply(self, problem: Problem) -> None:
        """Maximise ``mu' w - (gamma / 2) v`` with ``v >= variance``."""
        mu = problem.align(self.expected_returns, "expected_returns")
        problem.model.objective(
            mf.ObjectiveSense.Maximize,
            mf.Expr.sub(mf.Expr.dot(mu, problem.weights), mf.Expr.mul(0.5 * self.risk_aversion, problem.variance())),
        )
