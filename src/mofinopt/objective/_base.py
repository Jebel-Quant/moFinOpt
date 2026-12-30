# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""The objective and penalty base classes, the ratio base and :class:`Penalized`."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

import mosek.fusion as mf
import numpy as np

from mofinopt._problem import as_dict, is_mapping

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from mofinopt._problem import Problem, Vector


class Penalty(ABC):
    """A cost term for an objective; build one with the penalty names in this module.

    Penalties are non-negative costs. ``objective - penalty`` charges the cost to an
    objective that is maximised (such as ``MeanVariance``), ``objective + penalty`` to
    one that is minimised (``MinimizeRisk``).

    A penalty with the wrong sign for the objective is refused:

    >>> from mofinopt import objective
    >>> isinstance(objective.L1Penalty(0.01), objective.Penalty)
    True
    >>> goal = objective.MinimizeRisk() + objective.L1Penalty(0.01)
    >>> objective.MinimizeRisk() - objective.L1Penalty(0.01)
    Traceback (most recent call last):
        ...
    TypeError: MinimizeRisk is minimised: add a penalty with +, not -
    """

    @abstractmethod
    def _cost(self, problem: Problem) -> mf.Expression:
        """Return the cost as a scalar Fusion expression (adding variables to ``problem`` as needed)."""


class Objective(ABC):
    """What the optimiser aims for; build one with the names in this module.

    >>> from mofinopt import objective
    >>> isinstance(objective.MinimizeRisk(), objective.Objective)
    True
    >>> objective.MaximizeReturn({"a": 0.06, "b": 0.10}).expected_returns
    {'a': 0.06, 'b': 0.1}
    >>> objective.MinimizeRisk().expected_returns is None
    True
    """

    #: Expected returns, if the objective uses them (reported back in the result).
    expected_returns: Vector | None = None

    def _maximizes(self) -> bool:
        """True if the objective is maximised (the default), False if minimised."""
        return True

    @abstractmethod
    def _expression(self, problem: Problem) -> mf.Expression:
        """Return the quantity to maximise or minimise (adding variables to ``problem`` as needed)."""

    def _apply(self, problem: Problem) -> None:
        """Set this objective on ``problem``."""
        problem.maximizes = self._maximizes()
        sense = mf.ObjectiveSense.Maximize if problem.maximizes else mf.ObjectiveSense.Minimize
        problem.model.objective(sense, self._expression(problem))

    def _with_penalty(self, penalty: Penalty) -> Penalized:
        """Return this objective with ``penalty`` charged as well."""
        return Penalized(self, (penalty,))

    def __sub__(self, other: object) -> Objective:
        """``objective - penalty``: charge a penalty to an objective that is maximised."""
        if not isinstance(other, Penalty):
            return NotImplemented
        if not self._maximizes():
            msg = f"{type(self).__name__} is minimised: add a penalty with +, not -"
            raise TypeError(msg)
        return self._with_penalty(other)

    def __add__(self, other: object) -> Objective:
        """``objective + penalty``: charge a penalty to an objective that is minimised."""
        if not isinstance(other, Penalty):
            return NotImplemented
        if self._maximizes():
            msg = f"{type(self).__name__} is maximised: subtract a penalty with -, not +"
            raise TypeError(msg)
        return self._with_penalty(other)


def _check_benchmark(who: str, values: Vector) -> None:
    """Require a non-empty, finite vector of benchmark weights (aligned to the assets when solving)."""
    raw = list(as_dict(values).values()) if is_mapping(values) else values
    array = np.asarray(raw, dtype=np.float64)
    if array.ndim != 1 or array.size == 0 or not np.isfinite(array).all():
        msg = f"{who}: benchmark_weights must be a non-empty, finite vector"
        raise ValueError(msg)


class _Ratio(Objective):
    """A ratio ``numerator' w / volatility``, maximised through the substitution ``y = z w``.

    ``optimize`` homogenises the problem first (``Problem.homogenise``); the ratio then
    fixes ``numerator' y = 1`` and minimises the volatility of ``y`` (MOSEK Modeling
    Cookbook, section 3.3.4). Shared by :class:`MaximizeSharpe` and
    :class:`MaximizeDiversification`, which ``optimize``, ``frontier``,
    ``multiperiod.Period`` and penalties treat alike.
    """

    #: Why ``constraint.Cash`` makes no sense with this ratio.
    _cash_reason = ""

    @abstractmethod
    def _numerator(self, problem: Problem) -> NDArray[np.float64]:
        """The per-asset coefficients ``a`` of the numerator ``a' w``."""

    @abstractmethod
    def _infeasible_reason(self) -> str:
        """Why the homogenised problem can be infeasible, for ``OptimizationError``."""

    def _apply(self, problem: Problem) -> None:
        """Minimise the volatility of the scaled weights (the reciprocal of the ratio)."""
        problem.model.objective(mf.ObjectiveSense.Minimize, self._expression(problem))

    def _expression(self, problem: Problem) -> mf.Expression:
        """Add ``a' y = 1`` and return the volatility bound of ``y``.

        ``optimize`` has already homogenised ``problem``, so ``problem.weights`` is ``y``.
        """
        name = type(self).__name__
        total = problem.budget_total
        if total is None or not total > 0:
            msg = (
                f"{name} needs a budget with a positive total, constraint.FullyInvested() or "
                f"constraint.Budget(total): the ratio doesn't change with the portfolio's scale, "
                "so the budget has to fix it"
            )
            raise ValueError(msg)
        problem.model.constraint(mf.Expr.dot(self._numerator(problem), problem.weights), mf.Domain.equalsTo(1.0))
        return problem.volatility()

    def __sub__(self, other: object) -> Objective:
        """Refuse penalties: a cost subtracted from a ratio has no conic form."""
        return self._refuse_penalty(other)

    def __add__(self, other: object) -> Objective:
        """Refuse penalties, as for ``-``."""
        return self._refuse_penalty(other)

    def _refuse_penalty(self, other: object) -> Objective:
        """Raise ``TypeError`` for a penalty; leave other operands to Python."""
        if not isinstance(other, Penalty):
            return NotImplemented
        msg = (
            f"{type(self).__name__} takes no penalties: a ratio less a cost is not a conic problem; "
            "use MeanVolatility or MeanVariance with the penalty instead"
        )
        raise TypeError(msg)


@dataclass(frozen=True, eq=False)
class Penalized(Objective):
    """An objective with penalty terms charged to it.

    Made by ``objective - penalty`` (for an objective that is maximised) or
    ``objective + penalty`` (minimised); further penalties chain:
    ``objective.MeanVariance(mu, 2.0) - objective.L1Penalty(0.002, target=x0) -
    objective.L2Penalty(0.1)``.

    >>> from mofinopt import objective
    >>> goal = objective.MinimizeRisk() + objective.L1Penalty(0.01)
    >>> type(goal).__name__
    'Penalized'
    >>> goal.objective
    MinimizeRisk()
    >>> len((goal + objective.L2Penalty(0.1)).penalties)
    2
    """

    objective: Objective
    penalties: tuple[Penalty, ...]

    def __post_init__(self) -> None:
        """Check the parts and report the inner objective's expected returns."""
        if not isinstance(self.objective, Objective):
            msg = f"Penalized: objective must come from mofinopt.objective, got {type(self.objective).__name__}"
            raise TypeError(msg)
        if not self.penalties or not all(isinstance(penalty, Penalty) for penalty in self.penalties):
            msg = "Penalized: penalties must be a non-empty tuple of penalties from mofinopt.objective"
            raise TypeError(msg)
        if isinstance(self.objective, _Ratio):
            self.objective._refuse_penalty(self.penalties[0])
        object.__setattr__(self, "expected_returns", self.objective.expected_returns)

    def _maximizes(self) -> bool:
        """Same direction as the inner objective."""
        return self.objective._maximizes()

    def _with_penalty(self, penalty: Penalty) -> Penalized:
        """Append ``penalty`` rather than nesting."""
        return Penalized(self.objective, (*self.penalties, penalty))

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return the inner objective minus (maximised) or plus (minimised) the costs."""
        cost = mf.Expr.add([penalty._cost(problem) for penalty in self.penalties])
        base = self.objective._expression(problem)
        return mf.Expr.sub(base, cost) if self._maximizes() else mf.Expr.add(base, cost)
