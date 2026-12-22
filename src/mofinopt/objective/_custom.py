# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""``objective.Custom``: your own MOSEK Fusion objective, the counterpart of ``constraint.Custom`` (#179)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import mosek.fusion as mf

from mofinopt._constraint import FusionContext
from mofinopt.objective._base import Objective

if TYPE_CHECKING:
    from mofinopt._problem import Problem, Vector

_SENSES = ("maximize", "minimize")


@dataclass(frozen=True, eq=False)
class Custom(Objective):
    """Optimise your own MOSEK Fusion expression: ``function(context)`` returns it.

    ``context`` is the :class:`~mofinopt.constraint.FusionContext` that
    ``constraint.Custom`` gets: the Fusion ``model``, the ``weights`` variable, the
    ``assets``, the ``cash`` position, the ``initial_weights`` and ``align``. The function
    may add variables and constraints (cones, say) and returns a scalar Fusion expression,
    which is maximised (``sense="maximize"``, the default) or minimised. For example, the
    expected log growth ``sum_s p_s log(1 + r_s' w)`` over scenarios, one exponential cone
    per scenario::

        import mosek.fusion as mf

        def log_growth(context):
            n = len(returns)
            t = context.model.variable(n)
            wealth = mf.Expr.add(mf.Expr.constTerm(n, 1.0), mf.Expr.mul(returns, context.weights))
            context.model.constraint(
                mf.Expr.hstack(wealth, mf.Expr.constTerm(n, 1.0), t), mf.Domain.inPExpCone()
            )
            return mf.Expr.dot(probabilities, t)

        optimize(risk_model, objective.Custom(log_growth), long_only)

    Penalties combine as with the built-in objectives: subtract them from a maximised
    ``Custom``, add them to a minimised one. ``frontier`` takes it with
    ``max_volatilities=`` (the function runs once), and ``multiperiod.Period`` runs it once
    per period on that period's weights. Pass ``expected_returns`` to have the result
    report ``mu' w``; it doesn't enter the objective. Shadow prices are in the units of
    your expression. Don't solve the model or set its objective yourself. Exceptions
    raised by ``function`` propagate unchanged.

    >>> from mofinopt import objective
    >>> def nothing(context):
    ...     pass
    >>> objective.Custom(nothing, sense="minimize").sense
    'minimize'
    """

    function: Callable[[FusionContext], mf.Expression]
    sense: Literal["maximize", "minimize"] = "maximize"
    expected_returns: Vector | None = None

    def __post_init__(self) -> None:
        """Require a callable and a known sense."""
        if not callable(self.function):
            msg = f"Custom: function must be callable, got {type(self.function).__name__}"
            raise TypeError(msg)
        if self.sense not in _SENSES:
            msg = f"Custom: sense must be 'maximize' or 'minimize', got {self.sense!r}"
            raise ValueError(msg)

    def _maximizes(self) -> bool:
        """As ``sense`` says."""
        return self.sense == "maximize"

    def _expression(self, problem: Problem) -> mf.Expression:
        """Call ``function`` with a public view of ``problem``; require a scalar Fusion expression back."""
        name = getattr(self.function, "__name__", "function")
        result = self.function(FusionContext(problem))
        if not isinstance(result, mf.Expression):
            msg = f"Custom: {name} must return a Fusion expression, got {type(result).__name__}"
            raise TypeError(msg)
        if result.getSize() != 1:
            msg = f"Custom: {name} must return a scalar expression, got {result.getSize()} entries"
            raise ValueError(msg)
        return result
