# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""``Custom``: a constraint written in MOSEK Fusion by the user."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mofinopt._constraint import Constraint, FusionContext

if TYPE_CHECKING:
    from mofinopt._problem import Problem


@dataclass(frozen=True)
class Custom(Constraint):
    """Add your own MOSEK Fusion constraints: ``function(context)`` runs once while the model is built.

    ``context`` is a :class:`FusionContext` with the Fusion ``model``, the ``weights``
    variable, the ``assets``, the ``cash`` position and the ``initial_weights`` (when
    given), and ``align`` to put a per-asset mapping into asset order. For example, a
    floor on the portfolio's average ESG score::

        import mosek.fusion as mf

        def esg_floor(context):
            scores = context.align(esg_scores, "esg_scores")
            context.model.constraint(mf.Expr.dot(scores, context.weights), mf.Domain.greaterThan(0.6))

        optimize(risk_model, objective.MeanVariance(mu), [*long_only, constraint.Custom(esg_floor)])

    With :func:`mofinopt.frontier` the function runs once and every point satisfies it.
    Add constraints (and any variables they need) only: don't solve the model or set its
    objective (for your own objective, use ``objective.Custom``). ``PortfolioResult``
    reports the usual statistics, not your own variables.
    Exceptions raised by ``function`` propagate unchanged.

    >>> from mofinopt import constraint
    >>> def nothing(context):
    ...     pass
    >>> constraint.Custom(nothing).function.__name__
    'nothing'
    """

    function: Callable[[FusionContext], object]

    def __post_init__(self) -> None:
        """Require a callable."""
        if not callable(self.function):
            msg = f"Custom: function must be callable, got {type(self.function).__name__}"
            raise TypeError(msg)

    def _apply(self, problem: Problem) -> None:
        """Call ``function`` with a public view of ``problem``."""
        self.function(FusionContext(problem))
