# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""The ``Constraint`` base class, apart from the constraints themselves.

``risk`` builds its risk limits on this class, and ``constraint`` imports ``objective``
(for the transaction costs ``SelfFinancing`` pays), which in turn needs ``risk``. Keeping
the base here lets ``risk`` import it without that chain coming back round (#144).
Users reach it as ``constraint.Constraint``.

:class:`FusionContext`, the public view of the model handed to ``constraint.Custom`` and
``objective.Custom``, lives here for the same reason (#179); users reach it as
``constraint.FusionContext``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, ClassVar

if TYPE_CHECKING:
    from collections.abc import Hashable

    import mosek.fusion as mf
    import numpy as np
    from numpy.typing import NDArray

    from mofinopt._problem import Problem, Vector


class Constraint(ABC):
    """A portfolio constraint; build one with the names in this module (or a risk model).

    Risk limits made by a risk model are constraints too:

    >>> from mofinopt import constraint, risk
    >>> model = risk.SampleCovariance([[0.04, 0.01], [0.01, 0.09]], assets=["a", "b"])
    >>> isinstance(constraint.LongOnly(), constraint.Constraint)
    True
    >>> isinstance(model.max_volatility(0.15), constraint.Constraint)
    True
    """

    #: When ``optimize`` applies it: ``Cash`` first (0), most constraints next (1), and the
    #: integer constraints and ``SelfFinancing`` last (2), once every position bound has been declared.
    _stage: ClassVar[int] = 1

    #: Whether ``objective.MaximizeSharpe`` can use it: true when the constraint is
    #: positively homogeneous in the weights apart from its constants, which it writes
    #: through ``Problem.constrain`` or ``Problem.cap_norm`` (see ``Problem.homogenise``).
    #: Each class opts in itself; a subclass does not inherit it (see :func:`_homogeneous`).
    _homogeneous: ClassVar[bool] = False

    @abstractmethod
    def _apply(self, problem: Problem) -> None:
        """Add this constraint to ``problem``."""


def _homogeneous(item: Constraint) -> bool:
    """True if ``item``'s own class declares it homogeneous (see ``Constraint._homogeneous``).

    Only the class itself counts, not a parent: a new subclass of a homogeneous
    constraint, such as another risk limit, may add constants that don't scale, so it is
    refused until it opts in.
    """
    return bool(type(item).__dict__.get("_homogeneous", False))


class FusionContext:
    """The MOSEK Fusion model being built, as handed to a ``constraint.Custom`` or ``objective.Custom`` function.

    It is only valid during that call: the model is disposed once it is solved.

    A function that caps ``a`` at 30%, written in Fusion:

    >>> from mosek.fusion import Domain
    >>> from mofinopt import constraint, objective, optimize, risk
    >>> def cap_a(context):
    ...     position = context.weights.index(context.assets.index("a"))
    ...     context.model.constraint(position, Domain.lessThan(0.3))
    >>> model = risk.SampleCovariance([[0.04, 0.01], [0.01, 0.09]], assets=["a", "b"])
    >>> rules = [constraint.FullyInvested(), constraint.Custom(cap_a)]
    >>> result = optimize(model, objective.MinimizeRisk(), rules)
    >>> {asset: round(weight, 3) for asset, weight in result.weights.items()}
    {'a': 0.3, 'b': 0.7}
    """

    def __init__(self, problem: Problem) -> None:
        """Wrap the internal problem; only the members below are public."""
        self._problem = problem

    @property
    def model(self) -> mf.Model:
        """The ``mosek.fusion.Model``; add constraints and variables to it."""
        return self._problem.model

    @property
    def weights(self) -> mf.Variable:
        """The weights variable: one entry per asset, in :attr:`assets` order."""
        return self._problem.weights

    @property
    def assets(self) -> tuple[Hashable, ...]:
        """The asset labels, in the order of :attr:`weights`."""
        return self._problem.assets

    @property
    def cash(self) -> mf.Variable | None:
        """The cash position (a one-entry variable) if :class:`Cash` is in the list, else ``None``."""
        return self._problem.cash

    @property
    def initial_weights(self) -> NDArray[np.float64] | None:
        """The current holdings passed as ``initial_weights=``, in :attr:`assets` order; else ``None``."""
        return None if self._problem.initial is None else self._problem.initial.copy()

    def align(self, values: Vector, name: str = "values") -> NDArray[np.float64]:
        """Per-asset ``values`` (a mapping by label, every asset required, or an array) in :attr:`assets` order.

        >>> from mosek.fusion import Domain, Expr
        >>> from mofinopt import constraint, objective, optimize, risk
        >>> def esg_floor(context):
        ...     scores = context.align({"b": 2.0, "a": 8.0}, "scores")
        ...     context.model.constraint(Expr.dot(scores, context.weights), Domain.greaterThan(6.5))
        >>> model = risk.SampleCovariance([[0.04, 0.01], [0.01, 0.04]], assets=["a", "b"])
        >>> rules = [constraint.FullyInvested(), constraint.Custom(esg_floor)]
        >>> result = optimize(model, objective.MinimizeRisk(), rules)
        >>> {asset: round(weight, 3) for asset, weight in result.weights.items()}
        {'a': 0.75, 'b': 0.25}
        """
        return self._problem.align(values, name)
