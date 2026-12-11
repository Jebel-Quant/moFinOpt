"""The ``Constraint`` base class, apart from the constraints themselves.

``risk`` builds its risk limits on this class, and ``constraint`` imports ``objective``
(for the transaction costs ``SelfFinancing`` pays), which in turn needs ``risk``. Keeping
the base here lets ``risk`` import it without that chain coming back round (#144).
Users reach it as ``constraint.Constraint``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, ClassVar

if TYPE_CHECKING:
    from mofinopt._problem import Problem


class Constraint(ABC):
    """A portfolio constraint; build one with the names in this module (or a risk model)."""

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
