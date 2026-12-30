# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Exceptions raised by the portfolio API."""

from __future__ import annotations

__all__ = ["LicenseError", "OptimizationError"]


class OptimizationError(RuntimeError):
    """The optimiser found no optimal portfolio (e.g. infeasible or unbounded constraints).

    Two assets of at most 40% each can't add up to 100%:

    >>> from mofinopt import OptimizationError, constraint, objective, optimize, risk
    >>> model = risk.SampleCovariance([[0.04, 0.01], [0.01, 0.09]], assets=["a", "b"])
    >>> rules = [constraint.LongOnly(), constraint.FullyInvested(), constraint.PositionBounds(upper=0.4)]
    >>> try:
    ...     result = optimize(model, objective.MinimizeRisk(), rules)
    ... except OptimizationError as error:
    ...     print(error.conflicting)
    (FullyInvested(), PositionBounds(lower=None, upper=0.4))

    Attributes:
        conflicting: For infeasible constraints, the constraints that conflict: a set
            no portfolio can satisfy, from which none can be dropped (found from MOSEK's
            infeasibility certificate and checked by re-solving). Empty when the cause
            is something else, or for problems with integer variables.

    """

    def __init__(self, message: str, conflicting: tuple[object, ...] = ()) -> None:
        """Store ``message`` and the ``conflicting`` constraints."""
        super().__init__(message)
        self.conflicting = tuple(conflicting)


class LicenseError(OptimizationError):
    """MOSEK could not check out a license (missing, expired or invalid ``mosek.lic``).

    A subclass of :class:`OptimizationError`, so ``except OptimizationError`` still
    catches it.

    >>> from mofinopt import LicenseError, OptimizationError
    >>> issubclass(LicenseError, OptimizationError)
    True
    """
