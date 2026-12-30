# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Exceptions raised by the portfolio API."""

from __future__ import annotations

__all__ = ["LicenseError", "OptimizationError"]


class OptimizationError(RuntimeError):
    """The optimiser found no optimal portfolio (e.g. infeasible or unbounded constraints).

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
    """
