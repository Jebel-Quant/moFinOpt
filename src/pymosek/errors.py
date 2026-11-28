"""Exceptions raised by the portfolio API."""

from __future__ import annotations


class OptimizationError(RuntimeError):
    """The optimiser found no optimal portfolio (e.g. infeasible or unbounded constraints)."""


class LicenseError(OptimizationError):
    """MOSEK could not check out a license (missing, expired or invalid ``mosek.lic``).

    A subclass of :class:`OptimizationError`, so ``except OptimizationError`` still
    catches it.
    """
