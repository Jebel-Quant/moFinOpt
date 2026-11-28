"""Exceptions raised by the portfolio API."""

from __future__ import annotations


class OptimizationError(RuntimeError):
    """The optimiser found no optimal portfolio (e.g. infeasible or unbounded constraints)."""
