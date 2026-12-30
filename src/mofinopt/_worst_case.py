# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""What the objectives and constraints that take ``uncertainty=`` share."""

from __future__ import annotations

from dataclasses import fields
from typing import TYPE_CHECKING, Any, cast

import mosek.fusion as mf
import numpy as np
from numpy.typing import NDArray

from mofinopt.uncertainty import UncertaintySet

if TYPE_CHECKING:
    from mofinopt._problem import Problem


def check_uncertainty(who: str, value: object) -> None:
    """Require ``value`` to be ``None`` or an uncertainty set from this module."""
    if value is not None and not isinstance(value, UncertaintySet):
        msg = f"{who}: uncertainty must be a set from mofinopt.uncertainty (or None), got {type(value).__name__}"
        raise TypeError(msg)


def worst_case_return(problem: Problem, mu: NDArray[np.float64], uncertainty: UncertaintySet | None) -> mf.Expression:
    """``mu' w`` (plus the cash return), less the worst-case shortfall if there is an uncertainty set."""
    nominal = problem.expected_return(mu)
    return nominal if uncertainty is None else mf.Expr.sub(nominal, uncertainty._shortfall(problem))


def nominal_repr(self: object) -> str:
    """Dataclass-style repr that leaves out ``uncertainty=None``, so nominal objectives print as before."""
    shown = [
        f"{f.name}={getattr(self, f.name)!r}"
        for f in fields(cast("Any", self))
        if f.repr and not (f.name == "uncertainty" and getattr(self, f.name) is None)
    ]
    return f"{type(self).__name__}({', '.join(shown)})"
