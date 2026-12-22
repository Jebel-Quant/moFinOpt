# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Internal optimisation context shared by risk models, objectives and constraints.

This module and ``RiskModel._risk_vector`` are the only places that know about cones.
Everything a user touches (``risk``, ``objective``, ``constraint``, ``optimize``) is
expressed in portfolio terms.
"""

from __future__ import annotations

from mofinopt._problem._core import (
    Gradient,
    Labels,
    Limit,
    Side,
    Vector,
    align,
    as_dict,
    check_labels,
    is_mapping,
    labelled,
    labels,
    relative_entropy,
)
from mofinopt._problem._risk import RiskMixin
from mofinopt._problem._scenario import ScenarioMixin
from mofinopt._problem._scenario import _sorting_network as _sorting_network


class Problem(RiskMixin, ScenarioMixin):
    """A Fusion model under construction, plus lazily created shared building blocks.

    The state and the row-level methods live in :class:`ProblemCore`; the mixins add the
    integer, risk and scenario building blocks.
    """


__all__ = [
    "Gradient",
    "Labels",
    "Limit",
    "Problem",
    "Side",
    "Vector",
    "align",
    "as_dict",
    "check_labels",
    "is_mapping",
    "labelled",
    "labels",
    "relative_entropy",
]
