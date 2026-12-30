# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Generic portfolio constraints, used as ``constraint.CashNeutral()`` etc.

Each name is called like a function and returns a :class:`Constraint` to put in the
list passed to :func:`mofinopt.optimize`. Arguments are checked immediately, so a bad
limit fails where it is written, not at solve time.

Risk limits are not here: they belong to the risk model
(``model.max_volatility(0.10)``, ``factor_model.exposure_bounds({...})``).

For a constraint moFinOpt does not offer, :class:`Custom` hands you the MOSEK Fusion
model and the weights variable while the problem is built.

>>> from mofinopt import constraint
>>> constraint.MaxTurnover(0.2)
MaxTurnover(limit=0.2)
"""

from __future__ import annotations

from mofinopt._constraint import Constraint, FusionContext
from mofinopt.constraint._budget import Budget, Cash, CashNeutral, FullyInvested, SelfFinancing
from mofinopt.constraint._custom import Custom
from mofinopt.constraint._integer import MaxPositions, MaxTrades, MinPosition, MinTrade, RoundLots
from mofinopt.constraint._leverage import Collateral, GrossExposure, MaxLeverage, MaxShort, MaxTurnover
from mofinopt.constraint._linear import BetaBounds, GroupLimits, LinearConstraints, MinReturn
from mofinopt.constraint._position import LongOnly, MaxConcentration, MaxTopHoldings, PositionBounds

__all__ = [
    "BetaBounds",
    "Budget",
    "Cash",
    "CashNeutral",
    "Collateral",
    "Constraint",
    "Custom",
    "FullyInvested",
    "FusionContext",
    "GrossExposure",
    "GroupLimits",
    "LinearConstraints",
    "LongOnly",
    "MaxConcentration",
    "MaxLeverage",
    "MaxPositions",
    "MaxShort",
    "MaxTopHoldings",
    "MaxTrades",
    "MaxTurnover",
    "MinPosition",
    "MinReturn",
    "MinTrade",
    "PositionBounds",
    "RoundLots",
    "SelfFinancing",
]
