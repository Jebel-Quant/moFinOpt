# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Portfolio objectives, used as ``objective.MaximizeReturn(mu)`` etc.

An objective can carry penalty terms: subtract a penalty from an objective that is
maximised, or add it to one that is minimised.

>>> from mofinopt import objective
>>> objective.MinimizeRisk()
MinimizeRisk()
>>> objective.MinimizeRisk() + objective.L1Penalty(0.01)
Penalized(objective=MinimizeRisk(), penalties=(L1Penalty(strength=0.01, target=None),))
"""

from __future__ import annotations

from mofinopt.objective._base import Objective, Penalized, Penalty
from mofinopt.objective._custom import Custom
from mofinopt.objective._penalty import FixedTradingCost, L1Penalty, L2Penalty, MarketImpact, Tiers, TradingCost
from mofinopt.objective._ratio import MaximizeDiversification, MaximizeSharpe
from mofinopt.objective._return_risk import (
    MaximizeExpectedUtility,
    MaximizeReturn,
    MeanVariance,
    MeanVolatility,
    MinimizeActiveRisk,
    MinimizeRisk,
    MinimizeTrackingError,
)
from mofinopt.objective._scenario import (
    MaximizeGrowth,
    MeanAlphaShortfall,
    MeanCVaR,
    MeanLowerPartialMoment,
    MeanMAD,
    MeanSemiDeviation,
    MinimizeAbsoluteTrackingError,
    MinimizeAlphaShortfall,
    MinimizeAverageDrawdown,
    MinimizeCDaR,
    MinimizeCVaR,
    MinimizeDownsideTrackingError,
    MinimizeEDaR,
    MinimizeEntropicRisk,
    MinimizeEVaR,
    MinimizeGini,
    MinimizeHuber,
    MinimizeLowerPartialMoment,
    MinimizeMAD,
    MinimizeMaxDrawdown,
    MinimizeRobustCVaR,
    MinimizeSemiDeviation,
    MinimizeUlcerIndex,
    MinimizeWorstRealization,
)

__all__ = [
    "Custom",
    "FixedTradingCost",
    "L1Penalty",
    "L2Penalty",
    "MarketImpact",
    "MaximizeDiversification",
    "MaximizeExpectedUtility",
    "MaximizeGrowth",
    "MaximizeReturn",
    "MaximizeSharpe",
    "MeanAlphaShortfall",
    "MeanCVaR",
    "MeanLowerPartialMoment",
    "MeanMAD",
    "MeanSemiDeviation",
    "MeanVariance",
    "MeanVolatility",
    "MinimizeAbsoluteTrackingError",
    "MinimizeActiveRisk",
    "MinimizeAlphaShortfall",
    "MinimizeAverageDrawdown",
    "MinimizeCDaR",
    "MinimizeCVaR",
    "MinimizeDownsideTrackingError",
    "MinimizeEDaR",
    "MinimizeEVaR",
    "MinimizeEntropicRisk",
    "MinimizeGini",
    "MinimizeHuber",
    "MinimizeLowerPartialMoment",
    "MinimizeMAD",
    "MinimizeMaxDrawdown",
    "MinimizeRisk",
    "MinimizeRobustCVaR",
    "MinimizeSemiDeviation",
    "MinimizeTrackingError",
    "MinimizeUlcerIndex",
    "MinimizeWorstRealization",
    "Objective",
    "Penalized",
    "Penalty",
    "Tiers",
    "TradingCost",
]
