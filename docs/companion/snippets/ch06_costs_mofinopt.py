# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Sections 6.1 and 6.3 with moFinOpt: mean-variance less linear costs and market impact."""

# start
import numpy as np
from cookbook_data import EQUAL, MU, SIGMA

from mofinopt import constraint, objective, optimize, risk

model = risk.SampleCovariance(SIGMA)
goal = (
    objective.MeanVariance(MU, 4.0)
    - objective.TradingCost(0.005)
    - objective.MarketImpact(0.05)  # exponent 3/2 by default
)
budget = [constraint.FullyInvested(), constraint.LongOnly()]
result = optimize(model, goal, budget, initial_weights=EQUAL)
# end
weights = np.array(list(result.weights.values()))
trade = np.abs(weights - EQUAL)
value = result.expected_return - 2.0 * result.volatility**2
value -= 0.005 * trade.sum() + 0.05 * (trade**1.5).sum()
