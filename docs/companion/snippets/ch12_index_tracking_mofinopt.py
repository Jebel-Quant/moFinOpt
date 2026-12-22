# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Eq. 12.18 with moFinOpt: least-squares index tracking, penalties on the trade."""

# start
import numpy as np
from cookbook_data import EQUAL, SIGMA, benchmark_returns, scenarios

from mofinopt import constraint, objective, optimize, risk

R = scenarios(count=200)
r = benchmark_returns(R)
R, r = R / np.sqrt(len(R) - 1), r / np.sqrt(len(R) - 1)

goal = (
    objective.MinimizeTrackingError(R, r)
    + objective.L1Penalty(1e-4, target=EQUAL)
    + objective.MarketImpact(1e-4)
)
model = risk.SampleCovariance(SIGMA)  # names the assets; the scenarios decide
budget = [constraint.FullyInvested(), constraint.LongOnly()]
result = optimize(model, goal, budget, initial_weights=EQUAL)
# end
weights = np.array(list(result.weights.values()))
trade = np.abs(weights - EQUAL)
value = float(np.sum((R @ weights - r) ** 2))
value += 1e-4 * trade.sum() + 1e-4 * (trade**1.5).sum()
