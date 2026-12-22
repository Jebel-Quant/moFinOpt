# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Eq. 11.5 with moFinOpt: three periods planned at once, linked by trading costs."""

# start
import numpy as np
from cookbook_data import EQUAL, MU, SIGMA

from mofinopt import constraint, multiperiod, objective, risk

model = risk.SampleCovariance(SIGMA)
budget = [constraint.FullyInvested(), constraint.LongOnly()]
periods = [
    multiperiod.Period(
        model,
        objective.MeanVariance(mu, 4.0)
        - objective.TradingCost(0.005)  # on the trade from the period before
        - objective.MarketImpact(0.05),
        budget,
    )
    for mu in [MU, 0.8 * MU, 0.6 * MU]
]
plan = multiperiod.optimize(periods, initial_weights=EQUAL)
print(plan.first.weights)  # trade this today
# end
path = [np.array(list(period.weights.values())) for period in plan.periods]
weights = np.concatenate(path)
trades = np.abs(np.diff(np.vstack([EQUAL, *path]), axis=0))
value = sum(
    float(mu @ w - 2.0 * w @ SIGMA @ w - 0.005 * d.sum() - 0.05 * (d**1.5).sum())
    for mu, w, d in zip([MU, 0.8 * MU, 0.6 * MU], path, trades, strict=True)
)
