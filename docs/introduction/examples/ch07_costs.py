# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Trading costs: a proportional fee and market impact make the optimiser trade less."""

# start
from intro_data import ASSETS, EQUAL, MU, SIGMA

from mofinopt import constraint, objective, optimize, risk

model = risk.SampleCovariance(SIGMA, assets=ASSETS)
rules = [constraint.LongOnly(), constraint.FullyInvested()]

turnover = {}
for scale in [0.0, 2.0, 4.0, 8.0, 16.0]:
    goal = objective.MeanVariance(MU, risk_aversion=4.0)
    if scale:
        goal = (
            goal
            - objective.TradingCost(0.005 * scale)  # 0.5% of every trade
            - objective.MarketImpact(0.02 * scale)  # grows like |trade|^1.5
        )
    result = optimize(model, goal, rules, initial_weights=EQUAL)
    turnover[scale] = result.turnover
    print(
        f"costs x{scale:>4}: turnover {result.turnover:.2f}, "
        f"return {result.expected_return:.2%}"
    )
# end

NUMBERS = {
    "costZero": (turnover[0.0], 2),
    "costTwo": (turnover[2.0], 2),
    "costFour": (turnover[4.0], 2),
    "costEight": (turnover[8.0], 2),
    "costSixteen": (turnover[16.0], 2),
}
