# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""The first portfolio: mean-variance on eight stocks, long only and fully invested."""

# start
from intro_data import ASSETS, MU, SIGMA

from mofinopt import constraint, objective, optimize, risk

model = risk.SampleCovariance(SIGMA, assets=ASSETS)  # 1. how risk is measured
goal = objective.MeanVariance(MU, risk_aversion=4.0)  # 2. what we want
rules = [constraint.LongOnly(), constraint.FullyInvested()]  # 3. what is allowed

result = optimize(model, goal, rules)

for asset, weight in result.weights.items():
    print(f"{asset}: {weight:7.2%}")
print(
    f"expected return {result.expected_return:.2%}, volatility {result.volatility:.2%}"
)
# end

held = {asset: weight for asset, weight in result.weights.items() if weight > 1e-4}
NUMBERS = {
    "firstReturn": (100 * result.expected_return, 1),
    "firstVol": (100 * result.volatility, 1),
    "firstHeld": (len(held), 0),
    "firstSFive": (100 * result.weights["S5"], 1),
    "firstSSix": (100 * result.weights["S6"], 1),
    "firstSSeven": (100 * result.weights["S7"], 1),
}
