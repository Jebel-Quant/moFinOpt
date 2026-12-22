# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""The least risky portfolio, and the equal-weight portfolio for comparison."""

# start
from intro_data import ASSETS, EQUAL, MU, SIGMA

from mofinopt import constraint, objective, optimize, risk

model = risk.SampleCovariance(SIGMA, assets=ASSETS)
rules = [constraint.LongOnly(), constraint.FullyInvested()]

safest = optimize(model, objective.MinimizeRisk(), rules)
print(f"minimum volatility: {safest.volatility:.2%}")

equal_vol = model.volatility(EQUAL)  # risk models also evaluate any portfolio
equal_ret = sum(MU[a] * EQUAL[a] for a in ASSETS)
print(f"equal weights: return {equal_ret:.2%}, volatility {equal_vol:.2%}")
# end

NUMBERS = {
    "minVol": (100 * safest.volatility, 1),
    "minVolSThree": (100 * safest.weights["S3"], 1),
    "minVolSFour": (100 * safest.weights["S4"], 1),
    "minVolSFive": (100 * safest.weights["S5"], 1),
    "equalVol": (100 * equal_vol, 1),
    "equalReturn": (100 * equal_ret, 1),
}
