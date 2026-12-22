# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Portfolios without expected returns: risk parity and maximum diversification."""

# start
from intro_data import ASSETS, SIGMA

from mofinopt import constraint, objective, optimize, risk, risk_budgeting

model = risk.SampleCovariance(SIGMA, assets=ASSETS)
parity = risk_budgeting(model)  # every stock contributes the same risk
shares = model.risk_contributions(parity.weights)  # they add up to the volatility
total = sum(shares.values())
for asset, w in parity.weights.items():
    print(f"{asset}: weight {w:.1%}, share of risk {shares[asset] / total:.1%}")

diverse = optimize(
    model,
    objective.MaximizeDiversification(),
    [constraint.LongOnly(), constraint.FullyInvested()],
)
print(f"diversification ratio {diverse.diversification_ratio:.3f}")
# end

NUMBERS = {
    "parityVol": (100 * parity.volatility, 1),
    "parityLargest": (100 * max(parity.weights.values()), 1),
    "paritySmallest": (100 * min(parity.weights.values()), 1),
    "parityLargestAsset": (int(max(parity.weights, key=parity.weights.get)[1:]), 0),
    "divRatio": (diverse.diversification_ratio, 3),
    "divVol": (100 * diverse.volatility, 1),
}
