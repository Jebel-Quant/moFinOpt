# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Covariance estimation: five years of monthly data, and what shrinkage buys."""

# start
from intro_data import ASSETS, SIGMA, history, vector

from mofinopt import constraint, estimate, objective, optimize

returns = history(60)  # 60 months x 8 stocks, drawn from the "true" SIGMA / 12
rules = [constraint.LongOnly(), constraint.FullyInvested()]
estimates = {
    "sample": estimate.sample(returns, assets=ASSETS),
    "Ledoit-Wolf": estimate.ledoit_wolf(returns, assets=ASSETS),
}
report = {}
for name, model in estimates.items():
    w = vector(optimize(model, objective.MinimizeRisk(), rules).weights)
    believed = (w @ model.covariance() @ w * 12) ** 0.5  # what the estimate promises
    actual = (w @ SIGMA @ w) ** 0.5  # what the true covariance delivers
    report[name] = (believed, actual)
    print(f"{name}: believed {believed:.2%}, actual {actual:.2%}")
# end

shrunk = estimate.ledoit_wolf(returns, assets=ASSETS)
NUMBERS = {
    "shrinkSampleBelieved": (100 * report["sample"][0], 2),
    "shrinkSampleActual": (100 * report["sample"][1], 2),
    "shrinkLWBelieved": (100 * report["Ledoit-Wolf"][0], 2),
    "shrinkLWActual": (100 * report["Ledoit-Wolf"][1], 2),
    "shrinkIntensity": (shrunk.shrinkage, 2),
}
