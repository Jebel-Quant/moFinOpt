# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""A single-factor model: split risk into market and specific parts, and limit each."""

# start
from intro_data import ASSETS, MARKET, MU, SPECIFIC

from mofinopt import constraint, objective, optimize, risk

model = risk.FactorRiskModel(
    MARKET[:, None],  # loadings B: 8 assets x 1 factor (scaled by its volatility)
    [[1.0]],  # factor covariance
    SPECIFIC**2,  # specific variances
    assets=ASSETS,
    factors=["market"],
)
rules = [constraint.LongOnly(), constraint.FullyInvested()]
goal = objective.MeanVariance(MU, risk_aversion=4.0)

free = optimize(model, goal, rules)
hedged = optimize(model, goal, [*rules, model.max_factor_volatility(0.18)])
for name, r in [("free", free), ("market risk <= 18%", hedged)]:
    w = r.weights
    print(
        f"{name}: market {model.factor_volatility(w):.2%}, "
        f"specific {model.specific_volatility(w):.2%}, total {r.volatility:.2%}, "
        f"return {r.expected_return:.2%}"
    )
# end

NUMBERS = {
    "factorFreeMarket": (100 * model.factor_volatility(free.weights), 1),
    "factorFreeSpecific": (100 * model.specific_volatility(free.weights), 1),
    "factorFreeTotal": (100 * free.volatility, 1),
    "factorFreeReturn": (100 * free.expected_return, 1),
    "factorCapMarket": (100 * model.factor_volatility(hedged.weights), 1),
    "factorCapSpecific": (100 * model.specific_volatility(hedged.weights), 1),
    "factorCapTotal": (100 * hedged.volatility, 1),
    "factorCapReturn": (100 * hedged.expected_return, 1),
}
