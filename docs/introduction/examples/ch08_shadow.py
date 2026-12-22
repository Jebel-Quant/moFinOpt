# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Shadow prices: what each limit costs, checked by relaxing it a little."""

# start
from intro_data import ASSETS, MU, SECTORS, SIGMA, vector

from mofinopt import PortfolioResult, constraint, objective, optimize, risk

model = risk.SampleCovariance(SIGMA, assets=ASSETS)
goal = objective.MeanVariance(MU, risk_aversion=4.0)


def solve(energy_cap: float) -> PortfolioResult:
    """Optimise with the energy sector capped at ``energy_cap``."""
    rules = [
        constraint.LongOnly(),
        constraint.FullyInvested(),
        constraint.GroupLimits(SECTORS, {"energy": (0.0, energy_cap)}),
    ]
    return optimize(model, goal, rules)


def value(result: PortfolioResult) -> float:
    """The objective mu'w - (4/2) w'Sigma w of a result."""
    w = vector(result.weights)
    return result.expected_return - 2.0 * w @ SIGMA @ w


base = solve(0.10)
for limit, price in base.shadow_prices.items():
    print(f"{limit}: {price}")
gain = (value(solve(0.101)) - value(base)) / 0.001  # relax the cap by 0.1 points
print(f"objective gain per unit of energy cap, re-solving: {gain:.4f}")
# end

energy_price = next(
    p["energy"] for k, p in base.shadow_prices.items() if "GroupLimits" in k
)
NUMBERS = {
    "shadowEnergy": (energy_price, 3),
    "shadowEnergyFD": (gain, 3),
    "shadowBudget": (base.shadow_prices["FullyInvested()"], 3),
    "shadowLongSOne": (base.shadow_prices["LongOnly()"]["S1"], 3),
    "shadowLongSFour": (base.shadow_prices["LongOnly()"]["S4"], 3),
    "shadowSFive": (100 * base.weights["S5"], 1),
}
