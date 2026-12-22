# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Three risk measures on the same scenarios, and the portfolio each one prefers."""

# start
from intro_data import ASSETS, MU, scenarios

from mofinopt import constraint, objective, optimize, risk

model = risk.ScenarioRiskModel(scenarios(), assets=ASSETS)  # 1000 x 8 returns
rules = [
    constraint.LongOnly(),
    constraint.FullyInvested(),
    constraint.MinReturn(MU, 0.25),  # at least 25% expected return
]
goals = {
    "variance": objective.MinimizeRisk(),
    "CVaR 95%": objective.MinimizeCVaR(confidence=0.95),
    "semi-deviation": objective.MinimizeSemiDeviation(),
}
table = {}
for name, goal in goals.items():
    w = optimize(model, goal, rules).weights
    table[name] = (model.volatility(w), model.cvar(w, 0.95), model.semi_deviation(w))
    print(
        f"{name:>15}: vol {table[name][0]:.2%}  CVaR {table[name][1]:.2%}  "
        f"semi-dev {table[name][2]:.2%}"
    )
# end

NUMBERS = {}
labels = [("Var", "variance"), ("CVaR", "CVaR 95%"), ("Semi", "semi-deviation")]
for key, name in labels:
    vol, cvar, semi = table[name]
    NUMBERS[f"measure{key}Vol"] = (100 * vol, 2)
    NUMBERS[f"measure{key}CVaR"] = (100 * cvar, 2)
    NUMBERS[f"measure{key}Semi"] = (100 * semi, 2)
