# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Drawdowns: read the scenarios as a path in time; limit the worst fall from a peak."""

import numpy as np

# start
from intro_data import ASSETS, weekly_path

from mofinopt import constraint, objective, optimize, risk

path = risk.ScenarioRiskModel(weekly_path(), assets=ASSETS)  # 260 weeks, in order
rules = [constraint.LongOnly(), constraint.FullyInvested()]

calm = optimize(path, objective.MinimizeRisk(), rules)
shallow = optimize(path, objective.MinimizeMaxDrawdown(), rules)
for name, result in [("min variance", calm), ("min drawdown", shallow)]:
    w = result.weights
    print(
        f"{name}: max drawdown {path.drawdown(w):.2%}, "
        f"average drawdown {path.average_drawdown(w):.2%}, "
        f"volatility {result.volatility:.2%}"
    )
# end

returns = weekly_path()
wealth = {
    name: np.concatenate([[0.0], np.cumsum(returns @ np.array([*r.weights.values()]))])
    for name, r in [("calm", calm), ("shallow", shallow)]
}
NUMBERS = {
    "ddCalmMax": (100 * path.drawdown(calm.weights), 1),
    "ddShallowMax": (100 * path.drawdown(shallow.weights), 1),
    "ddCalmAvg": (100 * path.average_drawdown(calm.weights), 1),
    "ddShallowAvg": (100 * path.average_drawdown(shallow.weights), 1),
    "ddCalmVol": (100 * calm.volatility, 1),
    "ddShallowVol": (100 * shallow.volatility, 1),
}
FIGURES = {
    f"path_{name}.dat": [("week", "cumulative"), *enumerate(values)]
    for name, values in wealth.items()
}
