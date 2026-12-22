# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""The efficient frontier: one model, re-solved for many risk aversions."""

# start
import numpy as np
from intro_data import ASSETS, MU, SIGMA

from mofinopt import constraint, frontier, objective, risk

model = risk.SampleCovariance(SIGMA, assets=ASSETS)
rules = [constraint.LongOnly(), constraint.FullyInvested()]
aversions = np.geomspace(0.5, 200, 40)

points = frontier(model, objective.MeanVariance(MU), rules, risk_aversions=aversions)
for gamma, point in list(zip(aversions, points, strict=True))[::8]:
    print(
        f"gamma {gamma:7.2f}: return {point.expected_return:6.2%}, "
        f"volatility {point.volatility:6.2%}"
    )

# The same frontier traced by volatility caps instead of risk aversions.
caps = frontier(
    model, objective.MaximizeReturn(MU), rules, max_volatilities=[0.25, 0.30]
)
print([f"{p.expected_return:.2%}" for p in caps])
# end

held = [sum(1 for w in p.weights.values() if w > 1e-4) for p in points]

NUMBERS = {
    "frontierLowVol": (100 * points[-1].volatility, 1),
    "frontierLowRet": (100 * points[-1].expected_return, 1),
    "frontierHighVol": (100 * points[0].volatility, 1),
    "frontierHighRet": (100 * points[0].expected_return, 1),
    "frontierHighSFive": (100 * points[0].weights["S5"], 0),
    "frontierMostHeld": (max(held), 0),
    "capQuarterRet": (100 * caps[0].expected_return, 1),
    "capThirtyRet": (100 * caps[1].expected_return, 1),
}
FIGURES = {
    "frontier.dat": [("vol", "ret")]
    + [(p.volatility, p.expected_return) for p in points],
}
# The weights stacked along the frontier: one closed band per asset, between the
# cumulative weight of the assets before it and including it.
vols = np.array([p.volatility for p in points])
stack = np.cumsum([[p.weights[a] for a in ASSETS] for p in points], axis=1)
for i, asset in enumerate(ASSETS):
    upper = stack[:, i]
    lower = stack[:, i - 1] if i else np.zeros(len(points))
    band = [*zip(vols, upper, strict=True), *zip(vols[::-1], lower[::-1], strict=True)]
    FIGURES[f"weights_{asset}.dat"] = [("vol", "weight"), *band]
