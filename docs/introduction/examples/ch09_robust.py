# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Robust optimisation: plan for the worst expected returns in an uncertainty set."""

# start
from intro_data import ASSETS, MU, SIGMA

from mofinopt import constraint, objective, optimize, risk, uncertainty

model = risk.SampleCovariance(SIGMA, assets=ASSETS)
rules = [constraint.LongOnly(), constraint.FullyInvested()]
# Means estimated from 5 years of data are uncertain with covariance SIGMA / 5.
doubt = uncertainty.Ellipsoid(SIGMA / 5, radius=1.0, assets=ASSETS)

results = {}
for name, goal in [
    ("nominal", objective.MeanVariance(MU, 4.0)),
    ("robust", objective.MeanVariance(MU, 4.0, uncertainty=doubt)),
]:
    r = results[name] = optimize(model, goal, rules)
    held = sum(1 for w in r.weights.values() if w > 1e-4)
    print(
        f"{name}: return {r.expected_return:.2%}, volatility {r.volatility:.2%}, "
        f"largest {max(r.weights.values()):.1%}, holds {held}"
    )
# end

nominal, robust = results["nominal"], results["robust"]
NUMBERS = {
    "robNomReturn": (100 * nominal.expected_return, 1),
    "robNomVol": (100 * nominal.volatility, 1),
    "robNomLargest": (100 * max(nominal.weights.values()), 1),
    "robRobReturn": (100 * robust.expected_return, 1),
    "robRobVol": (100 * robust.volatility, 1),
    "robRobLargest": (100 * max(robust.weights.values()), 1),
    "robRobHeld": (sum(1 for w in robust.weights.values() if w > 1e-4), 0),
}
