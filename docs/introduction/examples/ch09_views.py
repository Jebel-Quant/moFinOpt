# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Black-Litterman: start from the returns the market implies, then add one view."""

# start
from intro_data import ASSETS, EQUAL, SIGMA

from mofinopt import constraint, estimate, objective, optimize, risk

prior = estimate.implied_returns(SIGMA, EQUAL, risk_aversion=2.5, assets=ASSETS)
posterior = estimate.black_litterman(
    prior,
    0.05 * SIGMA,  # how uncertain the prior is
    views=[{"S5": 1.0, "S1": -1.0}],  # "S5 beats S1 ...
    view_returns=[0.10],  # ... by 10% a year"
    view_covariance=[0.02**2],  # held with 2% uncertainty
)
model = risk.SampleCovariance(SIGMA, assets=ASSETS)
rules = [constraint.LongOnly(), constraint.FullyInvested()]
weights = {}
for name, mu in [("prior", prior), ("posterior", posterior)]:
    w = weights[name] = optimize(model, objective.MeanVariance(mu, 2.5), rules).weights
    print(
        f"{name}: S1 return {mu['S1']:.2%}, weight {w['S1']:.1%}; "
        f"S5 return {mu['S5']:.2%}, weight {w['S5']:.1%}"
    )
# end

prior_w, post_w = weights["prior"], weights["posterior"]
NUMBERS = {
    "blPriorSOne": (100 * prior["S1"], 2),
    "blPriorSFive": (100 * prior["S5"], 2),
    "blPostSOne": (100 * posterior["S1"], 2),
    "blPostSFive": (100 * posterior["S5"], 2),
    "blPriorWeight": (100 * prior_w["S5"], 1),
    "blPostWeightSFive": (100 * post_w["S5"], 1),
    "blPostWeightSOne": (100 * post_w["S1"], 1),
}
