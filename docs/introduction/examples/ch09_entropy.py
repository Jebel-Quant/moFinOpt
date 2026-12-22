# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Entropy pooling: reweight the scenarios as little as possible to meet a view."""

# start
from intro_data import ASSETS, scenarios

from mofinopt import constraint, estimate, objective, optimize

prior = scenarios()  # 1000 equally likely scenarios
posterior = estimate.entropy_pooling(
    prior, views=[estimate.mean_view("S5", "<=", 0.30)], assets=ASSETS
)
means = posterior.expected_returns()  # probability-weighted means, {asset: mean}
print(f"S5 mean: {prior[:, 4].mean():.2%} -> {means['S5']:.2%}")
print(
    f"relative entropy {posterior.relative_entropy:.4f}, "
    f"largest probability {posterior.probabilities.max():.4f}"
)

w = optimize(
    posterior,  # a scenario model, with the new probabilities
    objective.MinimizeCVaR(0.95),
    [
        constraint.LongOnly(),
        constraint.FullyInvested(),
        constraint.MinReturn(means, 0.25),
    ],
).weights
print({a: round(x, 3) for a, x in w.items() if x > 1e-4})
# end

NUMBERS = {
    "epPriorSFive": (100 * prior[:, 4].mean(), 1),
    "epPostSFive": (100 * means["S5"], 1),
    "epEntropy": (posterior.relative_entropy, 3),
    "epMaxProb": (1000 * posterior.probabilities.max(), 2),
}
