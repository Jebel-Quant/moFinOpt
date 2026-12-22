# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Planning several periods at once when forecasts change and trading costs money."""

# start
import numpy as np
from intro_data import ASSETS, EQUAL, SIGMA, mu_vector

from mofinopt import constraint, multiperiod, objective, optimize, risk

model = risk.SampleCovariance(SIGMA, assets=ASSETS)
rules = [constraint.LongOnly(), constraint.FullyInvested()]
mu = mu_vector()
forecasts = [mu + t / 5 * (mu[::-1] - mu) for t in range(6)]  # drifts over 6 periods


def goal(forecast: np.ndarray) -> objective.Objective:
    """Mean-variance for one period, minus a fee and market impact on its trades."""
    return (
        objective.MeanVariance(dict(zip(ASSETS, forecast, strict=True)), 4.0)
        - objective.TradingCost(0.005)
        - objective.MarketImpact(0.05)
    )


plan = multiperiod.optimize(
    [multiperiod.Period(model, goal(f), rules) for f in forecasts],
    initial_weights=EQUAL,
)
print("planned turnover:", [round(p.turnover, 2) for p in plan.periods])

held, greedy = EQUAL, []  # one period at a time, never looking ahead
for f in forecasts:
    result = optimize(model, goal(f), rules, initial_weights=held)
    greedy.append(result)
    held = result.weights
print("myopic turnover: ", [round(r.turnover, 2) for r in greedy])
# end


def total_value(results: list) -> float:
    """The plan's objective: per-period mean-variance minus fee and impact, summed."""
    value, before = 0.0, np.array([EQUAL[a] for a in ASSETS])
    for f, r in zip(forecasts, results, strict=True):
        w = np.array([r.weights[a] for a in ASSETS])
        trade = np.abs(w - before)
        value += f @ w - 2.0 * w @ SIGMA @ w - 0.005 * trade.sum()
        value -= 0.05 * (trade**1.5).sum()
        before = w
    return value


NUMBERS = {
    "planValue": (total_value(list(plan.periods)), 4),
    "greedyValue": (total_value(greedy), 4),
    "planFirstTurnover": (plan.periods[0].turnover, 2),
    "greedyFirstTurnover": (greedy[0].turnover, 2),
    "planTotalTurnover": (sum(p.turnover for p in plan.periods), 2),
    "greedyTotalTurnover": (sum(r.turnover for r in greedy), 2),
}
FIGURES = {
    "turnover_plan.dat": [("period", "turnover")]
    + [(t + 1, p.turnover) for t, p in enumerate(plan.periods)],
    "turnover_myopic.dat": [("period", "turnover")]
    + [(t + 1, r.turnover) for t, r in enumerate(greedy)],
}
