# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Round lots: trade whole blocks of shares in a 250,000 portfolio."""

# start
from intro_data import ASSETS, EQUAL, MU, SIGMA

from mofinopt import constraint, objective, optimize, risk

price_list = [41.0, 87.0, 152.0, 63.0, 228.0, 119.0, 95.0, 54.0]  # per share
prices = dict(zip(ASSETS, price_list, strict=True))
model = risk.SampleCovariance(SIGMA, assets=ASSETS)
result = optimize(
    model,
    objective.MeanVariance(MU, risk_aversion=4.0),
    [
        constraint.LongOnly(),
        constraint.Cash(),  # leftover money that does not fill a lot stays in cash
        constraint.Budget(1.0),
        constraint.RoundLots(prices, value=250_000, lot_sizes=100),
    ],
    initial_weights=EQUAL,
)
for asset, w in result.weights.items():
    shares = round((w - EQUAL[asset]) * 250_000 / prices[asset])
    print(f"{asset}: trade {shares:+6d} shares")
print(f"cash {result.cash:.4%}")
# end

trades = [(result.weights[a] - EQUAL[a]) * 250_000 / prices[a] for a in ASSETS]
NUMBERS = {
    "lotsCash": (100 * result.cash, 2),
    "lotsLargestTrade": (max(abs(t) for t in trades), 0),
}
