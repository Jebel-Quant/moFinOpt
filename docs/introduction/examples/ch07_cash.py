# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Cash that earns interest, and costs paid out of the portfolio itself."""

# start
from intro_data import ASSETS, EQUAL, MU, SIGMA

from mofinopt import constraint, objective, optimize, risk

model = risk.SampleCovariance(SIGMA, assets=ASSETS)
result = optimize(
    model,
    objective.MeanVariance(MU, risk_aversion=12.0),
    [
        constraint.LongOnly(),
        constraint.Cash(rate=0.03),  # a risk-free position paying 3%
        constraint.SelfFinancing(objective.TradingCost(0.01)),  # pay 1% per trade
    ],
    initial_weights=EQUAL,
)
print(
    f"invested {result.net_exposure:.2%}, cash {result.cash:.2%}, "
    f"costs {result.trading_cost:.2%}"
)
print("total:", result.net_exposure + result.cash + result.trading_cost)
# end

NUMBERS = {
    "cashInvested": (100 * result.net_exposure, 1),
    "cashCash": (100 * result.cash, 1),
    "cashCosts": (100 * result.trading_cost, 2),
}
