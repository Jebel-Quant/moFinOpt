# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""A market-neutral long-short book: no exposure to the factor, leverage capped."""

# start
from intro_data import ASSETS, MARKET, MU, SPECIFIC

from mofinopt import constraint, objective, optimize, risk

model = risk.FactorRiskModel(
    MARKET[:, None], [[1.0]], SPECIFIC**2, assets=ASSETS, factors=["market"]
)
result = optimize(
    model,
    objective.MaximizeReturn(MU),
    [
        constraint.CashNeutral(),  # longs pay for shorts: weights sum to 0
        constraint.MaxLeverage(2.0),  # sum of |w| at most 2
        model.exposure_bounds({"market": (0.0, 0.0)}),  # market neutral
        model.max_volatility(0.10),
    ],
)
print(result.factor_exposures, result.gross_leverage)
print(f"return {result.expected_return:.2%}, volatility {result.volatility:.2%}")
# end

NUMBERS = {
    "neutralReturn": (100 * result.expected_return, 1),
    "neutralVol": (100 * result.volatility, 1),
    "neutralGross": (result.gross_leverage, 2),
}
