# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""The tangency portfolio: the best ratio of excess return to volatility."""

# start
from intro_data import ASSETS, MU, SIGMA

from mofinopt import constraint, objective, optimize, risk

model = risk.SampleCovariance(SIGMA, assets=ASSETS)
best = optimize(
    model,
    objective.MaximizeSharpe(MU, risk_free=0.03),
    [constraint.LongOnly(), constraint.FullyInvested()],
)
print(
    f"Sharpe ratio {best.sharpe_ratio:.3f}: return {best.expected_return:.2%}, "
    f"volatility {best.volatility:.2%}"
)
# end

NUMBERS = {
    "sharpeRatio": (best.sharpe_ratio, 3),
    "sharpeReturn": (100 * best.expected_return, 1),
    "sharpeVol": (100 * best.volatility, 1),
}
