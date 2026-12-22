# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Two assets: the feasible set as a curve, and the best point under a risk cap."""

import numpy as np

# start
from mofinopt import constraint, objective, optimize, risk

mu = {"bonds": 0.04, "stocks": 0.09}
cov = [[0.05**2, 0.0], [0.0, 0.20**2]]  # 5% and 20% volatility, uncorrelated
model = risk.SampleCovariance(cov, assets=["bonds", "stocks"])

result = optimize(
    model,
    objective.MaximizeReturn(mu),
    [constraint.LongOnly(), constraint.FullyInvested(), model.max_volatility(0.10)],
)
print(result.weights)  # how much in bonds and stocks
print(result.expected_return, result.volatility)
# end

# Every fully invested, long-only mix: w in bonds, 1 - w in stocks.
share = np.linspace(0.0, 1.0, 101)
returns = share * 0.04 + (1 - share) * 0.09
vols = np.sqrt((share * 0.05) ** 2 + ((1 - share) * 0.20) ** 2)
lowest = int(np.argmin(vols))

NUMBERS = {
    "twoBonds": (100 * result.weights["bonds"], 1),
    "twoStocks": (100 * result.weights["stocks"], 1),
    "twoReturn": (100 * result.expected_return, 2),
    "twoVol": (100 * result.volatility, 2),
    "twoMinVolBonds": (100 * share[lowest], 0),
    "twoMinVol": (100 * vols[lowest], 2),
}
FIGURES = {
    "two_assets.dat": [("vol", "ret"), *zip(vols, returns, strict=True)],
}
