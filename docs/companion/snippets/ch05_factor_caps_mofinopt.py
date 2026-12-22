# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Eq. 5.3 with moFinOpt: maximise return with caps on factor and specific volatility."""

# start
import numpy as np
from cookbook_data import G_MARKET, G_SPECIFIC, MU

from mofinopt import constraint, objective, optimize, risk

model = risk.FactorRiskModel(
    G_MARKET[:, None],  # n x 1 loadings, SPY volatility folded in
    [[1.0]],  # so the factor covariance is one
    G_SPECIFIC**2,
    factors=["market"],
)
result = optimize(
    model,
    objective.MaximizeReturn(MU),
    [
        constraint.FullyInvested(),
        constraint.LongOnly(),
        model.max_factor_volatility(0.20),
        model.max_specific_volatility(0.10),
    ],
)
# end
weights = np.array(list(result.weights.values()))
value = result.expected_return
