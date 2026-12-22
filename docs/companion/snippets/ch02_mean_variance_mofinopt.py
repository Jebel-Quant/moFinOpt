# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Eq. 2.3 with moFinOpt: the mean-variance trade-off with risk aversion delta."""

# start
import numpy as np
from cookbook_data import MU, SIGMA

from mofinopt import constraint, objective, optimize, risk

model = risk.SampleCovariance(SIGMA)
result = optimize(
    model,
    objective.MeanVariance(MU, risk_aversion=4.0),  # mu'w - (4 / 2) w' Sigma w
    [constraint.FullyInvested(), constraint.LongOnly()],
)
# end
weights = np.array(list(result.weights.values()))
value = result.expected_return - 2.0 * result.volatility**2
