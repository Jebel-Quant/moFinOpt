# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Eq. 10.17 with moFinOpt: robust mean-variance, expected returns in an ellipsoid."""

# start
import numpy as np
from cookbook_data import MU, SIGMA

from mofinopt import constraint, objective, optimize, risk, uncertainty

model = risk.SampleCovariance(SIGMA)
returns_set = uncertainty.Ellipsoid(SIGMA / 60, radius=2.0)
result = optimize(
    model,
    objective.MeanVariance(MU, 4.0, uncertainty=returns_set),
    [constraint.FullyInvested(), constraint.LongOnly()],
)
# end
weights = np.array(list(result.weights.values()))
shortfall = 2.0 * float(np.sqrt(weights @ (SIGMA / 60) @ weights))
value = result.expected_return - shortfall - 2.0 * result.volatility**2
