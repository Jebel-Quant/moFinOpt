# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Sections 6.4 and 6.5 with moFinOpt: at most three holdings, each zero or at least 10%."""

# start
import numpy as np
from cookbook_data import MU, SIGMA

from mofinopt import constraint, objective, optimize, risk

model = risk.SampleCovariance(SIGMA)
result = optimize(
    model,
    objective.MeanVariance(MU, 10.0),
    [
        constraint.FullyInvested(),
        constraint.LongOnly(),
        constraint.PositionBounds(upper=1.0),  # big-M comes from the bounds
        constraint.MaxPositions(3),
        constraint.MinPosition(0.10),
    ],
)
print(result.status, result.mip_gap)  # "optimal" and the gap MOSEK proved
# end
weights = np.array(list(result.weights.values()))
value = result.expected_return - 5.0 * result.volatility**2
