# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Section 4.3 with moFinOpt: mean-variance with a 2-norm (ridge) penalty on the weights."""

# start
import numpy as np
from cookbook_data import MU, SIGMA

from mofinopt import constraint, objective, optimize, risk

model = risk.SampleCovariance(SIGMA)
result = optimize(
    model,
    objective.MeanVariance(MU, risk_aversion=4.0) - objective.L2Penalty(0.5),
    [constraint.FullyInvested(), constraint.LongOnly()],
)
# end
weights = np.array(list(result.weights.values()))
value = result.expected_return - 2.0 * result.volatility**2 - 0.5 * float(weights @ weights)
