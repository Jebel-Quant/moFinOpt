# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Chapter 7 with moFinOpt: maximise alpha with a 5% limit on the ex-ante tracking error."""

# start
import numpy as np
from cookbook_data import EQUAL, MU, SIGMA

from mofinopt import constraint, objective, optimize, risk

model = risk.SampleCovariance(SIGMA)
result = optimize(
    model,
    objective.MaximizeReturn(MU),
    [
        constraint.FullyInvested(),
        constraint.LongOnly(),
        model.max_tracking_error(EQUAL, 0.05),
    ],
)
print(model.tracking_error(result.weights, EQUAL))  # 0.05: the limit binds
# end
weights = np.array(list(result.weights.values()))
value = result.expected_return
