# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Section 3.3.3 with moFinOpt: a dollar-neutral book with gross leverage at most 2."""

# start
import numpy as np
from cookbook_data import MU, SIGMA

from mofinopt import constraint, objective, optimize, risk

model = risk.SampleCovariance(SIGMA)
result = optimize(
    model,
    objective.MaximizeReturn(MU),
    [constraint.CashNeutral(), constraint.MaxLeverage(2.0), model.max_volatility(0.35)],
)
# end
weights = np.array(list(result.weights.values()))
value = result.expected_return
