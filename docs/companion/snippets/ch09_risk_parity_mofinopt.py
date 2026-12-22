# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Section 9.3.2 with moFinOpt: risk parity, contributions equal to machine precision."""

# start
import numpy as np
from cookbook_data import SIGMA

from mofinopt import risk, risk_budgeting

model = risk.SampleCovariance(SIGMA)
result = risk_budgeting(model)  # no budgets: every asset contributes equally
print(model.risk_contributions(result.weights))
# end
weights = np.array(list(result.weights.values()))
value = result.volatility
