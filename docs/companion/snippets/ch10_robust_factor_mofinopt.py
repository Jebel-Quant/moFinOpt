# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Section 10.3 with moFinOpt: minimum worst-case risk when the loadings are uncertain."""

# start
import numpy as np
from cookbook_data import G_MARKET, G_SPECIFIC

from mofinopt import constraint, objective, optimize, risk

model = risk.RobustFactorRiskModel(
    G_MARKET[:, None],  # nominal loadings B0
    [[1.0]],  # factor covariance
    G_SPECIFIC**2,  # specific variances at their upper ends
    exposure_radius=0.05,  # each asset's loading within 0.05 of B0
)
budget = [constraint.FullyInvested(), constraint.LongOnly()]
result = optimize(model, objective.MinimizeRisk(), budget)
print(result.volatility)  # the worst case over the loadings
print(model.worst_case_exposures(result.weights))  # the loadings that attain it
# end
weights = np.array(list(result.weights.values()))
value = result.volatility
