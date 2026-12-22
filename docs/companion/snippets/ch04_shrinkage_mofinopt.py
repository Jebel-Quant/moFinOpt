# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Section 4.2.1 with moFinOpt: a shrunk covariance estimated from returns, then used."""

# start
import numpy as np
from cookbook_data import scenarios

from mofinopt import constraint, estimate, objective, optimize

returns = scenarios(count=60)  # T x n: few periods for eight assets
model = estimate.ledoit_wolf(returns, target="constant_correlation")
print(round(model.shrinkage, 2))  # the intensity, chosen from the data
budget = [constraint.FullyInvested(), constraint.LongOnly()]
result = optimize(model, objective.MinimizeRisk(), budget)
# end
weights = np.array(list(result.weights.values()))
value = result.volatility
