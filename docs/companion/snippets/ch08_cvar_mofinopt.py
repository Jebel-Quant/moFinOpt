# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Eq. 8.14 with moFinOpt: minimise the 95% CVaR of the loss over return scenarios."""

# start
import numpy as np
from cookbook_data import scenarios

from mofinopt import constraint, objective, optimize, risk

model = risk.ScenarioRiskModel(scenarios())  # T x n, equal probabilities
budget = [constraint.FullyInvested(), constraint.LongOnly()]
result = optimize(model, objective.MinimizeCVaR(0.95), budget)
print(model.cvar(result.weights, 0.95))
# end
weights = np.array(list(result.weights.values()))
value = model.cvar(result.weights, 0.95)
