# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""When no portfolio satisfies every rule: the error names the rules that conflict."""

# start
from intro_data import ASSETS, MU, SECTORS, SIGMA

from mofinopt import OptimizationError, constraint, objective, optimize, risk

model = risk.SampleCovariance(SIGMA, assets=ASSETS)
rules = [
    constraint.LongOnly(),
    constraint.FullyInvested(),
    constraint.PositionBounds(upper=0.40),
    constraint.GroupLimits(SECTORS, {"tech": (0.0, 0.30)}),
    constraint.MinReturn(MU, 0.35),  # too ambitious together with...
    model.max_volatility(0.22),  # ...this risk limit
]
try:
    optimize(model, objective.MinimizeRisk(), rules)
except OptimizationError as error:
    conflicting = error.conflicting  # the smallest set of rules that cannot all hold
    print(error)
    for item in conflicting:
        print("  conflicting:", item)
# end

NUMBERS = {
    "infeasibleCount": (len(conflicting), 0),
    "infeasibleRules": (len(rules), 0),
}
