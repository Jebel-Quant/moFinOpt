# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Attribution: the unconstrained optimum, and how far each constraint pushed it."""

# start
from intro_data import ASSETS, MU, SIGMA

from mofinopt import constraint, objective, optimize, risk

model = risk.SampleCovariance(SIGMA, assets=ASSETS)
result = optimize(
    model,
    objective.MeanVariance(MU, risk_aversion=4.0),
    [constraint.LongOnly(), constraint.FullyInvested()],
)
parts = result.attribution
print("unconstrained:", {a: round(w, 2) for a, w in parts.unconstrained.items()})
for name, move in parts.contributions.items():
    print(f"{name}:", {a: round(w, 2) for a, w in move.items()})
print("residual:", max(abs(w) for w in parts.residual.values()))
# end

NUMBERS = {
    "attrFreeSOne": (parts.unconstrained["S1"], 2),
    "attrFreeTotal": (sum(parts.unconstrained.values()), 2),
}
