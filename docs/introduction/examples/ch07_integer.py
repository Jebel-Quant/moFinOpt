# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Yes-or-no decisions: hold at most four stocks, each at least 10% if held."""

# start
from intro_data import ASSETS, MU, SIGMA

from mofinopt import constraint, objective, optimize, risk

model = risk.SampleCovariance(SIGMA, assets=ASSETS)
goal = objective.MinimizeRisk()
rules = [
    constraint.PositionBounds(0.0, 0.5),  # also the big-M bounds integers need
    constraint.FullyInvested(),
    constraint.MinReturn(MU, 0.20),
]
smooth = optimize(model, goal, rules)
sparse = optimize(
    model, goal, [*rules, constraint.MaxPositions(4), constraint.MinPosition(0.10)]
)
for name, r in [("continuous", smooth), ("at most 4", sparse)]:
    held = {a: round(w, 3) for a, w in r.weights.items() if w > 1e-6}
    print(
        f"{name}: volatility {r.volatility:.3%}, status {r.status}, "
        f"gap {r.mip_gap}, holds {held}"
    )
# end

NUMBERS = {
    "intSmoothVol": (100 * smooth.volatility, 2),
    "intSmoothHeld": (sum(1 for w in smooth.weights.values() if w > 1e-6), 0),
    "intSparseVol": (100 * sparse.volatility, 2),
    "intSparseHeld": (sum(1 for w in sparse.weights.values() if w > 1e-6), 0),
}
