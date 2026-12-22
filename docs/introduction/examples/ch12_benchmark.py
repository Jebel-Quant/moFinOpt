# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Investing against a benchmark: beat it while staying close to it."""

# start
from intro_data import ASSETS, EQUAL, MU, SIGMA

from mofinopt import constraint, objective, optimize, risk

model = risk.SampleCovariance(SIGMA, assets=ASSETS)
benchmark = EQUAL  # the index: equal weights
bench_return = sum(MU[a] * benchmark[a] for a in ASSETS)
rules = [constraint.LongOnly(), constraint.FullyInvested()]

active = {}
for limit in [0.02, 0.05, 0.10]:
    r = optimize(
        model,
        objective.MaximizeReturn(MU),
        [*rules, model.max_tracking_error(benchmark, limit)],
    )
    active[limit] = r.expected_return - bench_return
    print(
        f"tracking error <= {limit:.0%}: active return {active[limit]:+.2%}, "
        f"tracking error {model.tracking_error(r.weights, benchmark):.2%}"
    )
# end

NUMBERS = {
    "benchReturn": (100 * bench_return, 1),
    "benchActiveTwo": (100 * active[0.02], 1),
    "benchActiveFive": (100 * active[0.05], 1),
    "benchActiveTen": (100 * active[0.10], 1),
}
