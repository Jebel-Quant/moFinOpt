# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Time an efficient frontier: ``optimize`` per point against one ``frontier`` call.

``frontier`` builds the Fusion model once and re-solves it with the swept value as a
parameter; calling ``optimize`` once per point rebuilds the model every time. For
long-only mean-variance portfolios under random factor models of growing size, this
prints the total wall time of each approach over the same risk aversions, and the
largest weight difference between them (which should be at solver precision).

Run (a MOSEK license is needed):

    uv run python examples/frontier_timing.py
"""

from __future__ import annotations

import time

import numpy as np

from mofinopt import constraint, frontier, objective, optimize, risk

SIZES = [(100, 10), (1000, 20), (5000, 50)]
RISK_AVERSIONS = np.geomspace(0.5, 50.0, 25)


def random_model(n: int, k: int, seed: int = 0) -> tuple[risk.FactorRiskModel, np.ndarray]:
    """A random factor risk model with ``n`` assets and ``k`` factors, and expected returns."""
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(k, k))
    model = risk.FactorRiskModel(
        rng.normal(size=(n, k)),
        (a @ a.T + np.eye(k)) * 1e-3 / k,
        rng.uniform(0.005, 0.02, n),
    )
    return model, rng.normal(0.0, 0.01, n)


def main() -> None:
    """Print the timing table."""
    header = f"{'n':>5} {'k':>3} {'points':>6}  {'optimize s':>10} {'frontier s':>10} {'speed-up':>8}  max |dw|"
    print(header)
    print("-" * len(header))
    constraints = [constraint.LongOnly(), constraint.FullyInvested()]
    for n, k in SIZES:
        model, mean = random_model(n, k)

        start = time.perf_counter()
        loop = [optimize(model, objective.MeanVariance(mean, gamma), constraints) for gamma in RISK_AVERSIONS]
        loop_seconds = time.perf_counter() - start

        start = time.perf_counter()
        swept = frontier(model, objective.MeanVariance(mean), constraints, risk_aversions=RISK_AVERSIONS)
        sweep_seconds = time.perf_counter() - start

        gap = max(
            float(np.abs(np.array(list(a.weights.values())) - np.array(list(b.weights.values()))).max())
            for a, b in zip(loop, swept, strict=True)
        )
        print(
            f"{n:>5} {k:>3} {len(RISK_AVERSIONS):>6}  {loop_seconds:>10.2f} {sweep_seconds:>10.2f}"
            f" {loop_seconds / sweep_seconds:>7.1f}x  {gap:.1e}"
        )


if __name__ == "__main__":
    main()
