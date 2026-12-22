# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Compare the two factor-model formulations of ``cash_neutral_factor_portfolio``.

For random factor models of growing size, with dense exposures (statistical
factors) and with sparse ones (one industry dummy per asset plus a market factor),
this prints, per formulation, the problem size MOSEK sees (variables, linear
constraints, non-zeros in the constraint matrix and in the cone rows), the median
solve time, and the expected return reached, which should agree to solver precision.

Run (a MOSEK license is needed for the timings):

    uv run python examples/compare_factor_formulations.py
"""

from __future__ import annotations

import statistics
import time

import numpy as np

from mofinopt.factor import FORMULATIONS, build_model

SIZES = [(100, 10), (500, 20), (2000, 40), (5000, 80)]
REPEATS = 3


def random_model(n: int, k: int, *, sparse: bool = False, seed: int = 0) -> dict[str, np.ndarray]:
    """Return a random factor model with ``n`` assets and ``k`` factors.

    ``sparse`` gives each asset a market exposure plus a single industry dummy, so
    ``B`` has two non-zeros per row; otherwise ``B`` is dense Gaussian.
    """
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(k, k))
    if sparse:
        exposures = np.zeros((n, k))
        exposures[:, 0] = rng.normal(1.0, 0.3, n)
        exposures[np.arange(n), rng.integers(1, k, n)] = 1.0
    else:
        exposures = rng.normal(size=(n, k))
    return {
        "mean": rng.normal(0.0, 0.01, n),
        "exposures": exposures,
        "factor_covariance": (a @ a.T + np.eye(k)) * 1e-3 / k,
        "specific_variance": rng.uniform(0.005, 0.02, n),
    }


def main() -> None:
    """Print the comparison table."""
    header = (
        f"{'B':<6} {'n':>5} {'k':>3}  {'formulation':<9} {'vars':>6} {'cons':>6}"
        f" {'A nnz':>8} {'cone nnz':>9} {'solve s':>8}  return"
    )
    print(header)
    print("-" * len(header))
    for sparse in (False, True):
        for n, k in SIZES:
            run(n, k, sparse=sparse)


def run(n: int, k: int, *, sparse: bool) -> None:
    """Build, size and time both formulations for one problem size."""
    data = random_model(n, k, sparse=sparse)
    label = "sparse" if sparse else "dense"
    for formulation in FORMULATIONS:
        times, value = [], float("nan")
        for _ in range(REPEATS):
            model, weights = build_model(**data, formulation=formulation)
            with model:
                task = model.getTask()
                size = (task.getnumvar(), task.getnumcon(), task.getnumanz(), task.getafefnumnz())
                start = time.perf_counter()
                model.solve()
                times.append(time.perf_counter() - start)
                value = float(data["mean"] @ np.asarray(weights.level()))
        vars_, cons, a_nnz, cone_nnz = size
        print(
            f"{label:<6} {n:>5} {k:>3}  {formulation:<9} {vars_:>6} {cons:>6} {a_nnz:>8} {cone_nnz:>9}"
            f" {statistics.median(times):>8.3f}  {value:.8f}"
        )


if __name__ == "__main__":
    main()
