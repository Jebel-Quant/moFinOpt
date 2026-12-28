# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""What moFinOpt saved in this study: the figures quoted in ``report.tex``.

For each kind of model solved in the study, ``to_fusion`` writes the equivalent MOSEK
Fusion program. We count the statements of both versions (data and imports left out),
run the exported program and compare its weights with those of ``optimize``.

uv run python examples/black_litterman/simplification.py
"""

from __future__ import annotations

import ast
import time

import numpy as np
from common import numbers, posterior, symmetric, view_variances

from mofinopt import OptimizationError, constraint, estimate, objective, optimize, risk, to_fusion


def fusion_calls(script: str) -> int:
    """Calls into Fusion made while building and solving the exported model."""
    block = next(node for node in ast.parse(script).body if isinstance(node, ast.With))
    return sum(isinstance(node, ast.Call) for node in ast.walk(block))


def rows(script: str) -> tuple[int, int]:
    """Variables and constraint blocks the exported model declares."""
    return script.count("M.variable("), script.count("M.constraint(")


def main() -> None:
    """Print the comparison, the shadow prices of charts 5 to 7 and an infeasibility message."""
    vols = numbers("16.0 20.3 24.8 27.1 21.0 20.0 18.7") / 100
    market = numbers("1.6 2.2 5.2 5.5 11.6 12.4 61.5") / 100
    corr = symmetric("""0.488
        0.478 0.664
        0.515 0.655 0.861
        0.439 0.310 0.355 0.354
        0.512 0.608 0.783 0.777 0.405
        0.491 0.779 0.668 0.653 0.306 0.652""")
    sigma = np.outer(vols, vols) * corr
    prior = estimate.implied_returns(sigma, market, 2.5).vector
    share = market[2] / (market[2] + market[5])
    views = np.array([[0, 0, -share, 1, 0, share - 1, 0], [0, 1, 0, 0, 0, 0, -1]])
    mean = posterior(prior, sigma, views, [0.05, 0.03], view_variances(sigma, views))
    beta = sigma @ market / (market @ sigma @ market)

    model = risk.SampleCovariance(sigma)
    budget, cap = constraint.FullyInvested(), model.max_volatility(0.20)
    neutral = constraint.BetaBounds(beta, lower=1.0, upper=1.0)
    best = objective.MaximizeReturn(mean)
    cases = {
        "unconstrained": (objective.MeanVariance(mean, 2.5), []),
        "chart 5: risk cap": (best, [cap]),
        "chart 6: + budget": (best, [cap, budget]),
        "chart 7: + beta": (best, [cap, budget, neutral]),
        "CVaR, long only": (objective.MeanVolatility(mean, 2.665), [budget, constraint.LongOnly()]),
        "Li and Hsieh": (
            objective.MeanVariance(mean, 5.0),
            [constraint.MaxLeverage(1.0), constraint.PositionBounds(-0.10, 0.10)],
        ),
    }
    print(f"{'model':20s}{'moFinOpt terms':>16s}{'Fusion calls':>14s}{'variables':>11s}{'constraints':>13s}{'gap':>9s}")
    for name, (goal, limits) in cases.items():
        result = optimize(model, goal, limits)
        script = to_fusion(model, goal, limits)
        scope: dict[str, object] = {}
        exec(compile(script, name, "exec"), scope)  # noqa: S102  # nosec B102 - our own export
        gap = np.abs(np.array(list(result.weights.values())) - scope["weights"]).max()
        variables, blocks = rows(script)
        # The risk model, the objective and each constraint.
        print(f"{name:20s}{2 + len(limits):16d}{fusion_calls(script):14d}{variables:11d}{blocks:13d}{gap:9.0e}")

    print("\nshadow prices: extra return per unit of relaxation")
    for name in ("chart 5: risk cap", "chart 6: + budget", "chart 7: + beta"):
        goal, limits = cases[name]
        result = optimize(model, goal, limits)
        prices = [f"{key.split('(')[0]} {value:+.4f}" for key, value in result.shadow_prices.items()]
        print(f"  {name}: expected return {mean @ np.array(list(result.weights.values())):.4f};", ", ".join(prices))

    try:
        optimize(model, best, [model.max_volatility(0.10), budget, constraint.LongOnly()])
    except OptimizationError as error:
        print("\n" + str(error))

    start = time.perf_counter()
    for _ in range(200):
        optimize(model, *cases["chart 7: + beta"])
    print(f"\n{1000 * (time.perf_counter() - start) / 200:.1f} ms per optimize call")


if __name__ == "__main__":
    main()
