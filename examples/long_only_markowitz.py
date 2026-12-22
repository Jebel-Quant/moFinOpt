# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""``long_only_markowitz`` rebuilt with the high-level API, and compared with it.

uv run python examples/long_only_markowitz.py
"""

from __future__ import annotations

import numpy as np

from mofinopt import constraint, long_only_markowitz, objective, optimize, risk


def main() -> None:
    """Optimise a small labelled universe both ways and print the comparison."""
    rng = np.random.default_rng(7)
    assets = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]
    returns = rng.normal(0.0005, 0.01, size=(500, len(assets)))
    mean = returns.mean(axis=0) * 252
    covariance = np.cov(returns, rowvar=False) * 252
    expected_returns = dict(zip(assets, mean, strict=True))

    result = optimize(
        risk.SampleCovariance(covariance, assets=assets),
        objective.MeanVariance(expected_returns, risk_aversion=5.0),
        [constraint.LongOnly(), constraint.FullyInvested()],
    )
    cone_level = long_only_markowitz(mean, covariance, risk_aversion=5.0)

    print(f"{'asset':<6}{'high-level API':>16}{'long_only_markowitz':>21}")
    for asset, old in zip(assets, cone_level, strict=True):
        print(f"{asset:<6}{result.weights[asset]:>16.4f}{old:>21.4f}")
    print(f"\nexpected return {result.expected_return:.4f}  volatility {result.volatility:.4f}")
    gap = max(abs(result.weights[asset] - old) for asset, old in zip(assets, cone_level, strict=True))
    print(f"max weight difference {gap:.2e}")


if __name__ == "__main__":
    main()
