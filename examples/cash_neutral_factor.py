# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""``cash_neutral_factor_portfolio`` rebuilt with the high-level API, and compared with it.

uv run python examples/cash_neutral_factor.py
"""

from __future__ import annotations

import numpy as np

from mofinopt import (
    cash_neutral_factor_portfolio,
    constraint,
    objective,
    optimize,
    risk,
)


def main() -> None:
    """Optimise a labelled factor model both ways and print the comparison."""
    rng = np.random.default_rng(11)
    assets = [f"S{i:02d}" for i in range(20)]
    factors = ["market", "value", "momentum"]
    exposures = rng.normal(size=(len(assets), len(factors)))
    exposures[:, 0] += 1.0  # market
    factor_covariance = np.diag([0.03, 0.01, 0.015])
    specific_variance = rng.uniform(0.01, 0.04, len(assets))
    mean = rng.normal(0.0, 0.02, len(assets))
    expected_returns = dict(zip(assets, mean, strict=True))

    model = risk.FactorRiskModel(exposures, factor_covariance, specific_variance, assets=assets, factors=factors)
    result = optimize(
        model,
        objective.MaximizeReturn(expected_returns),
        [constraint.CashNeutral(), constraint.MaxLeverage(5), model.max_volatility(0.10)],
    )
    cone_level = cash_neutral_factor_portfolio(mean, exposures, factor_covariance, specific_variance)

    print(f"{'asset':<6}{'high-level API':>16}{'cash_neutral_factor_portfolio':>31}")
    for asset, old in zip(assets, cone_level, strict=True):
        print(f"{asset:<6}{result.weights[asset]:>16.4f}{old:>31.4f}")
    print(
        f"\nexpected return {result.expected_return:.4f}  volatility {result.volatility:.4f}"
        f"  gross leverage {result.gross_leverage:.3f}  net {result.net_exposure:+.1e}"
    )
    if result.factor_exposures is not None:  # always set for a factor risk model
        print("factor exposures:", {factor: round(value, 3) for factor, value in result.factor_exposures.items()})
    gap = max(abs(result.weights[asset] - old) for asset, old in zip(assets, cone_level, strict=True))
    print(f"max weight difference {gap:.2e}")


if __name__ == "__main__":
    main()
