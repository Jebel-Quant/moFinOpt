"""``long_only_markowitz`` rebuilt with the high-level API, and compared with it.

uv run python examples/long_only_markowitz.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pymosek import constraint, long_only_markowitz, objective, optimize, risk


def main() -> None:
    """Optimise a small labelled universe both ways and print the comparison."""
    rng = np.random.default_rng(7)
    assets = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]
    returns = pd.DataFrame(rng.normal(0.0005, 0.01, size=(500, len(assets))), columns=assets)
    expected_returns = returns.mean() * 252
    covariance = returns.cov() * 252

    result = optimize(
        risk.SampleCovariance(covariance),
        objective.MeanVariance(expected_returns, risk_aversion=5.0),
        [constraint.LongOnly(), constraint.FullyInvested()],
    )
    cone_level = long_only_markowitz(expected_returns.to_numpy(), covariance.to_numpy(), risk_aversion=5.0)

    table = pd.DataFrame({"high-level API": result.weights, "long_only_markowitz": cone_level}, index=assets)
    print(table.round(4))
    print(f"\nexpected return {result.expected_return:.4f}  volatility {result.volatility:.4f}")
    print(f"max weight difference {np.abs(result.weights.to_numpy() - cone_level).max():.2e}")


if __name__ == "__main__":
    main()
