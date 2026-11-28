"""``cash_neutral_factor_portfolio`` rebuilt with the high-level API, and compared with it.

uv run python examples/cash_neutral_factor.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pymosek import cash_neutral_factor_portfolio, constraint, objective, optimize, risk


def main() -> None:
    """Optimise a labelled factor model both ways and print the comparison."""
    rng = np.random.default_rng(11)
    assets = [f"S{i:02d}" for i in range(20)]
    factors = ["market", "value", "momentum"]
    exposures = pd.DataFrame(rng.normal(size=(len(assets), len(factors))), index=assets, columns=factors)
    exposures["market"] += 1.0
    factor_covariance = pd.DataFrame(np.diag([0.03, 0.01, 0.015]), index=factors, columns=factors)
    specific_variance = pd.Series(rng.uniform(0.01, 0.04, len(assets)), index=assets)
    expected_returns = pd.Series(rng.normal(0.0, 0.02, len(assets)), index=assets)

    model = risk.FactorRiskModel(exposures, factor_covariance, specific_variance)
    result = optimize(
        model,
        objective.MaximizeReturn(expected_returns),
        [constraint.CashNeutral(), constraint.MaxLeverage(5), model.max_volatility(0.10)],
    )
    cone_level = cash_neutral_factor_portfolio(
        expected_returns.to_numpy(),
        exposures.to_numpy(),
        factor_covariance.to_numpy(),
        specific_variance.to_numpy(),
    )

    table = pd.DataFrame({"high-level API": result.weights, "cash_neutral_factor_portfolio": cone_level}, index=assets)
    print(table.round(4))
    print(
        f"\nexpected return {result.expected_return:.4f}  volatility {result.volatility:.4f}"
        f"  gross leverage {result.gross_leverage:.3f}  net {result.net_exposure:+.1e}"
    )
    if result.factor_exposures is not None:  # always set for a factor risk model
        print("factor exposures:", result.factor_exposures.round(3).to_dict())
    print(f"max weight difference {np.abs(result.weights.to_numpy() - cone_level).max():.2e}")


if __name__ == "__main__":
    main()
