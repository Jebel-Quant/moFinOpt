# Examples

Interactive [marimo](https://marimo.io) notebooks build portfolios with the
high-level API. The pages below are static renderings from the latest build. The
sources live in `docs/notebooks/`, and each carries a PEP 723 header, so you can
open it locally with sliders:

```bash
uvx marimo edit --sandbox docs/notebooks/long_only_markowitz.py
```

All notebooks need a MOSEK license.

| Notebook | What it shows |
|---|---|
| [Long-only mean-variance](notebooks/long_only_markowitz.html) | `SampleCovariance` + `MeanVariance` with `LongOnly`, `FullyInvested` and a per-asset weight cap; the efficient frontier. |
| [Cash-neutral factor portfolio](notebooks/cash_neutral_factor.html) | `FactorRiskModel` + `MaximizeReturn` with `CashNeutral`, `MaxLeverage`, `model.max_volatility(...)` and an optional market-neutral `model.exposure_bounds(...)`; which limit binds. |
| [Efficient frontier](notebooks/efficient_frontier.html) | `pymosek.frontier` over risk aversions for long-only, capped, 130/30 (`MaxShort`) and leveraged books; the capital market line with `Cash`; the same frontier from `MinimizeRisk` + `MinReturn` and from `MeanVolatility`; `frontier` against one `optimize` per point; the exact frontier from [cvxcla](https://github.com/cvxgrp/cvxcla)'s critical line algorithm, and which constraints each tool handles. |
| [Rebalancing with trading costs](notebooks/rebalancing_costs.html) | A 130/30 book under a `FactorRiskModel` rebalanced from current holdings with `TradingCost` and `MarketImpact`; `MaxShort`, `Collateral`, `MaxTurnover`, `max_factor_volatility` and `max_specific_volatility`; linear against convex costs; costs paid with `SelfFinancing` and `Cash`. |

The first two end by checking their portfolio against the cone-level function they
rebuild (`long_only_markowitz` / `cash_neutral_factor_portfolio`).
