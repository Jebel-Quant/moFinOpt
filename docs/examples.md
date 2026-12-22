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
| [Efficient frontier](notebooks/efficient_frontier.html) | `mofinopt.frontier` over risk aversions for long-only, capped, 130/30 (`MaxShort`) and leveraged books; the capital market line with `Cash`; the same frontier from `MinimizeRisk` + `MinReturn` and from `MeanVolatility`; `frontier` against one `optimize` per point; the exact frontier from [cvxcla](https://github.com/cvxgrp/cvxcla)'s critical line algorithm, and which constraints each tool handles. |
| [Rebalancing with trading costs](notebooks/rebalancing_costs.html) | A 130/30 book under a `FactorRiskModel` rebalanced from current holdings with `TradingCost` and `MarketImpact`; `MaxShort`, `Collateral`, `MaxTurnover`, `max_factor_volatility` and `max_specific_volatility`; linear against convex costs; costs paid with `SelfFinancing` and `Cash`. |
| [Covariance estimation](notebooks/covariance_estimation.html) | `estimate.sample`, `estimate.ledoit_wolf` (identity and single-factor targets), `estimate.oas` and `estimate.pca_factor_model` compared out of sample: rolling minimum-variance portfolios on simulated factor-model returns, fully invested and long-only, against 1/N. |

The first two end by checking their portfolio against the cone-level function they
rebuild (`long_only_markowitz` / `cash_neutral_factor_portfolio`).

For a guided tour from first principles, read *Optimising Portfolios*
([PDF](introduction/introduction.pdf)), an introduction to optimisation and moFinOpt.
Its runnable examples are in `docs/introduction/examples`.

## Scripts

Plain Python scripts in the repository's
[`examples/`](https://github.com/Jebel-Quant/moFinOpt/tree/main/examples) folder. Run one
from a clone of the repository; all of them need a MOSEK license:

```bash
uv run python examples/min_variance.py
```

To write your own risk model, start with `min_variance.py`: it defines one next to two
built-in models of the same covariance matrix, and all three give the same weights.

| Script | What it shows |
|---|---|
| [`min_variance.py`](https://github.com/Jebel-Quant/moFinOpt/blob/main/examples/min_variance.py) | A minimum-variance function that works with any risk model, including one you write yourself. |
| [`long_only_markowitz.py`](https://github.com/Jebel-Quant/moFinOpt/blob/main/examples/long_only_markowitz.py) | The cone-level function `long_only_markowitz` rebuilt with the high-level API, and compared with it. |
| [`cash_neutral_factor.py`](https://github.com/Jebel-Quant/moFinOpt/blob/main/examples/cash_neutral_factor.py) | The same for `cash_neutral_factor_portfolio`. |
| [`compare_factor_formulations.py`](https://github.com/Jebel-Quant/moFinOpt/blob/main/examples/compare_factor_formulations.py) | Problem size and solve time of the two factor-model formulations, for models of growing size. |
| [`frontier_timing.py`](https://github.com/Jebel-Quant/moFinOpt/blob/main/examples/frontier_timing.py) | The time for an efficient frontier: one `optimize` call per point against a single `frontier` call. |

## Portfolio Optimization Cookbook

The examples of MOSEK's
[Portfolio Optimization Cookbook](https://docs.mosek.com/portfolio-cookbook/index.html),
rewritten with moFinOpt's API, one notebook per chapter. They use the cookbook's data
(the eight stocks of its section 2.4) and assert agreement where the cookbook prints a
result. Where a chapter prints no numbers (chapters 6 to 11), the notebook checks
properties of its solutions instead, or compares. The few parts left out, such as
resampling (4.4) and estimating uncertainty sets by regression (10.4), are listed per
chapter in the [MOSEK guide](guide.md).

| Notebook | Cookbook sections |
|---|---|
| [Chapter 2: Markowitz](notebooks/cookbook_markowitz.html) | The four forms (2.1)-(2.4) of the mean-variance problem; the constraints of 2.2 (bounds, groups, top-m holdings, short limits, collateral, leverage, turnover); 2.4.1 maximising return, checked against the printed solution; 2.4.2 the efficient frontier. |
| [Chapter 3: long-short portfolios](notebooks/cookbook_long_short.html) | 3.3.3: gross leverage, Reg T and per-asset margins, 130/30, dollar and beta neutrality; why the volatility penalty gives zero or full leverage. |
| [Chapter 4: estimation error](notebooks/cookbook_estimation_error.html) | 4.3, problem (4.8): the 1-norm as a short-sale budget, the 2-norm as `MaxConcentration`, and `L2Penalty` as shrinkage of the covariance towards the identity. |
| [Chapter 5: factor models](notebooks/cookbook_factor_models.html) | 5.5.1 the single-factor (SPY) model and its frontier; 5.3.2 the models (5.2) and (5.3) with separate factor and specific risk caps; 5.5.2 runtimes of the sample covariance against the factor model. |
| [Chapter 6: transaction costs](notebooks/cookbook_transaction_costs.html) | cardinality on trades and holdings (6.4, `MaxTrades`, `MaxPositions`); buy-in thresholds (6.5, `MinPosition`); 6.6.1 market impact paid out of the budget, with cash at 1%; 6.6.2 fixed and variable costs with a buy-in threshold on a 130/30 book. |
| [Chapter 7: benchmark relative](notebooks/cookbook_benchmark_relative.html) | 7.2 alpha, beta and the tracking-error decomposition; 7.3/7.5 maximising alpha under tracking-error, active-holding and active-beta limits (Fig. 7.1, 7.2); 7.4.1 an added volatility limit; 7.4.2 passive management; 7.4.3 the linear tracking-error measures on scenarios. The chapter prints no numbers, so nothing is asserted against it. |
| [Chapter 8: other risk measures](notebooks/cookbook_risk_measures.html) | 8.4 the mean-CVaR frontier (figures 8.1, 8.2) on seeded log-normal scenarios, against mean-variance; one minimum-risk portfolio per measure of 8.1-8.2 (volatility, MAD, alpha-shortfall, Huber, semi-deviation, CVaR, EVaR); 8.3 expected utility and EVaR under a two-regime Gaussian mixture. The chapter prints no numbers to check against. |
| [Chapter 9: risk budgeting](notebooks/cookbook_risk_budgeting.html) | 9.1 risk contributions; 9.4 the risk parity portfolio, next to equal weights and minimum variance; unequal budgets; 9.3.2 a long-short orthant; 9.3.3 the mixed-integer choice of orthant, checked against all 128 orthants. |
| [Chapter 10: robust optimization](notebooks/cookbook_robust.html) | 10.5 robust mean-variance (10.17): frontiers and weights as the ellipsoid's radius grows, compared rather than asserted (the chapter prints no numbers); the worst-case return floor (10.9) with a box against an ellipsoid; 10.3 a robust one-factor model with uncertain loadings. |
| [Chapter 11: multi-period optimization](notebooks/cookbook_multiperiod.html) | 11.3 the example (eq. 11.8) planned over six periods with a rotating forecast: the plan against trading one period at a time, the periods decoupling without costs, turnover falling as costs rise, and 11.2 a terminal portfolio (eq. 11.6) reached in one jump or spread out by market impact. The chapter prints no numbers, so the notebook checks properties of the plan. |
| [Chapter 12: regularization](notebooks/cookbook_regularization.html) | 12.2 the ridge, LASSO and 3/2 penalties on the trade, attached to a mean-variance problem (the tracking objective of 12.3 is not covered). |
