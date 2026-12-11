# MOSEK optimization guide

pyMosek's formulations follow MOSEK's own guides. This page points to them and
maps each relevant chapter to what pyMosek implements, so you can read the theory
next to the code.

- [MOSEK Portfolio Optimization Cookbook](https://docs.mosek.com/portfolio-cookbook/index.html)
  ([PDF](https://docs.mosek.com/MOSEKPortfolioCookbook-a4paper.pdf)): portfolio
  models written as conic programs, with Fusion examples.
- [MOSEK Modeling Cookbook](https://docs.mosek.com/modeling-cookbook/index.html)
  ([PDF](https://docs.mosek.com/MOSEKModelingCookbook-a4paper.pdf)): the general
  conic modeling toolkit behind those models: cones, duality, numerics.

## Portfolio Optimization Cookbook

Each covered chapter has a notebook that reworks the cookbook's own example with
pyMosek. They are listed on the [Examples](examples.md#portfolio-optimization-cookbook)
page.

| Chapter | In pyMosek |
|---|---|
| [2 Markowitz portfolio optimization](https://docs.mosek.com/portfolio-cookbook/markowitz.html) | `objective.MeanVariance`, `objective.MaximizeReturn` with `model.max_volatility(...)`, `objective.MinimizeRisk`, and `objective.MinimizeRisk` with `constraint.MinReturn(mu, target)` for the [minimum-risk portfolio at a target return](https://docs.mosek.com/portfolio-cookbook/markowitz.html#solution-of-the-mean-variance-model) (eq. 2.1). The volatility-penalised form (eq. 2.4, conic 2.9) is `objective.MeanVolatility(mu, risk_aversion)`; with `Cash` its optimum is all cash or fully invested ([13.3](https://docs.mosek.com/portfolio-cookbook/appendix.html#quadratic-cones-and-riskless-solution)). The [conic formulation](https://docs.mosek.com/portfolio-cookbook/markowitz.html#conic-formulation) is the one `_problem.py` uses: volatility in a quadratic cone, variance in a rotated quadratic cone, both over a risk vector `G' w` with `Σ = G G'`. The [constraints](https://docs.mosek.com/portfolio-cookbook/markowitz.html#constraints-modifications) map to `LongOnly`, `FullyInvested`, `Budget`, `CashNeutral`, `MaxLeverage`, `PositionBounds` and `GroupLimits`; the [budget with a risk-free asset](https://docs.mosek.com/portfolio-cookbook/markowitz.html#budget-constraint) is `Cash(rate)` next to `FullyInvested`, the [total short-sale limit](https://docs.mosek.com/portfolio-cookbook/markowitz.html#total-short-sale-limit) is `MaxShort` (130/30 is `MaxShort(0.3)` with `FullyInvested`), the [collateralization requirement](https://docs.mosek.com/portfolio-cookbook/markowitz.html#collateralization-requirement) is `Collateral(ratio)` (exact and linear for `0 <= ratio <= 1`; above one it is not convex and is rejected), the cap on the m largest positions is `MaxTopHoldings`, and the [turnover limit](https://docs.mosek.com/portfolio-cookbook/markowitz.html#turnover-constraints) is `MaxTurnover` (with `optimize(..., initial_weights=current)`). The [efficient frontier](https://docs.mosek.com/portfolio-cookbook/markowitz.html#efficient-frontier) is `pymosek.frontier`, which re-solves one model with the risk aversion (or volatility limit) as a Fusion parameter. Cone-level version: `long_only_markowitz`. |
| [3 Input data preparation](https://docs.mosek.com/portfolio-cookbook/inputdata.html) | pyMosek takes expected returns and covariances as given. From the [long-short section](https://docs.mosek.com/portfolio-cookbook/inputdata.html#long-short-portfolios): gross exposure is `MaxLeverage`, margin requirements are `MaxLeverage(limit, margins=...)`, dollar neutrality is `CashNeutral`, factor neutrality is `model.exposure_bounds(...)`. |
| [4 Dealing with estimation error](https://docs.mosek.com/portfolio-cookbook/estimationerror.html) | [Using constraints](https://docs.mosek.com/portfolio-cookbook/estimationerror.html#using-constraints): the 1-norm bound is `MaxLeverage`, the 2-norm bound is `MaxConcentration` (as a hard limit) or `objective.L2Penalty` (as a penalty); `PositionBounds` and `GroupLimits` also apply. Estimators are not covered: shrink the covariance yourself and pass it to `risk.SampleCovariance`. |
| [5 Factor models](https://docs.mosek.com/portfolio-cookbook/factormodels.html) | `risk.FactorRiskModel` with `Σ = B F B' + diag(d)`, never formed. [Optimization with a factor model](https://docs.mosek.com/portfolio-cookbook/factormodels.html#portfolio-optimization-with-factor-model) is the `"exposure"` formulation (`y = B' w` as a variable); `"direct"` puts `L' B' w` in the cone. `model.exposure_bounds(...)` limits factor exposures, and `constraint.MinReturn` is the [return floor](https://docs.mosek.com/portfolio-cookbook/factormodels.html#modeling-risk-terms) of eq. 5.2. [Separate caps on factor and specific risk](https://docs.mosek.com/portfolio-cookbook/factormodels.html#modeling-risk-terms) (eq. 5.3) are `model.max_factor_volatility(...)` and `model.max_specific_volatility(...)`. Cone-level version: `cash_neutral_factor_portfolio`; `examples/compare_factor_formulations.py` compares the two formulations. |
| [6 Transaction costs](https://docs.mosek.com/portfolio-cookbook/transaction.html) | [Variable costs](https://docs.mosek.com/portfolio-cookbook/transaction.html#variable-transaction-costs) are `objective.TradingCost(buy, sell)`, with rates per asset or one for all; [market impact](https://docs.mosek.com/portfolio-cookbook/transaction.html#market-impact-costs) is `objective.MarketImpact(coefficient, exponent=1.5)`, one power cone per asset. Both need `optimize(..., initial_weights=current)`. As penalties they are charged in the objective; [paid out of the budget](https://docs.mosek.com/portfolio-cookbook/transaction.html#transaction-costs) (eq. 6.2, and with a risk-free asset as in 6.6) they go to `constraint.SelfFinancing(costs)` together with `constraint.Cash`, and the result reports the `trading_cost`. The [cardinality constraint](https://docs.mosek.com/portfolio-cookbook/transaction.html#cardinality-constraints) is `constraint.MaxPositions(count)` and the [buy-in threshold](https://docs.mosek.com/portfolio-cookbook/transaction.html#buy-in-threshold) is `constraint.MinPosition(size)`, both on holdings, long or short. They add binary variables (a mixed-integer problem), and their big-M values are the position bounds, so every weight needs a finite lower and upper bound from `LongOnly` and `PositionBounds`. Not covered yet: fixed costs, and cardinality or buy-in on trades rather than holdings (#34). |
| [7 Benchmark relative portfolio optimization](https://docs.mosek.com/portfolio-cookbook/benchmarkrel.html) | Not covered. |
| [8 Other risk measures](https://docs.mosek.com/portfolio-cookbook/riskmeasures.html) | Not covered. A new risk measure that fits a quadratic cone can be added as a `risk.RiskModel` subclass (see `examples/min_variance.py`). |
| [9 Risk budgeting](https://docs.mosek.com/portfolio-cookbook/risk_parity.html) | Not covered. |
| [10 Robust optimization](https://docs.mosek.com/portfolio-cookbook/robustopt.html) | Not covered. |
| [11 Multi-period portfolio optimization](https://docs.mosek.com/portfolio-cookbook/multiperiod.html) | Not covered. pyMosek solves single-period problems. |
| [12 Regression and regularization](https://docs.mosek.com/portfolio-cookbook/regression.html) | The [ridge and LASSO penalties](https://docs.mosek.com/portfolio-cookbook/regression.html#example-penalty-terms) are `objective.L2Penalty` and `objective.L1Penalty`, with an optional `target` (for example, the current holdings). The [3/2-power penalty](https://docs.mosek.com/portfolio-cookbook/regression.html#the-3-2-regularization) towards the current holdings is `objective.MarketImpact`. [Index tracking as least squares](https://docs.mosek.com/portfolio-cookbook/regression.html#portfolio-optimization-as-regression-problem) over return scenarios is `objective.MinimizeTrackingError`; with both penalties added it is the cookbook's example (eq. 12.18). The example's scenarios are random and unseeded, so the notebook draws its own and can't match the printed weights exactly. |
| [13 Appendix](https://docs.mosek.com/portfolio-cookbook/appendix.html) | The [conic optimization refresher](https://docs.mosek.com/portfolio-cookbook/appendix.html#conic-optimization-refresher) covers the cones pyMosek uses. [Quadratic cones and the riskless solution](https://docs.mosek.com/portfolio-cookbook/appendix.html#quadratic-cones-and-riskless-solution): with `constraint.Cash`, a volatility cap or a variance penalty gives mixes of cash and one risky portfolio. |

## Modeling Cookbook

The chapters most useful alongside pyMosek:

- [3 Conic quadratic optimization](https://docs.mosek.com/modeling-cookbook/cqo.html):
  the quadratic and rotated quadratic cones behind every risk constraint and the
  variance term.
- [7 Practical optimization](https://docs.mosek.com/modeling-cookbook/practical.html):
  scaling and ill-posed problems. Worth reading if `optimize` raises
  `OptimizationError`, or with returns and volatilities on very different scales.
- [8 Duality in conic optimization](https://docs.mosek.com/modeling-cookbook/duality.html):
  how MOSEK certifies that a problem is infeasible or unbounded. `optimize` turns
  that status into the message of the `OptimizationError` it raises.
- [10 Quadratic optimization](https://docs.mosek.com/modeling-cookbook/qcqo.html):
  turning quadratic objectives into cones, including a
  [factor model example](https://docs.mosek.com/modeling-cookbook/qcqo.html#example-factor-model).
