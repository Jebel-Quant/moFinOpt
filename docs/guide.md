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

| Chapter | In pyMosek |
|---|---|
| [2 Markowitz portfolio optimization](https://docs.mosek.com/portfolio-cookbook/markowitz.html) | `objective.MeanVariance`, `objective.MaximizeReturn` with `model.max_volatility(...)`, `objective.MinimizeRisk`. The [conic formulation](https://docs.mosek.com/portfolio-cookbook/markowitz.html#conic-formulation) is the one `_problem.py` uses: volatility in a quadratic cone, variance in a rotated quadratic cone, both over a risk vector `G' w` with `Σ = G G'`. The [constraints](https://docs.mosek.com/portfolio-cookbook/markowitz.html#constraints-modifications) map to `LongOnly`, `FullyInvested`, `Budget`, `CashNeutral`, `MaxLeverage`, `PositionBounds` and `GroupLimits`. Cone-level version: `long_only_markowitz`. |
| [3 Input data preparation](https://docs.mosek.com/portfolio-cookbook/inputdata.html) | Not covered. pyMosek takes expected returns and covariances as given. |
| [4 Dealing with estimation error](https://docs.mosek.com/portfolio-cookbook/estimationerror.html) | Not covered beyond [using constraints](https://docs.mosek.com/portfolio-cookbook/estimationerror.html#using-constraints) (`PositionBounds`, `GroupLimits`). Shrink the covariance yourself and pass it to `risk.SampleCovariance`. |
| [5 Factor models](https://docs.mosek.com/portfolio-cookbook/factormodels.html) | `risk.FactorRiskModel` with `Σ = B F B' + diag(d)`, never formed. [Optimization with a factor model](https://docs.mosek.com/portfolio-cookbook/factormodels.html#portfolio-optimization-with-factor-model) is the `"exposure"` formulation (`y = B' w` as a variable); `"direct"` puts `L' B' w` in the cone. `model.exposure_bounds(...)` limits factor exposures. Cone-level version: `cash_neutral_factor_portfolio`; `examples/compare_factor_formulations.py` compares the two formulations. |
| [6 Transaction costs](https://docs.mosek.com/portfolio-cookbook/transaction.html) | Not covered. The gross-position variable `z >= abs(w)` behind `MaxLeverage` is the same construction the chapter uses for variable costs. |
| [7 Benchmark relative portfolio optimization](https://docs.mosek.com/portfolio-cookbook/benchmarkrel.html) | Not covered. |
| [8 Other risk measures](https://docs.mosek.com/portfolio-cookbook/riskmeasures.html) | Not covered. A new risk measure that fits a quadratic cone can be added as a `risk.RiskModel` subclass (see `examples/min_variance.py`). |
| [9 Risk budgeting](https://docs.mosek.com/portfolio-cookbook/risk_parity.html) | Not covered. |
| [10 Robust optimization](https://docs.mosek.com/portfolio-cookbook/robustopt.html) | Not covered. |
| [11 Multi-period portfolio optimization](https://docs.mosek.com/portfolio-cookbook/multiperiod.html) | Not covered. pyMosek solves single-period problems. |
| [12 Regression and regularization](https://docs.mosek.com/portfolio-cookbook/regression.html) | Not covered. |
| [13 Appendix](https://docs.mosek.com/portfolio-cookbook/appendix.html) | The [conic optimization refresher](https://docs.mosek.com/portfolio-cookbook/appendix.html#conic-optimization-refresher) covers the cones pyMosek uses. |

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
