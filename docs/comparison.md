# moFinOpt, MOSEK Fusion and skfolio

All three let you build optimised portfolios in Python, but they work at different
levels:

- **MOSEK Fusion** is MOSEK's general modelling API. You write variables, affine
  expressions and cones yourself. It knows nothing about portfolios, so it can
  express any conic model.
- **moFinOpt** is a portfolio API on top of Fusion. You name a risk model, an
  objective and constraints. It writes the Fusion model, solves it with MOSEK and
  returns weights and diagnostics. When you need a row it doesn't offer,
  `constraint.Custom` gives you the Fusion model being built.
- **skfolio** is a portfolio library in the scikit-learn style. Estimators are
  `fit` on a returns matrix, the convex models go through CVXPY to any supported
  solver (Clarabel by default, MOSEK if installed), and much of the library is
  about model selection and backtesting rather than the optimisation itself.

Versions compared: moFinOpt on `main`, MOSEK 11.2.9 and skfolio 1.15.13.

## At a glance

| | MOSEK Fusion | moFinOpt | skfolio |
|---|---|---|---|
| Level | conic modelling | portfolio optimisation | portfolio construction, selection and backtesting |
| You write | variables, expressions, cones | risk model, objective, constraints | estimators, fitted on returns |
| Solver | MOSEK | MOSEK, through Fusion | CVXPY: Clarabel by default; MOSEK, Gurobi and others if installed |
| Runtime dependencies | `mosek` | `mosek`, `numpy` | `numpy`, `scipy`, `pandas`, `cvxpy-base`, `clarabel`, `scikit-learn`, `plotly` |
| Licence | commercial (free academic licences) | MIT; MOSEK needs a licence | BSD-3-Clause |
| Input | arrays you place in the model | $\mu$, $\Sigma$, factor loadings or scenarios | a $T \times n$ returns matrix (`X`) |
| Output | variable levels and duals | weights, risk numbers, shadow prices, attribution | a `Portfolio` with weights and many performance metrics |
| Mixed-integer models | yes | yes (cardinality, buy-in, round lots, fixed costs) | yes, with a MIP-capable solver (cardinality, thresholds) |

## The same model three ways

The minimum 95% CVaR portfolio, long only and fully invested, on $T$ equally likely
return scenarios `R` (a $T \times n$ array). All three give the same weights (to
$10^{-8}$ with MOSEK behind each).

MOSEK Fusion (the Rockafellar–Uryasev linear program, written out):

```python
from mosek.fusion import Domain, Expr, Model, ObjectiveSense

T, n = R.shape
alpha = 0.95
with Model("cvar") as M:
    w = M.variable("w", n, Domain.greaterThan(0.0))
    M.constraint(Expr.sum(w), Domain.equalsTo(1.0))
    t = M.variable("t")
    u = M.variable("u", T, Domain.greaterThan(0.0))
    M.constraint(Expr.add(u, Expr.add(Expr.mul(R, w), Expr.repeat(t, T, 0))), Domain.greaterThan(0.0))
    M.objective(ObjectiveSense.Minimize, Expr.add(t, Expr.mul(1 / ((1 - alpha) * T), Expr.sum(u))))
    M.solve()
    weights = w.level()
```

moFinOpt:

```python
from mofinopt import constraint, objective, optimize, risk

model = risk.ScenarioRiskModel(R)
result = optimize(model, objective.MinimizeCVaR(confidence=0.95), [constraint.LongOnly(), constraint.FullyInvested()])
result.weights  # {0: 0.115, 1: 0.269, ...}
model.cvar(result.weights, 0.95)
```

skfolio:

```python
from skfolio import RiskMeasure
from skfolio.optimization import MeanRisk

model = MeanRisk(risk_measure=RiskMeasure.CVAR, cvar_beta=0.95, solver="MOSEK")
model.fit(R)
model.weights_
```

In Fusion you write the formulation. moFinOpt and skfolio pick it for you: moFinOpt
by composing objects, skfolio by setting parameters on one estimator.

## Risk measures

Fusion can express all of these, but you formulate each one yourself.

| Measure | moFinOpt | skfolio |
|---|---|---|
| Variance, volatility | all risk models | `VARIANCE`, `STANDARD_DEVIATION` |
| Factor model (structured $\Sigma$) | `FactorRiskModel`: factor and specific volatility caps, exposure bounds | `FactorModel` prior: the covariance is rebuilt, not kept as factors |
| Semi-deviation, MAD, first lower partial moment | yes | yes |
| CVaR, EVaR | yes | yes |
| Worst realisation, Gini mean difference | yes; optimising the Gini needs equally likely scenarios | yes |
| Max, average drawdown, CDaR, EDaR, ulcer index | yes | yes |
| Huber, $\alpha$-shortfall | yes | no |
| Absolute / downside tracking error (linear) | yes | `max_tracking_error` (a volatility) and `BenchmarkTracker` |
| Wasserstein-robust CVaR | `robust_cvar`, norm `l1`, `linf` or `l2` | `DistributionallyRobustCVaR` |
| Gaussian-mixture certainty equivalent and EVaR (cookbook 8.3) | `GaussianMixture` | no |
| Value at risk, skew, kurtosis | no | reported (`ExtraRiskMeasure`), not optimised |

In moFinOpt each measure is a method of its risk model, with a `max_*` limit and a
`Minimize*` objective. In skfolio it is a `RiskMeasure` passed to `MeanRisk`, with a
`max_*` argument per measure.

## Objectives and portfolio rules

| | moFinOpt | skfolio |
|---|---|---|
| Max return, min risk, mean-risk utility | `MaximizeReturn`, `MinimizeRisk`, `MeanVariance`, `MeanVolatility`, `Mean*` per measure | `ObjectiveFunction.MAXIMIZE_RETURN`, `MINIMIZE_RISK`, `MAXIMIZE_UTILITY` |
| Max ratio | `MaximizeSharpe` (variance) | `MAXIMIZE_RATIO` with any risk measure |
| Max diversification | `MaximizeDiversification` | `MaximumDiversification` |
| Risk parity and budgeting | `risk_budgeting` for variance, incl. long-short with chosen or binary-picked signs | `RiskBudgeting` for any risk measure, long only |
| Hierarchical (HRP, HERC, NCO, Schur) | no | yes |
| Ensembles (`StackingOptimization`), naive (equal weight, inverse volatility, random) | no | yes |
| Budget, bounds, groups, leverage, short limits | yes | yes |
| Turnover, tracking error caps | yes | yes |
| Cardinality, buy-in thresholds | `MaxPositions`, `MinPosition`, also on trades (`MaxTrades`, `MinTrade`) | `cardinality`, `group_cardinalities`, `threshold_long` / `threshold_short` |
| Round lots | `RoundLots` | no |
| Proportional costs | `TradingCost`, flat or tiered | `transaction_costs`, flat |
| Fixed costs, market impact ($\lvert x\rvert^{3/2}$) | `FixedTradingCost`, `MarketImpact` | no |
| Cash and self-financing (costs paid from the portfolio) | `Cash`, `SelfFinancing` | no (`management_fees` are charged in the objective) |
| L1 / L2 regularisation | `L1Penalty`, `L2Penalty` | `l1_coef`, `l2_coef` |
| Robust expected returns | `uncertainty.Box`, `Ellipsoid`, incl. `.estimate(returns)` | $\mu$ uncertainty sets: empirical and bootstrap |
| Robust covariance | `RobustFactorRiskModel` (cookbook 10.3) | covariance uncertainty sets |
| Multi-period plans | `multiperiod.optimize` (cookbook ch. 11) | no |
| Efficient frontier | `frontier(...)`: one model re-solved with a Fusion parameter | `efficient_frontier_size=`: one solve per point |
| Escape hatch | `constraint.Custom`: raw Fusion on the model being built | `add_constraints`, `add_objective`: raw CVXPY |

## Estimation

| | moFinOpt (`estimate`) | skfolio (`moments`, `prior`) |
|---|---|---|
| Shrinkage | `ledoit_wolf` (three targets), `oas`, `nonlinear_shrinkage` | `LedoitWolf`, `OAS`, `ShrunkCovariance`, `GeodesicShrinkageCovariance` |
| Spectral | `denoise`, `detone`, `nearest_psd`, `condition_regularized` | `DenoiseCovariance`, `DetoneCovariance` |
| Robust co-movement | `gerber` | `GerberCovariance` |
| Exponential weighting | `ewma`, `iewma`, `cm_iewma`, `ewma_mean` | `EWCovariance`, `EWMu`, `RegimeAdjustedEWCovariance` |
| Sparse precision | no | `GraphicalLassoCV` |
| Factor models | `pca_factor_model` | `FactorModel`, `TimeSeriesFactorModel`, `CharacteristicsFactorModel` |
| Expected returns | `james_stein`, `jorion`, `implied_returns` | `ShrunkMu`, `EquilibriumMu`, `EWMu` |
| Views | `black_litterman`, `entropy_pooling` (with `mean_view`, `variance_view`, `probability_view`) | `BlackLitterman`, `EntropyPooling`, `OpinionPooling` |
| Synthetic scenarios | no | `SyntheticData` with vine copulas and fitted marginals |

## Technical design

### MOSEK Fusion: what you write is what MOSEK solves

A Fusion `Model` holds variables, affine expressions (`Expr`) and constraints of the
form *expression ∈ domain*, where a domain is a box, a linear range or a cone:
quadratic, rotated quadratic, exponential, power or semidefinite. Fusion does no
reformulation. A volatility limit is a quadratic cone because you wrote one, so you
also choose how many variables and rows it takes. Models can be modified and
re-solved, and `Parameter`s change data without rebuilding the model. Results are
variable levels and duals, indexed by position.

### moFinOpt: portfolio objects that write Fusion

- **Three kinds of object.** A *risk model* describes the risk: sample, factor,
  robust factor, scenario or Gaussian mixture. An *objective* is what to optimise,
  and *constraints* are the rules. Objectives and constraints are frozen
  dataclasses that check their arguments when created, so mistakes fail at the call
  site rather than inside the solver.
- **The risk model is a cone.** Each risk model provides `covariance()` and
  `_risk_vector(problem)`: an expression whose norm is the portfolio's volatility.
  A factor model returns $(B^\top w$ scaled by the factor covariance, specific part$)$
  rather than a dense $\Sigma^{1/2} w$, so its cone stays small and its parts can be
  capped separately. Scenario measures (CVaR, drawdowns, ...) are methods on
  `ScenarioRiskModel` that add their own LP or exponential-cone rows. Risk limits
  are methods too (`model.max_cvar(0.05)`), bound to the model that made them.
- **One shared build context.** An internal `Problem` holds the weights, cash and
  current holdings, and caches shared pieces: gross exposure, the trade split,
  shortfalls per target, drawdown gaps per path. Several measures can therefore
  share one set of variables; CVaR and CDaR, for example, use one tail-mean builder.
  Cones live only there and in the risk models.
- **Staged application.** Constraints run in a fixed order: `Cash` first, then
  ordinary limits, then the integer ones (`MaxPositions`, `RoundLots`, ...). The
  integer ones take their big-M from the position bounds the earlier constraints
  declared.
- **Every limit is recorded.** A row whose right-hand side is a user's number goes
  through `Problem.constrain` / `Problem.limit` with its owner and label. That's what
  makes `shadow_prices`, `attribution` and the infeasibility diagnosis possible: the
  duals and MOSEK's certificate are read back row by row and mapped to the user's
  constraints.
- **Ratio objectives** (`MaximizeSharpe`, `MaximizeDiversification`) are solved by
  homogenisation: weights $y = z\,w$ with a scale $z$. Constraints opt in to scaling
  their constants by $z$, and those that can't are refused by name.
- **Solving.** `frontier` builds once and re-solves with a Fusion `Parameter`.
  `multiperiod` puts one `Problem` per period into one model. Every solution is
  checked against MOSEK's primal violation and, if it fails, re-solved with presolve
  off.
- **Plain data.** Inputs are arrays or mappings aligned by asset label, and results
  are `{label: float}` dicts. pandas is not a dependency.

### skfolio: scikit-learn estimators over CVXPY

- **Everything is an estimator.** `fit(X)` on a returns matrix sets `weights_`;
  `predict(X)` returns a `Portfolio` (or a `Population` of them) with its returns
  and risk metrics. Hyperparameters are constructor arguments, so `GridSearchCV`,
  `Pipeline` and cross-validation work unchanged.
- **Priors decouple estimation from allocation.** A prior estimator (`EmpiricalPrior`,
  `BlackLitterman`, `EntropyPooling`, `FactorModel`, `SyntheticData`, ...) produces a
  `ReturnDistribution`: `mu`, `covariance`, `returns`, `sample_weight` and an
  optional factor model. Every optimiser reads that, so any prior combines with any
  optimiser.
- **One convex base class.** `ConvexOptimization` turns the parameters (risk measure,
  limits, costs, uncertainty sets, groups, cardinality) into a CVXPY problem and
  solves it with the chosen solver. CVXPY then reformulates the problem for that
  solver. `scale_objective` / `scale_constraints` and a `fallback` list of
  alternative estimators deal with numerical trouble and failed solves.
- **Non-convex methods are separate.** Hierarchical methods (HRP, HERC, NCO) use
  clustering and distance estimators, and `StackingOptimization` combines other
  optimisers. These are built in plain numpy and scikit-learn, not on the convex
  base.

### Consequences of the designs

| | MOSEK Fusion | moFinOpt | skfolio |
|---|---|---|---|
| What reaches the solver | exactly what you wrote | a fixed, documented formulation per object | CVXPY's reformulation of the problem |
| Cost of a solve | lowest | Fusion build plus a little Python bookkeeping | CVXPY canonicalisation on each `fit`, then the solver |
| Solver feedback (duals, certificates) | raw, by position | mapped to the user's constraints | not exposed in portfolio terms |
| Composition | write it | combine objects; measures share variables | combine estimators; prior × optimiser × CV |
| Extending | anything | a new risk model implements two methods; `Custom` for rows | `add_constraints` / `add_objective` in CVXPY, or a new estimator |

## Strengths and weaknesses

### MOSEK Fusion

Strengths:

- Every conic model, with full control over its formulation and size.
- The fastest route to MOSEK: no layer in between, and models can be modified and
  re-solved in place.
- Duals and infeasibility certificates for every row.

Weaknesses:

- Verbose and positional: indices instead of asset names, and no portfolio
  vocabulary.
- Every risk measure, cost model and diagnosis has to be derived and written by
  hand, and it's easy to get a formulation subtly wrong.
- No estimation, no backtesting. Needs a MOSEK licence.

### moFinOpt

Strengths:

- Short portfolio code that still states exactly what MOSEK solves. Each object
  follows a cookbook formulation, and the tests compare it with hand-written Fusion
  models and the cookbook's printed results.
- Answers about *why*: shadow prices, mean-variance attribution and an irreducible
  set of conflicting constraints when a problem is infeasible.
- Costs and integer models other libraries lack: tiered and fixed costs, market
  impact, round lots, cardinality on trades, self-financing budgets, multi-period
  plans.
- Factor and robust factor models kept in factor form, with separate caps on their
  parts.
- Small: `mosek` and `numpy` only.

Weaknesses:

- MOSEK only, so a licence is required even for small problems.
- Young, with a small user base so far; its API may still change.
- No backtesting, cross-validation, plotting or hierarchical methods.
- Some measures are limited where an exact conic form is costly: optimising the
  Gini needs equally likely scenarios and slows beyond about 1,000 of them.
  Risk budgeting is for variance only.
- Results are plain dicts; users who live in pandas convert themselves.

### skfolio

Strengths:

- Very broad: over a dozen optimisers, many estimators and priors, distributions and
  copulas, and synthetic data.
- The scikit-learn workflow, including model selection designed for financial time
  series (`WalkForward`, `CombinatorialPurgedCV`).
- Works without a commercial solver, and with MOSEK when you have one.
- Backtest analysis and plots built in; mature documentation and an active
  community.

Weaknesses:

- CVXPY sits between the model and the solver: rebuilding and canonicalising on
  every `fit` adds overhead, and the reformulation is not under your control.
  `scale_objective` and `scale_constraints` exist because conditioning can be
  delicate.
- No shadow prices or conflict diagnosis in portfolio terms when a solve binds or
  fails.
- Thinner on implementation detail: flat transaction costs only, no market impact,
  round lots, cash or self-financing, and no multi-period planning.
- A heavy dependency stack (scipy, pandas, scikit-learn, CVXPY, plotly).

## Overlap and distinctive features

**Where moFinOpt and skfolio overlap.** After the skfolio-inspired additions (#148–#151),
the overlap is large:

- every risk measure skfolio optimises (its `RiskMeasure` list, from variance
  through the Gini and the drawdown family);
- maximum diversification, risk budgeting, the Wasserstein-robust CVaR and robust
  expected returns;
- cardinality and buy-in thresholds, turnover and tracking-error caps;
- the estimators: Ledoit–Wolf, OAS, denoising, detoning, Gerber, exponential
  weighting, Black–Litterman and entropy pooling.

Both moFinOpt and skfolio (with `solver="MOSEK"`) end up solving these with MOSEK,
and on the same data they agree to solver tolerance, as in the example above.

**Only in skfolio:** it is a workflow library.

- scikit-learn integration: `Pipeline`, `GridSearchCV` and `cross_val_predict` on
  portfolios;
- time-series model selection: `WalkForward`, `CombinatorialPurgedCV`,
  `MultipleRandomizedCV`, covariance forecast evaluation;
- pre-selection transformers (`DropCorrelated`, `SelectKExtremes`,
  `SelectNonDominated`, ...);
- hierarchical (HRP, HERC, NCO, Schur complementary) and ensemble methods;
- distributions and copulas, vine-copula synthetic data and stress scenarios,
  opinion pooling, sparse precision (`GraphicalLassoCV`);
- `Portfolio` and `Population` objects with plots and many performance and risk
  measures for backtests.

**Only in moFinOpt:** it goes deeper into the optimisation.

- shadow prices, mean-variance attribution and infeasibility diagnosis;
- round lots, fixed costs, cardinality on trades, tiered costs, market impact, cash
  and self-financing budgets;
- multi-period plans with costs on the path and terminal targets;
- factor and robust factor models in factor form (cookbook 10.3), Gaussian
  mixtures (8.3), Huber and $\alpha$-shortfall, linear tracking errors;
- `ewma`/`iewma`/`cm_iewma` (Johansson et al. 2023), `nonlinear_shrinkage`,
  `condition_regularized`, James–Stein and Jorion means;
- solution checks against MOSEK's primal violation;
- the MOSEK Portfolio Cookbook worked through chapter by chapter in notebooks and
  a Fusion-vs-moFinOpt companion.

**Only in Fusion:** anything that isn't a portfolio, and any formulation you want to
control yourself. moFinOpt's `constraint.Custom` gives you that inside a moFinOpt
model.

## Which one to use

- **Fusion** when the model isn't a portfolio problem, or when you need a
  formulation neither library offers and prefer writing it directly.
- **moFinOpt** when you have MOSEK and want portfolio models that are short to
  write but still exact about what MOSEK solves: cookbook models, costs and integer
  constraints, multi-period plans, or answers about *why* (shadow prices,
  attribution, infeasibility).
- **skfolio** when the job is research and backtesting: comparing many estimators
  and allocation methods under cross-validation, hierarchical methods, or working
  without a commercial solver.

They combine. skfolio estimators return plain arrays, so a skfolio covariance or
`EntropyPooling` prior can feed a moFinOpt `SampleCovariance` or
`ScenarioRiskModel`. The repository's test suite already uses skfolio as a reference
for the detone and Gerber estimators.
