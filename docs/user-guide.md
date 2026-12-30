# User guide

What moFinOpt offers, one namespace at a time, and how to read what it returns. For
every signature and argument, see the [API reference](api/index.md). The README's
[quick start](index.md#quick-start) shows the basic pattern: a risk model, an
objective and a list of constraints go into `optimize`.

```python
from mofinopt import constraint, estimate, objective, optimize, risk, uncertainty
```

## Risk models (`risk`)

A risk model describes how assets move together. Every model gives
`model.volatility(w)`, `model.risk_contributions(w)` (a portfolio's volatility split
by asset) and the ex-ante tracking error `model.tracking_error(w, benchmark_weights)`.
Risk limits are methods on the model, returning a constraint bound to it:
`model.max_volatility(limit)` and `model.max_tracking_error(benchmark_weights, limit)`.

### Covariance models

- **`SampleCovariance(cov, assets=...)`**: a covariance matrix.
- **`FactorRiskModel(B, F, d, assets=..., factors=...)`**: exposures `B`, factor
  covariance `F` and specific variances `d`. Its extra limits are
  `exposure_bounds({factor: (lo, hi)})`, `max_factor_volatility(limit)` and
  `max_specific_volatility(limit)`; `factor_volatility(w)` and
  `specific_volatility(w)` split the risk.
- **`RobustFactorRiskModel(B0, F, d, exposure_radius=rho, exposure_shape=G,
  factor_covariance_radius=zeta, ...)`**: a factor model whose loadings may stray by
  `rho_i` per asset (in the `G`-norm), whose specific variances `d` are upper ends,
  and whose factor covariance may grow to `F + zeta N`. Volatility, `max_volatility`
  and every covariance-based objective use the worst case;
  `worst_case_exposures(w)` gives the loadings that attain it.

### Scenario risk models

`ScenarioRiskModel(scenarios, probabilities=None, assets=...)` works on `T x n`
return scenarios. Each measure below has a matching `max_*` limit (for example
`model.cvar(w)` and `model.max_cvar(limit)`) and, where it makes sense, a
`Minimize*` objective.

| Family | Measures |
|---|---|
| Tail risk | `cvar(w, confidence=0.95)` (expected loss in the worst 5%), `evar(w)` (entropic value at risk, an upper bound on the CVaR), `robust_cvar(w, confidence, radius, norm="l1" \| "linf" \| "l2")` (worst CVaR over a Wasserstein ball), `worst_realization(w)` (worst scenario loss) |
| Deviation | `mad(w)` (mean absolute deviation), `semi_deviation(w, target=None)`, `lower_partial_moment(w, target=None)`, `alpha_shortfall(w, alpha=0.05)`, `huber(w, threshold)`, `gini(w)` (Gini mean difference; optimising it needs equally likely scenarios) |
| Drawdown (scenarios read as a time-ordered path) | `drawdown(w)` (maximum drawdown), `average_drawdown(w)`, `cdar(w, confidence=0.95)`, `ulcer_index(w)`, `edar(w, confidence=0.95)` |
| Tracking error | `absolute_tracking_error(w, benchmark_weights)`, `downside_tracking_error(w, benchmark_weights)` |
| Growth and utility | `entropic_risk(w, risk_aversion)` (`(1/d) log sum_s p_s exp(-d r_s'w)`, the certainty-equivalent loss under exponential utility), `growth(w)` (expected log growth `sum_s p_s log(1 + r_s'w)`; maximised by `MaximizeGrowth`, no limit) |

`target=None` means the portfolio's own mean.

Risk limits are bound to the model being optimised, with one exception: `max_cvar`
caps the CVaR on its own scenarios whichever model is optimised, as long as the assets
match. `ScenarioRiskModel.max_average_cvar(models, limit, confidence, coefficients=None)`
caps `sum_k c_k CVaR_k` over several scenario sets (`average_cvar` evaluates it); see
[CVaR on stressed scenario sets](#cvar-on-stressed-scenario-sets).

### Gaussian mixtures

`GaussianMixture(probabilities, means, covariances, assets=...)` models returns as a
mixture of `K` Gaussian regimes. It adds `certainty_equivalent(w, risk_aversion)`,
`evar(w, confidence=0.95)` and `max_evar(limit, confidence=0.95)`.

## Estimators (`estimate`)

They turn a `T x n` returns table into a risk model or expected returns, with numpy
only (entropy pooling is the one that solves).

- **Covariance:** `sample`, `ledoit_wolf(returns, target="identity" |
  "constant_correlation" | "single_factor")` and `oas` (shrunk covariances that report
  their `shrinkage`), `nonlinear_shrinkage` (Ledoit-Wolf 2020), `denoise`
  (Marchenko-Pastur clipping), `detone` (market mode removed), `gerber` (Gerber et al.
  2022) and `condition_regularized(returns, max_condition)`.
- **Exponentially weighted:** `ewma(returns, halflife)`, `iewma(returns,
  volatility_halflife, correlation_halflife)` and `cm_iewma(returns, halflife_pairs,
  window=10)`, which mixes several IEWMAs by maximum likelihood.
- **Factor model:** `pca_factor_model(returns, k)` returns a `FactorRiskModel`.
- **Repair:** `nearest_psd(matrix, correlation=False, min_eigenvalue=0)`.
- **Expected returns:** `james_stein(returns)`, `jorion(returns)`, `ewma_mean(returns,
  halflife)`, `implied_returns(covariance, market_weights, risk_aversion)` and
  `black_litterman(prior, prior_covariance, views, view_returns, view_covariance)`.
  Each returns a `MeanEstimate`, an `{asset: mu}` mapping that goes straight into an
  objective.
- **Black-Litterman views by confidence:** `black_litterman(..., view_confidence=c)` takes
  confidences from 0 to 1 (Idzorek 2005) instead of `view_covariance`. The result's
  `posterior_covariance` is the uncertainty left in the expected returns.
- **Views on scenarios:** `entropy_pooling(scenarios, prior_probabilities=None,
  views=[...])` (Meucci 2008) reweights scenarios as little as possible so that views
  such as `mean_view(asset, ">=", 0.01)` hold, and returns a `ScenarioRiskModel`.

For Black-Litterman, a single view held with confidence `c` moves the expected returns the
fraction `c` of the way a certain view would. Adding `posterior_covariance` to the
covariance of the returns gives the risk model that goes with them (He and Litterman 1999):

```pycon
>>> import numpy as np
>>> from mofinopt import estimate, risk
>>> sigma = np.array([[0.04, 0.01], [0.01, 0.09]])
>>> prior = estimate.implied_returns(sigma, [0.6, 0.4], 2.5, assets=["A", "B"])
>>> views = [{"A": 1.0, "B": -1.0}]
>>> tau = 0.05
>>> mu = estimate.black_litterman(prior, tau * sigma, views, [0.02], view_confidence=0.5)
>>> print({asset: round(value, 4) for asset, value in mu.items()})
{'A': 0.0775, 'B': 0.085}
>>> model = risk.SampleCovariance(sigma + mu.posterior_covariance, assets=mu.assets)

```

For entropy pooling, the posterior is the prior tilted by the views: `q_s ∝ p_s exp(sum_k λ_k a_{k,s})`,
where `a_k` holds view `k`'s coefficients. `view_multipliers` returns the `λ`, one per
view in the order given and `0.0` for a slack view. With every asset's mean excess
return viewed `== 0`, they are the `θ` of the minimum-entropy stochastic discount
factor `M_s ∝ exp(θ'R_s)` (Ghosh, Julliard and Taylor 2016):

```pycon
>>> import numpy as np
>>> from mofinopt import estimate
>>> returns = np.array([[0.02, 0.01], [-0.03, 0.00], [0.01, -0.02], [0.04, 0.01]])
>>> pooled = estimate.entropy_pooling(returns, views=[estimate.mean_view(0, "==", 0.02)])
>>> lam = pooled.view_multipliers
>>> round(float(lam[0]), 2)
18.01
>>> tilted = 0.25 * np.exp(lam[0] * returns[:, 0])
>>> bool(np.allclose(tilted / tilted.sum(), pooled.probabilities))
True

```

Two more kinds of views can be combined with `mean_view`:

- `variance_view(asset, value, mean, relation="==")` sets or bounds the expected squared
  distance of an asset's return from `mean`. With a `mean_view` that fixes the same mean,
  this is the asset's variance.
- `probability_view(mask, relation, value)` sets or bounds the probability of an event,
  given as one boolean per scenario.

Here asset 0 returns 2% on average with a variance of at most 0.0003, and asset 1 loses
money with a probability of at least 35%. Before the views, its probability was 25%:

```pycon
>>> pooled = estimate.entropy_pooling(
...     returns,
...     views=[
...         estimate.mean_view(0, "==", 0.02),
...         estimate.variance_view(0, 0.0003, mean=0.02, relation="<="),
...         estimate.probability_view(returns[:, 1] < 0, ">=", 0.35),
...     ],
... )
>>> [round(float(p), 2) for p in pooled.probabilities]
[0.28, 0.06, 0.35, 0.31]

```

## Objectives (`objective`)

- **Return and risk:** `MaximizeReturn(mu)`, `MinimizeRisk()`, `MeanVariance(mu,
  risk_aversion)` (variance penalty) and `MeanVolatility(mu, risk_aversion)`
  (volatility penalty).
- **Ratios:** `MaximizeSharpe(mu, risk_free=0)` (the tangency portfolio) and
  `MaximizeDiversification()` (maximises `w'σ / σ(w)`). Both need `FullyInvested` or
  `Budget` and take only constraints that scale with the portfolio, no penalties.
- **Benchmarks:** `MinimizeActiveRisk(benchmark_weights)`,
  `MinimizeTrackingError(scenarios, benchmark)` (least-squares index tracking),
  `MinimizeAbsoluteTrackingError` and `MinimizeDownsideTrackingError`.
- **Scenario measures:** `MinimizeCVaR`, `MinimizeRobustCVaR`, `MinimizeEVaR`,
  `MinimizeMAD`, `MinimizeSemiDeviation`, `MinimizeLowerPartialMoment`,
  `MinimizeAlphaShortfall`, `MinimizeHuber`, `MinimizeGini`,
  `MinimizeWorstRealization` and the drawdown family (`MinimizeMaxDrawdown`,
  `MinimizeAverageDrawdown`, `MinimizeCDaR`, `MinimizeUlcerIndex`, `MinimizeEDaR`),
  plus `MinimizeEntropicRisk(risk_aversion=1)`, which fixes the risk aversion that
  `MinimizeEVaR` optimises.
  The `Mean*` variants (`MeanCVaR`, `MeanMAD`, `MeanSemiDeviation`, ...) trade the
  measure against expected return.
- **Utility:** `MaximizeExpectedUtility(risk_aversion=1)` with a `GaussianMixture`;
  `MaximizeGrowth(radius=0, norm="l1")` (Kelly's growth-optimal portfolio, one
  exponential cone per scenario; with a radius, the Wasserstein-robust version) with a
  `ScenarioRiskModel`.
- **Your own:** `Custom(function, sense="maximize")` optimises a MOSEK Fusion
  expression you build (see [below](#custom-objectives-mosek-fusion)).

**Penalties and costs** are subtracted from a maximised objective or added to a
minimised one: `MeanVariance(mu, 2) - TradingCost(0.001)`, `MinimizeRisk() +
L2Penalty(0.1)`. They are `L1Penalty`, `L2Penalty`, `TradingCost(buy, sell=None)` (a
rate per unit traded, or rising tiers `[(breakpoint, rate), ..., (math.inf, rate)]`),
`FixedTradingCost(buy, sell=None)` (per traded asset; binary variables) and
`MarketImpact(coefficient, exponent=1.5)`.

## Constraints (`constraint`)

- **Budget and exposure:** `LongOnly`, `FullyInvested`, `Budget(total)`,
  `CashNeutral`, `MaxLeverage(limit, margins=None)`, `GrossExposure(value)` or
  `GrossExposure(minimum=, maximum=None)` (for example 1.6 for 130/30), `MaxShort`,
  `Collateral(ratio)`.
- **Positions:** `PositionBounds(lower, upper)`, `GroupLimits(groups, bounds)`,
  `MaxTopHoldings(count, limit)`, `MaxConcentration(limit)`,
  `BetaBounds(beta, lower=None, upper=None)`, `MinReturn(mu, target,
  uncertainty=None)`, and general rows `LinearConstraints(A, lower=None, upper=None,
  names=None, assets=None)` (see [below](#linear-constraints)).
- **Trading:** `MaxTurnover(limit)`; with binary variables, `MaxTrades(count)` and
  `MinTrade(size)`; with integer variables, `RoundLots(prices, value, lot_sizes=1,
  on="trades")`.
- **Cardinality:** `MaxPositions(count)` and `MinPosition(size)` (binary variables;
  they need finite bounds from `LongOnly` or `PositionBounds`, or implied by a
  budget: `LongOnly` with `FullyInvested` is enough). `size` is one number
  or one per asset (a mapping or an array; zero sets no threshold).
- **Cash and costs:** `Cash(rate, lower=0, upper=None)` is a risk-free position that
  budgets count and return objectives earn interest on. `SelfFinancing(costs,
  total=1)` replaces `FullyInvested` and pays trading costs out of the portfolio
  (needs `Cash`).
- **Your own:** `Custom(function)` adds MOSEK Fusion constraints (see
  [below](#custom-constraints-mosek-fusion)).

## Robust expected returns (`uncertainty`)

`Box(radius)` (each `mu_i` within `radius_i`) and `Ellipsoid(covariance, radius=1)`
are sets of expected returns. Pass one as `uncertainty=` to `MaximizeReturn`,
`MeanVariance`, `MeanVolatility` or `constraint.MinReturn`, and the worst-case return
replaces `mu'w`. `Box.estimate(returns, confidence=0.95)` and
`Ellipsoid.estimate(...)` size either set from a returns history.

## Results

`optimize` returns a `PortfolioResult` with:

- `weights` (a `{asset: weight}` dict), `expected_return`, `volatility`,
  `gross_leverage`, `net_exposure`, and `factor_exposures` for factor models;
- `turnover` given `initial_weights=`, `cash` with `constraint.Cash`, `trading_cost`
  with `constraint.SelfFinancing`, `sharpe_ratio` and `diversification_ratio` with
  those objectives;
- `status`, `mip_gap` and `run_id` (see [solver settings](#solver-settings) and
  [logging](logging.md));
- `shadow_prices` and `attribution` (see [below](#what-the-constraints-cost)).

**Errors.** If no optimal portfolio exists, `optimize` raises `OptimizationError` and
says why. For infeasible constraints it names a set that conflicts, none of which can
be dropped, in the error's `conflicting` attribute. A missing or expired MOSEK license
raises `LicenseError`, a subclass, which says where MOSEK looks for `mosek.lic`.

### What the constraints cost

Every continuous result carries `shadow_prices`: for each limit, how much the optimal
objective would gain per unit of relaxing it, keyed by the constraint's repr. A limit
that doesn't bind costs nothing; `LongOnly`, `PositionBounds`, `GroupLimits`,
`LinearConstraints` and `exposure_bounds` are priced per asset, group, row or factor. For a plain `MeanVariance`
objective, `attribution` splits the optimal weights into the unconstrained optimum and
one move per constraint (MOSEK Modeling Cookbook, section 8.5.2). Both are `None` for
problems with integer variables.

### Solver settings

`optimize` and `frontier` take three keywords for hard mixed-integer problems.
`time_limit=` stops the solver after that many seconds, and `mip_gap=` sets the
relative gap at which an integer problem counts as solved (MOSEK's default is
`1e-4`). If the solver stops before proving its best solution optimal, `optimize`
raises `OptimizationError` with the gap reached; `accept_feasible=True` takes that
solution instead, with `status="feasible"`. Continuous problems are unaffected.

The time limit applies to each solve, not to the whole call. `frontier` solves once per
point, and `optimize` solves an infeasible problem several more times to find out which
constraints are in conflict.

## More examples

The examples below continue from the README's quick start:

```pycon
>>> from mofinopt import constraint, objective, optimize, risk
>>> assets = ["AAA", "BBB", "CCC", "DDD"]
>>> expected_returns = {"AAA": 0.08, "BBB": 0.04, "CCC": 0.07, "DDD": 0.03}
>>> covariance = [
...     [0.04, 0.006, 0.01, 0.002],
...     [0.006, 0.09, 0.012, 0.004],
...     [0.01, 0.012, 0.0625, 0.003],
...     [0.002, 0.004, 0.003, 0.0225],
... ]
>>> risk_model = risk.SampleCovariance(covariance, assets=assets)
>>> long_only = [constraint.LongOnly(), constraint.FullyInvested()]
>>> current = {"AAA": 0.10, "BBB": 0.10, "CCC": 0.40, "DDD": 0.40}

```

### Long-short risk budgeting

`risk_budgeting(risk_model, signs=...)` takes a sign per asset, +1 long and -1 short,
and finds the risk budgeting portfolio in that orthant, scaled to gross exposure one.
`signs="auto"` lets a mixed-integer search pick the orthant too (the first asset is
kept long). Each short position still contributes its full budget:

```pycon
>>> from mofinopt import risk_budgeting
>>> hedged = risk_budgeting(risk_model, signs={"AAA": 1, "BBB": -1, "CCC": 1, "DDD": 1})
>>> {asset: round(weight, 2) for asset, weight in hedged.weights.items()}
{'AAA': 0.25, 'BBB': -0.21, 'CCC': 0.2, 'DDD': 0.34}
>>> chosen = risk_budgeting(risk_model, signs="auto")
>>> {asset: round(weight, 2) for asset, weight in chosen.weights.items()}
{'AAA': 0.27, 'BBB': 0.17, 'CCC': -0.23, 'DDD': -0.33}
>>> round(chosen.volatility, 3)
0.096

```

### Multi-period planning

`multiperiod.optimize(periods, initial_weights=...)` plans the portfolio over several
periods at once (MOSEK Portfolio Cookbook, chapter 11). Each `multiperiod.Period`
takes what `optimize` takes, for that period. Costs and turnover limits measure each
period's trade from the period before, so the plan doesn't buy what it will soon have
to sell. Only the first period's trade is meant to be executed (`plan.first`).

Here AAA's expected return of 8% lasts one period and then drops to 2%. With trading
costs of 1%, a single-period optimisation buys 0.34 of the book in AAA; the plan buys
less:

```pycon
>>> from mofinopt import multiperiod
>>> fading = {**expected_returns, "AAA": 0.02}
>>> def period(mu):
...     return multiperiod.Period(risk_model, objective.MeanVariance(mu, 4.0) - objective.TradingCost(0.01), long_only)
>>> plan = multiperiod.optimize([period(expected_returns), period(fading), period(fading)], initial_weights=current)
>>> round(plan.first.weights["AAA"], 2), [round(p.turnover, 2) for p in plan.periods]
(0.25, [0.3, 0.12, 0.0])

```

Without trading costs the periods are independent, and each is the single-period
optimum. `terminal_weights=` fixes the last period's portfolio (a benchmark, or all
zeros to plan a liquidation). `constraint.SelfFinancing` isn't supported across
periods.

### Scenario trees (planning with recourse)

`multiperiod.optimize` fixes every period's portfolio in advance. On a scenario tree,
`multiperiod.optimize_tree(tree, objective, constraints, terminal_constraints=...)`
chooses a portfolio at every node, knowing the returns on the path to it but not those
after it: a multi-stage stochastic program, as in asset-liability management. A
`multiperiod.ScenarioTree(parents, returns, probabilities, cash_flows=None)` lists each
node's parent, the returns that lead to it and its probability given the parent;
`ScenarioTree.from_stages` builds one with the same outcomes after every node.

Positions are money. Each node invests exactly its wealth: its parent's holdings
grown by the node's returns, plus its cash flow (negative for a liability), less the
proportional `trading_cost=` of rebalancing. `FullyInvested` is implied. Each
`constraints` entry applies at every node, scaled by that node's wealth: any constraint
`objective.MaximizeSharpe` accepts, such as `LongOnly`, `PositionBounds`, `GroupLimits`
or `LinearConstraints`. Every node's wealth stays non-negative. The objectives score
terminal wealth: `multiperiod.ExpectedWealth()`, `MeanCVaR(risk_aversion, confidence)`,
`MinimizeCVaR(confidence)` and `ExpectedLogWealth()` (Kelly over the tree). The
terminal limits are `multiperiod.MaxCVaR(limit, confidence)` on the loss `W_0 - W`,
and `MinWealth(floor)` at every leaf.

Here a stock either gains 20% or loses 10% in each of two periods, and a bond earns
1%. With no loss allowed in the worst quarter of outcomes, the plan holds a little
stock now, more after a gain, and none after a loss:

```pycon
>>> tree = multiperiod.ScenarioTree.from_stages([[[0.20, 0.01], [-0.10, 0.01]]] * 2, assets=["stock", "bond"])
>>> tree.decisions, tree.leaves
((0, 1, 2), (3, 4, 5, 6))
>>> plan = multiperiod.optimize_tree(
...     tree,
...     multiperiod.ExpectedWealth(),
...     [constraint.LongOnly()],
...     terminal_constraints=[multiperiod.MaxCVaR(0.0, 0.75)],
... )
>>> [abs(round(plan.nodes[k].weights["stock"], 2)) for k in tree.decisions]
[0.18, 0.48, 0.0]
>>> round(plan.expected_wealth, 3)
1.037

```

`plan.root` is the decision to take now; each `plan.nodes[k]` reports its wealth,
holdings, weights and trading cost, and `plan.terminal_wealth` the wealth at every
leaf. `initial_holdings=` (money per asset) replaces `initial_wealth=` when the plan
starts from a portfolio. Not supported on a tree: risk-model limits, trade limits,
`Cash` and the integer constraints. A tree can't be exported with `to_fusion` yet.

### Growth-optimal (Kelly) betting

`objective.MaximizeGrowth()` maximises the expected log growth `sum_s p_s log(1 +
r_s'w)` over a `ScenarioRiskModel`'s scenarios (simple returns; wealth not invested
earns nothing, or the cash rate with `constraint.Cash`). No scenario may wipe the
wealth out. A coin that doubles the stake with probability 0.6 and loses it otherwise
gets Kelly's fraction `0.6 - 0.4 = 0.2`. `objective.MinimizeEntropicRisk(d)` instead
maximises expected exponential utility with risk aversion `d` and bets less:

```pycon
>>> coin = risk.ScenarioRiskModel([[1.0], [-1.0]], probabilities=[0.6, 0.4])
>>> kelly = optimize(coin, objective.MaximizeGrowth())
>>> round(kelly.weights[0], 2), round(coin.growth(kelly.weights), 3)
(0.2, 0.02)
>>> cautious = optimize(coin, objective.MinimizeEntropicRisk(risk_aversion=2.0))
>>> round(cautious.weights[0], 2)
0.1

```

The Kelly portfolio trusts the scenarios fully. `MaximizeGrowth(radius=..., norm=...)`
maximises the worst expected log growth over every distribution of log returns
`log(1 + r)` within Wasserstein distance `radius` of the scenarios (Li 2023,
"Wasserstein-Kelly portfolios"), solved through its dual with one exponential cone per
scenario and asset. Wealth is then `sum_i w_i (1 + r_i)`, so it needs
`constraint.FullyInvested()` and no `Cash`, and the weights come out non-negative. In
`"l1"` or `"l2"` a larger ball spreads the weights; in `"linf"` the worst case lowers
every log return by `radius`, which keeps the Kelly portfolio and lowers its growth by
`radius`.

### Linear constraints

`constraint.LinearConstraints(A, lower=None, upper=None, names=None)` holds
`lower <= A w <= upper` row by row: a carbon budget, regulatory ratios, overlapping
groups. `A` has one column per asset (`assets=` labels them, or pass a
`pd.DataFrame`), bounds are a number or one per row, an infinite bound leaves that
side open and `lower == upper` makes an equality. `names` label the rows, so each row
gets its own shadow price. Here a carbon intensity per asset is capped at 100, and AAA
and CCC must outweigh BBB and DDD by at least 0.1:

```pycon
>>> inf = float("inf")
>>> rows = constraint.LinearConstraints(
...     [[120, 40, 300, 60], [1, -1, 1, -1]],
...     lower=[-inf, 0.1],
...     upper=[100, inf],
...     names=["carbon", "tilt"],
... )
>>> rows
LinearConstraints(lower=(-inf, 0.1), upper=(100.0, inf), names=('carbon', 'tilt'))
>>> tilted = optimize(risk_model, objective.MeanVariance(expected_returns, 4.0), [*long_only, rows])
>>> {asset: round(weight, 2) for asset, weight in tilted.weights.items()}
{'AAA': 0.5, 'BBB': 0.09, 'CCC': 0.05, 'DDD': 0.36}
>>> prices = tilted.shadow_prices[repr(rows)]
>>> round(prices["carbon"], 4), round(prices["tilt"], 4)
(0.0002, 0.0054)

```

`GroupLimits` and `BetaBounds` are special cases. The rows work with
`MaximizeSharpe`, in a `frontier` and in every period of a plan; infeasibility
diagnosis names the whole `LinearConstraints`, so split rows into several to tell
them apart.

### CVaR on stressed scenario sets

Basel III caps a market-risk charge built from CVaRs on many stressed scenario sets:
the CVaR on one set, and a multiple of the average over the others (Wen et al. 2013,
*Asset Allocation under the Basel Accord Risk Measures*). Each is a Rockafellar-Uryasev
LP on its own scenarios. A scenario model's `max_cvar` caps a portfolio optimised under
any risk model with the same assets, here the covariance model, and
`ScenarioRiskModel.max_average_cvar` caps a weighted sum of CVaRs (`coefficients=`,
`1/K` each by default; Basel's `l/60` per set):

```pycon
>>> import numpy as np
>>> rng = np.random.default_rng(0)
>>> crash = np.array([-0.06, -0.02, -0.04, -0.01])
>>> stressed = [
...     risk.ScenarioRiskModel(scale * rng.multivariate_normal(crash, covariance, size=250), assets=assets)
...     for scale in (1.0, 1.2, 1.4)
... ]
>>> charge = [
...     stressed[0].max_cvar(0.28, confidence=0.975),
...     risk.ScenarioRiskModel.max_average_cvar(stressed[1:], 0.40, confidence=0.975),
... ]
>>> capped = optimize(risk_model, objective.MeanVariance(expected_returns, 4.0), [*long_only, *charge])
>>> {asset: round(weight, 2) for asset, weight in capped.weights.items()}
{'AAA': 0.31, 'BBB': 0.09, 'CCC': 0.18, 'DDD': 0.42}
>>> round(risk.ScenarioRiskModel.average_cvar(stressed[1:], capped.weights, confidence=0.975), 3)
0.4

```

The other scenario limits (`max_mad`, `max_evar`, ...) still refuse a model other than
the one being optimised, as do the covariance limits.

### Custom constraints (MOSEK Fusion)

For a constraint moFinOpt doesn't offer, `constraint.Custom(function)` hands you the
MOSEK Fusion model while it is built. `function` gets a context with the Fusion
`model`, the `weights` variable, the `assets`, the `cash` position, the
`initial_weights` (when given), and `align` to put a `{ticker: value}` dict into asset
order. Here a floor on the average ESG score raises it from 0.54 to 0.65:

```pycon
>>> import mosek.fusion as mf
>>> esg = {"AAA": 0.3, "BBB": 0.9, "CCC": 0.6, "DDD": 0.8}
>>> def esg_floor(context):
...     scores = context.align(esg, "esg")
...     context.model.constraint(mf.Expr.dot(scores, context.weights), mf.Domain.greaterThan(0.65))
>>> goal = objective.MeanVariance(expected_returns, risk_aversion=4.0)
>>> unconstrained = optimize(risk_model, goal, long_only)
>>> floored = optimize(risk_model, goal, [*long_only, constraint.Custom(esg_floor)])
>>> [round(sum(esg[a] * w for a, w in p.weights.items()), 2) for p in (unconstrained, floored)]
[0.54, 0.65]

```

The function runs once per model, so with `frontier` every point satisfies it. Add
constraints and variables only; don't solve the model or set its objective.

### Custom objectives (MOSEK Fusion)

`objective.Custom(function, sense="maximize")` is the same idea for the objective.
`function` gets the same context, may add variables and constraints, and returns a
scalar Fusion expression to maximise (or minimise, with `sense="minimize"`). Here the
expected log growth `sum_s p_s log(1 + r_s'w)` (the Kelly portfolio), one exponential
cone per scenario. A stock that returns 5% on average and a bond that returns 2%:
`MaximizeReturn` puts everything in the stock, the growth-optimal portfolio about 72%.

```pycon
>>> import numpy as np
>>> returns = np.array([[0.30, 0.02], [-0.25, 0.02], [0.10, 0.02], [-0.10, 0.02]])
>>> p = np.array([0.3, 0.2, 0.3, 0.2])
>>> scenarios = risk.ScenarioRiskModel(returns, probabilities=p, assets=["stock", "bond"])
>>> def log_growth(context):
...     n = len(returns)
...     t = context.model.variable(n)
...     wealth = mf.Expr.add(mf.Expr.constTerm(n, 1.0), mf.Expr.mul(mf.Matrix.dense(returns), context.weights))
...     context.model.constraint(mf.Expr.hstack(wealth, mf.Expr.constTerm(n, 1.0), t), mf.Domain.inPExpCone())
...     return mf.Expr.dot(p, t)
>>> kelly = optimize(scenarios, objective.Custom(log_growth), long_only)
>>> round(kelly.weights["stock"], 2)
0.72

```

Penalties combine as usual (`objective.Custom(log_growth) - objective.L1Penalty(0.01)`).
`frontier` takes a `Custom` objective with `max_volatilities=`, and
`multiperiod.Period` runs the function once per period, on that period's weights. Pass
`expected_returns=` to have the result report `mu'w`; it doesn't enter the objective.

### Exporting to MOSEK Fusion

`to_fusion` takes the same arguments as `optimize` and returns a standalone MOSEK
Fusion script that builds the same model, call for call. It solves nothing, so it
needs no license. Use it to hand a model to someone working in Fusion, to see exactly
what `optimize` solves, or as a starting point for a model of your own. For the
mean-variance example the model part reads:

```python
with Model("mofinopt") as M:
    # weights
    w = M.variable("w", 4, Domain.unbounded())

    # LongOnly()
    M.constraint(w, Domain.greaterThan(0.0))

    # FullyInvested()
    M.constraint(Expr.sum(w), Domain.equalsTo(1.0))

    # objective: MeanVariance(expected_returns=expected_returns, risk_aversion=4.0)
    variance = M.variable("variance", 1, Domain.greaterThan(0.0))
    M.constraint(
        Expr.vstack([variance, Expr.constTerm(0.5), Expr.mul(Matrix.dense(g.T), w)]),
        Domain.inRotatedQCone(),
    )
    M.objective(
        ObjectiveSense.Maximize,
        Expr.sub(Expr.dot(expected_returns, w), Expr.mul(2.0, variance)),
    )

    M.solve()
    weights = np.array(w.level())
    value = M.primalObjValue()
```

A comment names the constraint or objective behind each block. Arrays are written
out above the model, each named after the input field it came from (`g` is
`SampleCovariance`'s covariance factor, `g g' = covariance`). Pass
`data={"MU": mu, ...}` to use your own names, and add `data_module="inputs"` to
import those arrays (`from inputs import MU`) instead of writing them out. The
script leaves `weights` in asset order, and they are the ones `optimize` returns:

```pycon
>>> from mofinopt import to_fusion
>>> goal = objective.MeanVariance(expected_returns, risk_aversion=4.0)
>>> namespace = {}
>>> exec(to_fusion(risk_model, goal, long_only), namespace)
>>> optimal = optimize(risk_model, goal, long_only)
>>> bool(max(abs(a - b) for a, b in zip(namespace["weights"], optimal.weights.values())) < 1e-9)
True

```

The script holds the model and nothing else that `optimize` computes around the
solve. It doesn't diagnose infeasibility, check the solution's primal violation,
report statistics, or return `constraint.SelfFinancing`'s cost overpayment to cash. Ratio
objectives (`MaximizeSharpe`, `MaximizeDiversification`) read back `y / z`. A
`constraint.Custom` or `objective.Custom` shows up as the Fusion calls its function made. `frontier`,
`risk_budgeting`, `multiperiod.optimize` and `multiperiod.optimize_tree` have no export yet.

## Cone-level functions

Two functions predate the high-level API and write the cones directly.
`examples/long_only_markowitz.py` and `examples/cash_neutral_factor.py` rebuild them
with the API, and the tests check that both give the same portfolios.

- `mofinopt.long_only_markowitz(mean, covariance, risk_aversion=1.0)`: fully invested,
  long-only mean-variance weights.
- `mofinopt.cash_neutral_factor_portfolio(mean, exposures, factor_covariance,
  specific_variance, max_volatility=0.10, max_leverage=5.0)`: the highest expected
  return for a cash-neutral book under a factor model, with volatility and leverage
  caps. `formulation="exposure"` (default) makes the factor exposures `y = B'w` a
  variable; `"direct"` writes `L'B'w` into the cone. With sparse exposures,
  `"exposure"` keeps the problem far smaller (`examples/compare_factor_formulations.py`).
