# moFinOpt

A Pythonic interface to the MOSEK optimization solver.

[![PyPI](https://img.shields.io/pypi/v/mofinopt?logo=pypi&logoColor=white)](https://pypi.org/project/mofinopt/)

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python versions](https://img.shields.io/badge/Python-3.11%20%E2%80%A2%203.12%20%E2%80%A2%203.13%20%E2%80%A2%203.14-blue?logo=python)](https://www.python.org/)
[![CI](https://github.com/Jebel-Quant/moFinOpt/actions/workflows/rhiza_ci.yml/badge.svg?event=push)](https://github.com/Jebel-Quant/moFinOpt/actions/workflows/rhiza_ci.yml)
[![Coverage](https://jebel-quant.github.io/moFinOpt/coverage-badge.svg)](https://jebel-quant.github.io/moFinOpt/reports/html-coverage/)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg?logo=ruff)](https://github.com/astral-sh/ruff)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![CodeFactor](https://www.codefactor.io/repository/github/Jebel-Quant/moFinOpt/badge)](https://www.codefactor.io/repository/github/Jebel-Quant/moFinOpt)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/Jebel-Quant/moFinOpt/badge)](https://scorecard.dev/viewer/?uri=github.com/Jebel-Quant/moFinOpt)
[![Rhiza](https://img.shields.io/badge/dynamic/yaml?url=https%3A%2F%2Fraw.githubusercontent.com%2Fjebel-quant%2FmoFinOpt%2Fmain%2F.rhiza%2Ftemplate.yml&query=%24.ref&label=rhiza)](https://github.com/jebel-quant/rhiza)

## Installation

moFinOpt requires Python 3.11 or newer. Install it from a clone with [uv](https://github.com/astral-sh/uv):

```bash
git clone https://github.com/Jebel-Quant/moFinOpt.git
cd moFinOpt
make install
```

## Usage

### Quick start

Describe the risk with a model from `risk`, pick an objective from `objective`, and
list the constraints. Matrices are numpy arrays (or nested lists), with their rows
named by `assets=`. Per-asset vectors are plain `{ticker: value}` dicts (arrays in asset
order work too), and the result comes back as dicts keyed the same way. pandas is not
required, though a `pd.Series` is accepted anywhere a dict is. No cones are involved.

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
>>> result = optimize(risk_model, objective.MeanVariance(expected_returns, risk_aversion=4.0), long_only)
>>> {asset: round(weight, 2) for asset, weight in result.weights.items()}
{'AAA': 0.45, 'BBB': 0.05, 'CCC': 0.2, 'DDD': 0.3}
>>> round(result.expected_return, 2), round(result.volatility, 2)
(0.06, 0.13)

```

The examples of MOSEK's Portfolio Optimization Cookbook, reworked with this API, are
in the [notebooks](#notebooks).

#### Factor models

A factor model is another risk model. The API stays the same, and risk limits come
from the model itself. This long/short book uses the same `assets` and
`expected_returns`. It is cash-neutral, has no market exposure, and earns its return
from stock-specific bets within a 10% volatility limit:

```pycon
>>> exposures = [[1.2, 0.5], [0.9, -0.3], [1.0, 0.1], [0.7, -0.6]]
>>> factor_covariance = [[0.03, 0.0], [0.0, 0.01]]
>>> specific_variance = {"AAA": 0.02, "BBB": 0.03, "CCC": 0.01, "DDD": 0.02}
>>> factor_model = risk.FactorRiskModel(
...     exposures, factor_covariance, specific_variance, assets=assets, factors=["market", "value"]
... )
>>> result = optimize(
...     factor_model,
...     objective.MaximizeReturn(expected_returns),
...     [
...         constraint.CashNeutral(),
...         constraint.MaxLeverage(2),
...         factor_model.max_volatility(0.10),
...         factor_model.exposure_bounds({"market": (0, 0)}),
...     ],
... )
>>> {asset: round(weight, 2) for asset, weight in result.weights.items()}
{'AAA': -0.24, 'BBB': -0.39, 'CCC': 0.65, 'DDD': -0.03}
>>> round(result.expected_return, 4), round(result.volatility, 3), round(result.gross_leverage, 2)
(0.0104, 0.1, 1.3)
>>> round(abs(result.factor_exposures["market"]), 6)
0.0

```

#### What's available

| Namespace | Contents |
|---|---|
| `risk` | `SampleCovariance(cov, assets=...)`, `FactorRiskModel(B, F, d, assets=..., factors=...)`. Their limits are `model.max_volatility(limit)` and, for factor models, `model.exposure_bounds({factor: (lo, hi)})`, `model.max_factor_volatility(limit)` and `model.max_specific_volatility(limit)`; `model.risk_contributions(w)` splits a portfolio's volatility by asset, `model.tracking_error(w, benchmark_weights)` is the ex-ante tracking error `sqrt((w - w_bm)' Σ (w - w_bm))` and `model.max_tracking_error(benchmark_weights, limit)` caps it (any risk model; factor models keep their factor structure), and `model.factor_volatility(w)` and `model.specific_volatility(w)` into its factor and specific parts. `RobustFactorRiskModel(B0, F, d, exposure_radius=rho, exposure_shape=G, factor_covariance_radius=zeta, ...)` is a factor model whose loadings may stray by `rho_i` per asset (in the `G`-norm), whose specific variances `d` are upper ends, and whose factor covariance may grow to `F + zeta N`: its volatility, `max_volatility` and every covariance-based objective use the worst case over these, and `model.worst_case_exposures(w)` gives the loadings that attain it. `ScenarioRiskModel(scenarios, probabilities=None, assets=...)` works on `T x n` return scenarios: `model.cvar(w, confidence=0.95)` is the conditional value at risk (expected loss in the worst 5%) and `model.max_cvar(limit, confidence=0.95)` caps it, while `model.robust_cvar(w, confidence=0.95, radius=eps, norm="l1")` and `model.max_robust_cvar(...)` take the worst CVaR over a Wasserstein ball around the scenarios (`norm` `"l1"`, `"linf"` or `"l2"`; Mohajerin Esfahani and Kuhn 2018); `model.evar(w)` and `model.max_evar(limit)` do the same for the entropic value at risk, an upper bound on the CVaR. The deviation measures `model.mad(w)` (mean absolute deviation), `model.alpha_shortfall(w, alpha=0.05)` and `model.huber(w, threshold)` work the same way, with `max_mad`, `max_alpha_shortfall` and `max_huber` limits. `model.semi_deviation(w, target=None)` is the downside deviation below `target` (default: the portfolio mean) and `model.max_semi_deviation(limit, target=None)` caps it. Against a benchmark, `model.absolute_tracking_error(w, benchmark_weights)` (mean absolute active return) and `model.downside_tracking_error(w, benchmark_weights)` (expected shortfall below the benchmark) are the linear tracking-error measures, with `max_absolute_tracking_error(benchmark_weights, limit)` and `max_downside_tracking_error(benchmark_weights, limit)` limits. Read as a time-ordered path, the scenarios also give `model.drawdown(w)`, the maximum drawdown of the summed returns, capped by `model.max_drawdown(limit)`; the rest of the drawdown family works the same way: `model.average_drawdown(w)`, `model.cdar(w, confidence=0.95)` (the mean of the worst 5% of drawdowns), `model.ulcer_index(w)` (their root mean square) and `model.edar(w, confidence=0.95)` (entropic), with `max_average_drawdown`, `max_cdar`, `max_ulcer_index` and `max_edar` limits. `model.worst_realization(w)` is the worst scenario loss (minimax), `model.lower_partial_moment(w, target=None)` the expected shortfall below `target` (or the portfolio's mean) and `model.gini(w)` the Gini mean difference `sum p_s p_k |r_s'w - r_k'w|`, with `max_worst_realization`, `max_lower_partial_moment` and `max_gini` limits (optimising the Gini needs equally likely scenarios). `GaussianMixture(probabilities, means, covariances, assets=...)` models returns as a mixture of `K` Gaussian regimes: `model.certainty_equivalent(w, risk_aversion)` values a portfolio under exponential utility, `model.evar(w, confidence=0.95)` is its entropic value at risk and `model.max_evar(limit, confidence=0.95)` caps it. |
| `estimate` | Risk models from a `T x n` returns table: `sample(returns)`, `ledoit_wolf(returns, target="identity" \| "constant_correlation" \| "single_factor")` and `oas(returns)` (shrunk covariances that report their `shrinkage`), `pca_factor_model(returns, k)` (a `FactorRiskModel`), and the exponentially weighted `ewma(returns, halflife)` and `iewma(returns, volatility_halflife, correlation_halflife)` (separate half-lives for volatilities and correlations), and `cm_iewma(returns, halflife_pairs, window=10)`, which mixes several IEWMAs with weights fitted by maximum likelihood (its `weights` report the mix). `nonlinear_shrinkage(returns)` (Ledoit-Wolf 2020, each eigenvalue shrunk on its own) and `denoise(returns)` (correlation eigenvalues below the Marchenko-Pastur edge clipped) are `SampleCovariance`s too, as are `detone(returns, components=1)` (the market mode removed; singular, for clustering and diagnostics) and `gerber(returns, threshold=0.5)` (co-movement correlations, Gerber et al. 2022). `ewma_mean(returns, halflife)` is an exponentially weighted `MeanEstimate`. `nearest_psd(matrix, correlation=False, min_eigenvalue=0)` repairs a matrix that is not positive semi-definite (nearest correlation matrix with `correlation=True`; `min_eigenvalue` also keeps it well conditioned), and `condition_regularized(returns, max_condition)` is the maximum-likelihood covariance whose condition number is at most `max_condition`, reporting its `eigenvalue_bounds`. Expected returns: `james_stein(returns)` and `jorion(returns)` shrink the sample mean, and `black_litterman(prior, prior_covariance, views, view_returns, view_covariance)` updates a prior such as `implied_returns(covariance, market_weights, risk_aversion)` by uncertain views; each returns a `MeanEstimate`, an `{asset: mu}` mapping that goes straight into an objective (it reports its `shrinkage` and `target`). `entropy_pooling(scenarios, prior_probabilities=None, views=[...])` (Meucci 2008) reweights scenarios as little as possible in relative entropy so that views hold, `mean_view(asset, ">=", 0.01)`, `variance_view(asset, value, mean)`, `probability_view(mask, "==", 0.1)` or `(coefficients, relation, value)` rows, and returns a `ScenarioRiskModel` with `prior_probabilities` and `relative_entropy`. |
| `objective` | `MaximizeReturn(mu)`, `MinimizeRisk()`, `MeanVariance(mu, risk_aversion)` (variance penalty), `MeanVolatility(mu, risk_aversion)` (volatility penalty), `MaximizeSharpe(mu, risk_free=0)` (the tangency portfolio; needs `FullyInvested` or `Budget`, takes only constraints that scale with the portfolio, no penalties), `MaximizeDiversification()` (the most-diversified portfolio, maximising `w'σ / σ(w)` with the same rules as `MaximizeSharpe`), `MinimizeActiveRisk(benchmark_weights)` (minimum ex-ante tracking error under the risk model), `MinimizeAbsoluteTrackingError(benchmark_weights)` and `MinimizeDownsideTrackingError(benchmark_weights)` (the linear tracking-error measures, with a `ScenarioRiskModel`), `MinimizeTrackingError(scenarios, benchmark, assets=None)` (least-squares index tracking over `T x n` return scenarios), `MinimizeCVaR(confidence=0.95)`, `MinimizeRobustCVaR(radius, confidence=0.95, norm="l1")` and `MeanCVaR(mu, risk_aversion, confidence=0.95)`, `MinimizeEVaR(confidence=0.95)`, `MinimizeMAD()`, `MeanMAD(mu, risk_aversion)`, `MinimizeAlphaShortfall(alpha=0.05)`, `MeanAlphaShortfall(mu, risk_aversion, alpha=0.05)`, `MinimizeHuber(threshold)`, `MinimizeMaxDrawdown()`, `MinimizeAverageDrawdown()`, `MinimizeCDaR(confidence=0.95)`, `MinimizeUlcerIndex()`, `MinimizeEDaR(confidence=0.95)`, `MinimizeSemiDeviation(target=None)`, `MeanSemiDeviation(mu, risk_aversion, target=None)`, `MinimizeWorstRealization()`, `MinimizeLowerPartialMoment(target=None)`, `MeanLowerPartialMoment(mu, risk_aversion, target=None)` and `MinimizeGini()` (with a `ScenarioRiskModel`; `MinimizeEVaR` also takes a `GaussianMixture`), and `MaximizeExpectedUtility(risk_aversion=1)` (expected exponential utility, as its certainty equivalent, with a `GaussianMixture`). Penalties `L1Penalty(strength, target=None)` and `L2Penalty(strength, target=None)`, and the transaction costs `TradingCost(buy, sell=None)` (a rate per unit traded, or tiers `[(breakpoint, rate), ..., (math.inf, rate)]` with rates rising by trade size), `FixedTradingCost(buy, sell=None)` (a fixed cost per traded asset; binary variables, so it needs `initial_weights` and finite bounds like `MaxTrades`) and `MarketImpact(coefficient, exponent=1.5)`, are subtracted from a maximised objective (`MeanVariance(mu, 2) - TradingCost(0.001)`) or added to a minimised one (`MinimizeRisk() + L2Penalty(0.1)`). |
| `constraint` | `LongOnly()`, `FullyInvested()`, `Budget(total)`, `CashNeutral()`, `MaxLeverage(limit, margins=None)`, `PositionBounds(lower, upper)`, `GroupLimits(groups, bounds)`, `MaxTopHoldings(count, limit)`, `MaxConcentration(limit)`, `MaxTurnover(limit)`, `MinReturn(mu, target, uncertainty=None)`, `BetaBounds(beta, lower=None, upper=None)` (bounds on the portfolio beta `β'w`), `MaxShort(limit)` (total short), `MaxPositions(count)` (at most `count` holdings), `MinPosition(size)` (each holding zero or at least `size`) and `GrossExposure(value)` or `GrossExposure(minimum=, maximum=None)` (`sum(|w|)` exact or at least, e.g. 1.6 for 130/30; no binaries when the bounds fix every sign), and on trades `MaxTrades(count)` (at most `count` assets traded) and `MinTrade(size)` (each trade zero or at least `size`, needs `initial_weights`), which add binary variables and need finite bounds on every weight from `LongOnly`/`PositionBounds`, `RoundLots(prices, value, lot_sizes=1, on="trades")` (trades or holdings in whole lots, with integer variables; add `Cash` to hold what an exact budget can't), `Collateral(ratio)` (shorts at most `ratio` times longs, `0 <= ratio <= 1`), `Cash(rate, lower=0, upper=None)` for a risk-free position that budget constraints count and return objectives earn interest on, `SelfFinancing(costs, total=1)`, which replaces `FullyInvested` to pay `TradingCost`/`FixedTradingCost`/`MarketImpact` out of the portfolio (needs `Cash`), and `Custom(function)` to add your own MOSEK Fusion constraints |
| `uncertainty` | Sets of expected returns for robust optimisation: `Box(radius)` (each `mu_i` within `radius_i`, worst-case return `mu' w - radius' \|w\|`) and `Ellipsoid(covariance, radius=1, assets=None)` (worst case `mu' w - radius * sqrt(w' Q w)`). Pass one as `uncertainty=` to `MaximizeReturn`, `MeanVariance`, `MeanVolatility` or `constraint.MinReturn`, and the worst-case return replaces `mu' w`; a zero radius is the nominal problem. `Box.estimate(returns, confidence=0.95)` and `Ellipsoid.estimate(returns, confidence=0.95)` size either set from a returns history around its sample mean (normal theory, or `bootstrap=` resamples). |
| `multiperiod` | `Period(risk_model, objective, constraints=())` and `optimize(periods, initial_weights=None, terminal_weights=None)`, which plans one portfolio per period with trading costs between periods and returns a `Plan` of `PortfolioResult`s (`plan.first` is the trade to make now) |

`optimize` returns a `PortfolioResult` with `weights` (a `{asset: weight}` dict),
`expected_return`, `volatility`, `gross_leverage`, `net_exposure` and, for factor
models, `factor_exposures`. Given the current holdings (`initial_weights=`), it also
reports `turnover`; with `constraint.Cash`, the `cash` position; with
`constraint.SelfFinancing`, the `trading_cost` paid; with `objective.MaximizeSharpe`,
the `sharpe_ratio`; with `objective.MaximizeDiversification`, the `diversification_ratio`. If no optimal portfolio exists,
`optimize` raises `OptimizationError` and says why (for example, infeasible
constraints, or a missing risk limit). For infeasible constraints it names the ones
that conflict, a set from which none can be dropped, and lists them in the error's
`conflicting` attribute: MOSEK's infeasibility certificate proposes them, and
re-solving without each one confirms it. A missing or expired MOSEK license raises
`LicenseError`, a subclass of `OptimizationError`, which says where MOSEK looks for
`mosek.lic`.

#### What the constraints cost

Every continuous result carries `shadow_prices`: for each limit, how much the
optimal objective would gain per unit of relaxing it (raising an upper limit,
lowering a lower one), keyed by the constraint's repr. A limit that does not bind
costs nothing; `LongOnly`, `PositionBounds`, `GroupLimits` and `exposure_bounds`
are priced per asset, group or factor. For a plain `MeanVariance` objective,
`attribution` goes one step further (MOSEK Modeling Cookbook, section 8.5.2): it
splits the optimal weights into the unconstrained optimum `Sigma^-1 mu / gamma`
and one move per constraint. Both are `None` for problems with integer variables.

#### Solver settings

`optimize` and `frontier` take three keywords for hard mixed-integer problems
(`MaxPositions`, `MinPosition`). `time_limit=` stops the solver after that many
seconds, and `mip_gap=` sets the relative optimality gap at which an integer
problem counts as solved (MOSEK's default is `1e-4`). If the solver stops before it
proves its best integer solution optimal, `optimize` raises `OptimizationError`
with the gap reached. Pass `accept_feasible=True` to take that solution instead:
the result's `status` is then `"feasible"` rather than `"optimal"`, and `mip_gap`
says how far from proven it is. For problems with integer variables the result
always carries `mip_gap`; for continuous problems it is `None` and `status` is
`"optimal"`, so the defaults change nothing there.

#### Logging

moFinOpt logs through the standard `logging` module under the `mofinopt` logger and
configures nothing itself. At `INFO` it writes one record per solve (status, solver
time, model size), at `WARNING` the recoverable surprises (a re-solve without
presolve, an accepted unproven integer solution), and at `DEBUG` what each
constraint added; `mofinopt.solver` at `DEBUG` carries MOSEK's own log. Results are
never logged. Every record has a `run_id`, also on `PortfolioResult.run_id`, and an
`event` for structured handlers; see [docs/logging.md](docs/logging.md) for the
fields and recipes.

#### Rebalancing

Pass the current holdings as `initial_weights=`. With `risk_model` and `long_only`
from the quick start, moving all the way to the optimal portfolio would trade 70% of
the book. `constraint.MaxTurnover` caps the trading instead. Alternatively, charge for
it: `objective.TradingCost(rate)` is a linear cost per unit traded (with an optional
separate `sell` rate, and tiers for rates that rise with trade size), and `objective.MarketImpact(coefficient)` makes large trades
disproportionately expensive:

```pycon
>>> current = {"AAA": 0.10, "BBB": 0.10, "CCC": 0.40, "DDD": 0.40}
>>> goal = objective.MeanVariance(expected_returns, risk_aversion=4.0)
>>> round(optimize(risk_model, goal, long_only, initial_weights=current).turnover, 2)
0.7
>>> capped = optimize(risk_model, goal, [*long_only, constraint.MaxTurnover(0.2)], initial_weights=current)
>>> {asset: round(weight, 2) for asset, weight in capped.weights.items()}, round(capped.turnover, 2)
({'AAA': 0.2, 'BBB': 0.1, 'CCC': 0.3, 'DDD': 0.4}, 0.2)
>>> costed = optimize(risk_model, goal - objective.TradingCost(0.01), long_only, initial_weights=current)
>>> round(costed.turnover, 2)
0.49

```

The cap is a hard limit. The cost lets the optimizer make only the trades whose gain
beats 1% per unit traded. So it trades less than without the cost, but more than the
cap allows.

#### Efficient frontier

`frontier` solves the same problem for a list of risk aversions (with a `MeanVariance`
objective) or volatility limits (`max_volatilities=`). It builds the model once and
re-solves it for each value, instead of rebuilding it each time:

```pycon
>>> from mofinopt import frontier
>>> points = frontier(risk_model, objective.MeanVariance(expected_returns), long_only, risk_aversions=[1, 4, 16])
>>> [(round(p.volatility, 2), round(p.expected_return, 2)) for p in points]
[(0.17, 0.08), (0.13, 0.06), (0.12, 0.05)]

```

`examples/frontier_timing.py` compares it with calling `optimize` once per point.

#### Risk budgeting

`risk_budgeting(risk_model, budgets=None, *, signs=None)` finds the long-only, fully invested
portfolio in which each asset's share of the risk matches its budget; without budgets
every asset contributes equally (risk parity). It is a function of its own rather than
an objective, because any further constraint would break the budgets.
`model.risk_contributions(w)` splits a portfolio's volatility by asset:

```pycon
>>> from mofinopt import risk_budgeting
>>> parity = risk_budgeting(risk_model)
>>> {asset: round(weight, 2) for asset, weight in parity.weights.items()}
{'AAA': 0.26, 'BBB': 0.17, 'CCC': 0.2, 'DDD': 0.37}
>>> {a: round(c / parity.volatility, 2) for a, c in risk_model.risk_contributions(parity.weights).items()}
{'AAA': 0.25, 'BBB': 0.25, 'CCC': 0.25, 'DDD': 0.25}

```

`signs=` gives a long-short pattern, +1 long and -1 short per asset; the result is the
risk budgeting portfolio in that orthant, scaled to gross exposure one. `signs="auto"`
lets a mixed-integer search pick the orthant as well (the first asset is kept long).
Each short position still contributes its full budget:

```pycon
>>> hedged = risk_budgeting(risk_model, signs={"AAA": 1, "BBB": -1, "CCC": 1, "DDD": 1})
>>> {asset: round(weight, 2) for asset, weight in hedged.weights.items()}
{'AAA': 0.25, 'BBB': -0.21, 'CCC': 0.2, 'DDD': 0.34}
>>> chosen = risk_budgeting(risk_model, signs="auto")
>>> {asset: round(weight, 2) for asset, weight in chosen.weights.items()}
{'AAA': 0.27, 'BBB': 0.17, 'CCC': -0.23, 'DDD': -0.33}
>>> round(parity.volatility, 3), round(chosen.volatility, 3)
(0.121, 0.096)

```

#### Multi-period planning
`multiperiod.optimize(periods, initial_weights=...)` plans the portfolio over several
periods at once (MOSEK Portfolio Cookbook, chapter 11). Each `multiperiod.Period`
takes what `optimize` takes, for that period: a risk model, an objective and
constraints. Costs and turnover limits measure each period's trade from the period
before, so the plan doesn't buy what it will soon have to sell. Only the first
period's trade is meant to be executed (`plan.first`). Here AAA's expected return of
8% lasts one period and then drops to 2%. Trading costs of 1% make the plan buy less
AAA than a single-period optimisation does (0.34 of the book, at 0.49 turnover):
>>> from mofinopt import multiperiod
>>> fading = {**expected_returns, "AAA": 0.02}
>>> def period(mu):
...     return multiperiod.Period(risk_model, objective.MeanVariance(mu, 4.0) - objective.TradingCost(0.01), long_only)
>>> plan = multiperiod.optimize([period(expected_returns), period(fading), period(fading)], initial_weights=current)
>>> round(plan.first.weights["AAA"], 2), [round(p.turnover, 2) for p in plan.periods]
(0.25, [0.3, 0.12, 0.0])
With no trading costs the periods are independent, and each is the single-period
optimum. `terminal_weights=` fixes the last period's portfolio (a benchmark, say,
or all zeros to plan a liquidation). Costs can only be charged in the objective for
now: `constraint.SelfFinancing` isn't supported across periods.
#### Custom constraints (MOSEK Fusion)

For a constraint moFinOpt doesn't offer, `constraint.Custom(function)` hands you the
MOSEK Fusion model while it is built. `function` gets a context with the Fusion
`model`, the `weights` variable, the `assets`, the `cash` position and the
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

`examples/long_only_markowitz.py` and `examples/cash_neutral_factor.py` rebuild the
two cone-level functions below with this API. The tests check that they give the
same portfolios.

### Notebooks

Interactive [marimo](https://marimo.io) notebooks in `docs/notebooks/` cover the
examples with sliders and charts:

- `long_only_markowitz.py`: mean-variance with a weight cap, plus the efficient frontier.
- `cash_neutral_factor.py`: a long/short book under a factor model, with volatility and
  leverage limits, an optional market-neutral constraint, and a plot showing which
  limit binds.
- `efficient_frontier.py`: `frontier` under different constraints (long-only, capped,
  130/30), the capital market line with cash, and the same frontier reached with
  `MinReturn` and with `MeanVolatility`.
- `rebalancing_costs.py`: rebalancing a 130/30 book under a factor model with trading
  costs and market impact, short-side, turnover and factor/specific risk limits, and
  costs paid out of the portfolio with `SelfFinancing`.
- `cookbook_*.py`: the examples of MOSEK's Portfolio Optimization Cookbook, rewritten
  with this API, one notebook per chapter: Markowitz (2), long-short portfolios (3),
  estimation error (4), factor models (5), transaction costs (6) and regularization
  (12). They use the cookbook's data and check moFinOpt against its printed results.
  Parts that need features moFinOpt doesn't have yet are left out.

Each has a PEP 723 header, so it brings its own environment. Open one with
`uvx marimo edit --sandbox docs/notebooks/long_only_markowitz.py`, or run it as a script
with `uv run --script docs/notebooks/long_only_markowitz.py`. They need a MOSEK license.

### Cone-level examples

`mofinopt.long_only_markowitz(mean, covariance, risk_aversion=1.0)` returns fully
invested, long-only mean-variance weights. It maximises
`mean' w - (risk_aversion / 2) * w' covariance w` subject to `sum(w) = 1` and `w >= 0`,
solved as a conic program with MOSEK Fusion.

`mofinopt.cash_neutral_factor_portfolio(mean, exposures, factor_covariance,
specific_variance, max_volatility=0.10, max_leverage=5.0)` maximises expected return
`mean' w` for a cash-neutral portfolio (`sum(w) = 0`) with gross leverage
`sum(|w|) <= max_leverage`. The risk is a hard constraint: the expected standard
deviation `sqrt(w' Σ w)` stays at or below `max_volatility`. Σ comes from a factor model,
`Σ = B F B' + diag(d)`. It is never formed. With `F = L L'`, the risk constraint is a
single quadratic cone, and `formulation` picks one of two equivalent ways to write it:

- `"exposure"` (default): factor exposures are a variable, `y = B' w`, and the cone is
  over `L' y` and `sqrt(d) * w`.
- `"direct"`: the cone is over `L' B' w` and `sqrt(d) * w`.

`examples/compare_factor_formulations.py` compares the two. With dense exposures they
are equivalent. With sparse exposures (industry dummies) `"exposure"` keeps the problem
far smaller: at n=5000, k=80 it has about 51k nonzeros against 435k, and solves in
0.10 s against 0.16 s.

MOSEK needs a license. Point `MOSEKLM_LICENSE_FILE` at your `mosek.lic`, or place the
file at `~/mosek/mosek.lic`. Without one, the solver tests are skipped locally. On CI
they fail.

### Further reading

moFinOpt's formulations follow MOSEK's
[Portfolio Optimization Cookbook](https://docs.mosek.com/portfolio-cookbook/index.html),
with the conic background in the
[Modeling Cookbook](https://docs.mosek.com/modeling-cookbook/index.html).
`docs/guide.md` (the "MOSEK guide" page of the docs site) maps each cookbook chapter to
the moFinOpt feature that implements it, and lists the chapters not covered yet.

Two books come with the [docs site](https://jebel-quant.github.io/moFinOpt/):

- [*Optimising Portfolios*](https://jebel-quant.github.io/moFinOpt/introduction/introduction.pdf)
  (PDF, about 55 pages): an introduction to portfolio optimisation through moFinOpt, for
  readers who know Python and some statistics but not optimisation.
- [*Cookbook companion*](https://jebel-quant.github.io/moFinOpt/companion/companion.pdf)
  (PDF): MOSEK's Portfolio Cookbook chapter by chapter, each model in MOSEK Fusion and in
  moFinOpt side by side.

## Development

Run `make help` to see all available targets:

```
 task              section         needs                  does
 book              Book            test benchmark stress  build the companion
                                   hypothesis-test        book
 book-nav          Book                                   check that every
                                                          mkdocs nav entry
                                                          resolves in the built
                                                          book
 marimo            Book            install                start the Marimo
                                                          editor
 marimo-validate   Book            install                check that every
                                                          Marimo notebook runs
 serve             Book            book                   build the book and
                                                          serve it on port 8000
 clean             Dev                                    remove build
                                                          artifacts and stale
                                                          local branches
 doctor            Dev                                    check local
                                                          prerequisites
 setup             Dev                                    run the repository's
                                                          own environment setup
                                                          hook
 failed-workflows  GitHub Helpers                         list recent failing
                                                          workflow runs
 latest-release    GitHub Helpers                         show information
                                                          about the latest
                                                          GitHub release
 view-issues       GitHub Helpers                         list open issues
 view-prs          GitHub Helpers                         list open pull
                                                          requests
 whoami            GitHub Helpers                         check github auth
                                                          status
 workflow-status   GitHub Helpers                         show recent runs for
                                                          the release workflow
 all               Python          fmt deps test          run every gate, as CI
                                   docs-coverage          does
                                   security license
                                   typecheck rhiza-test
 coverage          Python          install                measure coverage and
                                                          write
                                                          _tests/coverage.xml
 deps              Python          install                run deptry over the
                                                          contributed folders
 dist-check        Python          setup                  build the sdist and
                                                          wheel, and check
                                                          their version and
                                                          licence metadata
 docs-coverage     Python          install                check docstring
                                                          coverage with
                                                          interrogate
 install           Python          setup                  create the venv and
                                                          sync dependencies
 license           Python          install                scan for copyleft
                                                          licences
 security          Python          install                run the bandit
                                                          security scan
 test              Python          install                run all tests
 test-lowest       Python          install                run the tests against
                                                          the oldest
                                                          dependencies the
                                                          manifest allows
 typecheck         Python          install                run ty and/or mypy
                                                          (typechecker = ty |
                                                          mypy | both)
 docs-examples     Quality         install                check the fenced
                                                          examples in the docs
                                                          tree
 fmt               Quality                                run the pre-commit
                                                          hooks over all files
 complexity        Quality                                fail on a block above
                                                          the
                                                          cyclomatic-complexity
                                                          ceiling
 test-pyproject    Quality         install                run the
                                                          pyproject.toml
                                                          structure checks,
                                                          verbosely
 rhiza-test        Quality         install                run the rhiza
                                                          repository checks
 semgrep           Quality                                run the semgrep
                                                          static analysis rules
 todos             Quality                                list every TODO,
                                                          FIXME and HACK
                                                          comment
 update            Template                               sync the rhiza
                                                          template into this
                                                          repository
 benchmark         Testing extras  install                run the performance
                                                          benchmarks
 hypothesis-test   Testing extras  install                run the
                                                          property-based tests
 stress            Testing extras  install                run the stress and
                                                          load tests
```

## License

[MIT](LICENSE)
