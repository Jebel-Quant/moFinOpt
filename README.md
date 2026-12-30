# moFinOpt

A Pythonic interface to the MOSEK optimization solver.

[![PyPI](https://img.shields.io/pypi/v/mofinopt?logo=pypi&logoColor=white)](https://pypi.org/project/mofinopt/)

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python versions](https://img.shields.io/badge/Python-3.12%20%E2%80%A2%203.13%20%E2%80%A2%203.14%20%E2%80%A2%203.15-blue?logo=python)](https://www.python.org/)
[![CI](https://github.com/Jebel-Quant/moFinOpt/actions/workflows/rhiza_ci.yml/badge.svg?event=push)](https://github.com/Jebel-Quant/moFinOpt/actions/workflows/rhiza_ci.yml)
[![Coverage](https://jebel-quant.github.io/moFinOpt/coverage-badge.svg)](https://jebel-quant.github.io/moFinOpt/reports/html-coverage/)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg?logo=ruff)](https://github.com/astral-sh/ruff)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![CodeFactor](https://www.codefactor.io/repository/github/Jebel-Quant/moFinOpt/badge)](https://www.codefactor.io/repository/github/Jebel-Quant/moFinOpt)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/Jebel-Quant/moFinOpt/badge)](https://scorecard.dev/viewer/?uri=github.com/Jebel-Quant/moFinOpt)
[![OpenSSF Best Practices](https://www.bestpractices.dev/projects/18541/badge)](https://www.bestpractices.dev/projects/18541)
[![Rhiza](https://img.shields.io/badge/dynamic/yaml?url=https%3A%2F%2Fraw.githubusercontent.com%2Fjebel-quant%2FmoFinOpt%2Fmain%2F.rhiza%2Ftemplate.yml&query=%24.ref&label=rhiza)](https://github.com/jebel-quant/rhiza)

moFinOpt builds portfolios with [MOSEK](https://www.mosek.com) without writing a single
cone. Describe the risk, pick an objective, list the constraints, and get the weights
back as a plain `{ticker: weight}` dict.

- **The usual building blocks:** covariance and factor risk models, scenario-based
  measures (CVaR, drawdowns, semi-deviation, ...), robust expected returns, estimators
  for covariances and means, transaction costs, cardinality and round-lot constraints,
  risk parity and multi-period planning.
- **Labelled inputs:** assets are named, per-asset values are dicts (a `pd.Series`
  works too), and pandas isn't required.
- **Answers you can act on:** infeasible problems name the constraints that conflict,
  and every result prices each limit (shadow prices).
- **An escape hatch:** `constraint.Custom` hands you the MOSEK Fusion model for
  anything moFinOpt doesn't cover.

Its formulations follow MOSEK's
[Portfolio Optimization Cookbook](https://docs.mosek.com/portfolio-cookbook/index.html).

## Installation

```bash
pip install mofinopt
```

moFinOpt needs Python 3.12 or newer and a MOSEK license to solve. Point
`MOSEKLM_LICENSE_FILE` at your `mosek.lic`, or place it at `~/mosek/mosek.lic`.
[Academic and trial licenses](https://www.mosek.com/products/academic-licenses/) are
free.

## Quick start

A risk model from `risk`, an objective from `objective`, constraints from
`constraint`:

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

### Factor models

A factor model is another risk model, and risk limits come from the model itself.
This long/short book is cash-neutral, has no market exposure, and earns its return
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

## What's in the box

| Module | What it holds |
|---|---|
| `risk` | Risk models: `SampleCovariance`, `FactorRiskModel`, `RobustFactorRiskModel`, `ScenarioRiskModel` (CVaR, EVaR, drawdowns, MAD, semi-deviation, Gini, ...), `GaussianMixture`. Risk limits are methods, such as `model.max_volatility(0.1)`. |
| `estimate` | From a returns table: shrunk, exponentially weighted, de-noised and PCA-factor covariances; James-Stein, Jorion and Black-Litterman expected returns; entropy pooling. |
| `objective` | `MaximizeReturn`, `MinimizeRisk`, `MeanVariance`, `MaximizeSharpe`, `MaximizeDiversification`, tracking-error and scenario objectives, plus penalties and trading costs (`goal - objective.TradingCost(0.001)`). |
| `constraint` | Budgets, bounds, leverage, group and factor limits, turnover, cardinality, round lots, cash, self-financing, and `Custom` for MOSEK Fusion. |
| `uncertainty` | `Box` and `Ellipsoid` sets for robust expected returns. |
| `multiperiod` | Plans over several periods, with trading costs between them. |

`optimize` returns a `PortfolioResult` (weights, expected return, volatility,
shadow prices, ...). The [user guide](https://jebel-quant.github.io/moFinOpt/user-guide/) walks through every module,
and the [API reference](https://jebel-quant.github.io/moFinOpt/api/) has every signature.

## More examples

### Rebalancing

Pass the current holdings as `initial_weights=`. Moving all the way to the optimal
portfolio would trade 70% of the book. `constraint.MaxTurnover` caps the trading;
`objective.TradingCost` charges for it instead, so only the trades worth more than
1% per unit happen:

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

### Efficient frontier

`frontier` solves the same problem for a list of risk aversions (or volatility
limits). It builds the model once and re-solves it for each value:

```pycon
>>> from mofinopt import frontier
>>> points = frontier(risk_model, objective.MeanVariance(expected_returns), long_only, risk_aversions=[1, 4, 16])
>>> [(round(p.volatility, 2), round(p.expected_return, 2)) for p in points]
[(0.17, 0.08), (0.13, 0.06), (0.12, 0.05)]

```

### Risk parity

`risk_budgeting` finds the portfolio in which each asset's share of the risk matches
its budget, equal by default:

```pycon
>>> from mofinopt import risk_budgeting
>>> parity = risk_budgeting(risk_model)
>>> {asset: round(weight, 2) for asset, weight in parity.weights.items()}
{'AAA': 0.26, 'BBB': 0.17, 'CCC': 0.2, 'DDD': 0.37}
>>> {a: round(c / parity.volatility, 2) for a, c in risk_model.risk_contributions(parity.weights).items()}
{'AAA': 0.25, 'BBB': 0.25, 'CCC': 0.25, 'DDD': 0.25}

```

The [user guide](https://jebel-quant.github.io/moFinOpt/user-guide/#more-examples) has long-short risk budgeting,
multi-period planning and custom MOSEK Fusion constraints.

## Learn more

- [Documentation](https://jebel-quant.github.io/moFinOpt/): the user guide, API reference and logging.
- [Examples](https://jebel-quant.github.io/moFinOpt/examples/): marimo notebooks, including MOSEK's Portfolio Cookbook
  reworked chapter by chapter and checked against its printed results.
- [MOSEK guide](https://jebel-quant.github.io/moFinOpt/guide/): which cookbook chapter maps to which feature.
- [Comparison](https://jebel-quant.github.io/moFinOpt/comparison/): moFinOpt next to MOSEK Fusion and skfolio.
- [*Optimising Portfolios*](https://jebel-quant.github.io/moFinOpt/introduction/introduction.pdf) (PDF, about 55
  pages): an introduction to portfolio optimisation through moFinOpt, for readers who
  know Python and some statistics but not optimisation.
- [*Cookbook companion*](https://jebel-quant.github.io/moFinOpt/companion/companion.pdf) (PDF): MOSEK's Portfolio
  Cookbook chapter by chapter, each model in MOSEK Fusion and in moFinOpt side by side.

## Development

```bash
git clone https://github.com/Jebel-Quant/moFinOpt.git
cd moFinOpt
make install   # create .venv and install the dependencies
make test      # run the tests (the solver tests need a MOSEK license)
make all       # every gate CI runs
```

`make help` lists every target.

Report bugs and suggest features in the [issue tracker](https://github.com/Jebel-Quant/moFinOpt/issues).
[CONTRIBUTING.md](https://github.com/Jebel-Quant/moFinOpt/blob/main/CONTRIBUTING.md) explains how to
contribute a change.
See also the [roadmap](https://github.com/Jebel-Quant/moFinOpt/blob/main/ROADMAP.md), the
[governance](https://github.com/Jebel-Quant/moFinOpt/blob/main/GOVERNANCE.md), the
[architecture](https://jebel-quant.github.io/moFinOpt/architecture/), the
[accessibility statement](https://github.com/Jebel-Quant/moFinOpt/blob/main/ACCESSIBILITY.md) and the
[security policy](https://github.com/Jebel-Quant/moFinOpt/blob/main/SECURITY.md).

## License

[MIT](LICENSE)
