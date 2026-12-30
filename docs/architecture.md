# Architecture

moFinOpt turns a description of a portfolio problem into a MOSEK Fusion model, solves it and
returns plain Python values. This page is the high-level design, for contributors and
reviewers.

## From inputs to weights

```text
risk model + objective + constraints      described by the user, validated when created
                 |
                 v
        optimize / frontier / ...         builds one model per call
                 |
                 v
        Problem (internal)                owns the Fusion model: weights, cash, trades, cones
                 |
                 v
        MOSEK                             solves it, in the same process
                 |
                 v
        PortfolioResult                   weights by asset, risk, shadow prices, status
```

## Components

| Module | Role |
|---|---|
| `risk` | risk models: covariance, factor, robust factor, scenarios, Gaussian mixture. Limits on risk are methods of the model |
| `objective` | what to maximise or minimise, plus penalties and trading costs |
| `constraint` | limits on positions, groups, turnover, leverage, cash and cardinality |
| `estimate` | covariances, expected returns and scenario probabilities from data |
| `uncertainty` | uncertainty sets for robust expected returns |
| `optimizer` | the entry points `optimize`, `frontier` and `risk_budgeting` |
| `multiperiod` | plans over several periods and scenario trees |
| `_problem` | the internal context around the Fusion model |
| `_build` | adds the weights, the constraints and the objective to the model |
| `_solver` | runs MOSEK, checks its solution, gives the reason when there is none. It imports no risk model, objective or constraint, so `estimate` can use it |
| `_diagnosis` | finds the constraints that conflict in an infeasible problem |
| `_results` | `PortfolioResult`, shadow prices and attribution |
| `errors` | `OptimizationError` and `LicenseError` |

## Design rules

- **Cones stay inside.** Only the `_problem` package and each risk model's `_risk_vector`
  write cones. Users reach Fusion through `constraint.Custom` and `objective.Custom` alone.
- **A risk model has two duties:** `covariance()` and `_risk_vector(problem)`. Volatility
  limits, objectives and tracking error follow from these.
- **Descriptions are immutable.** Objectives and constraints are frozen dataclasses that
  check their arguments when created, so a mistake fails where it was made.
- **Assets are matched by label.** A label that is missing or unknown raises an error.
- **Results are checked.** A reported solution that violates a constraint by more than a
  small tolerance raises `OptimizationError` instead of being returned.
- **Infeasibility is explained.** The diagnosis re-solves smaller problems and names the
  constraints that conflict.
- **Few dependencies.** At runtime only `mosek` and `numpy`.

What this means for security is on the [security design](security-design.md) page.
