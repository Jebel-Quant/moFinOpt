# Conventions

## Importing

Import the modules and use their names through them:

```python
from mofinopt import constraint, estimate, multiperiod, objective, optimize, risk, uncertainty
```

So it's `risk.SampleCovariance(...)`, `objective.MeanVariance(...)` and `constraint.LongOnly()`.
Objectives and constraints are classes, but you use them like functions.

## Assets and labels

Matrices are plain arrays. Name their columns with `assets=` (and `factors=` in a factor model),
or leave that out to get `0 .. n-1`. The risk model fixes the assets and their order.

## Vectors

A value per asset, such as expected returns or current holdings, is either

- a mapping from asset to value, for example a `dict` or a pandas `Series`. It is matched by
  label, and every asset has to be there; or
- an array in the order of the risk model's assets.

## Returns, weights and limits

- Returns, risks and limits are plain fractions: `0.02` is 2%.
- Weights are fractions of the budget. A negative weight is a short position.
- Volatilities, expected returns and limits refer to whatever period your data has; nothing is annualised.

## Risk limits belong to a risk model

A limit on risk is a method of the model that measures it, such as `model.max_volatility(0.10)`.
Pass it to `optimize` together with that same model. Only
[`max_cvar`][mofinopt.risk.ScenarioRiskModel.max_cvar] and
[`max_average_cvar`][mofinopt.risk.ScenarioRiskModel.max_average_cvar] also work with another
model of the same assets.

## Results and errors

Results hold plain `{label: value}` dictionaries in the order of the assets.

- A wrong argument raises `ValueError` or `TypeError` where you make the mistake, not later.
- A problem without a solution raises [`OptimizationError`][mofinopt.errors.OptimizationError],
  which names the conflicting constraints where it can.
- A missing MOSEK licence raises [`LicenseError`][mofinopt.errors.LicenseError].
