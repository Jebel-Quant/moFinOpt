# API reference

This is the complete reference of moFinOpt. For worked examples, start with the
[user guide](../user-guide.md).

**Start here**

- [Conventions](conventions.md): importing, labels, vectors, limits and errors
- [Grouped by topic](topics.md): every name by what it is for, with a one-line summary

**Finding a portfolio**

- [Optimiser](optimizer.md): `optimize`, `frontier`, `risk_budgeting` and their results
- [Objectives](objective.md): what to maximise or minimise, with trading costs and penalties
- [Constraints](constraint.md): what the portfolio has to satisfy
- [Multi-period planning](multiperiod.md): several rebalancing dates, and scenario trees

**Describing risk and return**

- [Risk models](risk.md): covariance, factor and mixture models
- [Scenario risk model](scenario-risk.md): CVaR, drawdowns and other measures on return scenarios
- [Estimating risk and return](estimate.md): from return data to a risk model or expected returns
- [Uncertainty sets](uncertainty.md): expected returns that are only known roughly

**Other**

- [Errors](errors.md)
- [Cone-level functions](cone-level.md): two models written directly in MOSEK Fusion
