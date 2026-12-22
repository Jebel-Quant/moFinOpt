# Roadmap

What moFinOpt intends to do, and not do, in 2027. It is a statement of intent, not a promise
of dates. Suggestions are welcome as
[issues](https://github.com/Jebel-Quant/moFinOpt/issues).

## Planned

- **Release what is on `main`:** scenario-tree planning with recourse, log-growth and
  entropic-risk objectives, general linear constraints, CVaR limits on several scenario
  sets, and `objective.Custom`.
- **A stable API:** settle the names and signatures in `risk`, `objective`, `constraint`,
  `estimate` and `multiperiod`, and work towards version 1.0.
- **Coverage guided by the literature:** use the comparison with published models in
  [#183](https://github.com/Jebel-Quant/moFinOpt/issues/183) to choose which portfolio
  problems to support next.
- **Upkeep:** follow new MOSEK and Python releases, and keep the notebooks and both books
  in step with the code.

## Not planned

- **Other solvers.** moFinOpt is an interface to MOSEK.
- **General-purpose modelling.** Problems that aren't about portfolio weights belong in
  MOSEK Fusion. `constraint.Custom` and `objective.Custom` cover the occasional extra row
  or term.
- **Data and trading.** No market data download, backtesting engine or order execution.
- **A pandas runtime dependency.** Series are accepted as inputs, but pandas stays optional.
