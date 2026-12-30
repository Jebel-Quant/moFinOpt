# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com),
and entries are generated from [Conventional Commits](https://www.conventionalcommits.org).

## [0.7.0] - 2026-12-30

### New Features
- Support Python 3.15 (#243)
- Add view confidences and the posterior covariance to black_litterman (#247)

### Bug Fixes
- Refuse NaN and infinite factor model inputs by name (#225) (#229)
- Give FixedTradingCost the bounds a budget implies (#266) (#279)

### Documentation
- State the expected use and what time_limit covers (#224)
- Runnable examples for the penalties (#226) (#230)
- Runnable examples for SampleCovariance and FactorRiskModel (#227) (#231)
- Publish the security review of 22 December 2026 (#236)
- Add an accessibility statement and issue templates (#281)
- Add runnable examples to the main entry points (#285) (#288)
- Darken the faint API labels and chart colours (#286) (#289)
- Repeat TOBAM's diversification experiments as examples (#245)
- Give the notebooks one palette with enough contrast (#286) (#292)
- Add runnable examples to the scenario objectives and limits (#293) (#297)
- Add runnable examples to the remaining public names (#299, #300, #301, #302) (#303)
- Add runnable examples to the risk methods, results and errors (#304, #305) (#306)
- Show the docstring examples as code on the API page (#311)
- Split the API reference by topic and module (#312)

### Dependencies
- *(deps)* Update mosek, drop skfolio, and keep cvxcla in its notebook (#237)
- *(deps-dev)* Drop scipy, marimo and plotly from the dev group (#238)

### Maintenance
- Add licence headers to the remaining source files (#221)
- Update rhiza to v1.16.0 (#240)
- Remove the conda recipe files (#241)
- Update rhiza to v1.17.0 (#242)
- Drop Python 3.11 support (#244)
- Update rhiza to v1.18.0 (#246)
- Use pytest-rhiza 0.9.0 for the repository checks (#248)
- Allow the integrality noise in two fixed-cost tests (#284) (#287)
- Give the solving code its own modules (#282) (#290)
- Split the complex modules and functions (#283) (#291)
- Declare __all__ in the modules that lacked it (#294) (#296)
- Split _tree.py into tree, goals and solving (#295) (#298)
- Split ScenarioRiskModel by kind of risk measure (#307) (#308)
- Limit complexity, size and missing examples, require 100% coverage (#309)
- Check architecture, public API, docs and tests as unit tests (#310)
- Sort the tests into folders (#313)
- Simplify the API reference extension (#314) (#315)

## [0.6.0] - 2026-12-22

### New Features
- Objective.Custom, a user's own Fusion objective (#179) (#184)
- CVaR limits on other scenario sets and their weighted average (#181) (#186)
- Expose entropy pooling's view multipliers (#187)
- General linear constraints and per-asset MinPosition sizes (#185)
- Log-growth (Kelly, also Wasserstein-robust) and entropic-risk objectives (#178) (#188)
- Scenario-tree planning with recourse (#189) (#191)

### Bug Fixes
- Derive missing position bounds from the budget for integer constraints (#190)
- *(estimate)* Replace np.linalg.inv with solves in cm_iewma (#198)
- Patch docutils advisories and add a security policy (#200)
- Refuse NaN and infinite expected returns and holdings by name (#208) (#213)
- Keep other threads' problems out of to_fusion (#217)

### Documentation
- A paper on the design of moFinOpt's API (#195)
- Add contributing guidelines (#202)
- Add the OpenSSF Best Practices badge to the README (#203)
- Add governance, roadmap, architecture and security design (#204)
- Explain how to rebuild a release bit for bit (#207)
- Show variance and probability views in the user guide (#210) (#215)
- Runnable examples for five constraints (#209) (#214)
- List the example scripts on the examples page (#211) (#216)

### Dependencies
- *(deps)* Require MOSEK 11.2.11 (#194)

### Maintenance
- Chore(deps-dev)(deps-dev): Bump marimo from 0.26.0 to 0.26.1 in the python-dependencies group (#192)
- Drop the MOSEK 11.2.9 presolve workaround (#193) (#196)
- Update rhiza to v1.15.3 (#197)
- Chore(deps-dev)(deps-dev): Bump skfolio from 1.15.13 to 1.17.1 in the python-dependencies group (#199)
- Update rhiza to v1.15.4 (#201)
- Add licence headers and document code review (#205)

## [0.5.0] - 2026-12-14

### New Features
- Export a problem as a MOSEK Fusion script (to_fusion) (#175) (#176)

### Documentation
- Restructure the README, add a user guide, publish the books on the docs site (#169)

### Maintenance
- Split objective.py into an objective package (#170) (#172)
- Split _problem.py into ProblemCore and mixins (#171) (#173)
- Update rhiza to v1.15.2 (#174)

## [0.4.1] - 2026-12-11

### Maintenance
- Drop the Private :: Do Not Upload classifier so releases publish to PyPI (#167)

## [0.4.0] - 2026-12-11

### New Features
- Turnover, penalty terms, top-holdings cap, margin leverage, concentration limit (#52)
- Transaction costs (TradingCost, MarketImpact) (#53)
- Frontier() sweeps and a cash position (constraint.Cash) (#54)
- SelfFinancing pays transaction costs out of the portfolio (#56)
- Short-sale limits (MaxShort, Collateral) (#58)
- Separate limits on factor and specific risk (#57)
- MeanVolatility objective and MinReturn constraint (#59)
- Least-squares index tracking over return scenarios (cookbook ch. 12) (#69)
- Constraint.Custom, a MOSEK Fusion escape hatch (#71)
- Cardinality and buy-in constraints (MaxPositions, MinPosition) (#72)
- Estimate module for covariance estimation (cookbook 4.2.1, 5.2.2) (#73)
- Scenario risk model with CVaR objectives and limits (cookbook 8.2.2) (#75)
- Risk budgeting and risk parity (cookbook 9.3.2) (#74)
- Estimate.nearest_psd repairs non-PSD covariance and correlation matrices (#86)
- Downside semi-deviation on scenario risk models (cookbook 8.1.2) (#87)
- MAD, alpha-shortfall and Huber risk on scenario models (cookbook 8.1.1) (#89)
- Entropic value at risk on scenario risk models (cookbook 8.2.3) (#88)
- Gaussian-mixture returns with expected utility and EVaR (cookbook 8.3) (#90)
- Cardinality and minimum ticket size on trades (MaxTrades, MinTrade) (#91)
- Estimate.ewma and estimate.iewma (RiskMetrics, iterated EWMA) (#93)
- Solver settings and unproven integer solutions for optimize/frontier (#78) (#95)
- Fixed transaction costs on trades (FixedTradingCost, cookbook 6.2) (#99)
- Nonlinear shrinkage and random-matrix de-noising (estimate, cookbook 4.2.2) (#92)
- Tracking error, active risk and beta bounds (cookbook ch. 7) (#96)
- Long-short risk budgeting per orthant and mixed-integer orthant choice (cookbook 9.3.2, 9.3.3) (#94)
- Robust expected returns with box and ellipsoidal uncertainty (cookbook 10.2-10.3) (#98)
- Multi-period planning with trading costs between periods (cookbook ch. 11) (#97)
- Linear tracking-error measures from scenarios (cookbook 7.4.3) (#104)
- CM-IEWMA, a likelihood-fitted mix of iterated EWMA covariances (#101) (#105)
- Robust factor model with uncertain loadings, specific and factor variances (cookbook 10.3, 10.3.4) (#106)
- Well-conditioned covariance estimates without a solver (#114) (#120)
- Expected-return estimators: James-Stein, Jorion and Black-Litterman (cookbook 4.1) (#115) (#125)
- Maximum-drawdown limit on scenario paths (Modeling Cookbook 2.2.7) (#110) (#121)
- Tiered (convex piecewise-linear) trading costs (#111) (#119)
- Round lots for trades or holdings (#112) (#122)
- Exact or minimum gross exposure with short positions (#113) (#127)
- Maximise the Sharpe ratio (#107) (#123)
- Shadow prices, constraint attribution and infeasibility diagnosis (#108, #109) (#126)
- Drawdown family (average drawdown, CDaR, ulcer index, EDaR) on scenario paths (#148) (#152)
- EW mean, detoned and Gerber covariance estimators (#151) (#153)
- Worst realisation, first lower partial moment, Gini mean difference, maximum diversification (#149) (#155)
- Entropy pooling, Wasserstein-robust CVaR and estimated uncertainty sets (#150) (#156)
- Structured logging (run ids, solve records, warnings, MOSEK's log) (#164)

### Bug Fixes
- Put the robust factor model's worst-case loadings exactly on the boundary (#124)
- Never return a solution that violates its constraints (MOSEK conic presolve, #129) (#130)
- Use Expr.repeat, since Var.repeat(x, 1) prints 'drepeat ...' from Fusion (#140)
- Centre the scenarios as a constant in semi_deviation below the mean (#138) (#141)
- Refuse self-financed results whose overpaid costs break the cash cap (#137) (#142)
- Break the risk → constraint → objective → risk import cycle (#144) (#145)
- Group companion snippet imports as CodeFactor does (#159, #160) (#161)

### Documentation
- Percent-encode Python versions badge URL so it renders (#26)
- Add model-agnostic minimum-variance example (#29)
- Add MOSEK optimization guide page mapping the cookbooks to pyMosek (#31)
- Efficient-frontier and rebalancing-costs notebooks (#60)
- Exact frontier with cvxcla in the efficient-frontier notebook (#61)
- Rework the MOSEK Portfolio Cookbook with the new API (#65)
- Rework the README usage examples (#67)
- Add the pyMosek presentation sources (#68)
- Record robust estimation (cookbook 4.2.3) as covered by the one-step route (#116) (#118)
- LaTeX companion to the Portfolio Cookbook, every model in Fusion (red) and pyMosek (blue) (#117)
- Cookbook chapter 9 notebook (risk budgeting) (#131)
- Notebooks for Portfolio Cookbook chapters 7 and 8 (#134)
- Cookbook notebooks for chapter 10 (robust) and chapter 6 (fixed costs, cardinality, buy-in) (#132)
- Drop the stale 'left out' list from the examples page (#139)
- List _constraint.py in the CLAUDE.md architecture map (#146)
- Chapter 11 (multi-period) cookbook notebook (#154)
- Compare moFinOpt with MOSEK Fusion and skfolio (#162)
- Using MOSEK with an LLM (#163)
- A 50-page introduction to moFinOpt and portfolio optimisation (LaTeX) (#165)

### Maintenance
- Update rhiza to v1.14.3 (#27)
- Update rhiza to v1.15.0 (#28)
- Update rhiza to v1.15.1 (#63)
- Chore(deps-dev)(deps-dev): Bump pandas (#64)
- Count fixed-cost trades above MOSEK's integrality noise (#100)
- Allow 2e-6 in the tight-tolerance attribution check (Linux, numpy 2.0) (#136)
- Split risk and estimate into packages and bring every block below CC 11 (#143) (#147)
- [**breaking**] Rename the package from pymosek to mofinopt (moFinOpt) (#157)
- Wrap the mofinopt import in the cash-neutral example for CodeFactor (#158)

## [0.3.0] - 2026-11-28

### New Features
- [**breaking**] Drop pandas from the public interface (#24)

### Maintenance
- Mark package Private :: Do Not Upload to skip PyPI publishing (#23)

## [0.2.0] - 2026-11-28

### New Features
- Long-only Markowitz portfolio with MOSEK Fusion (#4)
- Cash-neutral factor-model portfolio (vol ≤ 10%, leverage ≤ 5), two formulations compared (#5)
- Finance-facing API — risk models, objectives and constraint lists (#6)
- Marimo notebooks for both high-level API examples (#7)
- Raise LicenseError when MOSEK cannot check out a license (#12) (#20)

### Documentation
- Add examples and API reference pages to the site nav (#9) (#18)
- Add doctest examples to the cone-level functions (#14) (#19)

### Maintenance
- Point repo at jebel-quant/rhiza@v1.14.2
- Add project skeleton + license metadata
- Update rhiza to v1.14.2 (#2)
- Chore(deps-dev)(deps-dev): Update uv-build requirement (#3)
- Share bound and factor-input checks in a private module (#8) (#16)
- Cover the build_model cleanup path (#13) (#17)
- Simplify FullyInvested, CashNeutral and PositionBounds (#15, partial) (#21)

### Other Changes
- Initial commit
- Merge pull request #1 from Jebel-Quant/rhiza_init_20261128

<!-- generated by git-cliff -->
