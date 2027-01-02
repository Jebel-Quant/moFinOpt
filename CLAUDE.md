# CLAUDE.md

Guidance for Claude Code sessions in this repository.

moFinOpt is a Pythonic interface to the MOSEK optimization solver. Python ≥ 3.12, managed with `uv`, built with `uv_build`.

## Commands

The Makefile is a thin shim over `rhiza-task`. Run `make help` for the full list. The main gates:

- `make install`: create `.venv` and sync dependencies
- `make fmt`: run the pre-commit hooks (ruff format + lint, etc.) over all files
- `make typecheck`: run ty and/or mypy
- `make docs-coverage`: check docstring coverage with interrogate
- `make deps`: run deptry for missing, unused or transitive dependencies
- `make security`: run the bandit scan
- `make license`: scan dependencies for copyleft licences
- `make test`: run the test suite
- `make rhiza-test`: run the rhiza repository checks (pyproject shape, imports, code size, public API etc.)
- `make all`: run every gate, as CI does
- `make update`: sync the rhiza template into this repository

Run bare `make <target>`. Never call `.venv/bin/…` directly.

## Architecture

```
src/mofinopt/      # the package (src layout)
  risk/           # a package (#143): _base (RiskModel, MaxVolatility), _sample, _factor, _robust, _scenario
                  #   (+ _scenario_limits: the max_* constraints, _scenario_checks: argument checks, #283), _mixture; __init__ re-exports the six models, so users still write risk.X.
                  #   ScenarioRiskModel (#307) = TailMeasures (_scenario_tail: CVaR, EVaR, worst loss, entropic risk, growth)
                  #   + DeviationMeasures (_scenario_deviation: semi-deviation, LPM, Gini, MAD, alpha-shortfall, Huber, tracking)
                  #   + DrawdownMeasures (_scenario_drawdown), all on ScenarioCore (_scenario_core: data, covariance); a new
                  #   measure goes into one of these, average_cvar / max_average_cvar (several models) stay in _scenario.
                  #   docs/api/risk.md and scenario-risk.md set inherited_members, else the API pages would lose these methods;
                  #   docs/extensions/doctest_fences.py (griffe, set in mkdocs.yml) puts docstring examples into code blocks there
                  #   high-level API: RiskModel ABC (covariance, volatility, risk_contributions),
                  #   SampleCovariance, FactorRiskModel; risk limits are methods
                  #   (model.max_volatility(x), factor_model.exposure_bounds({...}), max_factor_volatility,
                  #   max_specific_volatility) returning Constraints; caps use Problem.cap_norm on the risk-vector parts;
                  #   tracking_error(w, bm) / max_tracking_error(bm, limit) (ch. 7) use the _active_risk_vector hook
                  #   (default: dense factor of covariance(); built-in models override it, factor models via B'(w - bm));
                  #   ScenarioRiskModel adds the linear ones (7.4.3): absolute_tracking_error / downside_tracking_error
                  #   (+ max_*), LPs via Problem.absolute_/downside_tracking_error, cached per benchmark, not demeaned;
                  #   RobustFactorRiskModel (ch. 10.3, 10.3.4: loadings beta0 + ||B_i||_G <= rho_i, specific variances
                  #   at their upper ends, factor covariance Q0 + zeta N): _risk_vector is (phi, sqrt(d) w), phi an
                  #   unnamed variable bounding the worst-case factor volatility via Problem.worst_case_factor_norm
                  #   (eq. 10.13 rescaled by phi); covariance() is the nominal one; variance(w) solves the S-lemma dual
                  #   by bisection; worst_case_exposures(w) attains it; risk_budgeting refuses it
                  #   ScenarioRiskModel (T x n scenarios + probabilities; covariance = weighted scenario covariance)
                  #   adds cvar(w, confidence) and max_cvar(limit, confidence) via Problem.cvar (Rockafellar-Uryasev
                  #   LP, one set of variables per confidence level; ch. 8.2.2), semi_deviation(w, target=None) and
                  #   max_semi_deviation(limit, target=None) via Problem.semi_deviation (shortfalls below target or
                  #   the portfolio mean in one quadratic cone, one set per target; ch. 8.1.2); likewise mad /
                  #   alpha_shortfall / huber with max_* limits via Problem.mad / alpha_shortfall / huber (ch. 8.1.1,
                  #   cached per parameter); evar(w, confidence) (numpy golden-section search over log z) and
                  #   max_evar via Problem.evar (one exp cone per scenario; ch. 8.2.3); drawdown(w) / max_drawdown(limit)
                  #   read the rows as a time-ordered path (summed returns from 0, probabilities ignored) via
                  #   Problem.drawdown (running maxima, Modeling Cookbook 2.2.7 eq. 2.13; LP, cached); the same
                  #   per-period gaps u - x (Problem.drawdowns, cached) give average_drawdown, cdar (Problem._tail_mean,
                  #   shared with cvar), ulcer_index (one cone) and edar (Problem._entropic, shared with evar), each
                  #   with max_* and objective.Minimize* (#148); every measure increases in the gaps, so one u serves all
                  #   (#149) worst_realization (max_s -r_s'w, LP; limit finite, either sign), lower_partial_moment
                  #   (expected shortfall below target/mean; Problem.lower_partial_moment = p'u on Problem._shortfalls,
                  #   the u that semi_deviation's cone also uses, cached per target) and gini (sum p_s p_k |x_s - x_k|,
                  #   numpy for any p; optimised only with equal p, else ValueError: Problem.gini = OWA weights on a
                  #   relaxed Batcher merge-exchange sorting network, sorting_network, O(T log^2 T) rows; no exact
                  #   LP is O(T), the permutahedron's extension complexity is Theta(T log T); slow beyond T ~ 2000)
                  #   robust_cvar(w, confidence, radius=, norm="l1"|"linf"|"l2") / max_robust_cvar / MinimizeRobustCVaR
                  #   (#150): worst CVaR over a Wasserstein ball, unbounded support, = cvar + radius ||w||_* / (1 - c)
                  #   (Esfahani & Kuhn 2018) via Problem.robust_cvar = Problem.cvar + Problem.dual_norm (cached per norm)
                  #   entropic_risk(w, risk_aversion) ((1/d) log sum p exp(-d r'w), d fixed; numpy log-sum-exp) and
                  #   max_entropic_risk via Problem.entropic_risk = Problem._log_moment with scale 1/d (the exp cones
                  #   _entropic, i.e. EVaR/EDaR, shares with a free scale z; cached per d); growth(w) (sum p log(1 + r'w),
                  #   -inf on ruin, no limit) via Problem.growth ((1 + r_s'w, 1, g_s) in Kexp per scenario, cached);
                  #   both drop zero-probability scenarios and earn the cash rate through scenario_returns (#178).
                  #   Wasserstein-Kelly (Li 2023): _robust_growth -> Problem.robust_growth on log1p(R), see objective
                  #   max_cvar is the one limit not bound to the optimised model (#181): on another model with the
                  #   same assets (any order) _scenarios_for reorders its columns and tags Problem.cvar's cache key
                  #   with @id(model), so each scenario set gets its own t, u; staticmethods average_cvar /
                  #   max_average_cvar(models, limit, confidence, coefficients=None) cap sum_k c_k CVaR_k in one row
                  #   (Basel III stressed charge, Wen et al. 2013); the other limits still refuse a foreign model
                  #   GaussianMixture (K regimes p_k, mu_k, S_k; covariance = mixture covariance) adds
                  #   certainty_equivalent, evar (golden-section in log t) and max_evar via Problem.mixture_cgf /
                  #   mixture_evar (exp + rotated cones per component; ch. 8.3; 8.34 needs the perspective (q, t, G'w))
  estimate/       # a package (#143): _covariance (sample, ledoit_wolf, oas, pca), _ewma (ewma, iewma, cm_iewma),
                  #   _spectral (nearest_psd, nonlinear_shrinkage, denoise, condition_regularized), _mean
                  #   (expected returns), _views (entropy_pooling); __init__ re-exports the public names, so users still write estimate.X.
                  #   T x n returns -> risk model, numpy only: sample, ledoit_wolf (identity / constant_correlation /
                  #   single_factor targets, 1/T as in the papers) and oas return ShrunkCovariance (a SampleCovariance
                  #   with .shrinkage, .target); pca_factor_model(returns, k) -> FactorRiskModel (ch. 4.2.1, 5.2.2)
                  #   nearest_psd(matrix, correlation=False, min_eigenvalue=0) -> array: eigenvalue clipping (at the
                  #   floor), or Higham's alternating projections (Dykstra) for the nearest correlation matrix, the PSD
                  #   step clipping at the floor (< 1 there); condition_regularized(returns, max_condition) ->
                  #   ConditionedCovariance (.max_condition, .eigenvalue_bounds): ML covariance with cond <= kappa
                  #   (Won et al. 2013), sample eigenvalues clipped to [u, kappa u], u exact per piece; numpy only,
                  #   tests compare with Fusion SDPs (Modeling Cookbook 6.2.2/6.2.3/6.3.1); graphical lasso left out (#114)
                  #   ewma(returns, halflife) and iewma(returns, vol_hl, cor_hl, clip=4.2) -> SampleCovariance:
                  #   weights beta^(T-1-t) normalised to sum 1, not demeaned (RiskMetrics; Johansson et al. 2023);
                  #   iewma standardises by the previous period's EWMA vols. cm_iewma(returns, halflife_pairs, window=10) ->
                  #   CombinedCovariance (.weights): L = sum p_k L_k of the candidates' precision Cholesky factors,
                  #   p on the simplex maximises the log-likelihood of the last `window` returns (log-barrier Newton,
                  #   numpy only, gap 1e-10)
                  #   nonlinear_shrinkage (analytical Ledoit-Wolf 2020, transcribed from the authors' Matlab; T >= 13)
                  #   and denoise (Marchenko-Pastur clipping of correlation eigenvalues, sample variances kept); detone
                  #   (largest correlation eigenvalues zeroed, rescaled; singular) and gerber (Gerber et al. 2022 PSD statistic,
                  #   thresholds on the population std as in skfolio, sample variances kept): tests compare both with skfolio's
                  #   results, stored in tests/estimate/skfolio_reference.py; ewma_mean (ewma weights) -> MeanEstimate
                  #   expected returns (ch. 4.1), in _mean: james_stein (target mean of means by default,
                  #   N_eff - 1 as in 4.5, alpha clipped to [0, 1]: positive part, 0 when N_eff too low), jorion
                  #   (Sigma (T-1)/(T-n-2) S unless given), black_litterman (eq. 4.1, Q in full, views as matrix or
                  #   {asset: coef} rows, V may be 0, or view_confidence= c in [0, 1] (Idzorek: V_kk = (1 - c) / c b'Qb,
                  #   0 drops the view); .posterior_covariance = Q - M B Q, of mu, not of the returns) and implied_returns (delta Sigma x_mkt) -> MeanEstimate, a read-only
                  #   {asset: mu} Mapping (.vector, .target, .shrinkage, .effective_dimension) usable as expected_returns
                  #   entropy_pooling(scenarios, prior=None, *, views) (#150, Meucci 2008; the one estimator that solves):
                  #   min sum q log(q/p) via _problem.relative_entropy (exp cones, own Fusion model), views are View
                  #   objects (mean_view / variance_view / probability_view) or (coefficients, relation, value) rows,
                  #   Newton polish on the binding views' dual; infeasible -> ValueError naming a deletion-filter
                  #   minimal conflict -> PosteriorScenarios (ScenarioRiskModel + .prior_probabilities, .relative_entropy,
                  #   .view_multipliers (#182): lambda per view, q_s ∝ p_s exp(a_s' lambda) on p_s > 0, 0 for slack
                  #   views; Newton's lambda, else the least-squares fit of log(q/p) when the polish fails; None if
                  #   the solver's q has a zero; empty without views)
  objective/      # a package (#170): _base (Objective, Penalty, Ratio, Penalized), _penalty (penalties and costs),
                  #   _return_risk (return / risk / tracking objectives, MaximizeExpectedUtility), _ratio (MaximizeSharpe,
                  #   MaximizeDiversification), _scenario (the ScenarioRiskModel objectives); __init__ re-exports the
                  #   public names, so users still write objective.X; optimizer / multiperiod import Ratio and
                  #   asset_volatilities from the submodules.
                  #   MaximizeReturn, MinimizeRisk, MeanVariance, MeanVolatility (mu'w - delta * vol),
                  #   MaximizeSharpe(mu, risk_free) (tangency; Modeling Cookbook 3.3.4): _build._homogenise calls
                  #   Problem.homogenise (weights become y = z w, scale z); constraints write constants through
                  #   Problem.constrain / cap_norm, which multiply them by z, and opt in with their own
                  #   Constraint._homogeneous = True (not inherited; others are refused by name); needs a positive
                  #   Budget; result weights y / z and sharpe_ratio; refused by frontier, penalties, multiperiod, Cash;
                  #   MaximizeDiversification() (w'sigma / vol, sigma = sqrt(diag covariance())) shares it through the
                  #   Ratio base (_numerator, _infeasible_reason, _cash_reason); result diversification_ratio;
                  #   MinimizeTrackingError (||R w - r_bm||^2 over T x n scenarios, rotated cone; ch. 12);
                  #   MinimizeActiveRisk(benchmark_weights) (ex-ante sigma(w - w_bm) under the risk model; ch. 7.4.2);
                  #   MinimizeAbsoluteTrackingError, MinimizeDownsideTrackingError (7.4.3; need a ScenarioRiskModel);
                  #   MinimizeCVaR, MeanCVaR (mu'w - delta * CVaR), MinimizeSemiDeviation, MeanSemiDeviation,
                  #   MinimizeMAD, MeanMAD, MinimizeAlphaShortfall,
                  #   MeanAlphaShortfall, MinimizeHuber, MinimizeMaxDrawdown, MinimizeAverageDrawdown,
                  #   MinimizeCDaR, MinimizeUlcerIndex, MinimizeEDaR, MinimizeWorstRealization,
                  #   MinimizeLowerPartialMoment, MeanLowerPartialMoment, MinimizeGini, MaximizeGrowth (Kelly; radius=/norm= the
                  #   Wasserstein-Kelly dual of Li 2023 via Problem.robust_growth: v_s in the simplex, (w, v, e) exp cones,
                  #   needs Budget(1) and no Cash; tests check it against a primal worst case),
                  #   MinimizeEntropicRisk(risk_aversion) need a ScenarioRiskModel (TypeError otherwise);
                  #   MaximizeExpectedUtility (certainty equivalent -K(-d)/d) needs a GaussianMixture;
                  #   MinimizeEVaR takes either (dispatches to the model's _evar);
                  #   penalties L1Penalty, L2Penalty, TradingCost (flat rates, or convex tiers [(breakpoint, rate), ...]
                  #   as the max of affine pieces via Problem.max_affine; Modeling Cookbook 2.2.1), FixedTradingCost (Problem.trade_indicator binaries,
                  #   like MaxTrades), MarketImpact (power cone) combine as
                  #   `objective - penalty` (maximised) / `objective + penalty` (minimised) into Penalized
                  #   Custom(function, sense=, expected_returns=) (#179, _custom): function(FusionContext) returns a
                  #   scalar Fusion expression; FusionContext lives in _constraint (objective can't import constraint)
  constraint/     # a package (#283): _budget (budgets, Cash, SelfFinancing), _position (single positions), _leverage
                  #   (leverage, shorts, gross exposure, turnover), _linear (MinReturn, BetaBounds, GroupLimits,
                  #   LinearConstraints), _integer (cardinality, trades, round lots), _custom (Custom); __init__
                  #   re-exports the public names, so users still write constraint.X.
                  #   LongOnly, FullyInvested, Budget, CashNeutral, MaxLeverage (opt. margins), PositionBounds,
                  #   GroupLimits, MaxTopHoldings, MaxConcentration, MaxTurnover, MinReturn (mu'w >= target, opt. uncertainty=),
                  #   BetaBounds (beta'w; ch. 7.3), LinearConstraints(A, lower, upper, names, assets) (#180: k x n rows
                  #   lower <= A w <= upper through Problem.constrain with labels=names (default 0..k-1) and gradient A;
                  #   equal sides one == row, infinite sides dropped; columns matched by assets=, a DataFrame lends
                  #   columns/index; homogeneous; repr leaves out A and assets; diagnosis names the whole object),
                  #   MaxShort (total short), MaxPositions / MinPosition (size scalar, or per asset >= 0 via align;
                  #   mixed-integer cardinality and buy-in:
                  #   binaries from Problem.position_indicator, big-M = bounds declared by LongOnly/PositionBounds
                  #   or implied by an exact Budget (Problem.complete_bounds fills infinite ones before stage 2, else at the end of apply),
                  #   so they run last via Constraint._stage), MaxTrades / MinTrade (the same on trades: binaries
                  #   from Problem.trade_indicator on the trade_parts split, big-M = bounds minus initial_weights;
                  #   shared with fixed costs, #76), RoundLots (integer lot counts k: trade or holding = k * lot *
                  #   price / value via Problem.round_lots, stage 2; Problem.hint adds "add Cash" to the
                  #   infeasible error when an exact Budget has no Cash; Modeling Cookbook 9.1.10),
                  #   GrossExposure(value | minimum=, maximum=) (sum|w| exact or at
                  #   least, Modeling Cookbook 9.1.7: position_indicator binaries, linear when the bounds fix every sign;
                  #   written as 2 sum(short) + sum(w), since the sum(long + short) form broke on MOSEK 11.2.9, #113;
                  #   kept as the robust form),
                  #   Collateral (shorts <= ratio * longs, ratio in [0, 1]); Cash (risk-free position, applied
                  #   first: budgets count it via Problem.total_weight, objectives earn it via Problem.expected_return)
                  #   SelfFinancing (weights + cash + costs = total; needs Cash; result charges the exact cost and
                  #   returns any solver overpayment to cash, raising OptimizationError when that breaks Cash(upper=)
                  #   (_results._check_overpayment, #137); applied last (stage 2), since FixedTradingCost needs the bounds)
                  #   Custom(function): the public Fusion escape hatch; function(FusionContext) runs once per
                  #   build with model, weights, assets, cash, initial_weights and align
  uncertainty.py  # expected-return uncertainty sets (ch. 10.2-10.3.2): Box(radius) -> radius'|w| via Problem.gross,
                  #   Ellipsoid(Q, radius, assets=None) -> radius * ||G'w|| via Problem.norm. Passed as uncertainty=
                  #   to MaximizeReturn / MeanVariance / MeanVolatility / MinReturn, which subtract the shortfall
                  #   (_worst_case.worst_case_return); results still report the nominal mu'w. Robust factor model: risk.RobustFactorRiskModel
                  #   Box.estimate / Ellipsoid.estimate(returns, confidence, bootstrap=None, seed=None) (#150, ch. 10.4):
                  #   z s_i / sqrt(T) per asset and S / T with radius sqrt(chi2_n(c)); _stats.chi2_quantile, no scipy
  _solver.py      # runs and checks one solve (run, solve, solved_weights, SolverOptions, Solution); below estimate
                  #   (entropy_pooling uses run), so it imports no risk model, objective or constraint module (#282)
  _build.py       # check_arguments, build, _homogenise: the Fusion model of one optimisation
  _diagnosis.py   # diagnosis, irreducible, certificate_owners, rebuilt: names the conflicting constraints
  _results.py     # PortfolioResult and Attribution (public as optimizer.X), make_result, shadow prices, attribution
                  #   all four log to mofinopt.optimizer (_logging.optimizer_logger), a documented name; nothing
                  #   imports a private name from optimizer.py
  optimizer.py    # optimize(risk_model, objective, constraints, *, initial_weights=None) -> PortfolioResult;
                  #   OptimizationError on failure. frontier(..., risk_aversions= | max_volatilities=) builds once
                  #   and re-solves with the value as a Fusion parameter (Problem.parameters).
                  #   Every solve goes through solve: a reported solution violating a row/bound/cone by > 1e-4
                  #   (_primal_violation, MOSEK's getpviol*, integer solutions included) raises OptimizationError
                  #   (a safety net since MOSEK 11.2.11 fixed the presolve bug of #129, #193); Budget refuses a second total.
                  #   Both take time_limit= (s, optimizerMaxTime), mip_gap= (mioTolRelGap) and accept_feasible=;
                  #   results carry status ("optimal" | "feasible") and mip_gap (None without integer variables),
                  #   shadow_prices ({repr: gain per unit relaxation}, from the duals of Problem.limits; None with
                  #   integers or ratio objectives, whose rows are rescaled) and attribution (MeanVariance only, Modeling Cookbook 8.5.2: w_hat + one move per
                  #   constraint + residual, needs a Limit.gradient on every limit; None otherwise).
                  #   Infeasible (continuous) solves: diagnosis reads the certificate's limit rows
                  #   (certificate_owners), then irreducible drops each candidate and re-solves a fresh model
                  #   (rebuilt; multiperiod._build_plan) -> OptimizationError(msg, conflicting=...); Custom rows are
                  #   invisible to the certificate, so candidates that aren't infeasible alone fall back to all.
                  #   risk_budgeting(risk_model, budgets=None, *, signs=None): risk parity / budgeting (ch. 9.3.2,
                  #   Problem.log_weights exp cones); its own function, since constraints break the budgets;
                  #   signs=+1/-1 per asset solves in that orthant (Problem.log_abs_weights, gross exposure 1),
                  #   signs="auto" lets binaries pick it (9.3.3, position_indicator, big-M sqrt(1/(kappa lambda_min)),
                  #   first asset long); _newton.polish_weights adds Newton steps (on s*w) so contributions match to machine precision
  _export.py      # three modules (#283): _export (to_fusion, comments), _export_trace (Tracer records the calls),
                  #   _export_script (Renderer writes them)
                  #   to_fusion(risk_model, objective, constraints, *, initial_weights, time_limit, mip_gap, data=,
                  #   data_module=) -> str (#175): a standalone Fusion script of the model optimize builds. Runs
                  #   _build.build under a tracer (no solve, no license): Fusion objects stay real, a side table
                  #   maps id -> statement; it patches the static functions of Expr/Domain/Var/Matrix, Model's
                  #   variable/constraint/objective/parameter/setSolverParam and the slicing methods, under one lock,
                  #   and restores them. A depth counter skips Fusion's own calls. ProblemCore.owned_by and the
                  #   objective's _apply are patched too, to add comments. Pure statements used once are inlined.
                  #   Variables are named by the nearest Problem.cached key, expressions by the innermost library
                  #   function. Arrays are named from data=, else by the input field holding them (with a
                  #   "# Type.field" comment). Ratio objectives read back y / z. Not exported: what happens around
                  #   the solve (diagnosis, violation check, overpayment); frontier/risk_budgeting/multiperiod.
                  #   tests/optimizer/test_export.py re-exports every companion optimize call and compares weights to 1e-7.
  multiperiod.py  # Period(risk_model, objective, constraints) and optimize(periods, *, initial_weights, terminal_weights)
                  #   -> Plan(periods=(PortfolioResult, ...), .first); one Fusion model, one Problem per period
                  #   (Problem(previous=..., suffix="_t") names its variables per period, trades measure w_t - w_{t-1});
                  #   cookbook ch. 11 eq. 11.5/11.6; SelfFinancing refused (costs only in the objective)
                  #   scenario trees (#189, #295), re-exported here: _tree.py (ScenarioTree and its checks) <-
                  #   _tree_goals.py (tree objectives + limits, and TreeBuild, the model they add rows to) <-
                  #   _tree_solve.py (optimize_tree, TreePlan): one Problem per decision node, homogenised with the node's
                  #   wealth as scale z (positions in money, so only homogeneous constraint.* apply; budget
                  #   sum(x) = z implied; z = arriving value + cash flow - proportional costs, z >= 0); terminal
                  #   wealth per leaf; ExpectedWealth / MeanCVaR / MinimizeCVaR / ExpectedLogWealth
                  #   (Problem.expected_log) and MaxCVaR / MinWealth go through root.limit, never root.constrain
                  #   (which would scale their money limits by z); tests compare to a per-scenario form with
                  #   explicit non-anticipativity rows
  _problem/       # a package (#171): Problem = ProblemCore + mixins. _core (labels/align helpers, Limit, ProblemCore:
                  #   state, constrain/limit, cash, trades, gross/short parts, norm/squared_norm/dual_norm), _integer
                  #   (IntegerMixin(ProblemCore): position/trade indicators, round lots), _risk (RiskMixin(IntegerMixin):
                  #   max_affine, power_of_abs, risk vector, volatility, tracking error, log weights, mixture CGF/EVaR),
                  #   _scenario (ScenarioMixin(ProblemCore): CVaR, shortfalls, drawdowns, Gini + sorting network, EVaR);
                  #   __init__ defines class Problem(RiskMixin, ScenarioMixin) and re-exports the helpers, so imports
                  #   stay `from mofinopt._problem import ...`. A mixin that calls another mixin inherits it (ty needs a
                  #   real base, not `self: Problem`); the core never calls a mixin.
                  #   internal Fusion context: weights, current holdings, cash, cached gross/trade_size/trade_parts/
                  #   risk_vector/volatility/variance, absolute/squared_norm/power_of_abs helpers, label alignment.
                  #   Problem.apply runs each constraint inside owned_by(item); a row whose right-hand side is a
                  #   user's limit goes through Problem.constrain(expr, relation, value, labels=, gradient=) (linear,
                  #   scales by z when homogenised, drops infinite rows with their labels) or Problem.limit(expr, domain,
                  #   side, labels=, gradient=), never model.constraint, so results can price it and diagnosis can
                  #   name it (definitional rows like z >= |w| stay unrecorded)
  errors.py       # OptimizationError; LicenseError (subclass) when MOSEK can't check out a license
  _logging.py     # logging helpers: run() gives each public call a run_id (contextvar; PortfolioResult.run_id),
                  #   fields(event, ...) builds the structured extra, model_size, and the MOSEK log stream for
                  #   logger mofinopt.solver (attached only when it is enabled for DEBUG). __init__ adds a NullHandler
                  #   and nothing else. Levels: DEBUG build/apply/diagnosis re-solves, INFO one record per solve,
                  #   WARNING accept_feasible, overpayment returned; never log results
                  #   (weights); errors are raised, not logged. docs/logging.md documents fields and recipes
  portfolio.py    # long-only Markowitz (risk-aversion objective)
  factor.py       # cash-neutral, vol-capped (<=10%), leverage-capped (<=5) portfolio under a factor model;
                  #   formulation="exposure" (y = B'w, default) | "direct" (L'B'w in the cone); build_model() needs no license
  _bounds.py      # shared (lower, upper) bound helpers and factor-input checks (constraint, risk, factor)
  _constraint.py  # the Constraint ABC (_stage, _homogeneous) and homogeneous(item); risk builds its limits on it
                  #   without importing constraint, which imports objective, which imports risk (#144); users
                  #   reach it as constraint.Constraint
  _linalg.py      # psd_factor: PSD square root via eigh (shared)
  _stats.py       # chi2_cdf / chi2_quantile (regularised incomplete gamma: series + Lentz continued fraction, bisection)
tests/            # pytest suite (testpaths = tests), in folders without __init__.py, so file names are unique across them
  risk/ estimate/ objective/ constraint/ uncertainty/ optimizer/ multiperiod/  # the module of that name; optimizer/ also
                  #   has the diagnosis, results, solver settings, export and logging
  cone_level/     # portfolio.py, factor.py and their equivalence with the high-level API
  docs/           # code in the user guide, notebooks and both books
  quality/        # rules for the code, public API, API reference and tests; helpers in source_tree.py
                  #   top level: conftest.py, api_data.py (shared test data) and the two files rhiza syncs
docs/             # MkDocs sources; docs/index.md includes README.md
  notebooks/      # marimo notebooks (PEP 723 headers, mofinopt as a path source): the two new-API examples,
                  #   efficient_frontier (frontier, MinReturn, MeanVolatility), rebalancing_costs (costs,
                  #   short/turnover/factor limits, SelfFinancing) and covariance_estimation (estimate.*, rolling
                  #   out-of-sample min-variance on simulated factor returns); cookbook_*.py rework MOSEK's Portfolio
                  #   Cookbook chapters 2-12 on its section 2.4 data (uncovered parts left out, see
                  #   docs/guide.md) and assert against its printed results (ch. 7 prints none: identities
                  #   only; ch. 10 compares; ch. 11 checks plan properties); rhiza's MARIMO workflow runs them with
                  #   `uv run --script`, the book exports them to HTML
  companion/      # companion.tex: the Portfolio Cookbook chapter by chapter, each model in Fusion (red) and
                  #   moFinOpt (blue); listings are snippets/ch*_{fusion,mofinopt}.py (between "# start" and
                  #   "# end", ruff line length 92 so they fit), data in snippets/cookbook_data.py;
                  #   tests/docs/test_companion.py runs every pair and compares weights/objectives; `make companion`
                  #   (local.mk) builds build/companion/companion.pdf with plain pdflatex
  introduction/   # introduction.tex + chapters/*.tex: a ~55-page book introducing optimisation through moFinOpt
                  #   (no cones, no Fusion: tests/docs/test_introduction.py greps for them); listings are examples/ch*.py
                  #   (between "# start" and "# end", ruff line length 88), data in examples/intro_data.py; each
                  #   example leaves NUMBERS = {macro: (value, decimals)} and optional FIGURES = {file: rows};
                  #   build_numbers.py runs them and writes numbers.tex (\newcommands; the text types no result)
                  #   and figures/*.dat (TikZ `plot file`: pgfplots is not in TeX Live basic); the test reruns it
                  #   and compares (±1 in the last digit, 5e-4 for figures) and checks every number is quoted;
                  #   rerun build_numbers.py after changing an example; `make introduction` builds the PDF
                  #   both books: `make books` compiles introduction + companion with tectonic beside their sources
                  #   (gitignored there); the BOOK build does the same in .github/actions/rhiza-setup (rhiza's book job
                  #   compiles only docs/paper), so the site publishes them; mkdocs.yml's nav and the README link them
examples/         # compare_factor_formulations.py: size + timing of both factor formulations (needs a license)
                  # frontier_timing.py: optimize per point vs one frontier() call (needs a license)
                  # min_variance.py: model-agnostic min-variance, incl. a user-defined RiskModel subclass
```

## High-level API rules

- Users write `risk.X(...)`, `objective.X(...)` and `constraint.X(...)`. Only the modules are exported from `mofinopt`, not their individual names.
- Cones live **only** in the `_problem` package and in each `RiskModel._risk_vector`. That's for the library's own code: users write Fusion only through `constraint.Custom`, whose `FusionContext` is the one public view of the model being built. A new risk model implements `covariance()` and `_risk_vector(problem)` and nothing else.
- Constraint and objective names are CapWords but are called like functions. They're frozen dataclasses because the template's ruff enables N802. Validate arguments in `__post_init__`, so mistakes fail at the call site.
- Risk-related limits are methods on the risk model, bound to it; `optimize` refuses a limit made by a different model. The exception is `ScenarioRiskModel.max_cvar` (and `max_average_cvar`), which caps the CVaR on its own scenarios under any optimised model with the same assets (#181).
- No pandas in `src/`: it isn't a runtime dependency (it's in the `dev` group for the tests). Matrices are arrays, labelled by `assets=`/`factors=` (default `0..n-1`, stored as tuples). Per-asset vectors are a `Mapping` (anything with `keys()`, so a `pd.Series` works too), aligned by label with an exact asset match required, or a positional array. Use `_problem.align`. Results (`weights`, `factor_exposures`) are plain `{label: float}` dicts in model order.
- `examples/long_only_markowitz.py` and `examples/cash_neutral_factor.py` rebuild the cone-level functions with this API. `tests/cone_level/test_api_equivalence.py` keeps them identical.
- README `pycon` blocks run as doctests in rhiza's `rhiza-test` job (`test_readme_pycon_transcripts_hold`), so that job is on the license allow-list. Keep printed numbers rounded well away from rounding boundaries.
- The README stays short (pitch, install, quick start, a few examples, links). Per-module detail, results, shadow prices, solver settings and the longer examples live in `docs/user-guide.md`, whose `pycon` blocks `tests/docs/test_user_guide.py` runs (no CI job runs `docs-examples`); a new feature goes there, and into the README only if it changes the overview.

## MOSEK license

- Locally, MOSEK reads `MOSEKLM_LICENSE_FILE` or `~/mosek/mosek.lic`. The `mosek_license` fixture in `tests/conftest.py` skips the solver tests when there's no license, and fails them when `CI` is set.
- On CI, `.github/actions/rhiza-setup/action.yml` (repo-owned, not synced) writes the `MOSEKLM_LICENSE` secret, which holds the full `mosek.lic` text (`secrets:` in `.rhiza/template.yml` maps the template's `RHIZA_SETUP_CREDENTIALS` to it), to a file and exports `MOSEKLM_LICENSE_FILE`. The template's CI runs it before every gate when the repo variable `RHIZA_SETUP_ENABLED=true` is set, but it writes the license **only** for the jobs that run tests (CI `test`/`lowest-deps`/`rhiza-test`, BOOK `build`, MARIMO `test-notebooks`, WEEKLY `dep-compat-test`), keyed on workflow name plus job ID. If another job ever needs MOSEK, add it to the `case` list there. Fork PRs can't use it. There is deliberately no Dependabot copy of the secret, so Dependabot PRs fail CI until you review and merge them.
- Coverage (100% floor, `coverage-fail-under` in `pyproject.toml`) only passes with a license, because without one the solver code never runs.

## Rhiza template split

This repo follows `jebel-quant/rhiza` (pinned in `.rhiza/template.yml`, profile `github-project`).

- **Rhiza-owned:** every path in the `files:` block of `.rhiza/template.lock`. That covers `Makefile`, `ruff.toml`, `pytest.ini`, `.pre-commit-config.yaml`, `.gitignore`, `.python-version`, `cliff.toml`, `.github/**`, `docs/index.md`, `docs/mkdocs-base.yml`, `docs/development/rhiza.md` and `tests/test_rhiza_packaging.py`. The next `/rhiza:update` overwrites them. Gaps or bugs in these files get fixed upstream in the template, not here.
- **Locally owned:** `src/`, `tests/` (apart from the synced file above), `pyproject.toml`, `uv.lock`, `README.md`, `CLAUDE.md`, `mkdocs.yml`, `LICENSE`.
- Repo-specific make targets go in `local.mk`. Never append them to `Makefile`.

## Conventions

- Tests live in the folders of `tests/`, named `test_*.py`; a new file goes into the folder of the module it tests. `pytest.ini` is strict (`--strict-markers --strict-config`) and needs pytest ≥ 9.1. Register custom markers in `tests/conftest.py` (`pytest_configure`), not in `pytest.ini`.
- Every public module, class and function needs a docstring, because interrogate gates docstring coverage.
- What `/rhiza:quality` judges and a test can check is a test (helpers in `tests/quality/source_tree.py`). Fix the code, not the limit; raising one needs a reason in the PR.
  - `test_quality_limits.py`: a `>>>` example on every public name and method (exceptions: `WITHOUT_EXAMPLE`, only ever shortened), complexity <= 10 (`docs/extensions` included), suppressions such as `noqa`, no TODOs, and the API pages showing methods inherited from private bases.
  - `test_quality_docs.py`: the guides mention every public name, relative links and the site menu lead to files, dependencies have lower bounds.
  - `test_api_reference.py`: every public name is on a page in `docs/api` and has a topic; all links there work.
  - `test_quality_tests.py`: every test file is in a folder, and no two share a name.
  - `test_quality_imports.py`: import-linter's contracts in `pyproject.toml` hold. Imports only point down the layers, and never in a circle. A new module gets a place there and in this file. No module imports a private name of another one, but nothing checks that.
- One more check comes from pytest-rhiza and runs in `make rhiza-test`, not in `make test`. `extra-rhiza-checks` in `pyproject.toml` turns it on.
  - `test_docs`: every page is in the site menu, and links to headings find them. pytest-rhiza drops it after 0.13. When the template brings a rhiza-task later than 1.22.0, replace it with `book-nav-strict = true`; 1.22.0 refuses that setting.
- Before a release, `uvx griffe check mofinopt --search src` lists the public names, parameters and defaults that are gone or changed since the newest tag. Each has to be meant. It also reports removed private base classes, which break nobody. No gate runs it.
- The API reference (`docs/api/`) follows MOSEK's: conventions, names grouped by topic, one page per module. A new public name goes into `TOPICS` in `docs/extensions/topics.py`; then run `uv run python docs/extensions/topics.py`, which writes `docs/api/topics.md` (also after changing a docstring's first line). `docs/extensions/cross_references.py` turns ``:meth:`x` `` and ``` ``module.Name`` ``` in docstrings into links.
- Give every dependency a lower bound (`uv add <pkg>` writes one).
- Notebooks declare every package they import in their PEP 723 header, including numpy and pandas. Otherwise `marimo export --sandbox` tries to add them itself and fails. marimo, plotly and cvxcla are declared only there, not in `pyproject.toml` (deptry ignores them), so `make marimo-validate` fails; `make notebooks` (local.mk) runs every notebook from its header instead, as CI does.
- README code examples are ```` ```pycon ```` doctests with `>>>` prompts, since `make docs-examples` checks them.
