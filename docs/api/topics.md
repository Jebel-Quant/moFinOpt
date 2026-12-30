# Grouped by topic

<!-- Written by docs/extensions/topics.py; change that file instead. -->

Every function, class and method of moFinOpt by what it is for. Names without a module
in front, such as `optimize`, come from `mofinopt` itself.

## Finding a portfolio

- [`optimize`][mofinopt.optimize]: Find the optimal portfolio for ``objective`` under ``constraints``.
- [`frontier`][mofinopt.frontier]: Solve one problem for a sequence of risk aversions or volatility limits.
- [`risk_budgeting`][mofinopt.risk_budgeting]: The portfolio whose risk contributions match ``budgets``.
- [`optimizer.PortfolioResult`][mofinopt.optimizer.PortfolioResult]: An optimal portfolio and its key statistics.
- [`optimizer.Attribution`][mofinopt.optimizer.Attribution]: How each constraint moved a ``MeanVariance`` portfolio (MOSEK Modeling Cookbook, section 8.5.2).
- [`to_fusion`][mofinopt.to_fusion]: Return a standalone MOSEK Fusion script for the problem ``optimize`` would solve.

## Return and risk objectives

- [`objective.MaximizeReturn`][mofinopt.objective.MaximizeReturn]: Maximise expected return ``mu' w``.
- [`objective.MinimizeRisk`][mofinopt.objective.MinimizeRisk]: Minimise portfolio volatility (equivalently, variance).
- [`objective.MeanVariance`][mofinopt.objective.MeanVariance]: Maximise ``mu' w - (risk_aversion / 2) * variance``.
- [`objective.MeanVolatility`][mofinopt.objective.MeanVolatility]: Maximise ``mu' w - risk_aversion * volatility``.
- [`objective.MaximizeSharpe`][mofinopt.objective.MaximizeSharpe]: Maximise the Sharpe ratio ``(mu - risk_free)' w / volatility``: the tangency portfolio.
- [`objective.MaximizeDiversification`][mofinopt.objective.MaximizeDiversification]: Maximise the diversification ratio ``w' sigma / volatility(w)``, ``sigma = sqrt(diag Sigma)``.
- [`objective.MaximizeExpectedUtility`][mofinopt.objective.MaximizeExpectedUtility]: Maximise expected exponential utility ``E[1 - exp(-risk_aversion * R)]`` (Cookbook, section 8.3.1).
- [`objective.MaximizeGrowth`][mofinopt.objective.MaximizeGrowth]: Maximise the expected log growth ``sum_s p_s log(1 + r_s' w)`` (Kelly's criterion).

## Tail risk objectives

- [`objective.MinimizeCVaR`][mofinopt.objective.MinimizeCVaR]: Minimise the conditional value at risk (MOSEK Portfolio Cookbook, eq. 8.14).
- [`objective.MeanCVaR`][mofinopt.objective.MeanCVaR]: Maximise ``mu' w - risk_aversion * CVaR`` (MOSEK Portfolio Cookbook, eq. 8.37).
- [`objective.MinimizeRobustCVaR`][mofinopt.objective.MinimizeRobustCVaR]: Minimise the worst CVaR over a Wasserstein ball of ``radius`` around the scenarios.
- [`objective.MinimizeEVaR`][mofinopt.objective.MinimizeEVaR]: Minimise the entropic value at risk (MOSEK Portfolio Cookbook, sections 8.2.3 and 8.3.2).
- [`objective.MinimizeEntropicRisk`][mofinopt.objective.MinimizeEntropicRisk]: Minimise the entropic risk ``(1 / risk_aversion) log sum_s p_s exp(-risk_aversion r_s' w)``.
- [`objective.MinimizeWorstRealization`][mofinopt.objective.MinimizeWorstRealization]: Minimise the worst scenario loss ``max_s -r_s' w`` (minimax; Young 1998).

## Deviation and shortfall objectives

- [`objective.MinimizeSemiDeviation`][mofinopt.objective.MinimizeSemiDeviation]: Minimise the downside deviation below ``target`` (MOSEK Portfolio Cookbook, section 8.1.2).
- [`objective.MeanSemiDeviation`][mofinopt.objective.MeanSemiDeviation]: Maximise ``mu' w - risk_aversion * downside deviation`` (MOSEK Portfolio Cookbook, section 8.1.2).
- [`objective.MinimizeLowerPartialMoment`][mofinopt.objective.MinimizeLowerPartialMoment]: Minimise the expected shortfall below ``target`` (first lower partial moment; Cookbook, 8.1.2).
- [`objective.MeanLowerPartialMoment`][mofinopt.objective.MeanLowerPartialMoment]: Maximise ``mu' w - risk_aversion * lower partial moment`` (Cookbook, section 8.1.2).
- [`objective.MinimizeGini`][mofinopt.objective.MinimizeGini]: Minimise the Gini mean difference ``sum_{s,k} p_s p_k |r_s' w - r_k' w|`` of the portfolio return.
- [`objective.MinimizeMAD`][mofinopt.objective.MinimizeMAD]: Minimise the mean absolute deviation of the portfolio return (MOSEK Portfolio Cookbook, 8.1.1.3).
- [`objective.MeanMAD`][mofinopt.objective.MeanMAD]: Maximise ``mu' w - risk_aversion * MAD`` on a ``risk.ScenarioRiskModel``.
- [`objective.MinimizeAlphaShortfall`][mofinopt.objective.MinimizeAlphaShortfall]: Minimise the alpha-shortfall of the portfolio return (MOSEK Portfolio Cookbook, eq. 8.4).
- [`objective.MeanAlphaShortfall`][mofinopt.objective.MeanAlphaShortfall]: Maximise ``mu' w - risk_aversion * alpha-shortfall`` on a ``risk.ScenarioRiskModel``.
- [`objective.MinimizeHuber`][mofinopt.objective.MinimizeHuber]: Minimise the Huber risk of the portfolio return (MOSEK Portfolio Cookbook, eq. 8.8).

## Drawdown objectives

- [`objective.MinimizeMaxDrawdown`][mofinopt.objective.MinimizeMaxDrawdown]: Minimise the maximum drawdown of the cumulative return path (MOSEK Modeling Cookbook, 2.2.7).
- [`objective.MinimizeAverageDrawdown`][mofinopt.objective.MinimizeAverageDrawdown]: Minimise the mean drawdown over the periods of the cumulative return path.
- [`objective.MinimizeCDaR`][mofinopt.objective.MinimizeCDaR]: Minimise the conditional drawdown at risk: the mean of the worst ``1 - confidence`` of the drawdowns.
- [`objective.MinimizeUlcerIndex`][mofinopt.objective.MinimizeUlcerIndex]: Minimise the ulcer index: the root mean square of the drawdowns (one quadratic cone).
- [`objective.MinimizeEDaR`][mofinopt.objective.MinimizeEDaR]: Minimise the entropic drawdown at risk: the EVaR of the drawdowns (one exponential cone per period).

## Tracking objectives

- [`objective.MinimizeTrackingError`][mofinopt.objective.MinimizeTrackingError]: Track a benchmark over return scenarios: minimise ``||R w - r_bm||^2``.
- [`objective.MinimizeActiveRisk`][mofinopt.objective.MinimizeActiveRisk]: Minimise the ex-ante tracking error ``sqrt((w - w_bm)' Sigma (w - w_bm))``.
- [`objective.MinimizeAbsoluteTrackingError`][mofinopt.objective.MinimizeAbsoluteTrackingError]: Minimise the mean absolute active return ``sum_s p_s |r_s' (w - w_bm)|``.
- [`objective.MinimizeDownsideTrackingError`][mofinopt.objective.MinimizeDownsideTrackingError]: Minimise the expected shortfall below the benchmark ``sum_s p_s max(-r_s' (w - w_bm), 0)``.

## Trading costs and penalties

- [`objective.TradingCost`][mofinopt.objective.TradingCost]: Transaction cost on the trade ``w - initial_weights``: linear, or tiered by trade size.
- [`objective.FixedTradingCost`][mofinopt.objective.FixedTradingCost]: Fixed transaction cost: ``buy_i`` whenever asset ``i`` is bought, ``sell_i`` whenever it is sold.
- [`objective.MarketImpact`][mofinopt.objective.MarketImpact]: Market impact cost ``sum(coefficient_i * |w_i - initial_i|^exponent)``.
- [`objective.L1Penalty`][mofinopt.objective.L1Penalty]: Cost ``strength * sum(|w_i - target_i|)``; ``target`` defaults to zero.
- [`objective.L2Penalty`][mofinopt.objective.L2Penalty]: Cost ``strength * sum((w_i - target_i)^2)``; ``target`` defaults to zero.
- [`objective.Penalty`][mofinopt.objective.Penalty]: A cost term for an objective; build one with the penalty names in this module.
- [`objective.Penalized`][mofinopt.objective.Penalized]: An objective with penalty terms charged to it.

## Budget and cash

- [`constraint.FullyInvested`][mofinopt.constraint.FullyInvested]: Weights sum to one (with ``constraint.Cash``, weights plus cash do).
- [`constraint.Budget`][mofinopt.constraint.Budget]: Weights sum to ``total`` (1 for fully invested, 0 for cash-neutral).
- [`constraint.CashNeutral`][mofinopt.constraint.CashNeutral]: Weights sum to zero: longs are financed by shorts.
- [`constraint.Cash`][mofinopt.constraint.Cash]: Let the portfolio hold cash, between ``lower`` and ``upper``, earning ``rate``.
- [`constraint.SelfFinancing`][mofinopt.constraint.SelfFinancing]: Pay transaction costs out of the portfolio: ``sum(w) + cash + costs = total``.

## Position limits

- [`constraint.LongOnly`][mofinopt.constraint.LongOnly]: No short positions: every weight is non-negative.
- [`constraint.PositionBounds`][mofinopt.constraint.PositionBounds]: Per-asset weight limits, e.g. ``PositionBounds(upper=0.05)`` or ``(-0.02, 0.02)``.
- [`constraint.MaxConcentration`][mofinopt.constraint.MaxConcentration]: The sum of squared weights ``sum(w_i^2)`` is at most ``limit``.
- [`constraint.MaxTopHoldings`][mofinopt.constraint.MaxTopHoldings]: The ``count`` largest weights sum to at most ``limit``.

## Leverage and turnover

- [`constraint.MaxLeverage`][mofinopt.constraint.MaxLeverage]: Gross leverage ``sum(|w|)`` is at most ``limit``.
- [`constraint.MaxShort`][mofinopt.constraint.MaxShort]: The total short position ``sum(max(-w_i, 0))`` is at most ``limit``.
- [`constraint.Collateral`][mofinopt.constraint.Collateral]: Short positions are at most ``ratio`` times the long ones: ``sum(w^-) <= ratio * sum(w^+)``.
- [`constraint.GrossExposure`][mofinopt.constraint.GrossExposure]: Gross exposure ``sum(|w|)`` equal to ``value``, or at least ``minimum``.
- [`constraint.MaxTurnover`][mofinopt.constraint.MaxTurnover]: Turnover ``sum(|w - initial_weights|)`` is at most ``limit``.

## Linear limits

- [`constraint.MinReturn`][mofinopt.constraint.MinReturn]: Expected return ``mu' w`` is at least ``target``.
- [`constraint.BetaBounds`][mofinopt.constraint.BetaBounds]: Bounds on the portfolio beta ``beta' w``, either side ``None`` for open.
- [`constraint.GroupLimits`][mofinopt.constraint.GroupLimits]: Limits on the summed weight of asset groups (sectors, countries, ...).
- [`constraint.LinearConstraints`][mofinopt.constraint.LinearConstraints]: General linear rows on the weights: ``lower <= A w <= upper``.

## Counting positions and trades

- [`constraint.MaxPositions`][mofinopt.constraint.MaxPositions]: Hold at most ``count`` positions: every other weight is exactly zero (cardinality).
- [`constraint.MinPosition`][mofinopt.constraint.MinPosition]: Buy-in threshold: each weight is zero or at least ``size`` in size, long or short.
- [`constraint.MaxTrades`][mofinopt.constraint.MaxTrades]: Trade at most ``count`` assets: every other weight stays at its current holding.
- [`constraint.MinTrade`][mofinopt.constraint.MinTrade]: Minimum ticket size: each trade is zero or at least ``size``, bought or sold.
- [`constraint.RoundLots`][mofinopt.constraint.RoundLots]: Trades (or holdings) in whole lots: ``w_i - initial_weights_i = k_i * lot_i * price_i / value``.
- [`constraint.RoundLots.lots`][mofinopt.constraint.RoundLots.lots]: The whole number of lots per asset in ``weights`` (a result's ``weights``), rounded.

## Risk models

- [`risk.RiskModel`][mofinopt.risk.RiskModel]: Base class for risk models.
- [`risk.SampleCovariance`][mofinopt.risk.SampleCovariance]: Risk from a full covariance matrix.
- [`risk.FactorRiskModel`][mofinopt.risk.FactorRiskModel]: Risk from a factor model ``Sigma = B F B' + diag(d)``.
- [`risk.RobustFactorRiskModel`][mofinopt.risk.RobustFactorRiskModel]: A factor model whose loadings, specific and factor variances are uncertain (Cookbook, section 10.3).
- [`risk.ScenarioRiskModel`][mofinopt.risk.ScenarioRiskModel]: Risk from return scenarios: ``T`` joint outcomes of the ``n`` asset returns.
- [`risk.GaussianMixture`][mofinopt.risk.GaussianMixture]: Risk from Gaussian-mixture returns: regime ``k`` has probability ``p_k`` and returns ``N(mu_k, S_k)``.

## Risk of a portfolio

- [`risk.RiskModel.covariance`][mofinopt.risk.RiskModel.covariance]: The full asset covariance matrix, rows and columns in `assets` order.
- [`risk.RiskModel.volatility`][mofinopt.risk.RiskModel.volatility]: Portfolio volatility (expected standard deviation) ``sqrt(w' Sigma w)``.
- [`risk.RiskModel.variance`][mofinopt.risk.RiskModel.variance]: Portfolio variance ``w' Sigma w``.
- [`risk.RiskModel.risk_contributions`][mofinopt.risk.RiskModel.risk_contributions]: Each asset's share of the volatility, ``w_i (Sigma w)_i / volatility``.
- [`risk.RiskModel.tracking_error`][mofinopt.risk.RiskModel.tracking_error]: Ex-ante tracking error ``sqrt((w - w_bm)' Sigma (w - w_bm))`` (Cookbook, section 7.2).
- [`risk.FactorRiskModel.factor_exposures`][mofinopt.risk.FactorRiskModel.factor_exposures]: Net factor exposures ``B' w`` of a portfolio, as ``{factor: exposure}``.
- [`risk.FactorRiskModel.factor_volatility`][mofinopt.risk.FactorRiskModel.factor_volatility]: The volatility from factor risk alone, ``sqrt(y' F y)`` with ``y = B' w``.
- [`risk.FactorRiskModel.specific_volatility`][mofinopt.risk.FactorRiskModel.specific_volatility]: The volatility from specific (idiosyncratic) risk alone, ``sqrt(sum(d * w^2))``.
- [`risk.RobustFactorRiskModel.worst_case_exposures`][mofinopt.risk.RobustFactorRiskModel.worst_case_exposures]: Loadings ``beta`` in the uncertainty set at which ``weights`` attain the worst case (``n x k``).
- [`risk.GaussianMixture.certainty_equivalent`][mofinopt.risk.GaussianMixture.certainty_equivalent]: The sure return worth as much as the portfolio under exponential utility.
- [`risk.GaussianMixture.evar`][mofinopt.risk.GaussianMixture.evar]: Entropic value at risk of the loss ``-r' w``: ``inf_{s > 0} (K(s) - log(1 - confidence)) / s``.
- [`risk.GaussianMixture.expected_returns`][mofinopt.risk.GaussianMixture.expected_returns]: The mixture's mean return of each asset, ``sum_k p_k mu_k``.

## Risk limits

- [`risk.RiskModel.max_volatility`][mofinopt.risk.RiskModel.max_volatility]: Constraint: the portfolio's volatility under this model is at most ``limit``.
- [`risk.RiskModel.max_tracking_error`][mofinopt.risk.RiskModel.max_tracking_error]: Constraint: the tracking error (see `tracking_error`) is at most ``limit`` (Cookbook, eq. 7.5).
- [`risk.FactorRiskModel.exposure_bounds`][mofinopt.risk.FactorRiskModel.exposure_bounds]: Constraint: limits on factor exposures, e.g. ``{"market": (0, 0), "value": (None, 0.1)}``.
- [`risk.FactorRiskModel.max_factor_volatility`][mofinopt.risk.FactorRiskModel.max_factor_volatility]: Constraint: the factor part of the volatility, ``sqrt(y' F y)``, is at most ``limit``.
- [`risk.FactorRiskModel.max_specific_volatility`][mofinopt.risk.FactorRiskModel.max_specific_volatility]: Constraint: the specific part of the volatility, ``sqrt(sum(d * w^2))``, is at most ``limit``.
- [`risk.GaussianMixture.max_evar`][mofinopt.risk.GaussianMixture.max_evar]: Constraint: the portfolio's EVaR (see `evar`) is at most ``limit`` (Cookbook, eq. 8.34).

## Tail risk on scenarios

- [`risk.ScenarioRiskModel.cvar`][mofinopt.risk.ScenarioRiskModel.cvar]: Conditional value at risk: the expected loss ``-r' w`` in the worst ``1 - confidence`` of outcomes.
- [`risk.ScenarioRiskModel.max_cvar`][mofinopt.risk.ScenarioRiskModel.max_cvar]: Constraint: the portfolio's CVaR (see `cvar`) is at most ``limit`` (Cookbook, eq. 8.15).
- [`risk.ScenarioRiskModel.average_cvar`][mofinopt.risk.ScenarioRiskModel.average_cvar]: Weighted sum ``sum_k c_k CVaR_k(w)`` of the CVaRs (see `cvar`) on several scenario sets.
- [`risk.ScenarioRiskModel.max_average_cvar`][mofinopt.risk.ScenarioRiskModel.max_average_cvar]: Constraint: `average_cvar` over ``models`` is at most ``limit``.
- [`risk.ScenarioRiskModel.robust_cvar`][mofinopt.risk.ScenarioRiskModel.robust_cvar]: Worst CVaR over every distribution within Wasserstein distance ``radius`` of the scenarios.
- [`risk.ScenarioRiskModel.max_robust_cvar`][mofinopt.risk.ScenarioRiskModel.max_robust_cvar]: Constraint: the worst-case CVaR (see `robust_cvar`) is at most ``limit``.
- [`risk.ScenarioRiskModel.evar`][mofinopt.risk.ScenarioRiskModel.evar]: Entropic value at risk of the loss ``-r' w`` (MOSEK Portfolio Cookbook, section 8.2.3).
- [`risk.ScenarioRiskModel.max_evar`][mofinopt.risk.ScenarioRiskModel.max_evar]: Constraint: the portfolio's EVaR (see `evar`) is at most ``limit``.
- [`risk.ScenarioRiskModel.entropic_risk`][mofinopt.risk.ScenarioRiskModel.entropic_risk]: Entropic risk ``(1 / d) log sum_s p_s exp(-d r_s' w)`` of the portfolio return, ``d = risk_aversion``.
- [`risk.ScenarioRiskModel.max_entropic_risk`][mofinopt.risk.ScenarioRiskModel.max_entropic_risk]: Constraint: the portfolio's entropic risk (see `entropic_risk`) is at most ``limit``.
- [`risk.ScenarioRiskModel.worst_realization`][mofinopt.risk.ScenarioRiskModel.worst_realization]: The worst loss ``max_s -r_s' w`` over the scenarios (minimax; Young 1998).
- [`risk.ScenarioRiskModel.max_worst_realization`][mofinopt.risk.ScenarioRiskModel.max_worst_realization]: Constraint: the portfolio's worst loss (see `worst_realization`) is at most ``limit``.
- [`risk.ScenarioRiskModel.growth`][mofinopt.risk.ScenarioRiskModel.growth]: Expected log growth ``sum_s p_s log(1 + r_s' w)`` of the portfolio (Kelly's criterion).
- [`risk.ScenarioRiskModel.expected_returns`][mofinopt.risk.ScenarioRiskModel.expected_returns]: The probability-weighted mean return of each asset, ``p' R``.

## Deviations and shortfalls on scenarios

- [`risk.ScenarioRiskModel.semi_deviation`][mofinopt.risk.ScenarioRiskModel.semi_deviation]: Downside deviation ``sqrt(sum_k p_k max(tau - r_k' w, 0)^2)`` (Cookbook, section 8.1.2).
- [`risk.ScenarioRiskModel.max_semi_deviation`][mofinopt.risk.ScenarioRiskModel.max_semi_deviation]: Constraint: the portfolio's downside deviation (see `semi_deviation`) is at most ``limit``.
- [`risk.ScenarioRiskModel.lower_partial_moment`][mofinopt.risk.ScenarioRiskModel.lower_partial_moment]: First lower partial moment ``sum_s p_s max(tau - r_s' w, 0)`` (Cookbook, section 8.1.2).
- [`risk.ScenarioRiskModel.max_lower_partial_moment`][mofinopt.risk.ScenarioRiskModel.max_lower_partial_moment]: Constraint: the expected shortfall (see `lower_partial_moment`) is at most ``limit``.
- [`risk.ScenarioRiskModel.gini`][mofinopt.risk.ScenarioRiskModel.gini]: Gini mean difference ``sum_{s,k} p_s p_k |r_s' w - r_k' w|``: the expected gap between two draws.
- [`risk.ScenarioRiskModel.max_gini`][mofinopt.risk.ScenarioRiskModel.max_gini]: Constraint: the portfolio's Gini mean difference (see `gini`) is at most ``limit``.
- [`risk.ScenarioRiskModel.mad`][mofinopt.risk.ScenarioRiskModel.mad]: Mean absolute deviation ``sum_s p_s |y_s - p' y|`` of the portfolio return ``y = R w``.
- [`risk.ScenarioRiskModel.max_mad`][mofinopt.risk.ScenarioRiskModel.max_mad]: Constraint: the portfolio's mean absolute deviation (see `mad`) is at most ``limit``.
- [`risk.ScenarioRiskModel.alpha_shortfall`][mofinopt.risk.ScenarioRiskModel.alpha_shortfall]: The alpha-shortfall ``min_q E[alpha (y - q)^+ + (1 - alpha) (q - y)^+]`` of ``y = R w``.
- [`risk.ScenarioRiskModel.max_alpha_shortfall`][mofinopt.risk.ScenarioRiskModel.max_alpha_shortfall]: Constraint: the portfolio's alpha-shortfall (see `alpha_shortfall`) is at most ``limit``.
- [`risk.ScenarioRiskModel.huber`][mofinopt.risk.ScenarioRiskModel.huber]: Huber risk ``min_q sum_s p_s h(y_s - q)`` of ``y = R w``.
- [`risk.ScenarioRiskModel.max_huber`][mofinopt.risk.ScenarioRiskModel.max_huber]: Constraint: the portfolio's Huber risk (see `huber`) is at most ``limit``.
- [`risk.ScenarioRiskModel.absolute_tracking_error`][mofinopt.risk.ScenarioRiskModel.absolute_tracking_error]: Mean absolute active return ``sum_s p_s |r_s' (w - w_bm)|`` (Cookbook, section 7.4.3).
- [`risk.ScenarioRiskModel.max_absolute_tracking_error`][mofinopt.risk.ScenarioRiskModel.max_absolute_tracking_error]: Constraint: `absolute_tracking_error` is at most ``limit`` (Cookbook, eq. 7.3).
- [`risk.ScenarioRiskModel.downside_tracking_error`][mofinopt.risk.ScenarioRiskModel.downside_tracking_error]: Expected shortfall below the benchmark ``sum_s p_s max(-r_s' (w - w_bm), 0)`` (Cookbook, section 7.4.3).
- [`risk.ScenarioRiskModel.max_downside_tracking_error`][mofinopt.risk.ScenarioRiskModel.max_downside_tracking_error]: Constraint: `downside_tracking_error` is at most ``limit`` (Cookbook, eq. 7.4).

## Drawdowns on scenarios

- [`risk.ScenarioRiskModel.drawdown`][mofinopt.risk.ScenarioRiskModel.drawdown]: Maximum drawdown of the cumulative return path ``x_k = sum_{s <= k} r_s' w``.
- [`risk.ScenarioRiskModel.max_drawdown`][mofinopt.risk.ScenarioRiskModel.max_drawdown]: Constraint: the portfolio's maximum drawdown (see `drawdown`) is at most ``limit`` (eq. 2.13).
- [`risk.ScenarioRiskModel.average_drawdown`][mofinopt.risk.ScenarioRiskModel.average_drawdown]: Mean drawdown over the periods: the drawdowns of `drawdown`, averaged over ``k = 1 .. T``.
- [`risk.ScenarioRiskModel.max_average_drawdown`][mofinopt.risk.ScenarioRiskModel.max_average_drawdown]: Constraint: the portfolio's mean drawdown (see `average_drawdown`) is at most ``limit``.
- [`risk.ScenarioRiskModel.cdar`][mofinopt.risk.ScenarioRiskModel.cdar]: Conditional drawdown at risk: the mean of the worst ``1 - confidence`` of the periods' drawdowns.
- [`risk.ScenarioRiskModel.max_cdar`][mofinopt.risk.ScenarioRiskModel.max_cdar]: Constraint: the portfolio's CDaR (see `cdar`) is at most ``limit``.
- [`risk.ScenarioRiskModel.ulcer_index`][mofinopt.risk.ScenarioRiskModel.ulcer_index]: Ulcer index: the root mean square of the periods' drawdowns (see `average_drawdown`).
- [`risk.ScenarioRiskModel.max_ulcer_index`][mofinopt.risk.ScenarioRiskModel.max_ulcer_index]: Constraint: the portfolio's ulcer index (see `ulcer_index`) is at most ``limit``.
- [`risk.ScenarioRiskModel.edar`][mofinopt.risk.ScenarioRiskModel.edar]: Entropic drawdown at risk: the EVaR (see `evar`) of the periods' drawdowns, each weighted ``1 / T``.
- [`risk.ScenarioRiskModel.max_edar`][mofinopt.risk.ScenarioRiskModel.max_edar]: Constraint: the portfolio's EDaR (see `edar`) is at most ``limit``.

## Estimating a covariance

- [`estimate.sample`][mofinopt.estimate.sample]: The sample covariance ``X'X / (T - 1)`` of the demeaned returns ``X``.
- [`estimate.ledoit_wolf`][mofinopt.estimate.ledoit_wolf]: Ledoit-Wolf linear shrinkage: ``s * target + (1 - s) * S`` with the optimal intensity ``s``.
- [`estimate.oas`][mofinopt.estimate.oas]: Oracle approximating shrinkage towards ``mean(diag(S)) * I`` (Chen, Wiesel, Eldar & Hero 2010).
- [`estimate.nonlinear_shrinkage`][mofinopt.estimate.nonlinear_shrinkage]: Analytical nonlinear shrinkage of the covariance (Ledoit and Wolf, 2020).
- [`estimate.condition_regularized`][mofinopt.estimate.condition_regularized]: The maximum-likelihood covariance whose condition number is at most ``max_condition``.
- [`estimate.denoise`][mofinopt.estimate.denoise]: Random-matrix de-noising: clip the correlation eigenvalues the noise can explain.
- [`estimate.detone`][mofinopt.estimate.detone]: Remove the market mode: the ``components`` largest eigenvalues of the sample correlation.
- [`estimate.gerber`][mofinopt.estimate.gerber]: Gerber covariance: correlations from co-movements beyond ``threshold`` standard deviations.
- [`estimate.ewma`][mofinopt.estimate.ewma]: Exponentially weighted covariance at the last period (RiskMetrics 1996).
- [`estimate.iewma`][mofinopt.estimate.iewma]: Iterated EWMA: volatilities and correlations with separate half-lives (Johansson et al. 2023).
- [`estimate.cm_iewma`][mofinopt.estimate.cm_iewma]: Combined iterated EWMA (CM-IEWMA): a fitted mix of several IEWMAs (Johansson et al. 2023).
- [`estimate.pca_factor_model`][mofinopt.estimate.pca_factor_model]: A statistical factor model from the ``factors`` leading principal components.
- [`estimate.nearest_psd`][mofinopt.estimate.nearest_psd]: The nearest positive semi-definite matrix, in the Frobenius norm.
- [`estimate.ShrunkCovariance`][mofinopt.estimate.ShrunkCovariance]: A covariance shrunk towards a structured target: ``s * target + (1 - s) * sample``.
- [`estimate.ConditionedCovariance`][mofinopt.estimate.ConditionedCovariance]: A covariance whose condition number is at most ``max_condition``.
- [`estimate.CombinedCovariance`][mofinopt.estimate.CombinedCovariance]: A combination of iterated EWMA covariances, made by `cm_iewma`.

## Estimating expected returns

- [`estimate.ewma_mean`][mofinopt.estimate.ewma_mean]: Exponentially weighted mean return: ``sum_t w_t r_t`` with the weights of `ewma`.
- [`estimate.james_stein`][mofinopt.estimate.james_stein]: The James-Stein estimate of the mean: the sample mean shrunk towards ``target``.
- [`estimate.jorion`][mofinopt.estimate.jorion]: Jorion's Bayes-Stein estimate of the mean (MOSEK Portfolio Cookbook, section 4.1.2).
- [`estimate.black_litterman`][mofinopt.estimate.black_litterman]: The Black-Litterman posterior mean: the prior ``pi`` updated by uncertain views.
- [`estimate.implied_returns`][mofinopt.estimate.implied_returns]: The equilibrium returns ``pi = delta Sigma x_mkt`` implied by the market portfolio.
- [`estimate.MeanEstimate`][mofinopt.estimate.MeanEstimate]: An expected-return vector, ``{asset: mu}`` in asset order, and how it was made.

## Views on scenarios

- [`estimate.entropy_pooling`][mofinopt.estimate.entropy_pooling]: New scenario probabilities that satisfy ``views`` and stay as close as possible to the prior.
- [`estimate.mean_view`][mofinopt.estimate.mean_view]: View: the posterior mean return of ``asset`` is ``==``, ``>=`` or ``<=`` ``value``.
- [`estimate.variance_view`][mofinopt.estimate.variance_view]: View: the posterior expectation of ``(r - mean)^2`` for ``asset`` is ``value`` (or at most / at least).
- [`estimate.probability_view`][mofinopt.estimate.probability_view]: View: the posterior probability of the scenarios where ``mask`` is true is ``==``, ``>=`` or ``<=`` ``value``.
- [`estimate.View`][mofinopt.estimate.View]: A view on the posterior: ``sum_s q_s * coefficient_s <relation> value``, its row built from the scenarios.
- [`estimate.PosteriorScenarios`][mofinopt.estimate.PosteriorScenarios]: A `mofinopt.risk.ScenarioRiskModel` whose probabilities come from `entropy_pooling`.

## Uncertain expected returns

- [`uncertainty.Box`][mofinopt.uncertainty.Box]: Each expected return is off by at most ``radius_i``: ``|mu_i - mu0_i| <= radius_i``.
- [`uncertainty.Box.estimate`][mofinopt.uncertainty.Box.estimate]: The box around the sample mean of ``returns`` that holds each true mean with ``confidence``.
- [`uncertainty.Ellipsoid`][mofinopt.uncertainty.Ellipsoid]: Expected returns within an ellipsoid: ``(mu - mu0)' Q^-1 (mu - mu0) <= radius^2``.
- [`uncertainty.Ellipsoid.estimate`][mofinopt.uncertainty.Ellipsoid.estimate]: The ellipsoid around the sample mean of ``returns`` that holds the true mean with ``confidence``.
- [`uncertainty.UncertaintySet`][mofinopt.uncertainty.UncertaintySet]: A set of expected-return vectors around the estimate; build one with the names in this module.

## Planning over several periods

- [`multiperiod.optimize`][mofinopt.multiperiod.optimize]: Plan the portfolio over several periods at once (MOSEK Portfolio Cookbook, eq. 11.5).
- [`multiperiod.Period`][mofinopt.multiperiod.Period]: One period of a plan: what `mofinopt.optimize` would take, for that period's weights.
- [`multiperiod.Plan`][mofinopt.multiperiod.Plan]: The optimal holdings for every period of a plan.

## Scenario trees

- [`multiperiod.optimize_tree`][mofinopt.multiperiod.optimize_tree]: Plan a portfolio for every node of a scenario tree at once (stochastic programming with recourse).
- [`multiperiod.ScenarioTree`][mofinopt.multiperiod.ScenarioTree]: A scenario tree: nodes with parents, the returns that lead to them and their probabilities.
- [`multiperiod.ScenarioTree.from_stages`][mofinopt.multiperiod.ScenarioTree.from_stages]: A tree with the same branching at every node: stage ``t``'s outcomes follow each node of stage ``t - 1``.
- [`multiperiod.ScenarioTree.path_probabilities`][mofinopt.multiperiod.ScenarioTree.path_probabilities]: Each node's unconditional probability: the product of the conditional ones along its path.
- [`multiperiod.ExpectedWealth`][mofinopt.multiperiod.ExpectedWealth]: Maximise the expected terminal wealth ``sum_l pi_l W_l``.
- [`multiperiod.ExpectedLogWealth`][mofinopt.multiperiod.ExpectedLogWealth]: Maximise the expected log of terminal wealth ``sum_l pi_l log W_l``: growth-optimal (Kelly) over the tree.
- [`multiperiod.MeanCVaR`][mofinopt.multiperiod.MeanCVaR]: Maximise ``E[W] - risk_aversion * CVaR`` of the terminal loss ``W_0 - W``.
- [`multiperiod.MinimizeCVaR`][mofinopt.multiperiod.MinimizeCVaR]: Minimise the CVaR of the terminal loss ``W_0 - W`` over the leaves.
- [`multiperiod.MaxCVaR`][mofinopt.multiperiod.MaxCVaR]: Cap the CVaR of the terminal loss ``W_0 - W`` at ``limit`` (money, like the wealth).
- [`multiperiod.MinWealth`][mofinopt.multiperiod.MinWealth]: Require terminal wealth of at least ``floor`` at every leaf (a guaranteed minimum, or a liability).
- [`multiperiod.TreePlan`][mofinopt.multiperiod.TreePlan]: The optimal plan on a scenario tree.
- [`multiperiod.TreePlan.cvar`][mofinopt.multiperiod.TreePlan.cvar]: The CVaR of the terminal loss ``initial_wealth - W`` at ``confidence``, computed from the solution.
- [`multiperiod.NodeResult`][mofinopt.multiperiod.NodeResult]: The plan at one decision node.
- [`multiperiod.TreeObjective`][mofinopt.multiperiod.TreeObjective]: What a scenario-tree plan optimises: a function of terminal wealth.
- [`multiperiod.TreeLimit`][mofinopt.multiperiod.TreeLimit]: A limit on terminal wealth in a scenario-tree plan.

## Your own terms

- [`constraint.Custom`][mofinopt.constraint.Custom]: Add your own MOSEK Fusion constraints: ``function(context)`` runs once while the model is built.
- [`objective.Custom`][mofinopt.objective.Custom]: Optimise your own MOSEK Fusion expression: ``function(context)`` returns it.
- [`constraint.FusionContext`][mofinopt.constraint.FusionContext]: The MOSEK Fusion model being built, as handed to a ``constraint.Custom`` or ``objective.Custom`` function.
- [`constraint.FusionContext.align`][mofinopt.constraint.FusionContext.align]: Per-asset ``values`` (a mapping by label, every asset required, or an array) in `assets` order.
- [`constraint.Constraint`][mofinopt.constraint.Constraint]: A portfolio constraint; build one with the names in this module (or a risk model).
- [`objective.Objective`][mofinopt.objective.Objective]: What the optimiser aims for; build one with the names in this module.

## Errors

- [`errors.OptimizationError`][mofinopt.errors.OptimizationError]: The optimiser found no optimal portfolio (e.g. infeasible or unbounded constraints).
- [`errors.LicenseError`][mofinopt.errors.LicenseError]: MOSEK could not check out a license (missing, expired or invalid ``mosek.lic``).

## Cone-level functions

- [`portfolio.long_only_markowitz`][mofinopt.portfolio.long_only_markowitz]: Compute fully invested long-only mean-variance weights.
- [`factor.cash_neutral_factor_portfolio`][mofinopt.factor.cash_neutral_factor_portfolio]: Maximise expected return, cash-neutral, under a volatility and a leverage cap.
- [`factor.build_model`][mofinopt.factor.build_model]: Build (but do not solve) the Fusion model; see `cash_neutral_factor_portfolio`.
