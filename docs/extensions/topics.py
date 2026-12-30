# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""The API reference's "grouped by topic" page: which public name belongs to which topic.

``uv run python docs/extensions/topics.py`` writes ``docs/api/topics.md``, with a summary taken
from each docstring. ``tests/quality/test_api_reference.py`` checks that the page is up to date and that
no public name is missing.
"""

from __future__ import annotations

import inspect
import re
from operator import attrgetter
from pathlib import Path

import mofinopt

PAGE = Path(__file__).parents[1] / "api" / "topics.md"


def names(prefix: str, text: str) -> list[str]:
    """The words of ``text``, each with ``prefix`` in front."""
    return [prefix + word for word in text.split()]


SCENARIO = "risk.ScenarioRiskModel."

TOPICS: dict[str, list[str]] = {
    "Finding a portfolio": [
        "optimize",
        "frontier",
        "risk_budgeting",
        *names("optimizer.", "PortfolioResult Attribution"),
        "to_fusion",
    ],
    "Return and risk objectives": names(
        "objective.",
        "MaximizeReturn MinimizeRisk MeanVariance MeanVolatility MaximizeSharpe MaximizeDiversification "
        "MaximizeExpectedUtility MaximizeGrowth",
    ),
    "Tail risk objectives": names(
        "objective.",
        "MinimizeCVaR MeanCVaR MinimizeRobustCVaR MinimizeEVaR MinimizeEntropicRisk MinimizeWorstRealization",
    ),
    "Deviation and shortfall objectives": names(
        "objective.",
        "MinimizeSemiDeviation MeanSemiDeviation MinimizeLowerPartialMoment MeanLowerPartialMoment MinimizeGini "
        "MinimizeMAD MeanMAD MinimizeAlphaShortfall MeanAlphaShortfall MinimizeHuber",
    ),
    "Drawdown objectives": names(
        "objective.",
        "MinimizeMaxDrawdown MinimizeAverageDrawdown MinimizeCDaR MinimizeUlcerIndex MinimizeEDaR",
    ),
    "Tracking objectives": names(
        "objective.",
        "MinimizeTrackingError MinimizeActiveRisk MinimizeAbsoluteTrackingError MinimizeDownsideTrackingError",
    ),
    "Trading costs and penalties": names(
        "objective.", "TradingCost FixedTradingCost MarketImpact L1Penalty L2Penalty Penalty Penalized"
    ),
    "Budget and cash": names("constraint.", "FullyInvested Budget CashNeutral Cash SelfFinancing"),
    "Position limits": names("constraint.", "LongOnly PositionBounds MaxConcentration MaxTopHoldings"),
    "Leverage and turnover": names("constraint.", "MaxLeverage MaxShort Collateral GrossExposure MaxTurnover"),
    "Linear limits": names("constraint.", "MinReturn BetaBounds GroupLimits LinearConstraints"),
    "Counting positions and trades": names(
        "constraint.", "MaxPositions MinPosition MaxTrades MinTrade RoundLots RoundLots.lots"
    ),
    "Risk models": names(
        "risk.",
        "RiskModel SampleCovariance FactorRiskModel RobustFactorRiskModel ScenarioRiskModel GaussianMixture",
    ),
    "Risk of a portfolio": [
        *names("risk.RiskModel.", "covariance volatility variance risk_contributions tracking_error"),
        *names("risk.FactorRiskModel.", "factor_exposures factor_volatility specific_volatility"),
        "risk.RobustFactorRiskModel.worst_case_exposures",
        *names("risk.GaussianMixture.", "certainty_equivalent evar expected_returns"),
    ],
    "Risk limits": [
        *names("risk.RiskModel.", "max_volatility max_tracking_error"),
        *names("risk.FactorRiskModel.", "exposure_bounds max_factor_volatility max_specific_volatility"),
        "risk.GaussianMixture.max_evar",
    ],
    "Tail risk on scenarios": names(
        SCENARIO,
        "cvar max_cvar average_cvar max_average_cvar robust_cvar max_robust_cvar evar max_evar entropic_risk "
        "max_entropic_risk worst_realization max_worst_realization growth expected_returns",
    ),
    "Deviations and shortfalls on scenarios": names(
        SCENARIO,
        "semi_deviation max_semi_deviation lower_partial_moment max_lower_partial_moment gini max_gini mad max_mad "
        "alpha_shortfall max_alpha_shortfall huber max_huber absolute_tracking_error max_absolute_tracking_error "
        "downside_tracking_error max_downside_tracking_error",
    ),
    "Drawdowns on scenarios": names(
        SCENARIO,
        "drawdown max_drawdown average_drawdown max_average_drawdown cdar max_cdar ulcer_index max_ulcer_index "
        "edar max_edar",
    ),
    "Estimating a covariance": names(
        "estimate.",
        "sample ledoit_wolf oas nonlinear_shrinkage condition_regularized denoise detone gerber ewma iewma cm_iewma "
        "pca_factor_model nearest_psd ShrunkCovariance ConditionedCovariance CombinedCovariance",
    ),
    "Estimating expected returns": names(
        "estimate.", "ewma_mean james_stein jorion black_litterman implied_returns MeanEstimate"
    ),
    "Views on scenarios": names(
        "estimate.", "entropy_pooling mean_view variance_view probability_view View PosteriorScenarios"
    ),
    "Uncertain expected returns": names("uncertainty.", "Box Box.estimate Ellipsoid Ellipsoid.estimate UncertaintySet"),
    "Planning over several periods": names("multiperiod.", "optimize Period Plan"),
    "Scenario trees": names(
        "multiperiod.",
        "optimize_tree ScenarioTree ScenarioTree.from_stages ScenarioTree.path_probabilities ExpectedWealth "
        "ExpectedLogWealth MeanCVaR MinimizeCVaR MaxCVaR MinWealth TreePlan TreePlan.cvar NodeResult TreeObjective "
        "TreeLimit",
    ),
    "Your own terms": [
        "constraint.Custom",
        "objective.Custom",
        *names("constraint.", "FusionContext FusionContext.align Constraint"),
        "objective.Objective",
    ],
    "Errors": names("errors.", "OptimizationError LicenseError"),
    "Cone-level functions": [
        "portfolio.long_only_markowitz",
        *names("factor.", "cash_neutral_factor_portfolio build_model"),
    ],
}


def summary(name: str) -> str:
    """The first line of the docstring, with references such as ``:meth:`cvar``` as plain code."""
    first = (inspect.getdoc(attrgetter(name)(mofinopt)) or "").split("\n")[0]
    return re.sub(r":\w+:`~?([^`]+)`", r"`\1`", first)


def page() -> str:
    """The Markdown of the page."""
    lines = [
        "# Grouped by topic",
        "",
        "<!-- Written by docs/extensions/topics.py; change that file instead. -->",
        "",
        "Every function, class and method of moFinOpt by what it is for. Names without a module",
        "in front, such as `optimize`, come from `mofinopt` itself.",
    ]
    for topic, members in TOPICS.items():
        lines += ["", f"## {topic}", ""]
        lines += [f"- [`{name}`][mofinopt.{name}]: {summary(name)}" for name in members]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    PAGE.write_text(page(), encoding="utf-8")
