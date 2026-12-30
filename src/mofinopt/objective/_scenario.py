# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Objectives over a scenario risk model (CVaR, drawdowns, MAD, ...) or a Gaussian mixture."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import mosek.fusion as mf

from mofinopt.objective._base import Objective, check_benchmark
from mofinopt.risk import GaussianMixture, ScenarioRiskModel
from mofinopt.risk._scenario_checks import check_norm, check_radius

if TYPE_CHECKING:
    from mofinopt._problem import Problem, Vector


def _scenario_model(problem: Problem, who: str) -> ScenarioRiskModel:
    """``problem``'s risk model, which must be a ``risk.ScenarioRiskModel``."""
    model = problem.risk_model
    if not isinstance(model, ScenarioRiskModel):
        msg = f"{who} needs a risk.ScenarioRiskModel, got {type(model).__name__}"
        raise TypeError(msg)
    return model


def _scenario_cvar(problem: Problem, confidence: float, who: str) -> mf.Expression:
    """The CVaR bound of ``problem``'s scenario risk model; refuse any other risk model."""
    return _scenario_model(problem, who)._cvar(problem, confidence)


def _check_alpha(who: str, alpha: float) -> None:
    """Require an alpha-shortfall level strictly between 0 and 1."""
    if not 0 < alpha < 1:
        msg = f"{who}: alpha must be between 0 and 1, got {alpha!r}"
        raise ValueError(msg)


def _check_risk_aversion(who: str, risk_aversion: float) -> None:
    """Require a finite, non-negative risk aversion."""
    if not (risk_aversion >= 0 and math.isfinite(risk_aversion)):
        msg = f"{who}: risk_aversion must be finite and non-negative"
        raise ValueError(msg)


@dataclass(frozen=True, eq=False)
class MinimizeAbsoluteTrackingError(Objective):
    """Minimise the mean absolute active return ``sum_s p_s |r_s' (w - w_bm)|``.

    The linear tracking-error measure of MOSEK Portfolio Cookbook section 7.4.3 (eq.
    7.3), over the scenarios of a ``risk.ScenarioRiskModel`` (see its
    ``absolute_tracking_error``). ``benchmark_weights`` is a mapping from asset to
    benchmark weight (every asset required) or an array in asset order. With no other
    constraints the optimum is the benchmark itself. Cap it instead with
    ``model.max_absolute_tracking_error(benchmark_weights, limit)``.

    >>> from mofinopt import objective
    >>> objective.MinimizeAbsoluteTrackingError({"a": 0.6, "b": 0.4})
    MinimizeAbsoluteTrackingError(benchmark_weights={'a': 0.6, 'b': 0.4})
    >>> objective.MinimizeAbsoluteTrackingError({"a": 0.6, "b": float("nan")})
    Traceback (most recent call last):
        ...
    ValueError: MinimizeAbsoluteTrackingError: benchmark_weights must be a non-empty, finite vector
    """

    benchmark_weights: Vector

    def __post_init__(self) -> None:
        """Require finite benchmark weights, one per asset."""
        check_benchmark("MinimizeAbsoluteTrackingError", self.benchmark_weights)

    def _maximizes(self) -> bool:
        """Tracking error is minimised."""
        return False

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return the bound, which the minimisation makes exact."""
        model = _scenario_model(problem, "MinimizeAbsoluteTrackingError")
        benchmark = problem.align(self.benchmark_weights, "MinimizeAbsoluteTrackingError.benchmark_weights")
        return model._absolute_tracking_error(problem, benchmark)


@dataclass(frozen=True, eq=False)
class MinimizeDownsideTrackingError(Objective):
    """Minimise the expected shortfall below the benchmark ``sum_s p_s max(-r_s' (w - w_bm), 0)``.

    The lower-partial-moment tracking error of MOSEK Portfolio Cookbook section 7.4.3
    (eq. 7.4): only scenarios in which the portfolio trails the benchmark count. Needs
    a ``risk.ScenarioRiskModel`` (see its ``downside_tracking_error``); benchmark
    weights as for :class:`MinimizeAbsoluteTrackingError`. Cap it instead with
    ``model.max_downside_tracking_error(benchmark_weights, limit)``.

    >>> from mofinopt import objective
    >>> objective.MinimizeDownsideTrackingError({"a": 0.6, "b": 0.4})
    MinimizeDownsideTrackingError(benchmark_weights={'a': 0.6, 'b': 0.4})
    >>> objective.MinimizeDownsideTrackingError({"a": 0.6, "b": float("nan")})
    Traceback (most recent call last):
        ...
    ValueError: MinimizeDownsideTrackingError: benchmark_weights must be a non-empty, finite vector
    """

    benchmark_weights: Vector

    def __post_init__(self) -> None:
        """Require finite benchmark weights, one per asset."""
        check_benchmark("MinimizeDownsideTrackingError", self.benchmark_weights)

    def _maximizes(self) -> bool:
        """Tracking error is minimised."""
        return False

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return the bound, which the minimisation makes exact."""
        model = _scenario_model(problem, "MinimizeDownsideTrackingError")
        benchmark = problem.align(self.benchmark_weights, "MinimizeDownsideTrackingError.benchmark_weights")
        return model._downside_tracking_error(problem, benchmark)


@dataclass(frozen=True)
class MinimizeMAD(Objective):
    """Minimise the mean absolute deviation of the portfolio return (MOSEK Portfolio Cookbook, 8.1.1.3).

    The deviation is from the mean, over the scenarios of a ``risk.ScenarioRiskModel``
    (see its ``mad``). The problem is linear. Pair it with a budget, as with
    ``MinimizeRisk``.

    >>> from mofinopt import objective, risk
    >>> objective.MinimizeMAD()
    MinimizeMAD()
    >>> model = risk.ScenarioRiskModel([[0.02, 0.01], [-0.03, 0.00], [0.01, -0.02], [0.04, 0.01]])
    >>> round(model.mad([0.5, 0.5]), 4)  # what it minimises, here for equal weights
    0.015
    """

    def _maximizes(self) -> bool:
        """MAD is minimised."""
        return False

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return the MAD bound, which the minimisation makes exact."""
        return _scenario_model(problem, "MinimizeMAD")._mad(problem)


@dataclass(frozen=True, eq=False)
class MeanMAD(Objective):
    """Maximise ``mu' w - risk_aversion * MAD`` on a ``risk.ScenarioRiskModel``.

    Konno and Yamazaki's mean-absolute-deviation model. Both terms scale linearly
    with the weights, so pair it with a budget or leverage limit.

    >>> from mofinopt import objective
    >>> objective.MeanMAD({"a": 0.08, "b": 0.05}, risk_aversion=2.0)
    MeanMAD(expected_returns={'a': 0.08, 'b': 0.05}, risk_aversion=2.0)
    >>> objective.MeanMAD({"a": 0.08, "b": 0.05}, risk_aversion=-1.0)
    Traceback (most recent call last):
        ...
    ValueError: MeanMAD: risk_aversion must be finite and non-negative
    """

    expected_returns: Vector
    risk_aversion: float = 1.0

    def __post_init__(self) -> None:
        """Require a finite, non-negative risk aversion."""
        _check_risk_aversion("MeanMAD", self.risk_aversion)

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return ``mu' w - delta * mad_bound``; maximising makes the bound exact."""
        mu = problem.align(self.expected_returns, "expected_returns", finite=True)
        mad = _scenario_model(problem, "MeanMAD")._mad(problem)
        return mf.Expr.sub(problem.expected_return(mu), mf.Expr.mul(float(self.risk_aversion), mad))


@dataclass(frozen=True)
class MinimizeMaxDrawdown(Objective):
    """Minimise the maximum drawdown of the cumulative return path (MOSEK Modeling Cookbook, 2.2.7).

    The scenarios of a ``risk.ScenarioRiskModel`` are read as consecutive periods (see
    its ``drawdown``). The problem is linear. Pair it with a budget, as with
    ``MinimizeRisk``, and usually with ``constraint.MinReturn``: holding nothing has no
    drawdown.

    >>> from mofinopt import objective, risk
    >>> objective.MinimizeMaxDrawdown()
    MinimizeMaxDrawdown()
    >>> model = risk.ScenarioRiskModel([[0.02, 0.01], [-0.03, 0.00], [0.01, -0.02], [0.04, 0.01]])
    >>> round(model.drawdown([0.5, 0.5]), 4)  # what it minimises, here for equal weights
    0.02
    """

    def _maximizes(self) -> bool:
        """The drawdown is minimised."""
        return False

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return the drawdown bound, which the minimisation makes exact."""
        return _scenario_model(problem, "MinimizeMaxDrawdown")._drawdown(problem)


@dataclass(frozen=True)
class MinimizeAverageDrawdown(Objective):
    """Minimise the mean drawdown over the periods of the cumulative return path.

    Reads the scenarios of a ``risk.ScenarioRiskModel`` as a path, like
    ``MinimizeMaxDrawdown`` (see the model's ``average_drawdown``). Linear.

    >>> from mofinopt import objective, risk
    >>> objective.MinimizeAverageDrawdown()
    MinimizeAverageDrawdown()
    >>> model = risk.ScenarioRiskModel([[0.02, 0.01], [-0.03, 0.00], [0.01, -0.02], [0.04, 0.01]])
    >>> round(model.average_drawdown([0.5, 0.5]), 5)  # what it minimises, here for equal weights
    0.00875
    """

    def _maximizes(self) -> bool:
        """The drawdown is minimised."""
        return False

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return the mean-drawdown bound, which the minimisation makes exact."""
        return _scenario_model(problem, "MinimizeAverageDrawdown")._average_drawdown(problem)


@dataclass(frozen=True)
class MinimizeCDaR(Objective):
    """Minimise the conditional drawdown at risk: the mean of the worst ``1 - confidence`` of the drawdowns.

    Reads the scenarios of a ``risk.ScenarioRiskModel`` as a path (see the model's
    ``cdar``). Linear (Rockafellar-Uryasev on the drawdowns).

    >>> from mofinopt import objective
    >>> objective.MinimizeCDaR(confidence=0.9)
    MinimizeCDaR(confidence=0.9)
    >>> objective.MinimizeCDaR(confidence=90)
    Traceback (most recent call last):
        ...
    ValueError: MinimizeCDaR: confidence must be between 0 and 1, got 90
    """

    confidence: float = 0.95

    def __post_init__(self) -> None:
        """Require a confidence level in (0, 1)."""
        _check_confidence("MinimizeCDaR", self.confidence)

    def _maximizes(self) -> bool:
        """CDaR is minimised."""
        return False

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return the CDaR bound, which the minimisation makes exact."""
        return _scenario_model(problem, "MinimizeCDaR")._cdar(problem, self.confidence)


@dataclass(frozen=True)
class MinimizeUlcerIndex(Objective):
    """Minimise the ulcer index: the root mean square of the drawdowns (one quadratic cone).

    Reads the scenarios of a ``risk.ScenarioRiskModel`` as a path (see the model's
    ``ulcer_index``).

    >>> from mofinopt import objective, risk
    >>> objective.MinimizeUlcerIndex()
    MinimizeUlcerIndex()
    >>> model = risk.ScenarioRiskModel([[0.02, 0.01], [-0.03, 0.00], [0.01, -0.02], [0.04, 0.01]])
    >>> round(model.ulcer_index([0.5, 0.5]), 4)  # what it minimises, here for equal weights
    0.0125
    """

    def _maximizes(self) -> bool:
        """The ulcer index is minimised."""
        return False

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return the ulcer-index bound, which the minimisation makes exact."""
        return _scenario_model(problem, "MinimizeUlcerIndex")._ulcer_index(problem)


@dataclass(frozen=True)
class MinimizeEDaR(Objective):
    """Minimise the entropic drawdown at risk: the EVaR of the drawdowns (one exponential cone per period).

    Reads the scenarios of a ``risk.ScenarioRiskModel`` as a path (see the model's ``edar``).

    >>> from mofinopt import objective
    >>> objective.MinimizeEDaR(confidence=0.9)
    MinimizeEDaR(confidence=0.9)
    >>> objective.MinimizeEDaR(confidence=90)
    Traceback (most recent call last):
        ...
    ValueError: MinimizeEDaR: confidence must be between 0 and 1, got 90
    """

    confidence: float = 0.95

    def __post_init__(self) -> None:
        """Require a confidence level in (0, 1)."""
        _check_confidence("MinimizeEDaR", self.confidence)

    def _maximizes(self) -> bool:
        """EDaR is minimised."""
        return False

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return the EDaR bound, which the minimisation makes exact."""
        return _scenario_model(problem, "MinimizeEDaR")._edar(problem, self.confidence)


@dataclass(frozen=True)
class MinimizeAlphaShortfall(Objective):
    """Minimise the alpha-shortfall of the portfolio return (MOSEK Portfolio Cookbook, eq. 8.4).

    Needs a ``risk.ScenarioRiskModel`` (see its ``alpha_shortfall``). The problem is
    linear. ``alpha = 0.5`` minimises the mean absolute deviation from the median.

    >>> from mofinopt import objective
    >>> objective.MinimizeAlphaShortfall(alpha=0.1)
    MinimizeAlphaShortfall(alpha=0.1)
    >>> objective.MinimizeAlphaShortfall(alpha=10)
    Traceback (most recent call last):
        ...
    ValueError: MinimizeAlphaShortfall: alpha must be between 0 and 1, got 10
    """

    alpha: float = 0.05

    def __post_init__(self) -> None:
        """Require ``alpha`` in (0, 1)."""
        _check_alpha("MinimizeAlphaShortfall", self.alpha)

    def _maximizes(self) -> bool:
        """The shortfall is minimised."""
        return False

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return the alpha-shortfall bound, which the minimisation makes exact."""
        return _scenario_model(problem, "MinimizeAlphaShortfall")._alpha_shortfall(problem, self.alpha)


@dataclass(frozen=True, eq=False)
class MeanAlphaShortfall(Objective):
    """Maximise ``mu' w - risk_aversion * alpha-shortfall`` on a ``risk.ScenarioRiskModel``.

    Both terms scale linearly with the weights, so pair it with a budget or leverage
    limit.

    >>> from mofinopt import objective
    >>> objective.MeanAlphaShortfall({"a": 0.08, "b": 0.05}, risk_aversion=2.0, alpha=0.1)
    MeanAlphaShortfall(expected_returns={'a': 0.08, 'b': 0.05}, risk_aversion=2.0, alpha=0.1)
    >>> objective.MeanAlphaShortfall({"a": 0.08, "b": 0.05}, alpha=10)
    Traceback (most recent call last):
        ...
    ValueError: MeanAlphaShortfall: alpha must be between 0 and 1, got 10
    """

    expected_returns: Vector
    risk_aversion: float = 1.0
    alpha: float = 0.05

    def __post_init__(self) -> None:
        """Require a finite, non-negative risk aversion and ``alpha`` in (0, 1)."""
        _check_risk_aversion("MeanAlphaShortfall", self.risk_aversion)
        _check_alpha("MeanAlphaShortfall", self.alpha)

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return ``mu' w - delta * shortfall_bound``; maximising makes the bound exact."""
        mu = problem.align(self.expected_returns, "expected_returns", finite=True)
        shortfall = _scenario_model(problem, "MeanAlphaShortfall")._alpha_shortfall(problem, self.alpha)
        return mf.Expr.sub(problem.expected_return(mu), mf.Expr.mul(float(self.risk_aversion), shortfall))


@dataclass(frozen=True)
class MinimizeHuber(Objective):
    """Minimise the Huber risk of the portfolio return (MOSEK Portfolio Cookbook, eq. 8.8).

    Needs a ``risk.ScenarioRiskModel`` (see its ``huber``): squared deviations up to
    ``threshold``, linear beyond, so outlying scenarios weigh less than in the
    variance. A rotated quadratic cone plus linear constraints.

    >>> from mofinopt import objective
    >>> objective.MinimizeHuber(threshold=0.02)
    MinimizeHuber(threshold=0.02)
    >>> objective.MinimizeHuber(threshold=0)
    Traceback (most recent call last):
        ...
    ValueError: MinimizeHuber: threshold must be positive and finite, got 0
    """

    threshold: float

    def __post_init__(self) -> None:
        """Require a positive, finite threshold."""
        if not 0 < self.threshold < float("inf"):
            msg = f"MinimizeHuber: threshold must be positive and finite, got {self.threshold!r}"
            raise ValueError(msg)

    def _maximizes(self) -> bool:
        """Huber risk is minimised."""
        return False

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return the Huber bound, which the minimisation makes exact."""
        return _scenario_model(problem, "MinimizeHuber")._huber(problem, float(self.threshold))


def _evar_bound(problem: Problem, confidence: float, who: str) -> mf.Expression:
    """The EVaR bound of ``problem``'s risk model (scenarios or a Gaussian mixture); refuse any other."""
    model = problem.risk_model
    if not isinstance(model, ScenarioRiskModel | GaussianMixture):
        msg = f"{who} needs a risk.ScenarioRiskModel or a risk.GaussianMixture, got {type(model).__name__}"
        raise TypeError(msg)
    return model._evar(problem, confidence)


def _check_confidence(who: str, confidence: float) -> None:
    """Require a confidence level strictly between 0 and 1."""
    if not 0 < confidence < 1:
        msg = f"{who}: confidence must be between 0 and 1, got {confidence!r}"
        raise ValueError(msg)


@dataclass(frozen=True)
class MinimizeCVaR(Objective):
    """Minimise the conditional value at risk (MOSEK Portfolio Cookbook, eq. 8.14).

    The CVaR at ``confidence`` is the expected loss in the worst ``1 - confidence`` of
    the scenarios of a ``risk.ScenarioRiskModel``, which ``optimize`` must be given.
    The problem is linear (Rockafellar and Uryasev). Penalties added with ``+`` are in
    units of return.

    >>> from mofinopt import objective
    >>> objective.MinimizeCVaR(confidence=0.9)
    MinimizeCVaR(confidence=0.9)
    >>> objective.MinimizeCVaR(confidence=90)
    Traceback (most recent call last):
        ...
    ValueError: MinimizeCVaR: confidence must be between 0 and 1, got 90
    """

    confidence: float = 0.95

    def __post_init__(self) -> None:
        """Require a confidence level in (0, 1)."""
        _check_confidence("MinimizeCVaR", self.confidence)

    def _maximizes(self) -> bool:
        """CVaR is minimised."""
        return False

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return the Rockafellar-Uryasev bound, which the minimisation makes exact."""
        return _scenario_cvar(problem, self.confidence, "MinimizeCVaR")


@dataclass(frozen=True)
class MinimizeRobustCVaR(Objective):
    """Minimise the worst CVaR over a Wasserstein ball of ``radius`` around the scenarios.

    Distributionally robust CVaR (Mohajerin Esfahani and Kuhn 2018): the scenarios of a
    ``risk.ScenarioRiskModel`` are an estimate, and the portfolio is judged by the worst
    distribution within Wasserstein distance ``radius``, measured in ``norm`` (``"l1"``,
    ``"linf"`` or ``"l2"``). With unbounded returns that is the CVaR plus ``radius *
    ||w||_* / (1 - confidence)``, so the ball regularises the weights: in the dual norm
    ``max |w_i|`` for ``"l1"`` (an LP), ``sum |w_i|`` for ``"linf"`` (an LP), ``||w||``
    for ``"l2"`` (one quadratic cone). See ``ScenarioRiskModel.robust_cvar``.
    Penalties added with ``+`` are in units of return.

    >>> from mofinopt import objective
    >>> objective.MinimizeRobustCVaR(radius=0.001, norm="l2")
    MinimizeRobustCVaR(radius=0.001, confidence=0.95, norm='l2')
    >>> objective.MinimizeRobustCVaR(radius=0.001, norm="l3")
    Traceback (most recent call last):
        ...
    ValueError: MinimizeRobustCVaR: norm must be one of 'l1', 'linf', 'l2', got 'l3'
    """

    radius: float
    confidence: float = 0.95
    norm: str = "l1"

    def __post_init__(self) -> None:
        """Require a non-negative radius, a confidence level in (0, 1) and a known norm."""
        check_radius("MinimizeRobustCVaR", self.radius)
        _check_confidence("MinimizeRobustCVaR", self.confidence)
        check_norm("MinimizeRobustCVaR", self.norm)

    def _maximizes(self) -> bool:
        """The worst-case CVaR is minimised."""
        return False

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return the CVaR bound plus the scaled dual norm of the weights."""
        model = _scenario_model(problem, "MinimizeRobustCVaR")
        return model._robust_cvar(problem, self.confidence, float(self.radius), self.norm)


@dataclass(frozen=True)
class MinimizeEVaR(Objective):
    """Minimise the entropic value at risk (MOSEK Portfolio Cookbook, sections 8.2.3 and 8.3.2).

    The EVaR at ``confidence`` bounds the CVaR from above. It needs a risk model that
    knows its EVaR: a ``risk.ScenarioRiskModel`` (one exponential cone per scenario) or
    a ``risk.GaussianMixture`` (size grows with the number of components only, eq. 8.34).
    Penalties added with ``+`` are in units of return.

    >>> from mofinopt import objective
    >>> objective.MinimizeEVaR(confidence=0.9)
    MinimizeEVaR(confidence=0.9)
    >>> objective.MinimizeEVaR(confidence=90)
    Traceback (most recent call last):
        ...
    ValueError: MinimizeEVaR: confidence must be between 0 and 1, got 90
    """

    confidence: float = 0.95

    def __post_init__(self) -> None:
        """Require a confidence level in (0, 1)."""
        _check_confidence("MinimizeEVaR", self.confidence)

    def _maximizes(self) -> bool:
        """EVaR is minimised."""
        return False

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return the conic EVaR bound, which the minimisation makes exact."""
        return _evar_bound(problem, self.confidence, "MinimizeEVaR")


@dataclass(frozen=True, eq=False)
class MeanCVaR(Objective):
    """Maximise ``mu' w - risk_aversion * CVaR`` (MOSEK Portfolio Cookbook, eq. 8.37).

    Needs a ``risk.ScenarioRiskModel``. ``expected_returns`` is a mapping from asset
    to expected return or an array in asset order; ``model.expected_returns()`` gives
    the scenario means. As with :class:`MeanVolatility`, both terms scale linearly
    with the weights, so pair it with a budget or leverage limit.

    >>> from mofinopt import objective
    >>> objective.MeanCVaR({"a": 0.08, "b": 0.05}, risk_aversion=2.0, confidence=0.9)
    MeanCVaR(expected_returns={'a': 0.08, 'b': 0.05}, risk_aversion=2.0, confidence=0.9)
    >>> objective.MeanCVaR({"a": 0.08, "b": 0.05}, risk_aversion=-1.0)
    Traceback (most recent call last):
        ...
    ValueError: MeanCVaR: risk_aversion must be finite and non-negative
    """

    expected_returns: Vector
    risk_aversion: float = 1.0
    confidence: float = 0.95

    def __post_init__(self) -> None:
        """Require a finite, non-negative risk aversion and a confidence level in (0, 1)."""
        _check_risk_aversion("MeanCVaR", self.risk_aversion)
        _check_confidence("MeanCVaR", self.confidence)

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return ``mu' w - delta * cvar_bound``; maximising makes the bound exact."""
        mu = problem.align(self.expected_returns, "expected_returns", finite=True)
        cvar = _scenario_cvar(problem, self.confidence, "MeanCVaR")
        return mf.Expr.sub(problem.expected_return(mu), mf.Expr.mul(float(self.risk_aversion), cvar))


def _scenario_semi_deviation(problem: Problem, target: float | None, who: str) -> mf.Expression:
    """The downside-deviation bound of ``problem``'s scenario risk model; refuse any other risk model."""
    model = problem.risk_model
    if not isinstance(model, ScenarioRiskModel):
        msg = f"{who} needs a risk.ScenarioRiskModel, got {type(model).__name__}"
        raise TypeError(msg)
    return model._semi_deviation(problem, target)


def _check_target(who: str, target: float | None) -> None:
    """Require a finite target return, or ``None`` for the portfolio's mean."""
    if target is not None and not math.isfinite(target):
        msg = f"{who}: target must be a finite return or None (the portfolio mean), got {target!r}"
        raise ValueError(msg)


@dataclass(frozen=True)
class MinimizeSemiDeviation(Objective):
    """Minimise the downside deviation below ``target`` (MOSEK Portfolio Cookbook, section 8.1.2).

    Only scenario returns below ``target`` count, or below the portfolio's mean return
    when ``target`` is ``None``. Needs a ``risk.ScenarioRiskModel``; its
    ``semi_deviation(w, target)`` evaluates the result. A quadratic cone over the
    scenario shortfalls. Penalties added with ``+`` are in units of return.

    >>> from mofinopt import objective
    >>> objective.MinimizeSemiDeviation(target=0.0)
    MinimizeSemiDeviation(target=0.0)
    >>> objective.MinimizeSemiDeviation(target=float("nan"))
    Traceback (most recent call last):
        ...
    ValueError: MinimizeSemiDeviation: target must be a finite return or None (the portfolio mean), got nan
    """

    target: float | None = None

    def __post_init__(self) -> None:
        """Require a finite target or ``None``."""
        _check_target("MinimizeSemiDeviation", self.target)

    def _maximizes(self) -> bool:
        """The downside deviation is minimised."""
        return False

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return the bound on the downside deviation, which the minimisation makes exact."""
        return _scenario_semi_deviation(problem, self.target, "MinimizeSemiDeviation")


@dataclass(frozen=True, eq=False)
class MeanSemiDeviation(Objective):
    """Maximise ``mu' w - risk_aversion * downside deviation`` (MOSEK Portfolio Cookbook, section 8.1.2).

    The downside analogue of :class:`MeanVolatility`, with the same caveat: both terms
    scale linearly with the weights, so pair it with a budget or leverage limit.
    Needs a ``risk.ScenarioRiskModel``; ``target=None`` measures the shortfall below
    the portfolio's mean return.

    >>> from mofinopt import objective
    >>> objective.MeanSemiDeviation({"a": 0.08, "b": 0.05}, risk_aversion=2.0)
    MeanSemiDeviation(expected_returns={'a': 0.08, 'b': 0.05}, risk_aversion=2.0, target=None)
    >>> objective.MeanSemiDeviation({"a": 0.08, "b": 0.05}, risk_aversion=-1.0)
    Traceback (most recent call last):
        ...
    ValueError: MeanSemiDeviation: risk_aversion must be finite and non-negative
    """

    expected_returns: Vector
    risk_aversion: float = 1.0
    target: float | None = None

    def __post_init__(self) -> None:
        """Require a finite, non-negative risk aversion and a finite target or ``None``."""
        if not (self.risk_aversion >= 0 and math.isfinite(self.risk_aversion)):
            msg = "MeanSemiDeviation: risk_aversion must be finite and non-negative"
            raise ValueError(msg)
        _check_target("MeanSemiDeviation", self.target)

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return ``mu' w - delta * s``; maximising makes the bound ``s`` exact."""
        mu = problem.align(self.expected_returns, "expected_returns", finite=True)
        bound = _scenario_semi_deviation(problem, self.target, "MeanSemiDeviation")
        return mf.Expr.sub(problem.expected_return(mu), mf.Expr.mul(float(self.risk_aversion), bound))


@dataclass(frozen=True)
class MinimizeWorstRealization(Objective):
    """Minimise the worst scenario loss ``max_s -r_s' w`` (minimax; Young 1998).

    Needs a ``risk.ScenarioRiskModel``; its ``worst_realization(w)`` evaluates the
    result. Linear: one row per scenario. Pair it with a budget, as with ``MinimizeRisk``.

    >>> from mofinopt import objective, risk
    >>> objective.MinimizeWorstRealization()
    MinimizeWorstRealization()
    >>> model = risk.ScenarioRiskModel([[0.02, 0.01], [-0.03, 0.00], [0.01, -0.02], [0.04, 0.01]])
    >>> round(model.worst_realization([0.5, 0.5]), 4)  # what it minimises, here for equal weights
    0.015
    """

    def _maximizes(self) -> bool:
        """The worst loss is minimised."""
        return False

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return the worst-loss bound, which the minimisation makes exact."""
        return _scenario_model(problem, "MinimizeWorstRealization")._worst_realization(problem)


@dataclass(frozen=True)
class MinimizeLowerPartialMoment(Objective):
    """Minimise the expected shortfall below ``target`` (first lower partial moment; Cookbook, 8.1.2).

    ``sum_s p_s max(tau - r_s' w, 0)`` with ``tau = target``, or the portfolio's mean
    return when ``target`` is ``None``. Needs a ``risk.ScenarioRiskModel``; its
    ``lower_partial_moment(w, target)`` evaluates the result. Linear.

    >>> from mofinopt import objective
    >>> objective.MinimizeLowerPartialMoment(target=0.0)
    MinimizeLowerPartialMoment(target=0.0)
    >>> objective.MinimizeLowerPartialMoment(target=float("nan"))
    Traceback (most recent call last):
        ...
    ValueError: MinimizeLowerPartialMoment: target must be a finite return or None (the portfolio mean), got nan
    """

    target: float | None = None

    def __post_init__(self) -> None:
        """Require a finite target or ``None``."""
        _check_target("MinimizeLowerPartialMoment", self.target)

    def _maximizes(self) -> bool:
        """The expected shortfall is minimised."""
        return False

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return the expected-shortfall bound, which the minimisation makes exact."""
        model = _scenario_model(problem, "MinimizeLowerPartialMoment")
        return model._lower_partial_moment(problem, self.target)


@dataclass(frozen=True, eq=False)
class MeanLowerPartialMoment(Objective):
    """Maximise ``mu' w - risk_aversion * lower partial moment`` (Cookbook, section 8.1.2).

    The linear analogue of :class:`MeanSemiDeviation`, with the same caveat: both terms
    scale linearly with the weights, so pair it with a budget or leverage limit.
    Needs a ``risk.ScenarioRiskModel``; ``target=None`` measures the shortfall below
    the portfolio's mean return.

    >>> from mofinopt import objective
    >>> objective.MeanLowerPartialMoment({"a": 0.08, "b": 0.05}, risk_aversion=2.0, target=0.0)
    MeanLowerPartialMoment(expected_returns={'a': 0.08, 'b': 0.05}, risk_aversion=2.0, target=0.0)
    >>> objective.MeanLowerPartialMoment({"a": 0.08, "b": 0.05}, risk_aversion=-1.0)
    Traceback (most recent call last):
        ...
    ValueError: MeanLowerPartialMoment: risk_aversion must be finite and non-negative
    """

    expected_returns: Vector
    risk_aversion: float = 1.0
    target: float | None = None

    def __post_init__(self) -> None:
        """Require a finite, non-negative risk aversion and a finite target or ``None``."""
        _check_risk_aversion("MeanLowerPartialMoment", self.risk_aversion)
        _check_target("MeanLowerPartialMoment", self.target)

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return ``mu' w - delta * lpm``; maximising makes the bound exact."""
        mu = problem.align(self.expected_returns, "expected_returns", finite=True)
        model = _scenario_model(problem, "MeanLowerPartialMoment")
        bound = model._lower_partial_moment(problem, self.target)
        return mf.Expr.sub(problem.expected_return(mu), mf.Expr.mul(float(self.risk_aversion), bound))


@dataclass(frozen=True)
class MinimizeGini(Objective):
    """Minimise the Gini mean difference ``sum_{s,k} p_s p_k |r_s' w - r_k' w|`` of the portfolio return.

    Needs a ``risk.ScenarioRiskModel`` with equally likely scenarios (``ValueError``
    otherwise); its ``gini(w)`` evaluates the result. Linear: the sorted scenario returns
    through a relaxed sorting network, ``O(T log^2 T)`` rows. Pair it with a budget.

    >>> from mofinopt import objective, risk
    >>> objective.MinimizeGini()
    MinimizeGini()
    >>> model = risk.ScenarioRiskModel([[0.02, 0.01], [-0.03, 0.00], [0.01, -0.02], [0.04, 0.01]])
    >>> round(model.gini([0.5, 0.5]), 4)  # what it minimises, here for equal weights
    0.0175
    """

    def _maximizes(self) -> bool:
        """The Gini mean difference is minimised."""
        return False

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return the Gini bound, which the minimisation makes exact."""
        return _scenario_model(problem, "MinimizeGini")._gini(problem)


@dataclass(frozen=True)
class MaximizeGrowth(Objective):
    """Maximise the expected log growth ``sum_s p_s log(1 + r_s' w)`` (Kelly's criterion).

    The growth-optimal portfolio over the scenarios of a ``risk.ScenarioRiskModel``
    (see its ``growth``): simple returns, ``w`` the fractions of wealth held. One
    exponential cone per scenario, which also keeps the wealth ``1 + r_s' w`` of every
    scenario of positive probability non-negative: no position that can be wiped out
    is taken. With ``constraint.Cash`` the cash earns its rate in every scenario;
    without it, wealth not invested earns nothing. Penalties subtracted with ``-`` are
    in units of log return.

    With ``radius > 0`` it maximises the worst expected log growth over every
    distribution of log returns ``log(1 + r)`` within Wasserstein distance ``radius``
    of the scenarios, distances in ``norm`` (``"l1"``, ``"linf"`` or ``"l2"``): the
    Wasserstein-Kelly portfolio (Li 2023, arXiv:2302.13979), solved through its dual,
    one exponential cone per scenario and asset. Wealth is then ``sum_i w_i (1 + r_i)``,
    so it needs ``constraint.FullyInvested()`` (or ``Budget(1)``) and no
    ``constraint.Cash``; the weights come out non-negative. With ``"linf"`` the worst
    case shifts every log return down by ``radius``, so the portfolio is the nominal
    one and the growth ``radius`` lower; ``"l1"`` and ``"l2"`` diversify.

    >>> from mofinopt import objective
    >>> objective.MaximizeGrowth()
    MaximizeGrowth(radius=0.0, norm='l1')
    >>> objective.MaximizeGrowth(radius=0.001, norm="l2")
    MaximizeGrowth(radius=0.001, norm='l2')
    >>> objective.MaximizeGrowth(radius=-0.001)
    Traceback (most recent call last):
        ...
    ValueError: MaximizeGrowth: radius must be finite and non-negative, got -0.001
    """

    radius: float = 0.0
    norm: str = "l1"

    def __post_init__(self) -> None:
        """Require a non-negative radius and a known norm."""
        check_radius("MaximizeGrowth", self.radius)
        check_norm("MaximizeGrowth", self.norm)

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return the (worst-case) growth bound, which the maximisation makes exact."""
        model = _scenario_model(problem, "MaximizeGrowth")
        if self.radius == 0:
            return model._growth(problem)
        if problem.cash is not None or problem.budget_total != 1.0:
            msg = (
                "MaximizeGrowth with a radius needs constraint.FullyInvested() (or Budget(1)) and no "
                "constraint.Cash: the worst case perturbs the log returns of fully invested weights"
            )
            raise ValueError(msg)
        return model._robust_growth(problem, float(self.radius), self.norm)


@dataclass(frozen=True)
class MinimizeEntropicRisk(Objective):
    """Minimise the entropic risk ``(1 / risk_aversion) log sum_s p_s exp(-risk_aversion r_s' w)``.

    The certainty-equivalent loss under exponential utility, over the scenarios of a
    ``risk.ScenarioRiskModel`` (see its ``entropic_risk``); minimising it maximises the
    expected utility ``E[1 - exp(-risk_aversion r' w)]``. The risk aversion is fixed,
    unlike in ``MinimizeEVaR``, which optimises its own. One exponential cone per
    scenario. It weighs the mean and the tails together (about ``-mean + risk_aversion
    * variance / 2`` for small risk), so it needs no ``Mean*`` variant; pair it with a
    budget. Penalties added with ``+`` are in units of return.

    >>> from mofinopt import objective
    >>> objective.MinimizeEntropicRisk(risk_aversion=2.0)
    MinimizeEntropicRisk(risk_aversion=2.0)
    >>> objective.MinimizeEntropicRisk(risk_aversion=0)
    Traceback (most recent call last):
        ...
    ValueError: MinimizeEntropicRisk: risk_aversion must be positive and finite, got 0
    """

    risk_aversion: float = 1.0

    def __post_init__(self) -> None:
        """Require a positive, finite risk aversion."""
        if not 0 < self.risk_aversion < math.inf:
            msg = f"MinimizeEntropicRisk: risk_aversion must be positive and finite, got {self.risk_aversion!r}"
            raise ValueError(msg)

    def _maximizes(self) -> bool:
        """The entropic risk is minimised."""
        return False

    def _expression(self, problem: Problem) -> mf.Expression:
        """Return the entropic-risk bound, which the minimisation makes exact."""
        model = _scenario_model(problem, "MinimizeEntropicRisk")
        return model._entropic_risk(problem, float(self.risk_aversion))
