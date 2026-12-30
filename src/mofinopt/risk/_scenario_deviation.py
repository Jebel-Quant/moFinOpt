# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Deviations and shortfalls on return scenarios: from the mean, a target or a benchmark (ch. 7.4.3, 8.1)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import mosek.fusion as mf
import numpy as np
from numpy.typing import NDArray

from mofinopt._constraint import Constraint
from mofinopt._problem import Vector
from mofinopt.risk._scenario_checks import check_alpha, check_target, check_threshold
from mofinopt.risk._scenario_core import ScenarioCore
from mofinopt.risk._scenario_limits import (
    MaxAbsoluteTrackingError,
    MaxAlphaShortfall,
    MaxDownsideTrackingError,
    MaxGini,
    MaxHuber,
    MaxLowerPartialMoment,
    MaxMAD,
    MaxSemiDeviation,
)

if TYPE_CHECKING:
    from mofinopt._problem import Problem


class DeviationMeasures(ScenarioCore):
    """The measures of how far returns stray from a reference, on both sides or below it only."""

    def semi_deviation(self, weights: Vector, target: float | None = None) -> float:
        """Downside deviation ``sqrt(sum_k p_k max(tau - r_k' w, 0)^2)`` (Cookbook, section 8.1.2).

        Only returns below ``tau`` count: ``tau`` is ``target``, or the portfolio's mean
        return when ``target`` is ``None``. It is in units of return, like the
        volatility, and for scenarios symmetric about the mean it is the volatility
        divided by ``sqrt(2)``.

        >>> from mofinopt import risk
        >>> scenarios = [[0.02, 0.01], [-0.03, 0.00], [0.01, -0.02], [0.04, 0.01]]
        >>> model = risk.ScenarioRiskModel(scenarios, assets=["a", "b"])
        >>> round(model.semi_deviation({"a": 0.5, "b": 0.5}), 4)
        0.0112
        >>> round(model.semi_deviation({"a": 0.5, "b": 0.5}, target=0.0), 4)
        0.0079
        """
        tau = check_target("semi_deviation", target)
        returns = self._scenarios @ self._weights(weights)
        reference = self._probabilities @ returns if tau is None else tau
        shortfall = np.maximum(reference - returns, 0.0)
        return float(np.sqrt(self._probabilities @ shortfall**2))

    def max_semi_deviation(self, limit: float, target: float | None = None) -> Constraint:
        """Constraint: the portfolio's downside deviation (see :meth:`semi_deviation`) is at most ``limit``.

        >>> from mofinopt import risk
        >>> model = risk.ScenarioRiskModel([[0.02, 0.01], [-0.03, 0.00], [0.01, -0.02]], assets=["a", "b"])
        >>> model.max_semi_deviation(0.02, target=0.0)
        ScenarioRiskModel.max_semi_deviation(0.02, target=0.0)
        >>> model.max_semi_deviation(-0.02)
        Traceback (most recent call last):
            ...
        ValueError: max_semi_deviation: limit must be positive and finite
        """
        return MaxSemiDeviation(self, limit, target)

    def lower_partial_moment(self, weights: Vector, target: float | None = None) -> float:
        """First lower partial moment ``sum_s p_s max(tau - r_s' w, 0)`` (Cookbook, section 8.1.2).

        The expected shortfall below ``tau``: ``target``, or the portfolio's mean return
        when ``target`` is ``None``. Below the mean it is half the mean absolute
        deviation (see :meth:`mad`).

        >>> from mofinopt import risk
        >>> model = risk.ScenarioRiskModel([[0.02, 0.01], [-0.03, 0.00], [0.01, -0.02]])
        >>> round(model.lower_partial_moment([0.5, 0.5], target=0.0), 4)
        0.0067
        """
        tau = check_target("lower_partial_moment", target)
        returns = self._scenarios @ self._weights(weights)
        reference = self._probabilities @ returns if tau is None else tau
        return float(self._probabilities @ np.maximum(reference - returns, 0.0))

    def max_lower_partial_moment(self, limit: float, target: float | None = None) -> Constraint:
        """Constraint: the expected shortfall (see :meth:`lower_partial_moment`) is at most ``limit``.

        >>> from mofinopt import risk
        >>> model = risk.ScenarioRiskModel([[0.02, 0.01], [-0.03, 0.00], [0.01, -0.02]], assets=["a", "b"])
        >>> model.max_lower_partial_moment(0.01, target=0.0)
        ScenarioRiskModel.max_lower_partial_moment(0.01, target=0.0)
        >>> model.max_lower_partial_moment(-0.01)
        Traceback (most recent call last):
            ...
        ValueError: max_lower_partial_moment: limit must be positive and finite
        """
        return MaxLowerPartialMoment(self, limit, target)

    def gini(self, weights: Vector) -> float:
        """Gini mean difference ``sum_{s,k} p_s p_k |r_s' w - r_k' w|``: the expected gap between two draws.

        ``E|X - X'|`` for independent draws ``X``, ``X'`` of the portfolio return
        (Yitzhaki 1982), computed from the sorted returns. With equal probabilities it is
        ``(T - 1) / T`` times the unbiased ``sum_{s != k} |x_s - x_k| / (T (T - 1))`` that
        skfolio reports. Like the volatility, it is unchanged by a constant shift.

        >>> from mofinopt import risk
        >>> model = risk.ScenarioRiskModel([[0.02, 0.01], [-0.03, 0.00], [0.01, -0.02]])
        >>> round(model.gini([0.5, 0.5]), 4)
        0.0133
        """
        returns = self._scenarios @ self._weights(weights)
        order = np.argsort(returns, kind="stable")
        x, p = returns[order], self._probabilities[order]
        below = np.cumsum(p) - p
        return float(2.0 * np.sum(p * x * (2.0 * below + p - 1.0)))

    def max_gini(self, limit: float) -> Constraint:
        """Constraint: the portfolio's Gini mean difference (see :meth:`gini`) is at most ``limit``.

        Needs equally likely scenarios (``ValueError`` otherwise): the linear form sorts
        the scenario returns through a sorting network, ``O(T log^2 T)`` rows.

        >>> from mofinopt import risk
        >>> model = risk.ScenarioRiskModel([[0.02, 0.01], [-0.03, 0.00], [0.01, -0.02]], assets=["a", "b"])
        >>> model.max_gini(0.02)
        ScenarioRiskModel.max_gini(0.02)
        >>> model.max_gini(-0.02)
        Traceback (most recent call last):
            ...
        ValueError: max_gini: limit must be positive and finite
        """
        self._check_equally_likely("max_gini")
        return MaxGini(self, limit)

    def _lower_partial_moment(self, problem: Problem, target: float | None) -> mf.Expression:
        """Upper bound on the expected shortfall below ``target``, built once per target."""
        return problem.lower_partial_moment(self._scenarios, self._probabilities, target)

    def _gini(self, problem: Problem) -> mf.Expression:
        """Upper bound on the Gini mean difference, built once; needs equally likely scenarios."""
        self._check_equally_likely("gini")
        return problem.gini(self._scenarios)

    def _check_equally_likely(self, who: str) -> None:
        """Refuse unequal probabilities: the sorted (ordered weighted average) form needs ``1/T`` each."""
        if np.ptp(self._probabilities) > 1e-12 * float(np.max(self._probabilities)):
            msg = (
                f"{who}: optimising the Gini mean difference needs equally likely scenarios (the linear form "
                "sorts the scenario returns); gini(w) evaluates any probabilities"
            )
            raise ValueError(msg)

    def _semi_deviation(self, problem: Problem, target: float | None) -> mf.Variable:
        """Upper bound on the downside deviation below ``target``, built once per target."""
        return problem.semi_deviation(self._scenarios, self._probabilities, target)

    def mad(self, weights: Vector) -> float:
        """Mean absolute deviation ``sum_s p_s |y_s - p' y|`` of the portfolio return ``y = R w``.

        The deviation is from the mean (Konno and Yamazaki's L1 risk; MOSEK Portfolio
        Cookbook, section 8.1.1.3). For normal returns it is ``sqrt(2 / pi)`` times the
        volatility. The median-based variant is ``alpha_shortfall(w, alpha=0.5)``.

        >>> from mofinopt import risk
        >>> scenarios = [[0.02, 0.01], [-0.03, 0.00], [0.01, -0.02], [0.04, 0.01]]
        >>> model = risk.ScenarioRiskModel(scenarios, assets=["a", "b"])
        >>> round(model.mad({"a": 0.5, "b": 0.5}), 4)
        0.015
        """
        y = self._portfolio_returns(weights)
        p = self._probabilities
        return float(p @ np.abs(y - p @ y))

    def max_mad(self, limit: float) -> Constraint:
        """Constraint: the portfolio's mean absolute deviation (see :meth:`mad`) is at most ``limit``.

        >>> from mofinopt import risk
        >>> model = risk.ScenarioRiskModel([[0.02, 0.01], [-0.03, 0.00], [0.01, -0.02]], assets=["a", "b"])
        >>> model.max_mad(0.02)
        ScenarioRiskModel.max_mad(0.02)
        >>> model.max_mad(-0.02)
        Traceback (most recent call last):
            ...
        ValueError: max_mad: limit must be positive
        """
        return MaxMAD(self, limit)

    def _mad(self, problem: Problem) -> mf.Expression:
        """Upper bound on the mean absolute deviation, built once."""
        return problem.mad(self._scenarios - self._probabilities @ self._scenarios, self._probabilities)

    def alpha_shortfall(self, weights: Vector, alpha: float = 0.05) -> float:
        """The alpha-shortfall ``min_q E[alpha (y - q)^+ + (1 - alpha) (q - y)^+]`` of ``y = R w``.

        An asymmetric deviation (MOSEK Portfolio Cookbook, section 8.1.1.2): returns
        below the alpha-quantile ``q`` weigh ``(1 - alpha) / alpha`` times more than
        those above it. It equals ``alpha * (mean + CVaR at confidence 1 - alpha)``,
        the mean's distance from the worst ``alpha`` of outcomes; ``alpha = 0.5`` gives
        half the mean absolute deviation from the median.

        >>> from mofinopt import risk
        >>> scenarios = [[0.02, 0.01], [-0.03, 0.00], [0.01, -0.02], [0.04, 0.01]]
        >>> model = risk.ScenarioRiskModel(scenarios, assets=["a", "b"])
        >>> round(model.alpha_shortfall({"a": 0.5, "b": 0.5}, alpha=0.25), 4)
        0.005
        """
        level = check_alpha("alpha_shortfall", alpha)
        y = self._portfolio_returns(weights)
        order = np.argsort(y, kind="stable")
        y, p = y[order], self._probabilities[order]
        # The objective is convex and piecewise linear in q with kinks at the y_s, so
        # its minimum is at one of them: f(y_k) = alpha (E y - y_k) + sum_{s <= k} p_s (y_k - y_s).
        below = np.cumsum(p) * y - np.cumsum(p * y)
        return float(np.min(level * (p @ y - y) + below))

    def max_alpha_shortfall(self, limit: float, alpha: float = 0.05) -> Constraint:
        """Constraint: the portfolio's alpha-shortfall (see :meth:`alpha_shortfall`) is at most ``limit``.

        >>> from mofinopt import risk
        >>> model = risk.ScenarioRiskModel([[0.02, 0.01], [-0.03, 0.00], [0.01, -0.02]], assets=["a", "b"])
        >>> model.max_alpha_shortfall(0.03, alpha=0.1)
        ScenarioRiskModel.max_alpha_shortfall(0.03, alpha=0.1)
        >>> model.max_alpha_shortfall(0.03, alpha=10)
        Traceback (most recent call last):
            ...
        ValueError: max_alpha_shortfall: alpha must be between 0 and 1, got 10
        """
        return MaxAlphaShortfall(self, limit, alpha)

    def _alpha_shortfall(self, problem: Problem, alpha: float) -> mf.Expression:
        """Upper bound on the alpha-shortfall at ``alpha`` (cookbook eq. 8.4), built once per level."""
        return problem.alpha_shortfall(self._scenarios, self._probabilities, alpha)

    def huber(self, weights: Vector, threshold: float) -> float:
        """Huber risk ``min_q sum_s p_s h(y_s - q)`` of ``y = R w``.

        ``h(z) = z^2`` for ``|z| <= threshold`` and ``2 threshold |z| - threshold^2``
        beyond (MOSEK Portfolio Cookbook, section 8.1.1.4): the variance for small
        deviations, linear in the tails, so outlying scenarios weigh less. It is in
        units of squared return: when no scenario deviates from the mean by more than
        the threshold, it equals the variance.

        No return is further than 0.05 from the mean, so the Huber risk is the variance:

        >>> from mofinopt import risk
        >>> scenarios = [[0.02, 0.01], [-0.03, 0.00], [0.01, -0.02], [0.04, 0.01]]
        >>> model = risk.ScenarioRiskModel(scenarios, assets=["a", "b"])
        >>> round(1e4 * model.huber({"a": 0.5, "b": 0.5}, threshold=0.05), 2)
        2.5
        >>> round(1e4 * model.variance({"a": 0.5, "b": 0.5}), 2)
        2.5
        """
        c = check_threshold("huber", threshold)
        y = self._portfolio_returns(weights)
        p = self._probabilities
        # The objective is convex and differentiable in q; its derivative,
        # -2 sum_s p_s clip(y_s - q, -c, c), increases in q. Bisect for its zero.
        low, high = float(np.min(y)), float(np.max(y))
        for _ in range(200):
            q = 0.5 * (low + high)
            if p @ np.clip(y - q, -c, c) > 0:
                low = q
            else:
                high = q
        z = np.abs(y - 0.5 * (low + high))
        return float(p @ np.where(z <= c, z**2, 2 * c * z - c**2))

    def max_huber(self, limit: float, threshold: float) -> Constraint:
        """Constraint: the portfolio's Huber risk (see :meth:`huber`) is at most ``limit``.

        >>> from mofinopt import risk
        >>> model = risk.ScenarioRiskModel([[0.02, 0.01], [-0.03, 0.00], [0.01, -0.02]], assets=["a", "b"])
        >>> model.max_huber(0.01, threshold=0.02)
        ScenarioRiskModel.max_huber(0.01, threshold=0.02)
        >>> model.max_huber(0.01, threshold=0)
        Traceback (most recent call last):
            ...
        ValueError: max_huber: threshold must be positive and finite, got 0
        """
        return MaxHuber(self, limit, threshold)

    def _huber(self, problem: Problem, threshold: float) -> mf.Expression:
        """Upper bound on the Huber risk at ``threshold`` (cookbook eq. 8.8), built once per threshold."""
        return problem.huber(self._scenarios, self._probabilities, threshold)

    def absolute_tracking_error(self, weights: Vector, benchmark_weights: Vector) -> float:
        """Mean absolute active return ``sum_s p_s |r_s' (w - w_bm)|`` (Cookbook, section 7.4.3).

        A linear alternative to :meth:`tracking_error`, less sensitive to outlying
        scenarios. It is not demeaned: a constant gap to the benchmark counts in full.

        >>> from mofinopt import risk
        >>> model = risk.ScenarioRiskModel([[0.02, 0.00], [-0.02, 0.01]])
        >>> round(model.absolute_tracking_error([1.0, 0.0], [0.5, 0.5]), 4)
        0.0125
        """
        active = self._scenarios @ (self._weights(weights) - self._benchmark(benchmark_weights))
        return float(self._probabilities @ np.abs(active))

    def max_absolute_tracking_error(self, benchmark_weights: Vector, limit: float) -> Constraint:
        """Constraint: :meth:`absolute_tracking_error` is at most ``limit`` (Cookbook, eq. 7.3).

        >>> from mofinopt import risk
        >>> model = risk.ScenarioRiskModel([[0.02, 0.01], [-0.03, 0.00], [0.01, -0.02]], assets=["a", "b"])
        >>> model.max_absolute_tracking_error({"a": 0.6, "b": 0.4}, 0.01)
        ScenarioRiskModel.max_absolute_tracking_error(..., 0.01)
        >>> model.max_absolute_tracking_error({"a": 0.6, "b": 0.4}, -0.01)
        Traceback (most recent call last):
            ...
        ValueError: max_absolute_tracking_error: limit must be positive
        """
        return MaxAbsoluteTrackingError(self, benchmark_weights, limit)

    def downside_tracking_error(self, weights: Vector, benchmark_weights: Vector) -> float:
        """Expected shortfall below the benchmark ``sum_s p_s max(-r_s' (w - w_bm), 0)`` (Cookbook, section 7.4.3).

        The first lower partial moment of the active return: only scenarios in which
        the portfolio trails the benchmark count. For active returns symmetric about
        zero it is half the :meth:`absolute_tracking_error`.

        >>> from mofinopt import risk
        >>> scenarios = [[0.02, 0.01], [-0.03, 0.00], [0.01, -0.02], [0.04, 0.01]]
        >>> model = risk.ScenarioRiskModel(scenarios, assets=["a", "b"])
        >>> round(model.downside_tracking_error({"a": 1.0, "b": 0.0}, {"a": 0.5, "b": 0.5}), 5)
        0.00375
        """
        active = self._scenarios @ (self._weights(weights) - self._benchmark(benchmark_weights))
        return float(self._probabilities @ np.maximum(-active, 0.0))

    def max_downside_tracking_error(self, benchmark_weights: Vector, limit: float) -> Constraint:
        """Constraint: :meth:`downside_tracking_error` is at most ``limit`` (Cookbook, eq. 7.4).

        >>> from mofinopt import risk
        >>> model = risk.ScenarioRiskModel([[0.02, 0.01], [-0.03, 0.00], [0.01, -0.02]], assets=["a", "b"])
        >>> model.max_downside_tracking_error({"a": 0.6, "b": 0.4}, 0.01)
        ScenarioRiskModel.max_downside_tracking_error(..., 0.01)
        >>> model.max_downside_tracking_error({"a": 0.6, "b": 0.4}, -0.01)
        Traceback (most recent call last):
            ...
        ValueError: max_downside_tracking_error: limit must be positive
        """
        return MaxDownsideTrackingError(self, benchmark_weights, limit)

    def _absolute_tracking_error(self, problem: Problem, benchmark: NDArray[np.float64]) -> mf.Expression:
        """Upper bound on the mean absolute active return, built once per benchmark."""
        return problem.absolute_tracking_error(self._scenarios, self._probabilities, benchmark)

    def _downside_tracking_error(self, problem: Problem, benchmark: NDArray[np.float64]) -> mf.Expression:
        """Upper bound on the expected shortfall below the benchmark, built once per benchmark."""
        return problem.downside_tracking_error(self._scenarios, self._probabilities, benchmark)
