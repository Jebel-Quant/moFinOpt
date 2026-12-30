# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Drawdowns: the scenarios read as a time-ordered path (Modeling Cookbook, section 2.2.7)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import mosek.fusion as mf
import numpy as np
from numpy.typing import NDArray

from mofinopt._constraint import Constraint
from mofinopt._problem import Vector
from mofinopt.risk._scenario_checks import _confidence, _evar, _tail_mean
from mofinopt.risk._scenario_core import _ScenarioCore
from mofinopt.risk._scenario_limits import _MaxAverageDrawdown, _MaxCDaR, _MaxDrawdown, _MaxEDaR, _MaxUlcerIndex

if TYPE_CHECKING:
    from mofinopt._problem import Problem


class _DrawdownMeasures(_ScenarioCore):
    """The measures built on the gaps between the running maximum of the summed returns and the path."""

    def drawdown(self, weights: Vector) -> float:
        """Maximum drawdown of the cumulative return path ``x_k = sum_{s <= k} r_s' w``.

        The rows are read as consecutive periods in time order, and the path starts at
        ``x_0 = 0``, so a loss from the first period on counts. Returns are summed, not
        compounded, which keeps the limit linear (MOSEK Modeling Cookbook, section
        2.2.7). The scenario probabilities don't enter: a drawdown is a property of the
        path, not of the distribution.

        >>> from mofinopt import risk
        >>> model = risk.ScenarioRiskModel([[0.02, 0.00], [-0.03, 0.01], [-0.01, 0.00], [0.04, 0.01]])
        >>> round(model.drawdown([1.0, 0.0]), 4)
        0.04
        """
        return float(np.max(self._drawdowns(weights)))

    def max_drawdown(self, limit: float) -> Constraint:
        """Constraint: the portfolio's maximum drawdown (see :meth:`drawdown`) is at most ``limit`` (eq. 2.13).

        >>> from mofinopt import risk
        >>> model = risk.ScenarioRiskModel([[0.02, 0.01], [-0.03, 0.00], [0.01, -0.02]], assets=["a", "b"])
        >>> model.max_drawdown(0.1)
        ScenarioRiskModel.max_drawdown(0.1)
        >>> model.max_drawdown(-0.1)
        Traceback (most recent call last):
            ...
        ValueError: max_drawdown: limit must be positive
        """
        return _MaxDrawdown(self, limit)

    def _drawdowns(self, weights: Vector) -> NDArray[np.float64]:
        """The drawdown ``max_{j <= k} x_j - x_k`` of each period ``k = 1 .. T`` of the path (``x_0 = 0``)."""
        path = np.concatenate([[0.0], np.cumsum(self._portfolio_returns(weights))])
        return (np.maximum.accumulate(path) - path)[1:]

    def average_drawdown(self, weights: Vector) -> float:
        """Mean drawdown over the periods: the drawdowns of :meth:`drawdown`, averaged over ``k = 1 .. T``.

        Like :meth:`drawdown`, it reads the rows as a path and ignores the probabilities.

        >>> from mofinopt import risk
        >>> model = risk.ScenarioRiskModel([[0.02, 0.00], [-0.03, 0.01], [-0.01, 0.00], [0.04, 0.01]])
        >>> round(model.average_drawdown([1.0, 0.0]), 4)
        0.0175
        """
        return float(np.mean(self._drawdowns(weights)))

    def max_average_drawdown(self, limit: float) -> Constraint:
        """Constraint: the portfolio's mean drawdown (see :meth:`average_drawdown`) is at most ``limit``.

        >>> from mofinopt import risk
        >>> model = risk.ScenarioRiskModel([[0.02, 0.01], [-0.03, 0.00], [0.01, -0.02]], assets=["a", "b"])
        >>> model.max_average_drawdown(0.05)
        ScenarioRiskModel.max_average_drawdown(0.05)
        >>> model.max_average_drawdown(-0.05)
        Traceback (most recent call last):
            ...
        ValueError: max_average_drawdown: limit must be positive
        """
        return _MaxAverageDrawdown(self, limit)

    def cdar(self, weights: Vector, confidence: float = 0.95) -> float:
        """Conditional drawdown at risk: the mean of the worst ``1 - confidence`` of the periods' drawdowns.

        The CVaR (see :meth:`cvar`) of the drawdowns of :meth:`drawdown`, each period
        weighted ``1 / T`` (Chekhlov, Uryasev and Zabarankin 2005). It lies between
        :meth:`average_drawdown` (``confidence -> 0``) and :meth:`drawdown` (``1 -
        confidence <= 1 / T``).

        >>> from mofinopt import risk
        >>> model = risk.ScenarioRiskModel([[0.02, 0.00], [-0.03, 0.01], [-0.01, 0.00], [0.04, 0.01]])
        >>> round(model.cdar([1.0, 0.0], confidence=0.5), 4)
        0.035
        """
        level = _confidence("cdar", confidence)
        drawdowns = self._drawdowns(weights)
        return _tail_mean(drawdowns, np.full(drawdowns.size, 1.0 / drawdowns.size), level)

    def max_cdar(self, limit: float, confidence: float = 0.95) -> Constraint:
        """Constraint: the portfolio's CDaR (see :meth:`cdar`) is at most ``limit``.

        >>> from mofinopt import risk
        >>> model = risk.ScenarioRiskModel([[0.02, 0.01], [-0.03, 0.00], [0.01, -0.02]], assets=["a", "b"])
        >>> model.max_cdar(0.1, confidence=0.9)
        ScenarioRiskModel.max_cdar(0.1, confidence=0.9)
        >>> model.max_cdar(0.1, confidence=90)
        Traceback (most recent call last):
            ...
        ValueError: max_cdar: confidence must be between 0 and 1, got 90
        """
        return _MaxCDaR(self, limit, confidence)

    def ulcer_index(self, weights: Vector) -> float:
        """Ulcer index: the root mean square of the periods' drawdowns (see :meth:`average_drawdown`).

        >>> from mofinopt import risk
        >>> model = risk.ScenarioRiskModel([[0.02, 0.00], [-0.03, 0.01], [-0.01, 0.00], [0.04, 0.01]])
        >>> round(model.ulcer_index([1.0, 0.0]), 4)
        0.025
        """
        return float(np.sqrt(np.mean(self._drawdowns(weights) ** 2)))

    def max_ulcer_index(self, limit: float) -> Constraint:
        """Constraint: the portfolio's ulcer index (see :meth:`ulcer_index`) is at most ``limit``.

        >>> from mofinopt import risk
        >>> model = risk.ScenarioRiskModel([[0.02, 0.01], [-0.03, 0.00], [0.01, -0.02]], assets=["a", "b"])
        >>> model.max_ulcer_index(0.05)
        ScenarioRiskModel.max_ulcer_index(0.05)
        >>> model.max_ulcer_index(-0.05)
        Traceback (most recent call last):
            ...
        ValueError: max_ulcer_index: limit must be positive
        """
        return _MaxUlcerIndex(self, limit)

    def edar(self, weights: Vector, confidence: float = 0.95) -> float:
        """Entropic drawdown at risk: the EVaR (see :meth:`evar`) of the periods' drawdowns, each weighted ``1 / T``.

        It is never below :meth:`cdar` at the same confidence, nor above :meth:`drawdown`.

        It lies between the CDaR and the largest drawdown:

        >>> from mofinopt import risk
        >>> scenarios = [[0.02, 0.01], [-0.03, 0.00], [0.01, -0.02], [0.04, 0.01]]
        >>> model = risk.ScenarioRiskModel(scenarios, assets=["a", "b"])
        >>> round(model.edar({"a": 0.5, "b": 0.5}, confidence=0.5), 4)
        0.0182
        >>> round(model.cdar({"a": 0.5, "b": 0.5}, confidence=0.5), 4)
        0.0175
        >>> round(model.drawdown({"a": 0.5, "b": 0.5}), 4)
        0.02
        """
        level = _confidence("edar", confidence)
        drawdowns = self._drawdowns(weights)
        return _evar(drawdowns, np.full(drawdowns.size, 1.0 / drawdowns.size), level)

    def max_edar(self, limit: float, confidence: float = 0.95) -> Constraint:
        """Constraint: the portfolio's EDaR (see :meth:`edar`) is at most ``limit``.

        >>> from mofinopt import risk
        >>> model = risk.ScenarioRiskModel([[0.02, 0.01], [-0.03, 0.00], [0.01, -0.02]], assets=["a", "b"])
        >>> model.max_edar(0.1, confidence=0.9)
        ScenarioRiskModel.max_edar(0.1, confidence=0.9)
        >>> model.max_edar(0.1, confidence=90)
        Traceback (most recent call last):
            ...
        ValueError: max_edar: confidence must be between 0 and 1, got 90
        """
        return _MaxEDaR(self, limit, confidence)

    def _average_drawdown(self, problem: Problem) -> mf.Expression:
        """Upper bound on the mean drawdown, built once."""
        return problem.average_drawdown(self._scenarios)

    def _cdar(self, problem: Problem, confidence: float) -> mf.Expression:
        """Upper bound on the CDaR at ``confidence``, built once per level."""
        return problem.cdar(self._scenarios, confidence)

    def _ulcer_index(self, problem: Problem) -> mf.Variable:
        """Upper bound on the ulcer index, built once."""
        return problem.ulcer_index(self._scenarios)

    def _edar(self, problem: Problem, confidence: float) -> mf.Expression:
        """Upper bound on the EDaR at ``confidence``, built once per level."""
        return problem.edar(self._scenarios, confidence)

    def _drawdown(self, problem: Problem) -> mf.Variable:
        """Upper bound on the maximum drawdown, built once."""
        return problem.drawdown(self._scenarios)
