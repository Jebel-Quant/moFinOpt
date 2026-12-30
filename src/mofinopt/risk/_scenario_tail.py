# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Tail risk and utility on return scenarios: CVaR, EVaR, worst loss, entropic risk and growth (ch. 8.2)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import mosek.fusion as mf
import numpy as np
from numpy.typing import NDArray

from mofinopt._constraint import Constraint
from mofinopt._problem import Vector
from mofinopt.risk._scenario_checks import (
    check_confidence,
    check_norm,
    check_radius,
    check_risk_aversion,
    dual_norm,
    evar,
    tail_mean,
)
from mofinopt.risk._scenario_core import ScenarioCore
from mofinopt.risk._scenario_limits import MaxCVaR, MaxEntropicRisk, MaxEVaR, MaxRobustCVaR, MaxWorstRealization

if TYPE_CHECKING:
    from mofinopt._problem import Problem


class TailMeasures(ScenarioCore):
    """The measures that weigh the losses in the tail, or the whole return through a utility."""

    def cvar(self, weights: Vector, confidence: float = 0.95) -> float:
        """Conditional value at risk: the expected loss ``-r' w`` in the worst ``1 - confidence`` of outcomes.

        Losses are negative returns, so a positive CVaR is a loss. The tail holds
        exactly ``1 - confidence`` of probability: a scenario straddling the cut counts
        in part (Rockafellar and Uryasev's definition for discrete distributions).

        The average loss in the worst two of four equally likely scenarios:

        >>> from mofinopt import risk
        >>> scenarios = [[0.02, 0.01], [-0.03, 0.00], [0.01, -0.02], [0.04, 0.01]]
        >>> model = risk.ScenarioRiskModel(scenarios, assets=["a", "b"])
        >>> round(model.cvar({"a": 0.5, "b": 0.5}, confidence=0.5), 4)
        0.01
        """
        level = check_confidence("cvar", confidence)
        return tail_mean(-(self._scenarios @ self._weights(weights)), self._probabilities, level)

    def max_cvar(self, limit: float, confidence: float = 0.95) -> Constraint:
        """Constraint: the portfolio's CVaR (see :meth:`cvar`) is at most ``limit`` (Cookbook, eq. 8.15).

        Unlike the other limits, it may cap a portfolio optimised under a different risk
        model, as long as that model has the same assets (in any order): the rows are
        built on this model's own scenarios. So one problem can cap the CVaR on several
        scenario sets, say stressed periods, while its objective uses another model (#181).

        >>> from mofinopt import risk
        >>> model = risk.ScenarioRiskModel([[0.02, 0.01], [-0.03, 0.00], [0.01, -0.02]], assets=["a", "b"])
        >>> model.max_cvar(0.02, confidence=0.9)
        ScenarioRiskModel.max_cvar(0.02, confidence=0.9)
        >>> model.max_cvar(0.02, confidence=90)
        Traceback (most recent call last):
            ...
        ValueError: max_cvar: confidence must be between 0 and 1, got 90
        """
        return MaxCVaR(self, limit, confidence)

    def worst_realization(self, weights: Vector) -> float:
        """The worst loss ``max_s -r_s' w`` over the scenarios (minimax; Young 1998).

        Probabilities don't enter, only which scenarios are possible: a scenario of
        probability zero still counts. Negative when every scenario gains.

        >>> from mofinopt import risk
        >>> model = risk.ScenarioRiskModel([[0.02, 0.01], [-0.03, 0.00], [0.01, -0.02]])
        >>> round(model.worst_realization([0.5, 0.5]), 4)
        0.015
        """
        return float(np.max(-(self._scenarios @ self._weights(weights))))

    def max_worst_realization(self, limit: float) -> Constraint:
        """Constraint: the portfolio's worst loss (see :meth:`worst_realization`) is at most ``limit``.

        >>> from mofinopt import risk
        >>> model = risk.ScenarioRiskModel([[0.02, 0.01], [-0.03, 0.00], [0.01, -0.02]], assets=["a", "b"])
        >>> model.max_worst_realization(0.02)
        ScenarioRiskModel.max_worst_realization(0.02)
        >>> model.max_worst_realization(float("inf"))
        Traceback (most recent call last):
            ...
        ValueError: max_worst_realization: limit must be finite
        """
        return MaxWorstRealization(self, limit)

    def _worst_realization(self, problem: Problem) -> mf.Variable:
        """Upper bound on the worst loss, built once."""
        return problem.worst_realization(self._scenarios)

    def evar(self, weights: Vector, confidence: float = 0.95) -> float:
        """Entropic value at risk of the loss ``-r' w`` (MOSEK Portfolio Cookbook, section 8.2.3).

        ``EVaR = inf_{z > 0} z (log sum_s p_s exp(L_s / z) - log(1 - confidence))``, the
        tightest upper bound on the value at risk that the Chernoff inequality gives.
        It is never below :meth:`cvar`, and is at most the worst loss (its limit as
        ``z -> 0``). For normally distributed losses with mean ``m`` and standard
        deviation ``s`` it is ``m + s sqrt(-2 log(1 - confidence))``.

        >>> from mofinopt import risk
        >>> scenarios = [[0.02, 0.01], [-0.03, 0.00], [0.01, -0.02], [0.04, 0.01]]
        >>> model = risk.ScenarioRiskModel(scenarios, assets=["a", "b"])
        >>> round(model.evar({"a": 0.5, "b": 0.5}, confidence=0.5), 4)
        0.0116
        """
        level = check_confidence("evar", confidence)
        keep = self._probabilities > 0
        losses = -(self._scenarios[keep] @ self._weights(weights))
        return evar(losses, self._probabilities[keep], level)

    def max_evar(self, limit: float, confidence: float = 0.95) -> Constraint:
        """Constraint: the portfolio's EVaR (see :meth:`evar`) is at most ``limit``.

        >>> from mofinopt import risk
        >>> model = risk.ScenarioRiskModel([[0.02, 0.01], [-0.03, 0.00], [0.01, -0.02]], assets=["a", "b"])
        >>> model.max_evar(0.03, confidence=0.9)
        ScenarioRiskModel.max_evar(0.03, confidence=0.9)
        >>> model.max_evar(0.03, confidence=90)
        Traceback (most recent call last):
            ...
        ValueError: max_evar: confidence must be between 0 and 1, got 90
        """
        return MaxEVaR(self, limit, confidence)

    def _evar(self, problem: Problem, confidence: float) -> mf.Expression:
        """Upper bound on the EVaR at ``confidence`` (exponential cones), built once per level."""
        return problem.evar(self._scenarios, self._probabilities, confidence)

    def entropic_risk(self, weights: Vector, risk_aversion: float) -> float:
        """Entropic risk ``(1 / d) log sum_s p_s exp(-d r_s' w)`` of the portfolio return, ``d = risk_aversion``.

        The certainty-equivalent loss under exponential utility with risk aversion ``d``
        (Follmer and Schied): ``-1 / d`` times the log of the expected utility
        ``E[exp(-d r' w)]``. It lies between the mean loss (its limit as ``d -> 0``) and
        the worst loss (as ``d -> inf``); for normal returns with mean ``m`` and
        standard deviation ``s`` it is ``-m + d s^2 / 2``. Unlike :meth:`evar`, ``d`` is
        fixed rather than optimised. Scenarios of probability zero are left out.

        >>> from mofinopt import risk
        >>> scenarios = [[0.02, 0.01], [-0.03, 0.00], [0.01, -0.02], [0.04, 0.01]]
        >>> model = risk.ScenarioRiskModel(scenarios, assets=["a", "b"])
        >>> round(model.entropic_risk({"a": 0.5, "b": 0.5}, risk_aversion=20.0), 4)
        -0.0025
        """
        d = check_risk_aversion("entropic_risk", risk_aversion)
        keep = self._probabilities > 0
        exponents = -d * (self._scenarios[keep] @ self._weights(weights))
        top = float(np.max(exponents))
        return (top + float(np.log(self._probabilities[keep] @ np.exp(exponents - top)))) / d

    def max_entropic_risk(self, limit: float, risk_aversion: float) -> Constraint:
        """Constraint: the portfolio's entropic risk (see :meth:`entropic_risk`) is at most ``limit``.

        >>> from mofinopt import risk
        >>> model = risk.ScenarioRiskModel([[0.02, 0.01], [-0.03, 0.00], [0.01, -0.02]], assets=["a", "b"])
        >>> model.max_entropic_risk(0.01, risk_aversion=2.0)
        ScenarioRiskModel.max_entropic_risk(0.01, risk_aversion=2.0)
        >>> model.max_entropic_risk(0.01, risk_aversion=0)
        Traceback (most recent call last):
            ...
        ValueError: max_entropic_risk: risk_aversion must be positive and finite, got 0
        """
        return MaxEntropicRisk(self, limit, risk_aversion)

    def _entropic_risk(self, problem: Problem, risk_aversion: float) -> mf.Variable:
        """Upper bound on the entropic risk at ``risk_aversion`` (exponential cones), built once per level."""
        return problem.entropic_risk(self._scenarios, self._probabilities, risk_aversion)

    def growth(self, weights: Vector) -> float:
        """Expected log growth ``sum_s p_s log(1 + r_s' w)`` of the portfolio (Kelly's criterion).

        The scenario returns are simple returns and ``w`` the fractions of wealth held,
        the rest earning nothing. ``-inf`` when a scenario of positive probability
        loses all the wealth or more. Scenarios of probability zero are left out.

        >>> from mofinopt import risk
        >>> scenarios = [[0.02, 0.01], [-0.03, 0.00], [0.01, -0.02], [0.04, 0.01]]
        >>> model = risk.ScenarioRiskModel(scenarios, assets=["a", "b"])
        >>> round(model.growth({"a": 0.5, "b": 0.5}), 4)
        0.0049
        >>> model.growth({"a": 40.0, "b": 0.0})
        -inf
        """
        keep = self._probabilities > 0
        wealth = 1.0 + self._scenarios[keep] @ self._weights(weights)
        if not (wealth > 0).all():
            return float("-inf")
        return float(self._probabilities[keep] @ np.log(wealth))

    def _growth(self, problem: Problem) -> mf.Expression:
        """Lower bound on the expected log growth (exponential cones), built once."""
        return problem.growth(self._scenarios, self._probabilities)

    def _robust_growth(self, problem: Problem, radius: float, norm: str) -> mf.Expression:
        """Lower bound on the worst expected log growth over a Wasserstein ball on the log returns."""
        keep = self._probabilities > 0
        if not (self._scenarios[keep] > -1.0).all():
            msg = (
                "MaximizeGrowth: a radius needs every scenario return above -100% "
                "(the ball is on log returns, log(1 + r))"
            )
            raise ValueError(msg)
        return problem.robust_growth(np.log1p(self._scenarios), self._probabilities, radius, norm)

    def robust_cvar(self, weights: Vector, confidence: float = 0.95, *, radius: float, norm: str = "l1") -> float:
        """Worst CVaR over every distribution within Wasserstein distance ``radius`` of the scenarios.

        The distance moves probability between return vectors at a cost of the distance
        moved, measured in ``norm`` (``"l1"``, ``"linf"`` or ``"l2"``); the returns are
        unbounded. The worst case is then :meth:`cvar` plus ``radius * ||w||_* / (1 -
        confidence)``, ``||.||_*`` the dual norm: ``max |w_i|`` for ``"l1"``, ``sum |w_i|``
        for ``"linf"``, ``||w||`` for ``"l2"`` (Mohajerin Esfahani and Kuhn 2018,
        "Data-driven distributionally robust optimization using the Wasserstein metric",
        Math. Programming 171). A zero radius gives :meth:`cvar` back; a cash position
        is not perturbed.

        >>> from mofinopt import risk
        >>> scenarios = [[0.02, 0.01], [-0.03, 0.00], [0.01, -0.02], [0.04, 0.01]]
        >>> model = risk.ScenarioRiskModel(scenarios, assets=["a", "b"])
        >>> round(model.robust_cvar({"a": 0.5, "b": 0.5}, confidence=0.5, radius=0.0), 4)
        0.01
        >>> round(model.robust_cvar({"a": 0.5, "b": 0.5}, confidence=0.5, radius=0.01), 4)
        0.02
        """
        level = check_confidence("robust_cvar", confidence)
        size = check_radius("robust_cvar", radius)
        which = check_norm("robust_cvar", norm)
        w = self._weights(weights)
        return self.cvar(w, level) + size * dual_norm(w, which) / (1.0 - level)

    def max_robust_cvar(self, limit: float, confidence: float = 0.95, *, radius: float, norm: str = "l1") -> Constraint:
        """Constraint: the worst-case CVaR (see :meth:`robust_cvar`) is at most ``limit``.

        >>> from mofinopt import risk
        >>> model = risk.ScenarioRiskModel([[0.02, 0.01], [-0.03, 0.00], [0.01, -0.02]], assets=["a", "b"])
        >>> model.max_robust_cvar(0.03, radius=0.001, norm="l2")
        ScenarioRiskModel.max_robust_cvar(0.03, confidence=0.95, radius=0.001, norm='l2')
        >>> model.max_robust_cvar(0.03, radius=-0.001)
        Traceback (most recent call last):
            ...
        ValueError: max_robust_cvar: radius must be finite and non-negative, got -0.001
        """
        return MaxRobustCVaR(self, limit, confidence, radius, norm)

    def _robust_cvar(self, problem: Problem, confidence: float, radius: float, norm: str) -> mf.Expression:
        """Upper bound on the worst-case CVaR: the CVaR bound plus the scaled dual norm of the weights."""
        return problem.robust_cvar(self._scenarios, self._probabilities, confidence, radius, norm)

    def _cvar(self, problem: Problem, confidence: float, who: str = "max_cvar") -> mf.Expression:
        """Upper bound on the CVaR at ``confidence`` (Rockafellar-Uryasev), built once per level and model.

        On a problem optimising another model, the rows use this model's scenarios
        (columns in the problem's asset order) and variables of their own.
        """
        scenarios, source = self._scenarios_for(problem, who)
        return problem.cvar(scenarios, self._probabilities, confidence, source=source)

    def _scenarios_for(self, problem: Problem, who: str) -> tuple[NDArray[np.float64], str]:
        """The scenarios with columns in ``problem``'s asset order, and a cache tag for :meth:`Problem.cvar`.

        The optimised model's own scenarios have the empty tag, so its objectives and
        limits share variables; another model gets a tag of its own, and must have the
        same assets as the problem (``ValueError`` naming ``who`` otherwise).
        """
        if problem.risk_model is self:
            return self._scenarios, ""
        if len(self._assets) != len(problem.assets) or set(self._assets) != set(problem.assets):
            msg = (
                f"{who}: the scenario model's assets must match the optimised model's "
                f"({len(self._assets)} vs {len(problem.assets)} assets, or different labels)"
            )
            raise ValueError(msg)
        position = {asset: i for i, asset in enumerate(self._assets)}
        order = [position[asset] for asset in problem.assets]
        return self._scenarios[:, order], f"@{id(self)}"
