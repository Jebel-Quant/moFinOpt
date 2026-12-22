# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""``ScenarioRiskModel``: risk measured on return scenarios (CVaR, EVaR, MAD, drawdown, ...; ch. 7.4.3, 8)."""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Sequence
from typing import TYPE_CHECKING, cast

import mosek.fusion as mf
import numpy as np
from numpy.typing import ArrayLike, NDArray

from mofinopt._constraint import Constraint
from mofinopt._problem import Vector, labelled, labels
from mofinopt.risk._base import RiskModel, _MaxTrackingError, _MaxVolatility

if TYPE_CHECKING:
    from mofinopt._problem import Problem

if TYPE_CHECKING:
    from mofinopt.risk._mixture import GaussianMixture


def _target(name: str, target: float | None) -> float | None:
    """Require a finite target return, or ``None`` for the portfolio's mean."""
    if target is None:
        return None
    if not np.isfinite(target):
        msg = f"{name}: target must be a finite return or None (the portfolio mean), got {target!r}"
        raise ValueError(msg)
    return float(target)


def _confidence(name: str, confidence: float) -> float:
    """Require a confidence level strictly between 0 and 1."""
    if not 0 < confidence < 1:
        msg = f"{name}: confidence must be between 0 and 1, got {confidence!r}"
        raise ValueError(msg)
    return float(confidence)


#: The norms a Wasserstein ball around the scenarios can be measured in, and their duals on the weights.
WASSERSTEIN_NORMS = {"l1": "max", "linf": "sum", "l2": "l2"}


def _radius(name: str, radius: float) -> float:
    """Require a finite, non-negative Wasserstein radius."""
    if not 0 <= radius < float("inf"):
        msg = f"{name}: radius must be finite and non-negative, got {radius!r}"
        raise ValueError(msg)
    return float(radius)


def _norm(name: str, norm: str) -> str:
    """Require one of the norms in :data:`WASSERSTEIN_NORMS`."""
    if norm not in WASSERSTEIN_NORMS:
        msg = f"{name}: norm must be one of {', '.join(map(repr, WASSERSTEIN_NORMS))}, got {norm!r}"
        raise ValueError(msg)
    return norm


def _dual_norm(weights: NDArray[np.float64], norm: str) -> float:
    """The dual of ``norm`` applied to ``weights``: ``l1 -> max |w|``, ``linf -> sum |w|``, ``l2 -> ||w||``."""
    dual = WASSERSTEIN_NORMS[norm]
    if dual == "max":
        return float(np.max(np.abs(weights)))
    if dual == "sum":
        return float(np.sum(np.abs(weights)))
    return float(np.linalg.norm(weights))


def _alpha(name: str, alpha: float) -> float:
    """Require an alpha-shortfall level strictly between 0 and 1."""
    if not 0 < alpha < 1:
        msg = f"{name}: alpha must be between 0 and 1, got {alpha!r}"
        raise ValueError(msg)
    return float(alpha)


def _risk_aversion(name: str, risk_aversion: float) -> float:
    """Require a positive, finite risk aversion."""
    if not 0 < risk_aversion < float("inf"):
        msg = f"{name}: risk_aversion must be positive and finite, got {risk_aversion!r}"
        raise ValueError(msg)
    return float(risk_aversion)


def _threshold(name: str, threshold: float) -> float:
    """Require a positive, finite Huber threshold."""
    if not 0 < threshold < float("inf"):
        msg = f"{name}: threshold must be positive and finite, got {threshold!r}"
        raise ValueError(msg)
    return float(threshold)


class ScenarioRiskModel(RiskModel):
    """Risk from return scenarios: ``T`` joint outcomes of the ``n`` asset returns.

    The scenarios are the rows of a ``T x n`` array, each with a probability (equal if
    ``probabilities`` is omitted): a historical sample, a bootstrap or a Monte Carlo
    simulation. Like every risk model it has a covariance, here the
    probability-weighted scenario covariance, so ``objective.MinimizeRisk`` and
    :meth:`max_volatility` work as usual. It also knows the conditional value at risk
    (MOSEK Portfolio Cookbook, section 8.2.2): :meth:`cvar` evaluates it,
    :meth:`max_cvar` limits it, and ``objective.MinimizeCVaR`` and
    ``objective.MeanCVaR`` optimise it. Likewise the downside (semi-)deviation below a
    target return (section 8.1.2): :meth:`semi_deviation`, :meth:`max_semi_deviation`,
    ``objective.MinimizeSemiDeviation`` and ``objective.MeanSemiDeviation``. The deviation
    measures of section 8.1.1 work the same way: :meth:`mad` (mean absolute deviation),
    :meth:`alpha_shortfall` and :meth:`huber`, each with a ``max_*`` limit and
    ``objective.Minimize*`` objectives.
    Against a Wasserstein ball of distributions around the scenarios (Mohajerin Esfahani
    and Kuhn 2018), the worst-case CVaR is :meth:`robust_cvar`, with
    :meth:`max_robust_cvar` and ``objective.MinimizeRobustCVaR``.
    The entropic value at risk (section 8.2.3), an upper bound on the CVaR, works the same
    way: :meth:`evar`, :meth:`max_evar` and ``objective.MinimizeEVaR``; so does the
    entropic risk at a fixed risk aversion, :meth:`entropic_risk`,
    :meth:`max_entropic_risk` and ``objective.MinimizeEntropicRisk``.
    :meth:`growth` evaluates the expected log growth that ``objective.MaximizeGrowth``
    (Kelly's criterion) maximises.
    Against a benchmark, the linear tracking-error measures of section 7.4.3 are
    :meth:`absolute_tracking_error` and :meth:`downside_tracking_error`, each with a
    ``max_*`` limit and an ``objective.Minimize*`` objective.
    Read as a time-ordered path, the scenarios also give the maximum drawdown
    (MOSEK Modeling Cookbook, section 2.2.7): :meth:`drawdown`, :meth:`max_drawdown`
    and ``objective.MinimizeMaxDrawdown``. The rest of the drawdown family builds on the
    same running maxima: :meth:`average_drawdown`, :meth:`cdar` (conditional drawdown at
    risk), :meth:`ulcer_index` and :meth:`edar` (entropic drawdown at risk), each with a
    ``max_*`` limit and an ``objective.Minimize*`` objective.
    Three more measures complete the set: :meth:`worst_realization` (the minimax loss),
    :meth:`lower_partial_moment` (the expected shortfall below a target, section 8.1.2)
    and :meth:`gini` (the Gini mean difference), again each with a ``max_*`` limit and
    an ``objective.Minimize*`` objective.

    Args:
        scenarios: The ``T x n`` scenario returns, one row per scenario and one column
            per asset; finite.
        probabilities: ``T`` non-negative scenario probabilities adding up to one;
            ``1/T`` each if omitted.
        assets: Labels for the columns, e.g. tickers; ``0 .. n-1`` if omitted.

    >>> from mofinopt import risk
    >>> model = risk.ScenarioRiskModel([[0.02, 0.01], [-0.03, 0.00], [0.01, -0.02], [0.04, 0.01]])
    >>> round(model.cvar([0.5, 0.5], confidence=0.75), 4)
    0.015

    """

    def __init__(
        self,
        scenarios: ArrayLike,
        probabilities: ArrayLike | None = None,
        assets: Iterable[Hashable] | None = None,
    ) -> None:
        """Validate the scenarios and probabilities."""
        r = np.asarray(scenarios, dtype=np.float64)
        if r.ndim != 2 or 0 in r.shape:
            msg = f"ScenarioRiskModel: scenarios must be a non-empty T x n matrix, got shape {r.shape}"
            raise ValueError(msg)
        if not np.isfinite(r).all():
            msg = "ScenarioRiskModel: scenarios must be finite"
            raise ValueError(msg)
        t = r.shape[0]
        if probabilities is None:
            p = np.full(t, 1.0 / t)
        else:
            p = np.asarray(probabilities, dtype=np.float64)
            if p.shape != (t,):
                msg = f"ScenarioRiskModel: probabilities must have one entry per scenario ({t}), got shape {p.shape}"
                raise ValueError(msg)
            if not (np.isfinite(p).all() and (p >= 0).all() and abs(p.sum() - 1.0) <= 1e-9):
                msg = "ScenarioRiskModel: probabilities must be non-negative and add up to one"
                raise ValueError(msg)
        super().__init__(labels(assets, r.shape[1], "asset"))
        self._scenarios = r
        self._probabilities = p
        self._centred = np.sqrt(p)[:, None] * (r - p @ r)

    @property
    def scenarios(self) -> NDArray[np.float64]:
        """The ``T x n`` scenario returns (a copy), columns in :attr:`assets` order."""
        return self._scenarios.copy()

    @property
    def probabilities(self) -> NDArray[np.float64]:
        """The scenario probabilities (a copy)."""
        return self._probabilities.copy()

    def expected_returns(self) -> dict[Hashable, float]:
        """The probability-weighted mean return of each asset, ``p' R``."""
        return labelled(self._probabilities @ self._scenarios, self._assets)

    def covariance(self) -> NDArray[np.float64]:
        """The probability-weighted scenario covariance, ``sum_s p_s (r_s - m)(r_s - m)'``."""
        return self._centred.T @ self._centred

    def cvar(self, weights: Vector, confidence: float = 0.95) -> float:
        """Conditional value at risk: the expected loss ``-r' w`` in the worst ``1 - confidence`` of outcomes.

        Losses are negative returns, so a positive CVaR is a loss. The tail holds
        exactly ``1 - confidence`` of probability: a scenario straddling the cut counts
        in part (Rockafellar and Uryasev's definition for discrete distributions).
        """
        level = _confidence("cvar", confidence)
        return _tail_mean(-(self._scenarios @ self._weights(weights)), self._probabilities, level)

    def max_cvar(self, limit: float, confidence: float = 0.95) -> Constraint:
        """Constraint: the portfolio's CVaR (see :meth:`cvar`) is at most ``limit`` (Cookbook, eq. 8.15).

        Unlike the other limits, it may cap a portfolio optimised under a different risk
        model, as long as that model has the same assets (in any order): the rows are
        built on this model's own scenarios. So one problem can cap the CVaR on several
        scenario sets, say stressed periods, while its objective uses another model (#181).
        """
        return _MaxCVaR(self, limit, confidence)

    @staticmethod
    def average_cvar(
        models: Sequence[ScenarioRiskModel],
        weights: Vector,
        confidence: float = 0.95,
        coefficients: ArrayLike | None = None,
    ) -> float:
        """Weighted sum ``sum_k c_k CVaR_k(w)`` of the CVaRs (see :meth:`cvar`) on several scenario sets.

        ``coefficients`` ``c_k`` are non-negative, ``1 / K`` each if omitted (the plain
        average); they need not add up to one. Basel III's stressed market-risk term
        ``(l / 60) sum_s CVaR_s`` takes ``l / 60`` each.

        >>> from mofinopt import risk
        >>> calm = risk.ScenarioRiskModel([[0.01, 0.02], [0.00, -0.01]])
        >>> stressed = risk.ScenarioRiskModel([[-0.05, 0.01], [0.02, -0.04]])
        >>> round(risk.ScenarioRiskModel.average_cvar([calm, stressed], [0.5, 0.5], confidence=0.5), 4)
        0.0125
        """
        level = _confidence("average_cvar", confidence)
        sets, c = _scenario_sets("average_cvar", models, coefficients)
        return float(sum(ck * model.cvar(weights, level) for model, ck in zip(sets, c, strict=True)))

    @staticmethod
    def max_average_cvar(
        models: Sequence[ScenarioRiskModel],
        limit: float,
        confidence: float = 0.95,
        coefficients: ArrayLike | None = None,
    ) -> Constraint:
        """Constraint: :meth:`average_cvar` over ``models`` is at most ``limit``.

        One Rockafellar-Uryasev LP per scenario set, summed into a single limit row. Like
        :meth:`max_cvar`, it works with any optimised risk model whose assets match the
        sets' (Wen et al. 2013, *Asset Allocation under the Basel Accord Risk Measures*).
        """
        return _MaxAverageCVaR(models, limit, confidence, coefficients)

    def semi_deviation(self, weights: Vector, target: float | None = None) -> float:
        """Downside deviation ``sqrt(sum_k p_k max(tau - r_k' w, 0)^2)`` (Cookbook, section 8.1.2).

        Only returns below ``tau`` count: ``tau`` is ``target``, or the portfolio's mean
        return when ``target`` is ``None``. It is in units of return, like the
        volatility, and for scenarios symmetric about the mean it is the volatility
        divided by ``sqrt(2)``.
        """
        tau = _target("semi_deviation", target)
        returns = self._scenarios @ self._weights(weights)
        reference = self._probabilities @ returns if tau is None else tau
        shortfall = np.maximum(reference - returns, 0.0)
        return float(np.sqrt(self._probabilities @ shortfall**2))

    def max_semi_deviation(self, limit: float, target: float | None = None) -> Constraint:
        """Constraint: the portfolio's downside deviation (see :meth:`semi_deviation`) is at most ``limit``."""
        return _MaxSemiDeviation(self, limit, target)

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
        """Constraint: the portfolio's worst loss (see :meth:`worst_realization`) is at most ``limit``."""
        return _MaxWorstRealization(self, limit)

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
        tau = _target("lower_partial_moment", target)
        returns = self._scenarios @ self._weights(weights)
        reference = self._probabilities @ returns if tau is None else tau
        return float(self._probabilities @ np.maximum(reference - returns, 0.0))

    def max_lower_partial_moment(self, limit: float, target: float | None = None) -> Constraint:
        """Constraint: the expected shortfall (see :meth:`lower_partial_moment`) is at most ``limit``."""
        return _MaxLowerPartialMoment(self, limit, target)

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
        """
        self._check_equally_likely("max_gini")
        return _MaxGini(self, limit)

    def _worst_realization(self, problem: Problem) -> mf.Variable:
        """Upper bound on the worst loss, built once."""
        return problem.worst_realization(self._scenarios)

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

    def evar(self, weights: Vector, confidence: float = 0.95) -> float:
        """Entropic value at risk of the loss ``-r' w`` (MOSEK Portfolio Cookbook, section 8.2.3).

        ``EVaR = inf_{z > 0} z (log sum_s p_s exp(L_s / z) - log(1 - confidence))``, the
        tightest upper bound on the value at risk that the Chernoff inequality gives.
        It is never below :meth:`cvar`, and is at most the worst loss (its limit as
        ``z -> 0``). For normally distributed losses with mean ``m`` and standard
        deviation ``s`` it is ``m + s sqrt(-2 log(1 - confidence))``.
        """
        level = _confidence("evar", confidence)
        keep = self._probabilities > 0
        losses = -(self._scenarios[keep] @ self._weights(weights))
        return _evar(losses, self._probabilities[keep], level)

    def max_evar(self, limit: float, confidence: float = 0.95) -> Constraint:
        """Constraint: the portfolio's EVaR (see :meth:`evar`) is at most ``limit``."""
        return _MaxEVaR(self, limit, confidence)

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
        """
        d = _risk_aversion("entropic_risk", risk_aversion)
        keep = self._probabilities > 0
        exponents = -d * (self._scenarios[keep] @ self._weights(weights))
        top = float(np.max(exponents))
        return (top + float(np.log(self._probabilities[keep] @ np.exp(exponents - top)))) / d

    def max_entropic_risk(self, limit: float, risk_aversion: float) -> Constraint:
        """Constraint: the portfolio's entropic risk (see :meth:`entropic_risk`) is at most ``limit``."""
        return _MaxEntropicRisk(self, limit, risk_aversion)

    def _entropic_risk(self, problem: Problem, risk_aversion: float) -> mf.Variable:
        """Upper bound on the entropic risk at ``risk_aversion`` (exponential cones), built once per level."""
        return problem.entropic_risk(self._scenarios, self._probabilities, risk_aversion)

    def growth(self, weights: Vector) -> float:
        """Expected log growth ``sum_s p_s log(1 + r_s' w)`` of the portfolio (Kelly's criterion).

        The scenario returns are simple returns and ``w`` the fractions of wealth held,
        the rest earning nothing. ``-inf`` when a scenario of positive probability
        loses all the wealth or more. Scenarios of probability zero are left out.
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
        """
        level = _confidence("robust_cvar", confidence)
        size = _radius("robust_cvar", radius)
        which = _norm("robust_cvar", norm)
        w = self._weights(weights)
        return self.cvar(w, level) + size * _dual_norm(w, which) / (1.0 - level)

    def max_robust_cvar(self, limit: float, confidence: float = 0.95, *, radius: float, norm: str = "l1") -> Constraint:
        """Constraint: the worst-case CVaR (see :meth:`robust_cvar`) is at most ``limit``."""
        return _MaxRobustCVaR(self, limit, confidence, radius, norm)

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

    def _portfolio_returns(self, weights: Vector) -> NDArray[np.float64]:
        """The portfolio return ``r_s' w`` in every scenario."""
        return self._scenarios @ self._weights(weights)

    def mad(self, weights: Vector) -> float:
        """Mean absolute deviation ``sum_s p_s |y_s - p' y|`` of the portfolio return ``y = R w``.

        The deviation is from the mean (Konno and Yamazaki's L1 risk; MOSEK Portfolio
        Cookbook, section 8.1.1.3). For normal returns it is ``sqrt(2 / pi)`` times the
        volatility. The median-based variant is ``alpha_shortfall(w, alpha=0.5)``.
        """
        y = self._portfolio_returns(weights)
        p = self._probabilities
        return float(p @ np.abs(y - p @ y))

    def max_mad(self, limit: float) -> Constraint:
        """Constraint: the portfolio's mean absolute deviation (see :meth:`mad`) is at most ``limit``."""
        return _MaxMAD(self, limit)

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
        """
        level = _alpha("alpha_shortfall", alpha)
        y = self._portfolio_returns(weights)
        order = np.argsort(y, kind="stable")
        y, p = y[order], self._probabilities[order]
        # The objective is convex and piecewise linear in q with kinks at the y_s, so
        # its minimum is at one of them: f(y_k) = alpha (E y - y_k) + sum_{s <= k} p_s (y_k - y_s).
        below = np.cumsum(p) * y - np.cumsum(p * y)
        return float(np.min(level * (p @ y - y) + below))

    def max_alpha_shortfall(self, limit: float, alpha: float = 0.05) -> Constraint:
        """Constraint: the portfolio's alpha-shortfall (see :meth:`alpha_shortfall`) is at most ``limit``."""
        return _MaxAlphaShortfall(self, limit, alpha)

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
        """
        c = _threshold("huber", threshold)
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
        """Constraint: the portfolio's Huber risk (see :meth:`huber`) is at most ``limit``."""
        return _MaxHuber(self, limit, threshold)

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
        """Constraint: :meth:`absolute_tracking_error` is at most ``limit`` (Cookbook, eq. 7.3)."""
        return _MaxAbsoluteTrackingError(self, benchmark_weights, limit)

    def downside_tracking_error(self, weights: Vector, benchmark_weights: Vector) -> float:
        """Expected shortfall below the benchmark ``sum_s p_s max(-r_s' (w - w_bm), 0)`` (Cookbook, section 7.4.3).

        The first lower partial moment of the active return: only scenarios in which
        the portfolio trails the benchmark count. For active returns symmetric about
        zero it is half the :meth:`absolute_tracking_error`.
        """
        active = self._scenarios @ (self._weights(weights) - self._benchmark(benchmark_weights))
        return float(self._probabilities @ np.maximum(-active, 0.0))

    def max_downside_tracking_error(self, benchmark_weights: Vector, limit: float) -> Constraint:
        """Constraint: :meth:`downside_tracking_error` is at most ``limit`` (Cookbook, eq. 7.4)."""
        return _MaxDownsideTrackingError(self, benchmark_weights, limit)

    def _absolute_tracking_error(self, problem: Problem, benchmark: NDArray[np.float64]) -> mf.Expression:
        """Upper bound on the mean absolute active return, built once per benchmark."""
        return problem.absolute_tracking_error(self._scenarios, self._probabilities, benchmark)

    def _downside_tracking_error(self, problem: Problem, benchmark: NDArray[np.float64]) -> mf.Expression:
        """Upper bound on the expected shortfall below the benchmark, built once per benchmark."""
        return problem.downside_tracking_error(self._scenarios, self._probabilities, benchmark)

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
        """Constraint: the portfolio's maximum drawdown (see :meth:`drawdown`) is at most ``limit`` (eq. 2.13)."""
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
        """Constraint: the portfolio's mean drawdown (see :meth:`average_drawdown`) is at most ``limit``."""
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
        """Constraint: the portfolio's CDaR (see :meth:`cdar`) is at most ``limit``."""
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
        """Constraint: the portfolio's ulcer index (see :meth:`ulcer_index`) is at most ``limit``."""
        return _MaxUlcerIndex(self, limit)

    def edar(self, weights: Vector, confidence: float = 0.95) -> float:
        """Entropic drawdown at risk: the EVaR (see :meth:`evar`) of the periods' drawdowns, each weighted ``1 / T``.

        It is never below :meth:`cdar` at the same confidence, nor above :meth:`drawdown`.
        """
        level = _confidence("edar", confidence)
        drawdowns = self._drawdowns(weights)
        return _evar(drawdowns, np.full(drawdowns.size, 1.0 / drawdowns.size), level)

    def max_edar(self, limit: float, confidence: float = 0.95) -> Constraint:
        """Constraint: the portfolio's EDaR (see :meth:`edar`) is at most ``limit``."""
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

    def _risk_vector(self, problem: Problem) -> mf.Expression:
        """``diag(sqrt(p)) (R - m) w``, whose norm is the scenario volatility."""
        return mf.Expr.mul(mf.Matrix.dense(self._centred), problem.weights)

    def _active_risk_vector(self, problem: Problem, benchmark: NDArray[np.float64]) -> mf.Expression:
        """``diag(sqrt(p)) (R - m) (w - w_bm)``."""
        return mf.Expr.mul(mf.Matrix.dense(self._centred), mf.Expr.sub(problem.weights, benchmark))


class _MaxAbsoluteTrackingError(_MaxTrackingError):
    """``mean absolute active return <= limit``, bound to the scenario model that created it."""

    _name = "max_absolute_tracking_error"

    def _apply(self, problem: Problem) -> None:
        """Cap the bound; refuse a limit made by a different model."""
        self._check_model(problem)
        bound = cast("ScenarioRiskModel", self.model)._absolute_tracking_error(problem, self.benchmark)
        problem.limit(bound, mf.Domain.lessThan(self.limit), "upper")


class _MaxDownsideTrackingError(_MaxTrackingError):
    """``expected shortfall below the benchmark <= limit``, bound to the scenario model that created it."""

    _name = "max_downside_tracking_error"

    def _apply(self, problem: Problem) -> None:
        """Cap the bound; refuse a limit made by a different model."""
        self._check_model(problem)
        bound = cast("ScenarioRiskModel", self.model)._downside_tracking_error(problem, self.benchmark)
        problem.limit(bound, mf.Domain.lessThan(self.limit), "upper")


class _MaxDrawdown(_MaxVolatility):
    """``maximum drawdown <= limit``, bound to the scenario model that created it."""

    _name = "max_drawdown"

    def _apply(self, problem: Problem) -> None:
        """Cap the drawdown bound; refuse a limit made by a different model."""
        self._check_model(problem)
        drawdown = cast("ScenarioRiskModel", self.model)._drawdown(problem)
        problem.limit(drawdown, mf.Domain.lessThan(float(self.limit)), "upper")


class _MaxMAD(_MaxVolatility):
    """``MAD <= limit``, bound to the scenario model that created it."""

    _name = "max_mad"

    def _apply(self, problem: Problem) -> None:
        """Cap the MAD bound; refuse a limit made by a different model."""
        self._check_model(problem)
        mad = cast("ScenarioRiskModel", self.model)._mad(problem)
        problem.limit(mad, mf.Domain.lessThan(float(self.limit)), "upper")


class _MaxAlphaShortfall(_MaxVolatility):
    """``alpha-shortfall <= limit`` at a level ``alpha``, bound to the scenario model that created it."""

    _name = "max_alpha_shortfall"

    def __init__(self, model: ScenarioRiskModel, limit: float, alpha: float) -> None:
        """Require a positive limit and ``alpha`` in (0, 1)."""
        super().__init__(model, limit)
        self.alpha = _alpha("max_alpha_shortfall", alpha)

    def __repr__(self) -> str:
        """Read like the call that made it."""
        return f"ScenarioRiskModel.max_alpha_shortfall({self.limit!r}, alpha={self.alpha!r})"

    def _apply(self, problem: Problem) -> None:
        """Cap the alpha-shortfall bound; refuse a limit made by a different model."""
        self._check_model(problem)
        bound = cast("ScenarioRiskModel", self.model)._alpha_shortfall(problem, self.alpha)
        problem.limit(bound, mf.Domain.lessThan(self.limit), "upper")


class _MaxHuber(_MaxVolatility):
    """``Huber risk <= limit`` at a threshold, bound to the scenario model that created it."""

    _name = "max_huber"

    def __init__(self, model: ScenarioRiskModel, limit: float, threshold: float) -> None:
        """Require a positive limit and a positive, finite threshold."""
        super().__init__(model, limit)
        self.threshold = _threshold("max_huber", threshold)

    def __repr__(self) -> str:
        """Read like the call that made it."""
        return f"ScenarioRiskModel.max_huber({self.limit!r}, threshold={self.threshold!r})"

    def _apply(self, problem: Problem) -> None:
        """Cap the Huber bound; refuse a limit made by a different model."""
        self._check_model(problem)
        bound = cast("ScenarioRiskModel", self.model)._huber(problem, self.threshold)
        problem.limit(bound, mf.Domain.lessThan(self.limit), "upper")


class _MaxAverageDrawdown(_MaxVolatility):
    """``mean drawdown <= limit``, bound to the scenario model that created it."""

    _name = "max_average_drawdown"

    def _apply(self, problem: Problem) -> None:
        """Cap the mean-drawdown bound; refuse a limit made by a different model."""
        self._check_model(problem)
        bound = cast("ScenarioRiskModel", self.model)._average_drawdown(problem)
        problem.limit(bound, mf.Domain.lessThan(self.limit), "upper")


class _MaxUlcerIndex(_MaxVolatility):
    """``ulcer index <= limit``, bound to the scenario model that created it."""

    _name = "max_ulcer_index"

    def _apply(self, problem: Problem) -> None:
        """Cap the ulcer-index bound; refuse a limit made by a different model."""
        self._check_model(problem)
        bound = cast("ScenarioRiskModel", self.model)._ulcer_index(problem)
        problem.limit(bound, mf.Domain.lessThan(self.limit), "upper")


class _MaxDrawdownAtRisk(_MaxVolatility):
    """``CDaR <= limit`` or ``EDaR <= limit`` at a confidence level, bound to the scenario model."""

    def __init__(self, model: ScenarioRiskModel, limit: float, confidence: float) -> None:
        """Require a positive limit (drawdowns are never negative) and a confidence level in (0, 1)."""
        super().__init__(model, limit)
        self.confidence = _confidence(self._name, confidence)

    def __repr__(self) -> str:
        """Read like the call that made it."""
        return f"ScenarioRiskModel.{self._name}({self.limit!r}, confidence={self.confidence!r})"

    #: The model's builder for the bound this limit caps.
    _builder = "_cdar"

    def _apply(self, problem: Problem) -> None:
        """Cap the bound; refuse a limit made by a different model."""
        self._check_model(problem)
        bound = getattr(self.model, self._builder)(problem, self.confidence)
        problem.limit(bound, mf.Domain.lessThan(self.limit), "upper")


class _MaxCDaR(_MaxDrawdownAtRisk):
    """``CDaR <= limit`` at a confidence level."""

    _name = "max_cdar"
    _builder = "_cdar"


class _MaxEDaR(_MaxDrawdownAtRisk):
    """``EDaR <= limit`` at a confidence level."""

    _name = "max_edar"
    _builder = "_edar"


class _MaxWorstRealization(_MaxVolatility):
    """``worst loss <= limit``, bound to the scenario model that created it."""

    _name = "max_worst_realization"

    def __init__(self, model: ScenarioRiskModel, limit: float) -> None:
        """Require a finite limit; it may be negative (every scenario must then gain)."""
        if not np.isfinite(limit):
            msg = "max_worst_realization: limit must be finite"
            raise ValueError(msg)
        self.model = model
        self.limit = float(limit)

    def _apply(self, problem: Problem) -> None:
        """Cap the worst-loss bound; refuse a limit made by a different model."""
        self._check_model(problem)
        bound = cast("ScenarioRiskModel", self.model)._worst_realization(problem)
        problem.limit(bound, mf.Domain.lessThan(self.limit), "upper")


class _MaxLowerPartialMoment(_MaxVolatility):
    """``expected shortfall below a target <= limit``, bound to the scenario model that created it."""

    _name = "max_lower_partial_moment"

    def __init__(self, model: ScenarioRiskModel, limit: float, target: float | None) -> None:
        """Require a positive, finite limit and a finite target (or ``None``)."""
        if not (limit > 0 and np.isfinite(limit)):
            msg = "max_lower_partial_moment: limit must be positive and finite"
            raise ValueError(msg)
        self.model = model
        self.limit = float(limit)
        self.target = _target("max_lower_partial_moment", target)

    def __repr__(self) -> str:
        """Read like the call that made it."""
        return f"ScenarioRiskModel.max_lower_partial_moment({self.limit!r}, target={self.target!r})"

    def _apply(self, problem: Problem) -> None:
        """Cap the expected shortfall; refuse a limit made by a different model."""
        self._check_model(problem)
        bound = cast("ScenarioRiskModel", self.model)._lower_partial_moment(problem, self.target)
        problem.limit(bound, mf.Domain.lessThan(self.limit), "upper")


class _MaxGini(_MaxVolatility):
    """``Gini mean difference <= limit``, bound to the scenario model that created it."""

    _name = "max_gini"

    def __init__(self, model: ScenarioRiskModel, limit: float) -> None:
        """Require a positive, finite limit."""
        if not (limit > 0 and np.isfinite(limit)):
            msg = "max_gini: limit must be positive and finite"
            raise ValueError(msg)
        self.model = model
        self.limit = float(limit)

    def _apply(self, problem: Problem) -> None:
        """Cap the Gini bound; refuse a limit made by a different model."""
        self._check_model(problem)
        bound = cast("ScenarioRiskModel", self.model)._gini(problem)
        problem.limit(bound, mf.Domain.lessThan(self.limit), "upper")


def _tail_mean(losses: NDArray[np.float64], p: NDArray[np.float64], confidence: float) -> float:
    """Mean of ``losses`` over their worst ``1 - confidence`` of probability ``p``.

    A loss straddling the cut counts in part (Rockafellar and Uryasev's definition for
    discrete distributions).
    """
    order = np.argsort(-losses, kind="stable")
    q = p[order]
    before = np.cumsum(q) - q
    tail = 1.0 - confidence
    taken = np.clip(tail - before, 0.0, q)
    return float(taken @ losses[order] / tail)


def _evar(losses: NDArray[np.float64], p: NDArray[np.float64], confidence: float) -> float:
    """``min_{z > 0} z (log sum_s p_s exp(L_s / z) - log(1 - confidence))`` for losses ``L``.

    The function is convex in ``z``, so it is unimodal in ``log z``: a golden-section
    search over a wide bracket around the losses' scale finds its minimum. Its limit as
    ``z -> 0`` is the worst loss, which bounds the result from above.
    """
    worst = float(np.max(losses))
    spread = float(worst - np.min(losses))
    if spread == 0.0:
        return worst
    k = -np.log(1.0 - confidence)
    log_p = np.log(p)

    def value(s: float) -> float:
        """The objective at ``z = exp(s)``, with a stable log-sum-exp."""
        z = np.exp(s)
        return float(z * (worst / z + np.log(np.exp(log_p + (losses - worst) / z).sum()) + k))

    golden = (np.sqrt(5.0) - 1.0) / 2.0
    lo, hi = np.log(spread) - 30.0, np.log(spread) + 30.0
    a, b = hi - golden * (hi - lo), lo + golden * (hi - lo)
    fa, fb = value(a), value(b)
    for _ in range(200):
        if fa <= fb:
            hi, b, fb = b, a, fa
            a = hi - golden * (hi - lo)
            fa = value(a)
        else:
            lo, a, fa = a, b, fb
            b = lo + golden * (hi - lo)
            fb = value(b)
    return min(fa, fb, worst)


class _MaxEVaR(_MaxVolatility):
    """``EVaR <= limit`` at a confidence level, bound to the scenario or mixture model that created it."""

    _name = "max_evar"

    def __init__(self, model: ScenarioRiskModel | GaussianMixture, limit: float, confidence: float) -> None:
        """Require a finite limit and a confidence level in (0, 1); a negative limit is allowed."""
        if not np.isfinite(limit):
            msg = "max_evar: limit must be finite"
            raise ValueError(msg)
        self.model = model
        self.limit = float(limit)
        self.confidence = _confidence("max_evar", confidence)

    def __repr__(self) -> str:
        """Read like the call that made it."""
        return f"{type(self.model).__name__}.max_evar({self.limit!r}, confidence={self.confidence!r})"

    def _apply(self, problem: Problem) -> None:
        """Cap the EVaR bound; refuse a limit made by a different model."""
        self._check_model(problem)
        evar = cast("ScenarioRiskModel | GaussianMixture", self.model)._evar(problem, self.confidence)
        problem.limit(evar, mf.Domain.lessThan(self.limit), "upper")


class _MaxEntropicRisk(_MaxVolatility):
    """``entropic risk <= limit`` at a risk aversion, bound to the scenario model that created it."""

    _name = "max_entropic_risk"

    def __init__(self, model: ScenarioRiskModel, limit: float, risk_aversion: float) -> None:
        """Require a finite limit (of any sign) and a positive, finite risk aversion."""
        if not np.isfinite(limit):
            msg = "max_entropic_risk: limit must be finite"
            raise ValueError(msg)
        self.model = model
        self.limit = float(limit)
        self.risk_aversion = _risk_aversion("max_entropic_risk", risk_aversion)

    def __repr__(self) -> str:
        """Read like the call that made it."""
        return f"ScenarioRiskModel.max_entropic_risk({self.limit!r}, risk_aversion={self.risk_aversion!r})"

    def _apply(self, problem: Problem) -> None:
        """Cap the entropic-risk bound; refuse a limit made by a different model."""
        self._check_model(problem)
        bound = cast("ScenarioRiskModel", self.model)._entropic_risk(problem, self.risk_aversion)
        problem.limit(bound, mf.Domain.lessThan(self.limit), "upper")


class _MaxCVaR(_MaxVolatility):
    """``CVaR <= limit`` at a confidence level, bound to the scenario model that created it."""

    _name = "max_cvar"

    def __init__(self, model: ScenarioRiskModel, limit: float, confidence: float) -> None:
        """Require a finite limit and a confidence level in (0, 1).

        A CVaR can be negative (a portfolio that gains even in its worst outcomes),
        so the limit need not be positive.
        """
        if not np.isfinite(limit):
            msg = "max_cvar: limit must be finite"
            raise ValueError(msg)
        self.model = model
        self.limit = float(limit)
        self.confidence = _confidence("max_cvar", confidence)

    def __repr__(self) -> str:
        """Read like the call that made it."""
        return f"ScenarioRiskModel.max_cvar({self.limit!r}, confidence={self.confidence!r})"

    def _apply(self, problem: Problem) -> None:
        """Cap the CVaR bound on the model's own scenarios, whichever model is optimised (assets must match)."""
        cvar = cast("ScenarioRiskModel", self.model)._cvar(problem, self.confidence)
        problem.limit(cvar, mf.Domain.lessThan(self.limit), "upper")


def _scenario_sets(
    name: str, models: Sequence[ScenarioRiskModel], coefficients: ArrayLike | None
) -> tuple[tuple[ScenarioRiskModel, ...], NDArray[np.float64]]:
    """Check the scenario sets and their coefficients (``1 / K`` each by default); the sets share assets."""
    sets = tuple(models)
    if not sets or not all(isinstance(model, ScenarioRiskModel) for model in sets):
        msg = f"{name}: models must be a non-empty sequence of ScenarioRiskModel"
        raise TypeError(msg)
    first = sets[0].assets
    if any(len(model.assets) != len(first) or set(model.assets) != set(first) for model in sets[1:]):
        msg = f"{name}: every scenario model must have the same assets"
        raise ValueError(msg)
    if coefficients is None:
        return sets, np.full(len(sets), 1.0 / len(sets))
    c = np.asarray(coefficients, dtype=np.float64)
    if c.shape != (len(sets),):
        msg = f"{name}: coefficients must have one entry per model ({len(sets)}), got shape {c.shape}"
        raise ValueError(msg)
    if not (np.isfinite(c).all() and (c >= 0).all() and c.sum() > 0):
        msg = f"{name}: coefficients must be finite, non-negative and not all zero"
        raise ValueError(msg)
    return sets, c


class _MaxAverageCVaR(Constraint):
    """``sum_k c_k CVaR_k <= limit`` over several scenario sets, for any optimised model with their assets."""

    def __init__(
        self, models: Sequence[ScenarioRiskModel], limit: float, confidence: float, coefficients: ArrayLike | None
    ) -> None:
        """Require scenario sets with shared assets, a finite limit, a confidence level and valid coefficients."""
        self.models, self.coefficients = _scenario_sets("max_average_cvar", models, coefficients)
        if not np.isfinite(limit):
            msg = "max_average_cvar: limit must be finite"
            raise ValueError(msg)
        self.limit = float(limit)
        self.confidence = _confidence("max_average_cvar", confidence)

    def __repr__(self) -> str:
        """Read like the call that made it, the models shortened to their count."""
        return (
            f"ScenarioRiskModel.max_average_cvar(<{len(self.models)} models>, {self.limit!r}, "
            f"confidence={self.confidence!r})"
        )

    def _apply(self, problem: Problem) -> None:
        """Cap the weighted sum of the sets' CVaR bounds in one row; each set has its own variables."""
        terms = [
            mf.Expr.mul(float(c), model._cvar(problem, self.confidence, "max_average_cvar"))
            for model, c in zip(self.models, self.coefficients, strict=True)
        ]
        problem.limit(mf.Expr.add(terms), mf.Domain.lessThan(self.limit), "upper")


class _MaxSemiDeviation(_MaxVolatility):
    """``downside deviation <= limit`` below a target, bound to the scenario model that created it."""

    _name = "max_semi_deviation"

    def __init__(self, model: ScenarioRiskModel, limit: float, target: float | None) -> None:
        """Require a positive, finite limit and a finite target (or ``None``)."""
        if not (limit > 0 and np.isfinite(limit)):
            msg = "max_semi_deviation: limit must be positive and finite"
            raise ValueError(msg)
        self.model = model
        self.limit = float(limit)
        self.target = _target("max_semi_deviation", target)

    def __repr__(self) -> str:
        """Read like the call that made it."""
        return f"ScenarioRiskModel.max_semi_deviation({self.limit!r}, target={self.target!r})"

    def _apply(self, problem: Problem) -> None:
        """Cap the downside deviation; refuse a limit made by a different model."""
        self._check_model(problem)
        bound = cast("ScenarioRiskModel", self.model)._semi_deviation(problem, self.target)
        problem.limit(bound, mf.Domain.lessThan(self.limit), "upper")


class _MaxRobustCVaR(_MaxVolatility):
    """``worst-case CVaR <= limit`` over a Wasserstein ball, bound to the scenario model that created it."""

    _name = "max_robust_cvar"

    def __init__(self, model: ScenarioRiskModel, limit: float, confidence: float, radius: float, norm: str) -> None:
        """Require a finite limit (of any sign), a confidence level in (0, 1), a radius and a known norm."""
        if not np.isfinite(limit):
            msg = "max_robust_cvar: limit must be finite"
            raise ValueError(msg)
        self.model = model
        self.limit = float(limit)
        self.confidence = _confidence("max_robust_cvar", confidence)
        self.radius = _radius("max_robust_cvar", radius)
        self.norm = _norm("max_robust_cvar", norm)

    def __repr__(self) -> str:
        """Read like the call that made it."""
        return (
            f"ScenarioRiskModel.max_robust_cvar({self.limit!r}, confidence={self.confidence!r}, "
            f"radius={self.radius!r}, norm={self.norm!r})"
        )

    def _apply(self, problem: Problem) -> None:
        """Cap the worst-case CVaR bound; refuse a limit made by a different model."""
        self._check_model(problem)
        model = cast("ScenarioRiskModel", self.model)
        bound = model._robust_cvar(problem, self.confidence, self.radius, self.norm)
        problem.limit(bound, mf.Domain.lessThan(self.limit), "upper")
