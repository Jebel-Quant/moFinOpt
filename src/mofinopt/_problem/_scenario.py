# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Scenario risk measures of :class:`Problem`: CVaR, shortfalls, drawdowns, Gini, EVaR, entropic risk, growth."""

from __future__ import annotations

import math

import mosek.fusion as mf
import numpy as np
from numpy.typing import NDArray

from mofinopt._problem._core import ProblemCore


class ScenarioMixin(ProblemCore):
    """Scenario measures (CVaR, shortfalls, drawdowns, Gini, EVaR, entropic risk, growth) for :class:`Problem`."""

    def cvar(
        self,
        returns: NDArray[np.float64],
        probabilities: NDArray[np.float64],
        confidence: float,
        *,
        source: str = "",
    ) -> mf.Expression:
        """Scalar expression bounding the conditional value at risk of the loss ``-R w`` from above.

        Rockafellar and Uryasev's linear form (MOSEK Portfolio Cookbook, eq. 8.14):
        ``t + p' u / (1 - confidence)`` with ``u >= 0`` and ``u >= -R w - t``. Minimised
        over ``t`` and ``u`` it equals the CVaR; as an upper bound it caps the CVaR. One
        set of variables per confidence level and scenario set, shared by objectives and
        limits: ``source`` tells the sets apart (empty for the optimised model's own
        scenarios, a tag per model for the sets other limits bring, #181).
        """

        def build() -> mf.Expression:
            """The tail mean of the scenario losses ``-R w``."""
            return self._tail_mean(mf.Expr.neg(self.scenario_returns(returns)), probabilities, confidence)

        return self.cached(f"cvar:{confidence!r}{source}", build)

    def robust_cvar(
        self,
        returns: NDArray[np.float64],
        probabilities: NDArray[np.float64],
        confidence: float,
        radius: float,
        norm: str,
    ) -> mf.Expression:
        """Scalar bound on the worst CVaR over a Wasserstein ball of ``radius`` around the scenarios.

        With the asset returns unbounded, the worst case is the scenarios' CVaR plus
        ``radius * ||w||_* / (1 - confidence)``, ``||.||_*`` the dual of the ball's
        ``norm`` (Mohajerin Esfahani and Kuhn 2018, the CVaR loss being piecewise linear
        with slopes ``0`` and ``-w / (1 - confidence)``). Built from :meth:`cvar` and
        :meth:`dual_norm`, so it shares their variables.
        """
        nominal = self.cvar(returns, probabilities, confidence)
        if radius == 0.0:
            return nominal
        return mf.Expr.add(nominal, mf.Expr.mul(radius / (1.0 - confidence), self.dual_norm(norm)))

    def _tail_mean(self, losses: mf.Expression, probabilities: NDArray[np.float64], confidence: float) -> mf.Expression:
        """Rockafellar-Uryasev bound ``t + p' u / (1 - confidence)``, ``u >= 0``, ``u >= losses - t``.

        Minimised over ``t`` and ``u`` it is the mean of ``losses`` over their worst
        ``1 - confidence`` of probability; it is increasing in every loss.
        """
        size = probabilities.size
        t = self.model.variable(1)
        u = self.model.variable(size, mf.Domain.greaterThan(0.0))
        excess = mf.Expr.sub(losses, mf.Expr.repeat(t, size, 0))
        self.model.constraint(mf.Expr.sub(u, excess), mf.Domain.greaterThan(0.0))
        tail = mf.Expr.mul(1.0 / (1.0 - confidence), mf.Expr.dot(probabilities, u))
        return mf.Expr.add(t, tail)

    def semi_deviation(
        self, returns: NDArray[np.float64], probabilities: NDArray[np.float64], target: float | None
    ) -> mf.Variable:
        """Variable ``s`` with ``s >= sqrt(sum_k p_k max(tau - r_k' w, 0)^2)``: the downside deviation.

        ``tau`` is ``target``, or the portfolio's mean ``p' R w`` when ``target`` is
        ``None`` (MOSEK Portfolio Cookbook, section 8.1.2, lower partial moment of order
        two). The shortfalls ``u >= tau - R w``, ``u >= 0`` enter a quadratic cone
        ``(s, diag(sqrt(p)) u) in Q``. One set of variables per target, shared by
        objectives and limits.

        Below the mean, ``tau - R w = -(R - 1 m') w`` with ``m = R' p`` a constant, as in
        :meth:`mad`: ``T x n`` nonzeros rather than ``T^2 x n`` from repeating ``p' R w``
        in every row, and a cash position, the same in every scenario, cancels (#138).
        """

        def build() -> mf.Variable:
            """Create the bound ``s`` and the cone over the shared shortfalls."""
            u = self._shortfalls(returns, probabilities, target)
            s = self.model.variable(1, mf.Domain.greaterThan(0.0))
            weighted = mf.Expr.mulElm(np.sqrt(probabilities), u)
            self.model.constraint(mf.Expr.vstack(s, weighted), mf.Domain.inQCone())
            return s

        return self.cached(f"semi_deviation:{target!r}", build)

    def _shortfalls(
        self, returns: NDArray[np.float64], probabilities: NDArray[np.float64], target: float | None
    ) -> mf.Variable:
        """Variables ``u >= tau - R w``, ``u >= 0``: the scenario shortfalls below ``target`` (or the mean).

        Shared by :meth:`semi_deviation` and :meth:`lower_partial_moment`, one set per
        target. Below the mean, ``tau - R w = -(R - 1 m') w`` with ``m = R' p`` a constant
        (#138): ``T x n`` nonzeros, and a cash position cancels.
        """

        def build() -> mf.Variable:
            """Create ``u`` and its linear constraint."""
            t = returns.shape[0]
            if target is None:
                centred = returns - probabilities @ returns
                shortfall = mf.Expr.neg(mf.Expr.mul(mf.Matrix.dense(centred), self.weights))
            else:
                shortfall = mf.Expr.sub(mf.Expr.constTerm(t, target), self.scenario_returns(returns))
            u = self.model.variable(t, mf.Domain.greaterThan(0.0))
            self.model.constraint(mf.Expr.sub(u, shortfall), mf.Domain.greaterThan(0.0))
            return u

        return self.cached(f"shortfalls:{target!r}", build)

    def lower_partial_moment(
        self, returns: NDArray[np.float64], probabilities: NDArray[np.float64], target: float | None
    ) -> mf.Expression:
        """Scalar expression ``p' u`` bounding the expected shortfall ``sum_s p_s max(tau - r_s' w, 0)`` from above.

        The first lower partial moment (MOSEK Portfolio Cookbook, section 8.1.2), on the
        shortfalls of :meth:`_shortfalls`. Linear; one per target.
        """

        def build() -> mf.Expression:
            """The probability-weighted shortfalls."""
            return mf.Expr.dot(probabilities, self._shortfalls(returns, probabilities, target))

        return self.cached(f"lower_partial_moment:{target!r}", build)

    def worst_realization(self, returns: NDArray[np.float64]) -> mf.Variable:
        """Variable ``v >= -r_s' w`` for every scenario: the worst loss (minimax). Linear; built once."""

        def build() -> mf.Variable:
            """Create ``v`` above every scenario's loss."""
            v = self.model.variable(1, mf.Domain.unbounded())
            losses = mf.Expr.neg(self.scenario_returns(returns))
            above = mf.Expr.sub(mf.Expr.repeat(v, returns.shape[0], 0), losses)
            self.model.constraint(above, mf.Domain.greaterThan(0.0))
            return v

        return self.cached("worst_realization", build)

    def gini(self, returns: NDArray[np.float64]) -> mf.Expression:
        """Scalar expression bounding the Gini mean difference of equally likely scenarios from above.

        With probabilities ``1/T`` the measure ``sum_{s,k} |(r_s - r_k)' w| / T^2`` is the
        ordered weighted average ``sum_i c_i x_(i)`` of the sorted scenario returns,
        ``c_i = 2 (2 i - T - 1) / T^2``, built by :meth:`_sorted_gini` in
        ``O(T log^2 T)`` rows. A cash position, the same in every scenario, cancels.
        Linear; built once.
        """
        return self.cached("gini", lambda: self._sorted_gini(returns))

    def _sorted_gini(self, returns: NDArray[np.float64]) -> mf.Expression:
        """The ordered weighted average of the scenario returns through a relaxed sorting network.

        Batcher's merge-exchange network (:func:`_sorting_network`) sorts ``x = R w``
        ascending. Each comparator ``(i, j)`` is relaxed to ``hi >= x_i``, ``hi >= x_j``,
        ``lo + hi = x_i + x_j``, with ``hi`` going to the upper position ``j``. The
        weights ``c_i`` increase with the position, so for any fixed ``x`` the smallest
        ``sum_i c_i y_i`` over the relaxation is attained with ``hi = max`` (exact
        sorting) and equals the ordered weighted average: minimising or capping the
        expression makes it exact. ``3`` rows and ``2`` variables per comparator, plus
        ``T`` rows for ``x = R w``.
        """
        t = returns.shape[0]
        network = _sorting_network(t)
        size = t + 2 * len(network)
        values = self.model.variable(size, mf.Domain.unbounded())  # x, then (lo, hi) per comparator
        self.model.constraint(
            mf.Expr.sub(values.slice(0, t), mf.Expr.mul(mf.Matrix.dense(returns), self.weights)),
            mf.Domain.equalsTo(0.0),
        )
        position = list(range(t))  # where each position's current value lives in ``values``
        upper_rows: list[tuple[int, int]] = []  # hi - a >= 0, as (hi, a)
        sum_rows: list[tuple[int, int, int, int]] = []  # lo + hi - a - b = 0
        for c, (i, j) in enumerate(network):
            lo, hi = t + 2 * c, t + 2 * c + 1
            a, b = position[i], position[j]
            upper_rows += [(hi, a), (hi, b)]
            sum_rows.append((lo, hi, a, b))
            position[i], position[j] = lo, hi
        if network:
            self.model.constraint(_difference_rows(upper_rows, size, values), mf.Domain.greaterThan(0.0))
            self.model.constraint(_sum_rows(sum_rows, size, values), mf.Domain.equalsTo(0.0))
        weights = 2.0 * (2.0 * np.arange(1, t + 1) - t - 1) / t**2
        return mf.Expr.dot(weights, values.pick(position))

    def _scenario_absolute(self, expr: mf.Expression, size: int) -> mf.Variable:
        """New variable ``a`` with ``a >= |expr|`` elementwise, for a per-scenario ``expr``."""
        a = self.model.variable(size, mf.Domain.greaterThan(0.0))
        self.model.constraint(mf.Expr.sub(a, expr), mf.Domain.greaterThan(0.0))
        self.model.constraint(mf.Expr.add(a, expr), mf.Domain.greaterThan(0.0))
        return a

    def mad(self, centred: NDArray[np.float64], probabilities: NDArray[np.float64]) -> mf.Expression:
        """Scalar expression bounding the mean absolute deviation ``sum_s p_s |(r_s - m)' w|`` from above.

        ``centred`` is the scenario matrix minus its probability-weighted mean ``m``, so
        a cash position, the same in every scenario, cancels. Linear: ``p' a`` with
        ``a >= |(R - m) w|`` (MOSEK Portfolio Cookbook, section 8.1.1.3, with ``q`` the mean).
        """

        def build() -> mf.Expression:
            """Create the absolute deviations and their two linear constraints."""
            deviation = mf.Expr.mul(mf.Matrix.dense(centred), self.weights)
            return mf.Expr.dot(probabilities, self._scenario_absolute(deviation, centred.shape[0]))

        return self.cached("mad", build)

    def _active_returns(self, returns: NDArray[np.float64], benchmark: NDArray[np.float64]) -> mf.Expression:
        """The active return ``R w - R w_bm`` in every scenario (a cash position earns its rate)."""
        return mf.Expr.sub(self.scenario_returns(returns), returns @ benchmark)

    def absolute_tracking_error(
        self, returns: NDArray[np.float64], probabilities: NDArray[np.float64], benchmark: NDArray[np.float64]
    ) -> mf.Expression:
        """Scalar expression bounding ``sum_s p_s |r_s' (w - w_bm)|`` from above.

        The mean absolute active return (MOSEK Portfolio Cookbook, section 7.4.3, eq.
        7.3): ``p' a`` with ``a >= |R w - R w_bm|``. Linear; one set of variables per
        benchmark, shared by objectives and limits.
        """

        def build() -> mf.Expression:
            """Create the absolute active returns and their two linear constraints."""
            active = self._active_returns(returns, benchmark)
            return mf.Expr.dot(probabilities, self._scenario_absolute(active, returns.shape[0]))

        return self.cached(f"absolute_tracking_error:{benchmark.tobytes().hex()}", build)

    def downside_tracking_error(
        self, returns: NDArray[np.float64], probabilities: NDArray[np.float64], benchmark: NDArray[np.float64]
    ) -> mf.Expression:
        """Scalar expression bounding ``sum_s p_s max(-r_s' (w - w_bm), 0)`` from above.

        The first lower partial moment of the active return (MOSEK Portfolio Cookbook,
        section 7.4.3, eq. 7.4): ``p' u`` with ``u >= R w_bm - R w`` and ``u >= 0``.
        Linear; one set of variables per benchmark, shared by objectives and limits.
        """

        def build() -> mf.Expression:
            """Create the shortfalls below the benchmark and their linear constraint."""
            u = self.model.variable(returns.shape[0], mf.Domain.greaterThan(0.0))
            self.model.constraint(mf.Expr.add(u, self._active_returns(returns, benchmark)), mf.Domain.greaterThan(0.0))
            return mf.Expr.dot(probabilities, u)

        return self.cached(f"downside_tracking_error:{benchmark.tobytes().hex()}", build)

    def drawdowns(self, returns: NDArray[np.float64]) -> mf.Expression:
        """Expression ``u - x`` bounding the drawdown of every period of the cumulative return path from above.

        The rows of ``returns`` are periods in time order. The path is
        ``x_k = sum_{s <= k} r_s' w`` (summed, not compounded), starting from
        ``x_0 = 0``, and a cash position earns ``rate * cash`` each period. MOSEK
        Modeling Cookbook, section 2.2.7, eq. 2.13: running maxima ``u`` with
        ``u_1 >= 0``, ``u_k >= u_{k-1}`` and ``u_k >= x_k``. Any feasible ``u`` lies
        above the true running maximum, so ``u_k - x_k`` is at least the drawdown in
        period ``k``; every measure built on it (maximum, mean, tail mean, root mean
        square, entropic) increases with each entry, so minimising or capping it makes
        the bound exact. Linear; built once and shared by all drawdown measures.
        """

        def build() -> mf.Expression:
            """Create the running maxima ``u`` and their linear constraints."""
            t = returns.shape[0]
            path = mf.Expr.mul(mf.Matrix.dense(np.cumsum(returns, axis=0)), self.weights)
            if self.cash is not None:
                periods = self.cash_rate * np.arange(1.0, t + 1.0)
                path = mf.Expr.add(path, mf.Expr.mulElm(periods, mf.Expr.repeat(self.cash, t, 0)))
            u = self.model.variable(t, mf.Domain.unbounded())
            self.model.constraint(u.index(0), mf.Domain.greaterThan(0.0))
            if t > 1:
                self.model.constraint(mf.Expr.sub(u.slice(1, t), u.slice(0, t - 1)), mf.Domain.greaterThan(0.0))
            gaps = mf.Expr.sub(u, path)
            self.model.constraint(gaps, mf.Domain.greaterThan(0.0))
            return gaps

        return self.cached("drawdowns", build)

    def drawdown(self, returns: NDArray[np.float64]) -> mf.Variable:
        """Variable ``d`` bounding the maximum drawdown from above: ``d >= u_k - x_k`` (see :meth:`drawdowns`)."""

        def build() -> mf.Variable:
            """Create ``d`` above every period's drawdown."""
            d = self.model.variable(1, mf.Domain.greaterThan(0.0))
            excess = mf.Expr.sub(self.drawdowns(returns), mf.Expr.repeat(d, returns.shape[0], 0))
            self.model.constraint(excess, mf.Domain.lessThan(0.0))
            return d

        return self.cached("drawdown", build)

    def average_drawdown(self, returns: NDArray[np.float64]) -> mf.Expression:
        """Scalar expression bounding the mean drawdown over the periods from above (linear)."""

        def build() -> mf.Expression:
            """The mean of the per-period drawdown bounds."""
            return mf.Expr.mul(1.0 / returns.shape[0], mf.Expr.sum(self.drawdowns(returns)))

        return self.cached("average_drawdown", build)

    def cdar(self, returns: NDArray[np.float64], confidence: float) -> mf.Expression:
        """Scalar expression bounding the conditional drawdown at risk from above.

        The mean of the worst ``1 - confidence`` of the periods' drawdowns, each period
        weighted ``1 / T``: Rockafellar-Uryasev on the drawdowns (Chekhlov, Uryasev and
        Zabarankin 2005). Linear; one set of variables per confidence level.
        """

        def build() -> mf.Expression:
            """The tail mean of the drawdowns."""
            t = returns.shape[0]
            return self._tail_mean(self.drawdowns(returns), np.full(t, 1.0 / t), confidence)

        return self.cached(f"cdar:{confidence!r}", build)

    def ulcer_index(self, returns: NDArray[np.float64]) -> mf.Variable:
        """Variable ``s >= sqrt(sum_k d_k^2 / T)``: the root mean square drawdown, one quadratic cone."""

        def build() -> mf.Variable:
            """Create ``s`` and the cone ``(s, d / sqrt(T)) in Q``."""
            t = returns.shape[0]
            s = self.model.variable(1, mf.Domain.greaterThan(0.0))
            scaled = mf.Expr.mul(1.0 / math.sqrt(t), self.drawdowns(returns))
            self.model.constraint(mf.Expr.vstack(s, scaled), mf.Domain.inQCone())
            return s

        return self.cached("ulcer_index", build)

    def edar(self, returns: NDArray[np.float64], confidence: float) -> mf.Expression:
        """Scalar expression bounding the entropic drawdown at risk from above.

        The EVaR of the periods' drawdowns, each weighted ``1 / T`` (one exponential
        cone per period; see :meth:`evar`). One set of variables per confidence level.
        """

        def build() -> mf.Expression:
            """The entropic bound on the drawdowns."""
            t = returns.shape[0]
            return self._entropic(self.drawdowns(returns), np.full(t, 1.0 / t), confidence)

        return self.cached(f"edar:{confidence!r}", build)

    def alpha_shortfall(
        self, returns: NDArray[np.float64], probabilities: NDArray[np.float64], alpha: float
    ) -> mf.Expression:
        """Scalar expression bounding the alpha-shortfall of the return ``R w`` from above.

        ``min_q alpha (p' R w - q) + p' max(q - R w, 0)`` (MOSEK Portfolio Cookbook,
        eq. 8.4): linear, with ``q`` free and ``s >= q - R w``, ``s >= 0``. Minimised over
        ``q`` and ``s`` it equals the alpha-shortfall; one set of variables per ``alpha``.
        """

        def build() -> mf.Expression:
            """Create ``q``, the shortfalls ``s`` and their linear constraints."""
            t = returns.shape[0]
            q = self.model.variable(1)
            s = self.model.variable(t, mf.Domain.greaterThan(0.0))
            portfolio = self.scenario_returns(returns)
            below = mf.Expr.sub(mf.Expr.repeat(q, t, 0), portfolio)
            self.model.constraint(mf.Expr.sub(s, below), mf.Domain.greaterThan(0.0))
            mean_excess = mf.Expr.sub(mf.Expr.dot(probabilities, portfolio), q)
            return mf.Expr.add(mf.Expr.mul(alpha, mean_excess), mf.Expr.dot(probabilities, s))

        return self.cached(f"alpha_shortfall:{alpha!r}", build)

    def huber(
        self, returns: NDArray[np.float64], probabilities: NDArray[np.float64], threshold: float
    ) -> mf.Expression:
        """Scalar expression bounding the Huber risk of the return ``R w`` from above.

        ``min_q sum_s p_s h(r_s' w - q)`` with ``h(y) = min_u u^2 + 2 c |y - u|`` (MOSEK
        Portfolio Cookbook, eq. 8.8): ``||diag(sqrt(p)) u||^2`` through a rotated
        quadratic cone plus ``2 c p' a`` with ``a >= |R w - q - u|``. One set of
        variables per threshold ``c``.
        """

        def build() -> mf.Expression:
            """Create ``q``, the quadratic parts ``u``, the linear parts ``a`` and the cone."""
            t = returns.shape[0]
            q = self.model.variable(1)
            u = self.model.variable(t)
            residual = mf.Expr.sub(mf.Expr.sub(self.scenario_returns(returns), mf.Expr.repeat(q, t, 0)), u)
            a = self._scenario_absolute(residual, t)
            quadratic = self.squared_norm(mf.Expr.mulElm(np.sqrt(probabilities), u))
            return mf.Expr.add(quadratic, mf.Expr.mul(2.0 * threshold, mf.Expr.dot(probabilities, a)))

        return self.cached(f"huber:{threshold!r}", build)

    def evar(
        self, returns: NDArray[np.float64], probabilities: NDArray[np.float64], confidence: float
    ) -> mf.Expression:
        """Scalar expression bounding the entropic value at risk of the loss ``-R w`` from above.

        The EVaR is ``inf_{z > 0} z (log sum_s p_s exp(L_s / z) - log(1 - confidence))``
        (MOSEK Portfolio Cookbook, section 8.2.3). Its conic form is ``t + z log(1 / (1 -
        confidence))`` with ``sum_s p_s u_s <= z`` and ``(u_s, z, L_s - t) in Kexp``, one
        exponential cone per scenario. Minimised over ``t``, ``z`` and ``u`` it equals the
        EVaR; as an upper bound it caps the EVaR. Scenarios of probability zero are left
        out. One set of variables per confidence level, shared by objectives and limits.
        """

        def build() -> mf.Expression:
            """The entropic bound on the losses of the scenarios with positive probability."""
            keep = probabilities > 0
            losses = mf.Expr.neg(self.scenario_returns(returns[keep]))
            return self._entropic(losses, probabilities[keep], confidence)

        return self.cached(f"evar:{confidence!r}", build)

    def _entropic(self, losses: mf.Expression, probabilities: NDArray[np.float64], confidence: float) -> mf.Expression:
        """Conic entropic bound ``t + z log(1 / (1 - confidence))`` on ``losses`` (positive probabilities).

        ``sum_s p_s u_s <= z`` and ``(u_s, z, L_s - t) in Kexp``, one exponential cone per
        entry (MOSEK Portfolio Cookbook, section 8.2.3); increasing in every loss. The
        cones are :meth:`_log_moment`'s with a free scale ``z``.
        """
        z = self.model.variable(1, mf.Domain.greaterThan(0.0))
        t = self._log_moment(losses, probabilities, z)
        return mf.Expr.add(t, mf.Expr.mul(-math.log(1.0 - confidence), z))

    def _log_moment(
        self, losses: mf.Expression, probabilities: NDArray[np.float64], scale: mf.Expression
    ) -> mf.Variable:
        """Variable ``t >= z log sum_s p_s exp(L_s / z)`` for the scale ``z`` (positive probabilities).

        ``sum_s p_s u_s <= z`` and ``(u_s, z, L_s - t) in Kexp``, one exponential cone per
        entry: ``u_s >= z exp((L_s - t) / z)``, so ``sum_s p_s exp((L_s - t) / z) <= 1``.
        Increasing in every loss. :meth:`_entropic` lets ``z`` vary (EVaR, EDaR);
        :meth:`entropic_risk` fixes it at ``1 / risk_aversion``.
        """
        size = probabilities.size
        t = self.model.variable(1)
        u = self.model.variable(size, mf.Domain.greaterThan(0.0))
        shifted = mf.Expr.sub(losses, mf.Expr.repeat(t, size, 0))
        self.model.constraint(mf.Expr.hstack(u, mf.Expr.repeat(scale, size, 0), shifted), mf.Domain.inPExpCone())
        self.model.constraint(mf.Expr.sub(scale, mf.Expr.dot(probabilities, u)), mf.Domain.greaterThan(0.0))
        return t

    def entropic_risk(
        self, returns: NDArray[np.float64], probabilities: NDArray[np.float64], risk_aversion: float
    ) -> mf.Variable:
        """Variable bounding the entropic risk ``(1 / d) log sum_s p_s exp(-d r_s' w)`` from above.

        ``d = risk_aversion`` is fixed: :meth:`_log_moment` with the scale ``1 / d``, one
        exponential cone per scenario of positive probability. Unlike :meth:`evar`, no
        scale is optimised and no confidence level enters. A cash position earns its
        rate in every scenario. One set of variables per risk aversion, shared by
        objectives and limits.
        """

        def build() -> mf.Variable:
            """The log-moment bound on the scenario losses at the fixed scale ``1 / d``."""
            keep = probabilities > 0
            losses = mf.Expr.neg(self.scenario_returns(returns[keep]))
            return self._log_moment(losses, probabilities[keep], mf.Expr.constTerm(1, 1.0 / risk_aversion))

        return self.cached(f"entropic_risk:{risk_aversion!r}", build)

    def growth(self, returns: NDArray[np.float64], probabilities: NDArray[np.float64]) -> mf.Expression:
        """Scalar expression bounding the expected log growth ``sum_s p_s log(1 + r_s' w)`` from below.

        Kelly's criterion: ``p' g`` with ``(1 + r_s' w, 1, g_s) in Kexp``, so
        ``g_s <= log(1 + r_s' w)``, one exponential cone per scenario of positive
        probability; the cones also keep every scenario's wealth ``1 + r_s' w``
        non-negative. A cash position earns its rate in every scenario. Maximised, the
        bound is exact. Built once.
        """

        def build() -> mf.Expression:
            """Create the log-wealth bounds ``g`` and their cones."""
            keep = probabilities > 0
            size = int(keep.sum())
            wealth = mf.Expr.add(mf.Expr.constTerm(size, 1.0), self.scenario_returns(returns[keep]))
            return self.expected_log(wealth, probabilities[keep])

        return self.cached("growth", build)

    def expected_log(self, values: mf.Expression, probabilities: NDArray[np.float64]) -> mf.Expression:
        """Scalar expression bounding ``sum_s p_s log(values_s)`` from below.

        ``p' g`` with ``(values_s, 1, g_s) in Kexp``, so ``g_s <= log(values_s)``: one
        exponential cone per entry, which also keeps every value non-negative. Maximised,
        the bound is exact. Shared by :meth:`growth` and the scenario-tree log-wealth
        objective; give only entries of positive probability.
        """
        size = probabilities.size
        g = self.model.variable(size, mf.Domain.unbounded())
        self.model.constraint(mf.Expr.hstack(values, mf.Expr.constTerm(size, 1.0), g), mf.Domain.inPExpCone())
        return mf.Expr.dot(probabilities, g)

    def robust_growth(
        self, log_returns: NDArray[np.float64], probabilities: NDArray[np.float64], radius: float, norm: str
    ) -> mf.Expression:
        """Scalar expression bounding the worst expected log growth over a Wasserstein ball from below.

        The ball of ``radius`` (type 1, distances in ``norm`` on the log returns) is
        around the scenarios' log returns ``r_s``; the wealth of fully invested weights
        is ``sum_i w_i exp(r_i)`` (Li 2023, "Wasserstein-Kelly portfolios"). By duality
        (Mohajerin Esfahani and Kuhn 2018) the worst case is
        ``max -radius * lambda + sum_s p_s (v_s' r_s - sum_i v_si log(v_si / w_i))`` over
        ``lambda >= 0`` and ``v_s`` in the simplex with ``||v_s||_* <= lambda``: the
        conjugate of ``log sum_i w_i exp(r_i)`` is the relative entropy of ``v`` to ``w``,
        finite only on the simplex. One exponential cone per scenario and asset,
        ``(w_i, v_si, e_si) in Kexp``, so the weights come out non-negative. With
        ``radius = 0`` it is the nominal growth. Built once per radius and norm.
        """

        def build() -> mf.Expression:
            """The dual variables, their cones and the dual objective."""
            keep = probabilities > 0
            r, p = log_returns[keep], probabilities[keep]
            size, n = r.shape
            lam = self.model.variable(1, mf.Domain.greaterThan(0.0))
            v = self.model.variable([size, n], mf.Domain.greaterThan(0.0))
            e = self.model.variable([size, n], mf.Domain.unbounded())
            self.model.constraint(mf.Expr.sum(v, 1), mf.Domain.equalsTo(1.0))
            spread = mf.Expr.repeat(mf.Expr.reshape(self.weights, 1, n), size, 0)
            self.model.constraint(
                mf.Expr.hstack(mf.Expr.flatten(spread), mf.Expr.flatten(v), mf.Expr.flatten(e)),
                mf.Domain.inPExpCone(),
            )
            if norm == "linf":  # dual l1: ||v_s||_1 = 1 on the simplex
                self.model.constraint(lam, mf.Domain.greaterThan(1.0))
            elif norm == "l1":  # dual linf: every v_si <= lambda
                self.model.constraint(
                    mf.Expr.sub(mf.Expr.repeat(lam, size * n, 0), mf.Expr.flatten(v)), mf.Domain.greaterThan(0.0)
                )
            else:  # l2: (lambda, v_s) in a quadratic cone per scenario
                bound = mf.Expr.reshape(mf.Expr.repeat(lam, size, 0), size, 1)
                self.model.constraint(mf.Expr.hstack(bound, v), mf.Domain.inQCone())
            gain = mf.Expr.add(mf.Expr.dot(p[:, None] * r, v), mf.Expr.dot(np.repeat(p[:, None], n, 1), e))
            return mf.Expr.sub(gain, mf.Expr.mul(radius, lam))

        return self.cached(f"robust_growth:{radius!r}:{norm}", build)


def _sorting_network(n: int) -> list[tuple[int, int]]:
    """Comparators ``(i, j)``, ``i < j``, of Batcher's merge exchange sort of ``n`` items (ascending).

    Knuth, *The Art of Computer Programming* 3, section 5.2.2, Algorithm M: about
    ``n log2(n)^2 / 4`` comparators, for any ``n``.
    """
    comparators: list[tuple[int, int]] = []
    if n < 2:
        return comparators
    t = math.ceil(math.log2(n))
    p = 1 << (t - 1)
    while p > 0:
        q, r, d = 1 << (t - 1), 0, p
        while True:
            comparators += [(i, i + d) for i in range(n - d) if i & p == r]
            if q == p:
                break
            d, q, r = q - p, q >> 1, p
        p >>= 1
    return comparators


def _difference_rows(rows: list[tuple[int, int]], size: int, values: mf.Variable) -> mf.Expression:
    """The expressions ``values[hi] - values[a]``, one per ``(hi, a)``."""
    index = np.array(rows, dtype=np.int64)
    count = index.shape[0]
    subi = np.repeat(np.arange(count), 2)
    subj = index.ravel()
    val = np.tile([1.0, -1.0], count)
    return mf.Expr.mul(mf.Matrix.sparse(count, size, subi.tolist(), subj.tolist(), val.tolist()), values)


def _sum_rows(rows: list[tuple[int, int, int, int]], size: int, values: mf.Variable) -> mf.Expression:
    """The expressions ``lo + hi - a - b``, one per comparator."""
    index = np.array(rows, dtype=np.int64)
    count = index.shape[0]
    subi = np.repeat(np.arange(count), 4)
    subj = index.ravel()
    val = np.tile([1.0, 1.0, -1.0, -1.0], count)
    return mf.Expr.mul(mf.Matrix.sparse(count, size, subi.tolist(), subj.tolist(), val.tolist()), values)
