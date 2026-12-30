# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Tests for multi-period planning (MOSEK Portfolio Cookbook, chapter 11)."""

from __future__ import annotations

import mosek.fusion as mf
import numpy as np
import pytest
from api_data import factor_model, sample_model, values

from mofinopt import OptimizationError, PortfolioResult, constraint, multiperiod, objective, optimize, risk

LONG_ONLY = [constraint.LongOnly(), constraint.FullyInvested()]
N = 6
H = 4
DELTA = 2.0
LINEAR = 0.002
IMPACT = 0.01


def horizon(seed: int = 0) -> list[tuple[risk.SampleCovariance, dict[str, float]]]:
    """Per-period risk models and expected returns on the same assets, one seed per period."""
    return [sample_model(seed + t, N) for t in range(H)]


def costs(linear: float = LINEAR, impact: float = IMPACT) -> list[objective.Penalty]:
    """The cookbook example's trading costs: linear plus 3/2-power market impact."""
    return [objective.TradingCost(linear), objective.MarketImpact(impact)]


def mean_variance(mean: dict[str, float], penalties: list[objective.Penalty]) -> objective.Objective:
    """``mu' w - DELTA w' S w`` (MeanVariance halves its risk aversion) minus ``penalties``."""
    result: objective.Objective = objective.MeanVariance(mean, 2 * DELTA)
    for penalty in penalties:
        result = result - penalty
    return result


def periods(penalties: list[objective.Penalty], seed: int = 0) -> list[multiperiod.Period]:
    """The test horizon as periods: long-only, fully invested mean-variance minus ``penalties``."""
    return [multiperiod.Period(model, mean_variance(mean, penalties), LONG_ONLY) for model, mean in horizon(seed)]


def equal_weights() -> np.ndarray:
    """The equally weighted portfolio, the cookbook example's starting point."""
    return np.full(N, 1.0 / N)


def utility(result: PortfolioResult) -> float:
    """The cookbook's per-period objective ``mu' w - DELTA w' S w`` at a solved portfolio."""
    assert result.expected_return is not None
    return result.expected_return - DELTA * result.volatility**2


def trajectory(plan: multiperiod.Plan) -> np.ndarray:
    """The planned weights as an ``H x N`` array."""
    return np.array([values(result.weights) for result in plan.periods])


def cookbook_reference(x0: np.ndarray, linear: float, impact: float) -> np.ndarray:
    """The cookbook's ``multiperiod_mvo`` (section 11.3, eq. 11.8), written out in Fusion; ``H x N`` weights."""
    data = horizon()
    with mf.Model("reference") as m:
        x = m.variable("x", [N, H], mf.Domain.greaterThan(0.0))
        s = m.variable("s", H)
        v = m.variable("v", [N, H])
        w = m.variable("w", [N, H])
        m.constraint(mf.Expr.sum(x, 0), mf.Domain.equalsTo(np.ones(H)))
        terms = []
        for t, (model, mean) in enumerate(data):
            g = np.linalg.cholesky(model.covariance())
            xt = x.slice([0, t], [N, t + 1]).reshape(N)
            previous = mf.Expr.constTerm(x0) if t == 0 else x.slice([0, t - 1], [N, t]).reshape(N)
            trade = mf.Expr.sub(xt, previous)
            vt = v.slice([0, t], [N, t + 1]).reshape(N)
            wt = w.slice([0, t], [N, t + 1]).reshape(N)
            m.constraint(
                mf.Expr.vstack([s.index(t), mf.Expr.constTerm(0.5), mf.Expr.mul(g.T, xt)]), mf.Domain.inRotatedQCone()
            )
            m.constraint(mf.Expr.sub(vt, trade), mf.Domain.greaterThan(0.0))
            m.constraint(mf.Expr.add(vt, trade), mf.Domain.greaterThan(0.0))
            m.constraint(mf.Expr.hstack(wt, mf.Expr.constTerm(N, 1.0), trade), mf.Domain.inPPowerCone(2 / 3))
            terms.append(mf.Expr.dot(values(mean), xt))
            terms.append(mf.Expr.mul(-DELTA, s.index(t)))
            terms.append(mf.Expr.mul(-linear, mf.Expr.sum(vt)))
            terms.append(mf.Expr.mul(-impact, mf.Expr.sum(wt)))
        m.objective(mf.ObjectiveSense.Maximize, mf.Expr.add(terms))
        m.solve()
        return np.asarray(x.level()).reshape(N, H).T


class TestCallSite:
    """Construction and validation; no license needed."""

    def test_period_keeps_constraints_as_tuple(self) -> None:
        """Constraints are stored as a tuple, so a generator is fine."""
        model, mean = sample_model(0, N)
        period = multiperiod.Period(model, objective.MeanVariance(mean), (item for item in LONG_ONLY))
        assert period.constraints == tuple(LONG_ONLY)

    def test_period_checks_types(self) -> None:
        """A period takes a risk model, an objective and constraints, as optimize does."""
        model, mean = sample_model(0, N)
        with pytest.raises(TypeError, match="risk_model"):
            multiperiod.Period("model", objective.MeanVariance(mean))  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="objective"):
            multiperiod.Period(model, "objective")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="constraints"):
            multiperiod.Period(model, objective.MeanVariance(mean), ["long only"])  # type: ignore[list-item]

    def test_self_financing_refused(self) -> None:
        """Paying costs out of the portfolio is not supported across periods yet."""
        model, mean = sample_model(0, N)
        financing = [constraint.Cash(), constraint.SelfFinancing(objective.TradingCost(0.01))]
        with pytest.raises(ValueError, match="SelfFinancing"):
            multiperiod.Period(model, objective.MeanVariance(mean), financing)

    def test_needs_a_period(self) -> None:
        """An empty horizon is an error."""
        with pytest.raises(ValueError, match="at least one period"):
            multiperiod.optimize([])

    def test_periods_must_be_periods(self) -> None:
        """A bare risk model is not a period."""
        model, _ = sample_model(0, N)
        with pytest.raises(TypeError, match=r"multiperiod\.Period"):
            multiperiod.optimize([model])  # type: ignore[list-item]

    def test_assets_must_match(self) -> None:
        """Every period's risk model must have the same assets in the same order."""
        model, mean = sample_model(0, N)
        other, other_mean = sample_model(0, N + 1)
        with pytest.raises(ValueError, match="same assets"):
            multiperiod.optimize(
                [
                    multiperiod.Period(model, objective.MeanVariance(mean)),
                    multiperiod.Period(other, objective.MeanVariance(other_mean)),
                ]
            )

    def test_senses_must_agree(self) -> None:
        """A maximised and a minimised objective can't be summed."""
        model, mean = sample_model(0, N)
        with pytest.raises(ValueError, match="all be maximised or all be minimised"):
            multiperiod.optimize(
                [
                    multiperiod.Period(model, objective.MeanVariance(mean)),
                    multiperiod.Period(model, objective.MinimizeRisk()),
                ]
            )

    def test_terminal_weights_aligned(self) -> None:
        """Terminal weights are a per-asset vector, checked against the assets."""
        with pytest.raises(ValueError, match="terminal_weights"):
            multiperiod.optimize(periods([]), terminal_weights={"nope": 1.0})

    def test_first_period_costs_need_holdings(self) -> None:
        """Without current holdings the first period's trades are undefined, as in optimize."""
        with pytest.raises(ValueError, match="initial_weights="):
            multiperiod.optimize(periods(costs()))


@pytest.mark.usefixtures("mosek_license")
class TestSolve:
    """Plans solved by MOSEK."""

    def test_one_period_is_optimize(self) -> None:
        """With H = 1 the plan is the single-period optimum, statistics included."""
        model, mean = sample_model(0, N)
        x0 = equal_weights()
        goal = mean_variance(mean, costs())
        single = optimize(model, goal, LONG_ONLY, initial_weights=x0)
        plan = multiperiod.optimize([multiperiod.Period(model, goal, LONG_ONLY)], initial_weights=x0)
        assert isinstance(plan.first, PortfolioResult)
        assert plan.periods == (plan.first,)
        np.testing.assert_allclose(values(plan.first.weights), values(single.weights), atol=1e-6)
        assert plan.first.turnover == pytest.approx(single.turnover, abs=1e-6)
        assert plan.first.expected_return == pytest.approx(single.expected_return, abs=1e-8)

    @pytest.mark.parametrize("penalties", [[], costs(0.0, 0.0)], ids=["no-costs", "zero-costs"])
    def test_without_costs_periods_decouple(self, penalties: list[objective.Penalty]) -> None:
        """Without trading costs each period is its own single-period problem (issue #50's acceptance).

        A mean-variance optimum is flat, so the weights agree to about the square root of
        the solver's gap (test_transaction_costs.py uses the same 1e-4); the utilities
        agree to the gap itself.
        """
        plan = multiperiod.optimize(periods(penalties), initial_weights=equal_weights())
        for result, (model, mean) in zip(plan.periods, horizon(), strict=True):
            alone = optimize(model, mean_variance(mean, []), LONG_ONLY)
            np.testing.assert_allclose(values(result.weights), values(alone.weights), atol=1e-4)
            assert utility(result) == pytest.approx(utility(alone), abs=1e-8)

    def test_matches_cookbook_fusion_model(self) -> None:
        """The plan solves the cookbook's eq. 11.8, written out separately in Fusion."""
        x0 = equal_weights()
        plan = multiperiod.optimize(periods(costs()), initial_weights=x0)
        np.testing.assert_allclose(trajectory(plan), cookbook_reference(x0, LINEAR, IMPACT), atol=1e-4)

    def test_costs_smooth_the_trajectory(self) -> None:
        """Trading costs make the plan trade less, period by period and in total."""
        x0 = equal_weights()
        free = multiperiod.optimize(periods([]), initial_weights=x0)
        costed = multiperiod.optimize(periods(costs(0.01, 0.05)), initial_weights=x0)
        turnover_free = [result.turnover for result in free.periods]
        turnover_costed = [result.turnover for result in costed.periods]
        assert sum(turnover_costed) < 0.5 * sum(turnover_free)
        # Turnover is measured from the period before.
        steps = np.abs(np.diff(np.vstack([x0, trajectory(costed)]), axis=0)).sum(axis=1)
        np.testing.assert_allclose(turnover_costed, steps, atol=1e-12)

    def test_plan_differs_from_greedy_first_step(self) -> None:
        """Looking ahead changes today's trade: the plan is not the single-period optimum."""
        x0 = equal_weights()
        plan = multiperiod.optimize(periods(costs(0.01, 0.05)), initial_weights=x0)
        model, mean = horizon()[0]
        greedy = optimize(model, mean_variance(mean, costs(0.01, 0.05)), LONG_ONLY, initial_weights=x0)
        assert np.abs(values(plan.first.weights) - values(greedy.weights)).sum() > 1e-3

    def test_terminal_portfolio_is_reached(self) -> None:
        """``terminal_weights`` pins the last period (eq. 11.6)."""
        x0 = equal_weights()
        terminal = np.zeros(N)
        terminal[0] = 1.0
        plan = multiperiod.optimize(periods(costs()), initial_weights=x0, terminal_weights=terminal)
        np.testing.assert_allclose(values(plan.periods[-1].weights), terminal, atol=1e-6)

    def test_turnover_limit_applies_per_period(self) -> None:
        """``MaxTurnover`` in a later period limits the trade from the period before."""
        x0 = equal_weights()
        data = horizon()
        plan = multiperiod.optimize(
            [
                multiperiod.Period(model, mean_variance(mean, []), [*LONG_ONLY, constraint.MaxTurnover(0.1)])
                for model, mean in data
            ],
            initial_weights=x0,
        )
        assert all(result.turnover <= 0.1 + 1e-6 for result in plan.periods)
        assert max(result.turnover for result in plan.periods) == pytest.approx(0.1, abs=1e-6)

    def test_trade_limits_apply_per_period(self) -> None:
        """Integer trade limits in every period get their own binaries, so periods don't clash by name."""
        x0 = equal_weights()
        limits = [*LONG_ONLY, constraint.PositionBounds(0.0, 1.0), constraint.MaxTrades(2), constraint.MinTrade(0.02)]
        goal = [mean_variance(mean, [objective.FixedTradingCost(1e-4)]) for _, mean in horizon()]
        plan = multiperiod.optimize(
            [multiperiod.Period(model, g, limits) for (model, _), g in zip(horizon(), goal, strict=True)],
            initial_weights=x0,
        )
        path = np.vstack([x0, trajectory(plan)])
        moves = np.abs(np.diff(path, axis=0))
        # Within MOSEK's integrality noise (1e-5): at most two assets trade per period, each by at least 0.02.
        traded = moves > 1e-5
        assert np.all(traded.sum(axis=1) <= 2)
        assert np.all(moves[traded] >= 0.02 - 1e-6)
        assert traded.any()

    def test_factor_models_and_minimised_objectives(self) -> None:
        """Factor models name their variables per period; minimised objectives are summed too."""
        model, _ = factor_model(0, N, 2)
        x0 = equal_weights()
        goal = objective.MinimizeRisk() + objective.TradingCost(0.01)
        limits = [*LONG_ONLY, model.exposure_bounds({"market": (None, 1.0)})]
        plan = multiperiod.optimize([multiperiod.Period(model, goal, limits)] * 2, initial_weights=x0)
        # Each period moves further towards the minimum-risk portfolio.
        assert plan.first.volatility < model.volatility(x0)
        assert plan.periods[1].volatility <= plan.first.volatility + 1e-8
        assert plan.first.factor_exposures is not None
        assert plan.first.factor_exposures["market"] <= 1.0 + 1e-6

    def test_infeasible_plan_raises(self) -> None:
        """An infeasible period makes the whole plan fail, with the usual error."""
        model, mean = sample_model(0, N)
        trapped = [*LONG_ONLY, constraint.MaxTurnover(0.0)]
        with pytest.raises(OptimizationError, match="in the plan"):
            multiperiod.optimize(
                [multiperiod.Period(model, objective.MeanVariance(mean), trapped)] * 2,
                initial_weights=equal_weights(),
                terminal_weights=np.eye(N)[0],
            )
