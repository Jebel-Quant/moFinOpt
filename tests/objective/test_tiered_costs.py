# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Tests for tiered (convex piecewise-linear) trading costs, ``objective.TradingCost`` with tiers (issue #111)."""

from __future__ import annotations

import math

import mosek.fusion as mf
import numpy as np
import pytest
from api_data import sample_model, values

from mofinopt import constraint, multiperiod, objective, optimize, risk

N = 8
RISK_AVERSION = 2.0
TIERS = [(0.02, 0.001), (0.05, 0.004), (math.inf, 0.01)]
LONG_ONLY = [constraint.LongOnly(), constraint.FullyInvested()]


def plain_cost(trade: np.ndarray, tiers: list[tuple[float, float]]) -> float:
    """The tiered cost of trade sizes ``trade >= 0``, tier by tier: each rate on the slice of the trade in its band."""
    total = 0.0
    for size in trade:
        lower = 0.0
        for edge, rate in tiers:
            total += rate * min(max(size - lower, 0.0), edge - lower)
            lower = edge
    return total


def start(n: int = N) -> np.ndarray:
    """Current holdings far from the optimum, so the optimiser trades."""
    weights = np.zeros(n)
    weights[0] = 1.0
    return weights


def utility(model: risk.SampleCovariance, mean: np.ndarray, weights: np.ndarray, cost: float) -> float:
    """``mu' w - (RISK_AVERSION / 2) w' S w - cost``, the objective of the penalised problem."""
    return float(mean @ weights - RISK_AVERSION / 2 * weights @ model.covariance() @ weights - cost)


def fusion_reference(model: risk.SampleCovariance, mean: np.ndarray, x0: np.ndarray) -> np.ndarray:
    """The tiered problem written out in Fusion with one variable per tier (segments), not the max of pieces."""
    n = len(mean)
    widths = [0.02, 0.03, math.inf]
    rates = [0.001, 0.004, 0.01]
    factor = np.linalg.cholesky(model.covariance())
    with mf.Model("tiered-reference") as m:
        w = m.variable(n, mf.Domain.greaterThan(0.0))
        m.constraint(mf.Expr.sum(w), mf.Domain.equalsTo(1.0))
        segments = []
        for width in widths:
            domain = mf.Domain.inRange(0.0, width) if math.isfinite(width) else mf.Domain.greaterThan(0.0)
            segments.append(m.variable(n, domain))
        sells = m.variable(n, mf.Domain.greaterThan(0.0))
        buys = mf.Expr.add(segments)
        m.constraint(mf.Expr.sub(mf.Expr.sub(buys, sells), mf.Expr.sub(w, x0)), mf.Domain.equalsTo(0.0))
        variance = m.variable(mf.Domain.greaterThan(0.0))
        m.constraint(mf.Expr.vstack(0.5, variance, mf.Expr.mul(factor.T, w)), mf.Domain.inRotatedQCone())
        cost = mf.Expr.add(
            mf.Expr.add(
                [mf.Expr.mul(rate, mf.Expr.sum(segment)) for rate, segment in zip(rates, segments, strict=True)]
            ),
            mf.Expr.mul(0.002, mf.Expr.sum(sells)),
        )
        objective_value = mf.Expr.sub(
            mf.Expr.sub(mf.Expr.dot(mean, w), mf.Expr.mul(RISK_AVERSION / 2, variance)),
            cost,
        )
        m.objective(mf.ObjectiveSense.Maximize, objective_value)
        m.solve()
        return np.asarray(w.level(), dtype=np.float64)


def actual(weights: np.ndarray, x0: np.ndarray, buy: list[tuple[float, float]], sell: float) -> float:
    """The exact cost of the trade ``weights - x0`` with tiered buys and a flat sell rate."""
    trade = weights - x0
    return plain_cost(np.maximum(trade, 0.0), buy) + sell * float(np.sum(np.maximum(-trade, 0.0)))


class TestValidation:
    """Tiers are checked at construction."""

    def test_tiers_are_stored_as_float_pairs(self) -> None:
        """Lists become a tuple of float pairs, so the repr is stable."""
        cost = objective.TradingCost([[0.02, 1e-3], [math.inf, 3e-3]])
        assert cost.buy == ((0.02, 0.001), (math.inf, 0.003))
        assert repr(cost) == "TradingCost(buy=((0.02, 0.001), (inf, 0.003)), sell=None)"

    @pytest.mark.parametrize(
        ("tiers", "message"),
        [
            ([(0.02, 0.004), (math.inf, 0.001)], "volume discounts"),
            ([(0.02, 0.001), (0.5, 0.002)], "the last one math.inf"),
            ([(0.0, 0.001), (math.inf, 0.002)], "positive and finite"),
            ([(0.05, 0.001), (0.02, 0.002), (math.inf, 0.003)], "strictly increasing"),
            ([(0.02, -0.001), (math.inf, 0.002)], "finite and non-negative"),
            ([(0.02, 0.001), (math.inf, math.inf)], "finite and non-negative"),
        ],
    )
    def test_malformed_tiers_are_refused(self, tiers: list[tuple[float, float]], message: str) -> None:
        """Non-convex or malformed tiers fail at the call, on either side."""
        with pytest.raises(ValueError, match=message):
            objective.TradingCost(tiers)
        with pytest.raises(ValueError, match=f"TradingCost: sell: .*{message}"):
            objective.TradingCost(0.001, sell=tiers)

    def test_flat_rates_are_still_checked(self) -> None:
        """A plain negative rate is refused as before."""
        with pytest.raises(ValueError, match="TradingCost: buy must be finite and non-negative"):
            objective.TradingCost(-0.001)


@pytest.mark.usefixtures("mosek_license")
class TestSolved:
    """Tiered costs in solved portfolios."""

    @pytest.mark.parametrize("target", [0.0, 0.01, 0.02, 0.035, 0.05, 0.3])
    def test_booked_cost_matches_plain_evaluation(self, target: float) -> None:
        """With the weights pinned, ``SelfFinancing`` books exactly the tier-by-tier cost of the trade.

        Trades land below, at and above each breakpoint. Tolerance 1e-12 (the booked
        cost is evaluated from the solved weights, which the bounds pin).
        """
        model, _ = sample_model(0, N)
        x0 = np.full(N, 1.0 / N)
        pinned = x0 / 2  # sell half of every position, leaving room for cash to pay the cost
        pinned[0] = x0[0] + target
        cost = objective.TradingCost(TIERS, sell=0.002)
        result = optimize(
            model,
            objective.MinimizeRisk(),
            [constraint.PositionBounds(pinned, pinned), constraint.Cash(), constraint.SelfFinancing(cost)],
            initial_weights=x0,
        )
        assert result.trading_cost == pytest.approx(
            actual(values(result.weights), x0, TIERS, 0.002), rel=1e-12, abs=1e-15
        )

    @pytest.mark.parametrize(
        ("buy", "sell"), [(0.003, None), (0.003, 0.001), ([0.001 * (i + 1) for i in range(N)], 0.002)]
    )
    def test_single_tier_is_the_flat_rate(self, buy: float | list[float], sell: float | None) -> None:
        """``[(math.inf, r)]`` builds the same model as ``r``: identical weights (atol 1e-12).

        A per-asset list of rates is not mistaken for tiers: it is passed through unchanged.
        """
        model, mean = sample_model(1, N)
        x0 = start()
        flat = optimize(
            model,
            objective.MeanVariance(mean, RISK_AVERSION) - objective.TradingCost(buy, sell=sell),
            LONG_ONLY,
            initial_weights=x0,
        )
        tiered_buy = buy if isinstance(buy, list) else [(math.inf, buy)]
        tiered_sell = None if sell is None else [(math.inf, sell)]
        tiered = optimize(
            model,
            objective.MeanVariance(mean, RISK_AVERSION) - objective.TradingCost(tiered_buy, sell=tiered_sell),
            LONG_ONLY,
            initial_weights=x0,
        )
        np.testing.assert_allclose(values(tiered.weights), values(flat.weights), atol=1e-12)

    def test_matches_fusion_reference(self) -> None:
        """The max-of-pieces model and a segment-per-tier Fusion model agree.

        Their exact objectives agree to 1e-8 (absolute: the optimum is close to zero,
        and 1e-8 is about the solver's accuracy). The optimum is flat, so objectives a
        billionth apart can sit 3e-5 apart in weights: those are compared to 1e-4.
        """
        model, mean = sample_model(2, N)
        x0 = start()
        result = optimize(
            model,
            objective.MeanVariance(mean, RISK_AVERSION) - objective.TradingCost(TIERS, sell=0.002),
            LONG_ONLY,
            initial_weights=x0,
        )
        ours = values(result.weights)
        mu = values(mean)
        reference = fusion_reference(model, mu, x0)
        mine = utility(model, mu, ours, actual(ours, x0, TIERS, 0.002))
        theirs = utility(model, mu, reference, actual(reference, x0, TIERS, 0.002))
        assert mine == pytest.approx(theirs, abs=1e-8)
        np.testing.assert_allclose(ours, reference, atol=1e-4)

    def test_steep_upper_tier_caps_each_trade(self) -> None:
        """A free first 2% and a prohibitive rate above it: no asset trades more than 2% (atol 1e-6)."""
        model, mean = sample_model(3, N)
        x0 = np.full(N, 1.0 / N)
        cost = objective.TradingCost([(0.02, 0.0), (math.inf, 10.0)])
        result = optimize(model, objective.MeanVariance(mean, RISK_AVERSION) - cost, LONG_ONLY, initial_weights=x0)
        trades = np.abs(values(result.weights) - x0)
        assert trades.max() <= 0.02 + 1e-6
        assert trades.max() >= 0.02 - 1e-6

    def test_sell_tiers_default_to_buy_tiers(self) -> None:
        """``sell=None`` reuses the buy tiers: the same weights as passing them twice (atol 1e-12)."""
        model, mean = sample_model(4, N)
        x0 = start()
        goal = objective.MeanVariance(mean, RISK_AVERSION)
        once = optimize(model, goal - objective.TradingCost(TIERS), LONG_ONLY, initial_weights=x0)
        twice = optimize(model, goal - objective.TradingCost(TIERS, sell=TIERS), LONG_ONLY, initial_weights=x0)
        np.testing.assert_allclose(values(once.weights), values(twice.weights), atol=1e-12)

    def test_self_financing_pays_the_tiered_cost(self) -> None:
        """Paid out of the portfolio: weights + cash + cost is the budget (1e-9); the booked cost is exact (1e-12)."""
        model, mean = sample_model(5, N)
        x0 = np.full(N, 1.0 / N)
        cost = objective.TradingCost(TIERS, sell=0.002)
        result = optimize(
            model,
            objective.MaximizeReturn(mean),
            [
                constraint.LongOnly(),
                constraint.PositionBounds(0.0, 0.3),
                constraint.Cash(),
                constraint.SelfFinancing(cost),
            ],
            initial_weights=x0,
        )
        w = values(result.weights)
        assert result.cash is not None
        assert result.trading_cost == pytest.approx(actual(w, x0, TIERS, 0.002), rel=1e-12)
        assert result.trading_cost > 0
        assert w.sum() + result.cash + result.trading_cost == pytest.approx(1.0, abs=1e-9)

    def test_tiers_apply_per_period_in_a_plan(self) -> None:
        """In a plan each period's trade is tiered against the period before: no move above the free 2% (atol 1e-6)."""
        x0 = np.full(N, 1.0 / N)
        cost = objective.TradingCost([(0.02, 0.0), (math.inf, 10.0)])
        periods = []
        for seed in range(3):
            model, mean = sample_model(10 + seed, N)
            periods.append(multiperiod.Period(model, objective.MeanVariance(mean, RISK_AVERSION) - cost, LONG_ONLY))
        plan = multiperiod.optimize(periods, initial_weights=x0)
        path = np.vstack([x0, *[values(result.weights) for result in plan.periods]])
        moves = np.abs(np.diff(path, axis=0))
        assert moves.max() <= 0.02 + 1e-6
        assert (moves.max(axis=1) >= 0.02 - 1e-6).any()
