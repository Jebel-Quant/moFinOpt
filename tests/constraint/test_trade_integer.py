# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Tests for the trade-based mixed-integer constraints ``MaxTrades`` and ``MinTrade`` (cookbook 6.4, 6.5)."""

from __future__ import annotations

from itertools import combinations, product

import numpy as np
import pytest
from api_data import sample_model, values

from mofinopt import OptimizationError, constraint, frontier, objective, optimize, risk

#: MOSEK stops a mixed-integer search within a relative gap of 1e-4 by default.
MIO_GAP = 1e-4
#: The current holdings of the five-asset tests: fully invested, every asset held.
CURRENT = np.array([0.3, 0.25, 0.2, 0.15, 0.1])
LONG_ONLY = [constraint.LongOnly(), constraint.FullyInvested(), constraint.PositionBounds(upper=1.0)]


def mean_variance(model: risk.SampleCovariance, mean: dict, weights: np.ndarray, risk_aversion: float) -> float:
    """The mean-variance objective ``mu' w - (gamma / 2) w' Sigma w``."""
    return float(values(mean) @ weights - 0.5 * risk_aversion * model.variance(weights))


def best_with_bounds(
    model: risk.SampleCovariance, mean: dict, risk_aversion: float, boxes: list[tuple[np.ndarray, np.ndarray]]
) -> float:
    """Brute force: the best objective over fully invested portfolios in any of the given boxes."""
    best = -np.inf
    goal = objective.MeanVariance(mean, risk_aversion)
    for lower, upper in boxes:
        try:
            result = optimize(model, goal, [constraint.FullyInvested(), constraint.PositionBounds(lower, upper)])
        except OptimizationError:
            continue
        best = max(best, mean_variance(model, mean, values(result.weights), risk_aversion))
    return best


def trade_set_boxes(n: int, largest: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """One box per set of at most ``largest`` traded assets: the others stay at ``CURRENT``, the set in [0, 1]."""
    boxes = []
    for size in range(largest + 1):
        for traded in combinations(range(n), size):
            inside = np.isin(np.arange(n), traded)
            boxes.append((np.where(inside, 0.0, CURRENT), np.where(inside, 1.0, CURRENT)))
    return boxes


def ticket_boxes(n: int, size: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """One box per choice of hold / buy at least ``size`` / sell at least ``size`` for each asset, within [0, 1]."""
    boxes = []
    for sides in product(("hold", "buy", "sell"), repeat=n):
        lower, upper = CURRENT.copy(), CURRENT.copy()
        for i, side in enumerate(sides):
            if side == "buy":
                lower[i], upper[i] = CURRENT[i] + size, 1.0
            elif side == "sell":
                lower[i], upper[i] = 0.0, CURRENT[i] - size
        if np.all(lower <= upper):
            boxes.append((lower, upper))
    return boxes


def traded(weights: np.ndarray, tolerance: float = 1e-6) -> np.ndarray:
    """Which assets moved away from ``CURRENT``."""
    return np.abs(weights - CURRENT) > tolerance


class TestCallSite:
    """Validation where the constraint is written; no license needed."""

    @pytest.mark.parametrize("count", [-1, 2.5, True, "3"])
    def test_count_is_a_whole_number(self, count: object) -> None:
        """Negatives, fractions, booleans and strings fail; zero is allowed."""
        with pytest.raises(ValueError, match="whole number of at least 0"):
            constraint.MaxTrades(count)  # type: ignore[arg-type]

    def test_zero_and_numpy_counts_are_accepted(self) -> None:
        """Zero (no trades) and numpy integers are whole numbers."""
        assert constraint.MaxTrades(0).count == 0
        assert constraint.MaxTrades(np.int64(3)).count == 3

    @pytest.mark.parametrize("size", [0.0, -0.1, float("nan"), float("inf")])
    def test_size_is_finite_and_positive(self, size: float) -> None:
        """Zero, negative, NaN and infinite sizes fail."""
        with pytest.raises(ValueError, match="finite and positive"):
            constraint.MinTrade(size)


@pytest.mark.usefixtures("mosek_license")
class TestSolve:
    """Solved mixed-integer portfolios, checked against brute force over the trade sets."""

    def test_max_trades_matches_brute_force(self) -> None:
        """At most 2 of 5 assets traded equals the best of all 16 trade sets."""
        model, mean = sample_model(n=5)
        result = optimize(
            model, objective.MeanVariance(mean, 2.0), [*LONG_ONLY, constraint.MaxTrades(2)], initial_weights=CURRENT
        )
        w = values(result.weights)

        assert np.sum(traded(w)) <= 2
        best = best_with_bounds(model, mean, 2.0, trade_set_boxes(5, 2))
        assert mean_variance(model, mean, w, 2.0) == pytest.approx(best, rel=MIO_GAP, abs=1e-7)

    def test_the_limit_binds(self) -> None:
        """Without the limit the optimum trades more assets, so the test above is not vacuous."""
        model, mean = sample_model(n=5)
        free = optimize(model, objective.MeanVariance(mean, 2.0), LONG_ONLY, initial_weights=CURRENT)
        assert np.sum(traded(values(free.weights))) > 2

    def test_max_trades_zero_keeps_the_holdings(self) -> None:
        """No trades allowed: the result is the current portfolio."""
        model, mean = sample_model(n=5)
        result = optimize(
            model, objective.MeanVariance(mean, 2.0), [*LONG_ONLY, constraint.MaxTrades(0)], initial_weights=CURRENT
        )
        np.testing.assert_allclose(values(result.weights), CURRENT, atol=1e-7)
        assert result.turnover == pytest.approx(0.0, abs=1e-6)

    def test_min_trade_matches_brute_force(self) -> None:
        """Every trade is 0 or at least 0.1: the optimum equals the best of all 243 hold/buy/sell patterns."""
        model, mean = sample_model(n=5)
        result = optimize(
            model, objective.MeanVariance(mean, 2.0), [*LONG_ONLY, constraint.MinTrade(0.1)], initial_weights=CURRENT
        )
        w = values(result.weights)
        size = np.abs(w - CURRENT)

        assert not np.any((size > 1e-6) & (size < 0.1 - 1e-6))
        best = best_with_bounds(model, mean, 2.0, ticket_boxes(5, 0.1))
        assert mean_variance(model, mean, w, 2.0) == pytest.approx(best, rel=MIO_GAP, abs=1e-7)

    def test_min_trade_binds(self) -> None:
        """Without the minimum some trade is smaller than 0.1, so the test above is not vacuous."""
        model, mean = sample_model(n=5)
        free = optimize(model, objective.MeanVariance(mean, 2.0), LONG_ONLY, initial_weights=CURRENT)
        size = np.abs(values(free.weights) - CURRENT)
        assert np.any((size > 1e-6) & (size < 0.1))

    def test_trades_and_positions_together_match_brute_force(self) -> None:
        """At most 3 trades and at most 3 positions: brute force over trade sets and the positions kept."""
        model, mean = sample_model(n=5)
        result = optimize(
            model,
            objective.MeanVariance(mean, 2.0),
            [*LONG_ONLY, constraint.MaxTrades(3), constraint.MaxPositions(3)],
            initial_weights=CURRENT,
        )
        w = values(result.weights)
        assert np.sum(traded(w)) <= 3
        assert np.sum(w > 1e-6) <= 3

        # Every untraded asset stays held, so a trade set S leaves 3 - (5 - |S|) positions for S.
        boxes = []
        for size in range(4):
            for trade_set in combinations(range(5), size):
                room = 3 - (5 - size)
                for kept in (k for m in range(max(room, 0) + 1) for k in combinations(trade_set, m)):
                    lower = np.where(np.isin(range(5), trade_set), 0.0, CURRENT)
                    upper = np.where(np.isin(range(5), kept), 1.0, lower)
                    boxes.append((lower, upper))
        best = best_with_bounds(model, mean, 2.0, boxes)
        assert mean_variance(model, mean, w, 2.0) == pytest.approx(best, rel=MIO_GAP, abs=1e-7)

    def test_min_trade_with_min_position(self) -> None:
        """Ticket size and buy-in threshold together: every trade and every holding respects its minimum."""
        model, mean = sample_model(n=5)
        result = optimize(
            model,
            objective.MeanVariance(mean, 2.0),
            [*LONG_ONLY, constraint.MinTrade(0.05), constraint.MinPosition(0.12)],
            initial_weights=CURRENT,
        )
        w = values(result.weights)
        size = np.abs(w - CURRENT)

        assert not np.any((size > 1e-6) & (size < 0.05 - 1e-6))
        assert not np.any((w > 1e-6) & (w < 0.12 - 1e-6))

    def test_shares_the_split_with_trading_costs(self) -> None:
        """With a variable cost the buy/sell split is the real trade, and the result reports it."""
        model, mean = sample_model(n=5)
        result = optimize(
            model,
            objective.MeanVariance(mean, 2.0) - objective.TradingCost(0.01),
            [*LONG_ONLY, constraint.MaxTrades(2)],
            initial_weights=CURRENT,
        )
        w = values(result.weights)
        assert np.sum(traded(w)) <= 2
        assert result.turnover == pytest.approx(float(np.abs(w - CURRENT).sum()), abs=1e-9)

    def test_frontier_keeps_the_limit_at_every_point(self) -> None:
        """Frontier re-solves the integer model for each risk aversion."""
        model, mean = sample_model(n=5)
        points = frontier(
            model,
            objective.MeanVariance(mean),
            [*LONG_ONLY, constraint.MaxTrades(2)],
            risk_aversions=[0.5, 2.0, 8.0],
            initial_weights=CURRENT,
        )
        for point in points:
            assert np.sum(traded(values(point.weights))) <= 2

    @pytest.mark.parametrize("limit", [constraint.MaxTrades(2), constraint.MinTrade(0.1)])
    def test_needs_initial_weights(self, limit: constraint.Constraint) -> None:
        """Without the current holdings there is no trade to count."""
        model, mean = sample_model(n=5)
        name = type(limit).__name__
        with pytest.raises(ValueError, match=f"{name} needs the current holdings"):
            optimize(model, objective.MeanVariance(mean), [*LONG_ONLY, limit])

    @pytest.mark.parametrize(
        "bounds",
        [
            [constraint.FullyInvested()],
            [constraint.LongOnly(), constraint.MaxLeverage(1.0)],
            [constraint.PositionBounds(upper=0.5), constraint.MaxLeverage(2.0)],
        ],
    )
    def test_needs_finite_bounds(self, bounds: list[constraint.Constraint]) -> None:
        """No upper bound, or no lower bound, is refused with the unbounded assets named."""
        model, mean = sample_model(n=5)
        with pytest.raises(ValueError, match="MaxTrades needs a finite lower and upper bound on every weight"):
            optimize(model, objective.MeanVariance(mean), [*bounds, constraint.MaxTrades(2)], initial_weights=CURRENT)
