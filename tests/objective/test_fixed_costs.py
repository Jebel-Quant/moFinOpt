# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Tests for ``objective.FixedTradingCost``: a fixed cost per traded asset (cookbook 6.2)."""

from __future__ import annotations

from itertools import product

import numpy as np
import pytest
from api_data import sample_model, values

from mofinopt import OptimizationError, constraint, frontier, multiperiod, objective, optimize, risk

#: MOSEK stops a mixed-integer search within a relative gap of 1e-4 by default.
MIO_GAP = 1e-4
#: The current holdings of the five-asset tests: fully invested, every asset held.
CURRENT = np.array([0.3, 0.25, 0.2, 0.15, 0.1])
LONG_ONLY = [constraint.LongOnly(), constraint.FullyInvested(), constraint.PositionBounds(upper=1.0)]
#: Bounds without a budget, for the self-financing tests (which bring their own).
BOUNDS = [constraint.Cash(), constraint.LongOnly(), constraint.PositionBounds(upper=1.0)]


def mean_variance(model: risk.SampleCovariance, mean: dict, weights: np.ndarray, risk_aversion: float) -> float:
    """The mean-variance objective ``mu' w - (gamma / 2) w' Sigma w``."""
    return float(values(mean) @ weights - 0.5 * risk_aversion * model.variance(weights))


#: A weight whose trade indicator is off can still move by up to big-M times MOSEK's
#: integrality tolerance (``mioTolAbsRelaxInt``, 1e-5); every big-M here is at most 1.
INTEGRALITY_NOISE = 1e-5


def traded(weights: np.ndarray, tolerance: float = INTEGRALITY_NOISE) -> np.ndarray:
    """Which assets moved away from ``CURRENT`` by more than the solver's integrality noise."""
    return np.abs(weights - CURRENT) > tolerance


def fixed_cost(weights: np.ndarray, buy: float, sell: float) -> float:
    """The fixed cost of moving from ``CURRENT`` to ``weights``."""
    trade = weights - CURRENT
    moved = traded(weights)
    return float(buy * np.sum(moved & (trade > 0)) + sell * np.sum(moved & (trade < 0)))


def brute_force(model: risk.SampleCovariance, mean: dict, risk_aversion: float, buy: float, sell: float) -> float:
    """The best net objective over every hold / buy / sell pattern of the five assets.

    Each pattern fixes the held assets at ``CURRENT``, lets bought ones rise and sold
    ones fall within [0, 1], solves the continuous problem and charges the pattern's
    fixed cost. A pattern whose optimum leaves a flagged asset unchanged overcharges,
    but the pattern without that asset is in the list too, so the maximum is exact.
    """
    best = -np.inf
    goal = objective.MeanVariance(mean, risk_aversion)
    for sides in product(("hold", "buy", "sell"), repeat=len(CURRENT)):
        lower, upper = CURRENT.copy(), CURRENT.copy()
        for i, side in enumerate(sides):
            if side == "buy":
                upper[i] = 1.0
            elif side == "sell":
                lower[i] = 0.0
        try:
            result = optimize(model, goal, [constraint.FullyInvested(), constraint.PositionBounds(lower, upper)])
        except OptimizationError:
            continue
        cost = buy * sides.count("buy") + sell * sides.count("sell")
        best = max(best, mean_variance(model, mean, values(result.weights), risk_aversion) - cost)
    return best


class TestCallSite:
    """Validation where the penalty is written; no license needed."""

    @pytest.mark.parametrize("cost", [-1e-4, float("nan"), float("inf"), np.array([1e-4, -1e-4])])
    def test_buy_is_finite_and_non_negative(self, cost: object) -> None:
        """Negative, NaN and infinite costs fail, per asset too."""
        with pytest.raises(ValueError, match="FixedTradingCost: buy must be finite and non-negative"):
            objective.FixedTradingCost(cost)  # type: ignore[arg-type]

    def test_sell_is_finite_and_non_negative(self) -> None:
        """The sell cost is checked like the buy cost."""
        with pytest.raises(ValueError, match="FixedTradingCost: sell must be finite and non-negative"):
            objective.FixedTradingCost(1e-4, -1e-4)

    def test_combines_as_a_penalty(self) -> None:
        """It is subtracted from a maximised objective like any other penalty."""
        cost = objective.FixedTradingCost(1e-4)
        goal = objective.MaximizeReturn({"a": 0.1}) - cost
        assert isinstance(goal, objective.Penalized)
        assert goal.penalties == (cost,)

    def test_self_financing_takes_it(self) -> None:
        """``SelfFinancing`` accepts a fixed cost, alone or with the other costs."""
        fixed = objective.FixedTradingCost(1e-4)
        assert constraint.SelfFinancing(fixed).costs == (fixed,)
        variable = objective.TradingCost(1e-3)
        assert constraint.SelfFinancing([fixed, variable]).costs == (fixed, variable)

    def test_self_financing_names_it_in_the_error(self) -> None:
        """The error for a wrong cost lists every accepted kind."""
        with pytest.raises(TypeError, match="FixedTradingCost"):
            constraint.SelfFinancing([objective.L1Penalty(0.1)])  # type: ignore[list-item]


@pytest.mark.usefixtures("mosek_license")
class TestSolve:
    """Solved mixed-integer portfolios, checked against brute force over the trade patterns."""

    def test_matches_brute_force(self) -> None:
        """Different buy and sell costs: the optimum equals the best of all 243 hold / buy / sell patterns."""
        model, mean = sample_model(n=5)
        buy, sell = 3e-4, 1e-4
        goal = objective.MeanVariance(mean, 2.0) - objective.FixedTradingCost(buy, sell)
        w = values(optimize(model, goal, LONG_ONLY, initial_weights=CURRENT).weights)

        net = mean_variance(model, mean, w, 2.0) - fixed_cost(w, buy, sell)
        assert net == pytest.approx(brute_force(model, mean, 2.0, buy, sell), rel=MIO_GAP, abs=1e-7)

    def test_fewer_trades_than_without(self) -> None:
        """The cost changes the answer: without it all five assets trade, with it only two."""
        model, mean = sample_model(n=5)
        goal = objective.MeanVariance(mean, 2.0)
        free = optimize(model, goal, LONG_ONLY, initial_weights=CURRENT)
        costed = optimize(model, goal - objective.FixedTradingCost(2e-4), LONG_ONLY, initial_weights=CURRENT)

        assert np.sum(traded(values(free.weights))) == 5
        assert np.sum(traded(values(costed.weights))) == 2
        # The trades that count are real ones, far above the noise threshold.
        moves = np.abs(values(costed.weights) - CURRENT)
        assert np.all(moves[traded(values(costed.weights))] > 1e-2)

    def test_a_large_cost_suppresses_every_trade(self) -> None:
        """A fixed cost above any trade's gain keeps the current holdings."""
        model, mean = sample_model(n=5)
        goal = objective.MeanVariance(mean, 2.0) - objective.FixedTradingCost(1e-2)
        result = optimize(model, goal, LONG_ONLY, initial_weights=CURRENT)
        np.testing.assert_allclose(values(result.weights), CURRENT, atol=1e-7)

    def test_zero_cost_reproduces_the_problem_without_it(self) -> None:
        """A zero fixed cost changes nothing but the problem class."""
        model, mean = sample_model(n=5)
        goal = objective.MeanVariance(mean, 2.0)
        plain = optimize(model, goal, LONG_ONLY, initial_weights=CURRENT)
        zero = optimize(model, goal - objective.FixedTradingCost(0.0), LONG_ONLY, initial_weights=CURRENT)
        assert mean_variance(model, mean, values(zero.weights), 2.0) == pytest.approx(
            mean_variance(model, mean, values(plain.weights), 2.0), rel=MIO_GAP, abs=1e-7
        )

    def test_per_asset_costs_by_label(self) -> None:
        """A cost per asset as a mapping: an asset too dear to trade stays where it is."""
        model, mean = sample_model(n=5)
        labels = list(model.assets)
        buy = dict.fromkeys(labels, 0.0)
        buy[labels[2]] = 1.0
        goal = objective.MeanVariance(mean, 2.0) - objective.FixedTradingCost(buy, 0.0)
        w = values(optimize(model, goal, LONG_ONLY, initial_weights=CURRENT).weights)
        assert w[2] <= CURRENT[2] + 1e-7

    def test_with_a_variable_cost_and_max_trades(self) -> None:
        """Fixed plus variable costs and a trade limit share the same trade split and binaries."""
        model, mean = sample_model(n=5)
        goal = objective.MeanVariance(mean, 2.0) - objective.FixedTradingCost(1e-4) - objective.TradingCost(1e-3)
        result = optimize(model, goal, [*LONG_ONLY, constraint.MaxTrades(1)], initial_weights=CURRENT)
        w = values(result.weights)
        # A fully invested portfolio can't move a single asset, so the limit of one means none.
        np.testing.assert_allclose(w, CURRENT, atol=1e-7)

        two = optimize(model, goal, [*LONG_ONLY, constraint.MaxTrades(2)], initial_weights=CURRENT)
        assert np.sum(traded(values(two.weights))) == 2

    def test_self_financing_charges_the_exact_cost(self) -> None:
        """Paid out of the portfolio, the result charges the fixed and variable costs exactly."""
        model, mean = sample_model(n=5)
        fixed, variable = objective.FixedTradingCost(2e-4), objective.TradingCost(1e-3)
        result = optimize(
            model,
            objective.MeanVariance(mean, 2.0),
            [*BOUNDS, constraint.SelfFinancing([fixed, variable])],
            initial_weights=CURRENT,
        )
        w = values(result.weights)
        trade = w - CURRENT
        expected = 2e-4 * np.sum(traded(w)) + 1e-3 * np.abs(trade).sum()

        assert np.sum(traded(w)) > 0
        assert result.trading_cost == pytest.approx(expected, rel=1e-9)
        assert result.cash is not None
        assert w.sum() + result.cash + result.trading_cost == pytest.approx(1.0, abs=1e-12)

    def test_self_financing_before_the_bounds(self) -> None:
        """``SelfFinancing`` runs after the bounds wherever it is listed, so its big-M values exist."""
        model, mean = sample_model(n=5)
        costs = constraint.SelfFinancing(objective.FixedTradingCost(2e-4))
        first = optimize(model, objective.MeanVariance(mean, 2.0), [costs, *BOUNDS], initial_weights=CURRENT)
        last = optimize(model, objective.MeanVariance(mean, 2.0), [*BOUNDS, costs], initial_weights=CURRENT)
        np.testing.assert_allclose(values(first.weights), values(last.weights), atol=2 * INTEGRALITY_NOISE)

    def test_untraded_assets_are_not_charged(self) -> None:
        """A cost so large nothing trades: the self-financed portfolio pays nothing."""
        model, mean = sample_model(n=5)
        result = optimize(
            model,
            objective.MeanVariance(mean, 2.0),
            [*BOUNDS, constraint.SelfFinancing(objective.FixedTradingCost(1.0))],
            initial_weights=np.concatenate([CURRENT[:-1], [0.0]]),
        )
        assert result.trading_cost == 0.0

    def test_frontier(self) -> None:
        """The cost holds at every point of a frontier: the higher the risk aversion, the fewer trades."""
        model, mean = sample_model(n=5)
        goal = objective.MeanVariance(mean, 1.0) - objective.FixedTradingCost(2e-4)
        results = frontier(model, goal, LONG_ONLY, risk_aversions=[0.5, 2.0], initial_weights=CURRENT)
        single = optimize(
            model,
            objective.MeanVariance(mean, 2.0) - objective.FixedTradingCost(2e-4),
            LONG_ONLY,
            initial_weights=CURRENT,
        )
        np.testing.assert_allclose(values(results[1].weights), values(single.weights), atol=2 * INTEGRALITY_NOISE)

    def test_needs_initial_weights(self) -> None:
        """Without the current holdings there is no trade to charge."""
        model, mean = sample_model(n=5)
        goal = objective.MeanVariance(mean, 2.0) - objective.FixedTradingCost(1e-4)
        with pytest.raises(ValueError, match="FixedTradingCost needs the current holdings"):
            optimize(model, goal, LONG_ONLY)

    def test_needs_finite_bounds(self) -> None:
        """Without an upper bound, declared or implied by a budget, there is no big-M value for a buy."""
        model, mean = sample_model(n=5)
        goal = objective.MeanVariance(mean, 2.0) - objective.FixedTradingCost(1e-4)
        with pytest.raises(ValueError, match="FixedTradingCost needs a finite lower and upper bound"):
            optimize(model, goal, [constraint.LongOnly(), constraint.MaxLeverage(1.0)], initial_weights=CURRENT)


@pytest.mark.usefixtures("mosek_license")
class TestImpliedBounds:
    """A budget implies the bounds the binaries need, also when no integer constraint asks for them (#266)."""

    #: Two solves of one problem may each carry the integrality noise.
    SAME = 2 * INTEGRALITY_NOISE
    #: No upper bound is declared: it follows from the budget and the lower bounds.
    IMPLIED = (constraint.LongOnly(), constraint.FullyInvested())

    @staticmethod
    def costed(mean: dict) -> objective.Objective:
        """Mean-variance less a fixed cost: the only part of the problem with binaries."""
        return objective.MeanVariance(mean, 2.0) - objective.FixedTradingCost(2e-4)

    def test_optimize(self) -> None:
        """The same portfolio as with the upper bound of 1 written out."""
        model, mean = sample_model(n=5)
        implied = optimize(model, self.costed(mean), self.IMPLIED, initial_weights=CURRENT)
        declared = optimize(model, self.costed(mean), LONG_ONLY, initial_weights=CURRENT)
        np.testing.assert_allclose(values(implied.weights), values(declared.weights), atol=self.SAME)

    def test_frontier(self) -> None:
        """Every point of a frontier gets the implied bounds."""
        model, mean = sample_model(n=5)
        implied, declared = (
            frontier(model, self.costed(mean), limits, risk_aversions=[1.0, 4.0], initial_weights=CURRENT)
            for limits in (self.IMPLIED, LONG_ONLY)
        )
        for one, other in zip(implied, declared, strict=True):
            np.testing.assert_allclose(values(one.weights), values(other.weights), atol=self.SAME)

    def test_plan(self) -> None:
        """Every period of a plan gets them; a later period also needs those of the one before."""
        model, mean = sample_model(n=5)
        implied, declared = (
            multiperiod.optimize([multiperiod.Period(model, self.costed(mean), limits)] * 2, initial_weights=CURRENT)
            for limits in (self.IMPLIED, LONG_ONLY)
        )
        for one, other in zip(implied.periods, declared.periods, strict=True):
            np.testing.assert_allclose(values(one.weights), values(other.weights), atol=self.SAME)

    def test_plan_with_an_integer_constraint_in_a_later_period(self) -> None:
        """``MaxTrades`` in period two needs period one's bounds, which only a budget implies there."""
        model, mean = sample_model(n=5)
        goal = objective.MeanVariance(mean, 2.0)
        periods = [
            multiperiod.Period(model, goal, self.IMPLIED),
            multiperiod.Period(model, goal, [*self.IMPLIED, constraint.MaxTrades(2)]),
        ]
        plan = multiperiod.optimize(periods, initial_weights=CURRENT)
        trade = np.abs(values(plan.periods[1].weights) - values(plan.periods[0].weights))
        assert np.sum(trade > INTEGRALITY_NOISE) <= 2

    def test_still_needs_a_budget(self) -> None:
        """Without a budget nothing implies the upper bounds, and the error names the assets."""
        model, mean = sample_model(n=5)
        with pytest.raises(ValueError, match="FixedTradingCost needs a finite lower and upper bound"):
            optimize(model, self.costed(mean), [constraint.LongOnly()], initial_weights=CURRENT)
