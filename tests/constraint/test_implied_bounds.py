# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Position bounds implied by a budget, the big-M values of the integer constraints."""

from __future__ import annotations

import numpy as np
import pytest
from api_data import sample_model, values

from mofinopt import constraint, multiperiod, objective, optimize
from mofinopt._problem._core import _sum_of_others

LONG_ONLY = [constraint.LongOnly(), constraint.FullyInvested()]


class TestSumOfOthers:
    """The helper behind the implied bounds; no license needed."""

    def test_finite(self) -> None:
        """Each entry gets the sum of the others."""
        np.testing.assert_allclose(_sum_of_others(np.array([0.1, 0.2, 0.3])), [0.5, 0.4, 0.3])

    def test_one_infinite(self) -> None:
        """Only the infinite entry itself still has finite others."""
        result = _sum_of_others(np.array([0.0, -np.inf, 0.1]))
        assert np.isnan(result[0])
        assert result[1] == pytest.approx(0.1)
        assert np.isnan(result[2])

    def test_two_infinite(self) -> None:
        """With two infinite entries, every sum of the others is undefined."""
        assert np.isnan(_sum_of_others(np.array([-np.inf, -np.inf, 0.0]))).all()


@pytest.mark.usefixtures("mosek_license")
class TestImpliedBounds:
    """Integer constraints get their big-M values from a budget when bounds aren't declared."""

    def test_max_positions_needs_no_position_bounds(self) -> None:
        """LongOnly + FullyInvested is enough, and equals declaring the upper bound 1."""
        model, mean = sample_model(n=8)
        goal = objective.MeanVariance(mean, 2.0)
        implied = optimize(model, goal, [*LONG_ONLY, constraint.MaxPositions(3)])
        declared = optimize(model, goal, [*LONG_ONLY, constraint.PositionBounds(upper=1.0), constraint.MaxPositions(3)])
        np.testing.assert_allclose(values(implied.weights), values(declared.weights), atol=1e-6)
        assert int((values(implied.weights) > 1e-6).sum()) <= 3

    def test_min_position(self) -> None:
        """A buy-in threshold works with LongOnly + FullyInvested alone."""
        model, mean = sample_model(n=8)
        result = optimize(model, objective.MeanVariance(mean, 2.0), [*LONG_ONLY, constraint.MinPosition(0.15)])
        held = values(result.weights)[values(result.weights) > 1e-6]
        assert (held >= 0.15 - 1e-6).all()

    def test_partial_budget(self) -> None:
        """Budget(0.5) with LongOnly caps each weight at 0.5, and the integer model runs."""
        model, mean = sample_model(n=6)
        result = optimize(
            model,
            objective.MaximizeReturn(mean),
            [constraint.LongOnly(), constraint.Budget(0.5), constraint.MaxPositions(1)],
        )
        w = values(result.weights)
        assert w.max() == pytest.approx(0.5, abs=1e-6)
        assert int((w > 1e-6).sum()) == 1

    def test_cash_with_a_floor_counts(self) -> None:
        """Cash bounded below keeps the implied upper bound finite."""
        model, mean = sample_model(n=6)
        constraints = [constraint.Cash(rate=0.01), *LONG_ONLY, constraint.MaxPositions(2)]
        result = optimize(model, objective.MeanVariance(mean, 4.0), constraints)
        assert int((values(result.weights) > 1e-6).sum()) <= 2

    def test_cash_without_a_floor_does_not(self) -> None:
        """Unbounded cash (borrowing) leaves the weights unbounded above: still refused."""
        model, mean = sample_model(n=4)
        constraints = [constraint.Cash(lower=None), *LONG_ONLY, constraint.MaxPositions(2)]
        with pytest.raises(ValueError, match="MaxPositions needs a finite lower and upper bound"):
            optimize(model, objective.MeanVariance(mean, 4.0), constraints)

    def test_lower_bound_from_upper_bounds(self) -> None:
        """PositionBounds(upper=0.5) + FullyInvested with 4 assets implies w >= 1 - 3 * 0.5."""
        model, mean = sample_model(n=4)
        constraints = [constraint.PositionBounds(upper=0.5), constraint.FullyInvested(), constraint.MaxPositions(3)]
        result = optimize(model, objective.MeanVariance(mean, 4.0), constraints)
        w = values(result.weights)
        assert int((np.abs(w) > 1e-6).sum()) <= 3
        assert w.min() >= -0.5 - 1e-6

    def test_declared_bounds_are_kept(self) -> None:
        """A declared upper bound tighter than the implied one is the one used."""
        model, mean = sample_model(n=6)
        constraints = [*LONG_ONLY, constraint.PositionBounds(upper=0.3), constraint.MaxPositions(4)]
        w = values(optimize(model, objective.MaximizeReturn(mean), constraints).weights)
        assert w.max() <= 0.3 + 1e-6

    def test_max_trades(self) -> None:
        """Trade binaries get their big-M values from the implied bounds too."""
        model, mean = sample_model(n=6)
        current = np.full(6, 1 / 6)
        result = optimize(
            model, objective.MeanVariance(mean, 2.0), [*LONG_ONLY, constraint.MaxTrades(2)], initial_weights=current
        )
        assert int((np.abs(values(result.weights) - current) > 1e-6).sum()) <= 2

    def test_multiperiod(self) -> None:
        """Every period of a plan completes its own bounds."""
        model, mean = sample_model(n=6)
        period = multiperiod.Period(model, objective.MeanVariance(mean, 2.0), [*LONG_ONLY, constraint.MaxPositions(2)])
        plan = multiperiod.optimize([period, period])
        for result in plan.periods:
            assert int((values(result.weights) > 1e-6).sum()) <= 2
