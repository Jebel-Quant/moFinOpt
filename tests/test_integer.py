# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Tests for the mixed-integer constraints ``MaxPositions`` (cardinality) and ``MinPosition`` (buy-in)."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pytest
from api_data import sample_model, values

from mofinopt import OptimizationError, constraint, frontier, objective, optimize, risk

#: MOSEK stops a mixed-integer search within a relative gap of 1e-4 by default.
MIO_GAP = 1e-4


def mean_variance(model: risk.SampleCovariance, mean: dict, weights: np.ndarray, risk_aversion: float) -> float:
    """The mean-variance objective ``mu' w - (gamma / 2) w' Sigma w``."""
    return float(values(mean) @ weights - 0.5 * risk_aversion * model.variance(weights))


def best_over_supports(
    model: risk.SampleCovariance,
    mean: dict,
    risk_aversion: float,
    supports: list[tuple[int, ...]],
    lower: float,
    upper: float,
    budget: list[constraint.Constraint],
) -> float:
    """Brute force: the best objective over the given supports, other weights fixed at zero."""
    best = -np.inf
    goal = objective.MeanVariance(mean, risk_aversion)
    for support in supports:
        inside = np.isin(np.arange(model.n_assets), support)
        bounds = constraint.PositionBounds(lower=np.where(inside, lower, 0.0), upper=np.where(inside, upper, 0.0))
        try:
            result = optimize(model, goal, [*budget, bounds])
        except OptimizationError:
            continue
        best = max(best, mean_variance(model, mean, values(result.weights), risk_aversion))
    return best


def subsets(n: int, largest: int) -> list[tuple[int, ...]]:
    """Every subset of ``range(n)`` with 1 .. ``largest`` members."""
    return [support for size in range(1, largest + 1) for support in combinations(range(n), size)]


class TestCallSite:
    """Validation where the constraint is written; no license needed."""

    @pytest.mark.parametrize("count", [0, -1, 2.5, True, "3"])
    def test_count_is_a_positive_whole_number(self, count: object) -> None:
        """Zero, negatives, fractions, booleans and strings fail."""
        with pytest.raises(ValueError, match="whole number"):
            constraint.MaxPositions(count)  # type: ignore[arg-type]

    def test_numpy_integer_count_is_accepted(self) -> None:
        """A numpy integer is a whole number too."""
        assert constraint.MaxPositions(np.int64(3)).count == 3

    @pytest.mark.parametrize("size", [0.0, -0.1, float("nan"), float("inf")])
    def test_size_is_finite_and_positive(self, size: float) -> None:
        """Zero, negative, NaN and infinite sizes fail."""
        with pytest.raises(ValueError, match="finite and positive"):
            constraint.MinPosition(size)


@pytest.mark.usefixtures("mosek_license")
class TestSolve:
    """Solved mixed-integer portfolios, checked against brute force over the supports."""

    def test_max_positions_long_only_matches_brute_force(self) -> None:
        """Long-only with at most 2 of 6 names equals the best of all 21 supports."""
        model, mean = sample_model(n=6)
        budget = [constraint.LongOnly(), constraint.FullyInvested()]
        result = optimize(
            model,
            objective.MeanVariance(mean, 2.0),
            [*budget, constraint.PositionBounds(upper=1.0), constraint.MaxPositions(2)],
        )
        w = values(result.weights)

        assert np.sum(np.abs(w) > 1e-6) <= 2
        best = best_over_supports(model, mean, 2.0, subsets(6, 2), 0.0, 1.0, budget)
        assert mean_variance(model, mean, w, 2.0) == pytest.approx(best, rel=MIO_GAP, abs=1e-7)

    def test_max_positions_long_short_matches_brute_force(self) -> None:
        """With weights in [-0.5, 0.5], at most 3 positions, long or short, equals brute force."""
        model, mean = sample_model(n=6)
        budget = [constraint.FullyInvested()]
        result = optimize(
            model,
            objective.MeanVariance(mean, 4.0),
            [*budget, constraint.PositionBounds(-0.5, 0.5), constraint.MaxPositions(3)],
        )
        w = values(result.weights)

        assert np.sum(np.abs(w) > 1e-6) <= 3
        best = best_over_supports(model, mean, 4.0, subsets(6, 3), -0.5, 0.5, budget)
        assert mean_variance(model, mean, w, 4.0) == pytest.approx(best, rel=MIO_GAP, abs=1e-7)

    def test_min_position_matches_brute_force(self) -> None:
        """Every weight is 0 or in [0.2, 1]; the optimum equals the best support with those bounds."""
        model, mean = sample_model(n=6)
        budget = [constraint.LongOnly(), constraint.FullyInvested()]
        result = optimize(
            model,
            objective.MeanVariance(mean, 2.0),
            [*budget, constraint.PositionBounds(upper=1.0), constraint.MinPosition(0.2)],
        )
        w = values(result.weights)

        assert not np.any((np.abs(w) > 1e-6) & (np.abs(w) < 0.2 - 1e-6))
        best = best_over_supports(model, mean, 2.0, subsets(6, 6), 0.2, 1.0, budget)
        assert mean_variance(model, mean, w, 2.0) == pytest.approx(best, rel=MIO_GAP, abs=1e-7)

    def test_min_position_holds_for_shorts(self) -> None:
        """Short positions respect the threshold too."""
        model, mean = sample_model(n=8)
        result = optimize(
            model,
            objective.MeanVariance(mean, 1.0),
            [constraint.CashNeutral(), constraint.PositionBounds(-0.3, 0.3), constraint.MinPosition(0.1)],
        )
        w = values(result.weights)

        assert np.any(w < -0.1 + 1e-6)
        assert not np.any((np.abs(w) > 1e-6) & (np.abs(w) < 0.1 - 1e-6))

    def test_both_share_one_set_of_binaries(self) -> None:
        """Cardinality and buy-in together: at most 3 names, each at least 0.25."""
        model, mean = sample_model(n=8)
        result = optimize(
            model,
            objective.MeanVariance(mean, 2.0),
            [
                constraint.MaxPositions(3),
                constraint.MinPosition(0.25),
                constraint.LongOnly(),
                constraint.FullyInvested(),
                constraint.PositionBounds(upper=0.6),
            ],
        )
        held = values(result.weights)[values(result.weights) > 1e-6]

        assert 1 <= len(held) <= 3
        assert np.all(held >= 0.25 - 1e-6)

    def test_order_in_the_list_does_not_matter(self) -> None:
        """Integer constraints run after the bounds, wherever they are listed."""
        model, mean = sample_model(n=6)
        goal = objective.MeanVariance(mean, 2.0)
        rest = [constraint.LongOnly(), constraint.FullyInvested(), constraint.PositionBounds(upper=1.0)]
        first = optimize(model, goal, [constraint.MaxPositions(2), *rest])
        last = optimize(model, goal, [*rest, constraint.MaxPositions(2)])

        np.testing.assert_allclose(values(first.weights), values(last.weights), atol=1e-5)

    def test_frontier_keeps_the_limit_at_every_point(self) -> None:
        """Frontier re-solves the integer model for each risk aversion."""
        model, mean = sample_model(n=6)
        points = frontier(
            model,
            objective.MeanVariance(mean),
            [
                constraint.LongOnly(),
                constraint.FullyInvested(),
                constraint.PositionBounds(upper=1.0),
                constraint.MaxPositions(2),
            ],
            risk_aversions=[0.5, 2.0, 8.0],
        )

        for point in points:
            assert np.sum(np.abs(values(point.weights)) > 1e-6) <= 2

    @pytest.mark.parametrize(
        ("bounds", "missing"),
        [
            ([constraint.FullyInvested()], "every weight"),
            ([constraint.LongOnly(), constraint.MaxLeverage(1.0)], "every weight"),
            ([constraint.PositionBounds(upper=0.5), constraint.MaxLeverage(2.0)], "every weight"),
        ],
    )
    def test_needs_finite_bounds(self, bounds: list[constraint.Constraint], missing: str) -> None:
        """No upper bound, or no lower bound, declared or implied by a budget, is refused."""
        model, mean = sample_model(n=4)
        with pytest.raises(ValueError, match=f"MaxPositions needs a finite lower and upper bound on {missing}"):
            optimize(model, objective.MeanVariance(mean), [*bounds, constraint.MaxPositions(2)])
