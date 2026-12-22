# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""General linear rows ``lower <= A w <= upper`` (``LinearConstraints``) and per-asset ``MinPosition`` sizes (#180).

``GroupLimits`` and ``BetaBounds`` are special cases of ``LinearConstraints``, so the
solves are checked against them; shadow prices against a finite difference of the
optimum, as in ``test_shadow_prices``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from api_data import values

from mofinopt import OptimizationError, PortfolioResult, constraint, frontier, multiperiod, objective, optimize, risk

ASSETS = ("a", "b", "c", "d", "e")
_A = np.random.default_rng(0).normal(size=(5, 5))
COV = _A @ _A.T / 5 + 0.05 * np.eye(5)
MU = np.array([0.05, 0.08, 0.03, 0.10, 0.06])
MODEL = risk.SampleCovariance(COV, assets=ASSETS)
GAMMA = 2.0
GOAL = objective.MeanVariance(MU, GAMMA)
BUDGET = [constraint.LongOnly(), constraint.FullyInvested()]
GROUPS = ["x", "x", "y", "y", "y"]
#: The rows of the two groups in ``GROUPS``.
INDICATORS = np.array([[1.0, 1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0, 1.0]])
BETA = np.array([0.6, 1.4, 0.8, 1.3, 1.0])
H = 1e-3
TOL = 1e-4


def weights(result: PortfolioResult) -> np.ndarray:
    """The result's weights in asset order."""
    return values(result.weights)


def price(result: PortfolioResult, prefix: str) -> Any:
    """The one shadow price whose key starts with ``prefix``."""
    prices = result.shadow_prices
    assert prices is not None
    (key,) = (key for key in prices if key.startswith(prefix))
    return prices[key]


def mean_variance_value(result: PortfolioResult) -> float:
    """``mu' w - (GAMMA / 2) w' COV w`` at the result."""
    w = weights(result)
    return float(MU @ w - 0.5 * GAMMA * w @ COV @ w)


class TestCallSite:
    """Validation where the constraint is written; no license needed."""

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"A": [[1.0, np.nan]], "upper": 1.0}, "A must be finite"),
            ({"A": [[1.0, np.inf]], "upper": 1.0}, "A must be finite"),
            ({"A": np.zeros((0, 3)), "upper": 1.0}, "non-empty"),
            ({"A": np.zeros((2, 2, 2)), "upper": 1.0}, "non-empty"),
            ({"A": [[1.0, 1.0]]}, "give lower, upper, or both"),
            ({"A": [[1.0, 1.0]], "lower": np.nan}, "lower must not be NaN"),
            ({"A": [[1.0, 1.0]], "upper": [np.nan]}, "upper must not be NaN"),
            ({"A": [[1.0, 1.0]], "upper": [1.0, 2.0]}, "one entry per row"),
            ({"A": [[1.0, 1.0], [1.0, 0.0]], "lower": [0.0, 0.5], "upper": [1.0, 0.4]}, "row 1: lower bound"),
            ({"A": [[1.0, 1.0]], "lower": np.inf}, "can never hold"),
            ({"A": [[1.0, 1.0]], "upper": -np.inf}, "can never hold"),
            ({"A": [[1.0, 1.0]], "upper": 1.0, "names": ["p", "q"]}, "must have 1 labels"),
            ({"A": [[1.0, 1.0], [0.0, 1.0]], "upper": 1.0, "names": ["p", "p"]}, "unique"),
            ({"A": [[1.0, 1.0]], "upper": 1.0, "assets": ["a"]}, "must have 2 labels"),
        ],
    )
    def test_bad_input_fails(self, kwargs: dict, match: str) -> None:
        """Bad matrices, bounds and labels fail at the call site."""
        with pytest.raises(ValueError, match=match):
            constraint.LinearConstraints(**kwargs)

    def test_one_row_and_default_names(self) -> None:
        """A 1-D array is one row; rows are named 0 .. k-1 by default; the repr leaves out A."""
        single = constraint.LinearConstraints([1.0, 2.0], upper=1.0)
        assert np.asarray(single.A).shape == (1, 2)
        assert single.names == (0,)
        assert repr(single) == "LinearConstraints(lower=None, upper=1.0, names=(0,))"
        two = constraint.LinearConstraints(np.eye(2), lower=[0, -np.inf], upper=np.array([1, 2]))
        assert two.names == (0, 1)
        assert two.lower == (0.0, -np.inf)
        assert two.upper == (1.0, 2.0)

    def test_data_frame_lends_its_labels(self) -> None:
        """A DataFrame's index names the rows and its columns are the assets."""
        frame = pd.DataFrame([[1.0, 0.0], [0.0, 1.0]], index=["p", "q"], columns=["b", "a"])
        rows = constraint.LinearConstraints(frame, upper=0.5)
        assert rows.names == ("p", "q")
        assert rows.assets == ("b", "a")
        renamed = constraint.LinearConstraints(frame, upper=0.5, names=["r", "s"], assets=["x", "y"])
        assert renamed.names == ("r", "s")
        assert renamed.assets == ("x", "y")

    @pytest.mark.parametrize("size", [{"a": -0.1, "b": 0.1}, [0.1, np.nan], [0.1, np.inf]])
    def test_per_asset_min_position_is_finite_and_non_negative(self, size: object) -> None:
        """Per-asset sizes must be finite and non-negative."""
        with pytest.raises(ValueError, match="MinPosition: size must be finite and non-negative"):
            constraint.MinPosition(size)  # type: ignore[arg-type]


@pytest.mark.usefixtures("mosek_license")
class TestSolve:
    """Solved problems against the special cases and finite differences."""

    def test_two_sided_rows_equal_group_limits(self) -> None:
        """Two groups with two-sided bounds: weights and shadow prices match GroupLimits."""
        bounds = {"x": (0.35, 0.5), "y": (0.1, 0.65)}
        groups = optimize(MODEL, GOAL, [*BUDGET, constraint.GroupLimits(GROUPS, bounds)])
        rows = constraint.LinearConstraints(INDICATORS, lower=[0.35, 0.1], upper=[0.5, 0.65], names=["x", "y"])
        linear = optimize(MODEL, GOAL, [*BUDGET, rows])
        np.testing.assert_allclose(weights(linear), weights(groups), atol=1e-6)
        group_prices = price(groups, "GroupLimits(")
        linear_prices = price(linear, "LinearConstraints(")
        assert set(linear_prices) == {"x", "y"}
        for name in ("x", "y"):
            assert linear_prices[name] == pytest.approx(group_prices[name], abs=1e-6)
        assert linear.attribution is not None
        assert groups.attribution is not None
        group_move = groups.attribution.contributions[repr(constraint.GroupLimits(GROUPS, bounds))]
        linear_move = linear.attribution.contributions[repr(rows)]
        np.testing.assert_allclose(values(linear_move), values(group_move), atol=1e-6)

    def test_equality_row_equals_group_limits(self) -> None:
        """``lower == upper`` is an equality row, like a pinned group."""
        groups = optimize(MODEL, GOAL, [*BUDGET, constraint.GroupLimits(GROUPS, {"x": (0.3, 0.3)})])
        rows = constraint.LinearConstraints(INDICATORS[0], lower=0.3, upper=0.3, names=["x"])
        linear = optimize(MODEL, GOAL, [*BUDGET, rows])
        np.testing.assert_allclose(weights(linear), weights(groups), atol=1e-6)
        assert weights(linear)[:2].sum() == pytest.approx(0.3, abs=1e-7)
        assert price(linear, "LinearConstraints(")["x"] == pytest.approx(price(groups, "GroupLimits(")["x"], abs=1e-6)

    def test_one_row_equals_beta_bounds(self) -> None:
        """A beta row equals BetaBounds, both for MaximizeReturn and for MaximizeSharpe."""
        for goal in (objective.MaximizeReturn(MU), objective.MaximizeSharpe(MU, risk_free=0.01)):
            beta = optimize(MODEL, goal, [*BUDGET, MODEL.max_volatility(0.6), constraint.BetaBounds(BETA, 0.9, 1.0)])
            rows = constraint.LinearConstraints(BETA, lower=0.9, upper=1.0)
            linear = optimize(MODEL, goal, [*BUDGET, MODEL.max_volatility(0.6), rows])
            np.testing.assert_allclose(weights(linear), weights(beta), atol=1e-6)

    def test_sharpe_equals_group_limits(self) -> None:
        """Homogenised rows (MaximizeSharpe) match GroupLimits, equality row included."""
        goal = objective.MaximizeSharpe(MU, risk_free=0.01)
        groups = optimize(MODEL, goal, [*BUDGET, constraint.GroupLimits(GROUPS, {"x": (0.4, 0.4), "y": (None, 0.6)})])
        rows = constraint.LinearConstraints(INDICATORS, lower=[0.4, -np.inf], upper=[0.4, 0.6])
        linear = optimize(MODEL, goal, [*BUDGET, rows])
        np.testing.assert_allclose(weights(linear), weights(groups), atol=1e-6)
        assert linear.sharpe_ratio == pytest.approx(groups.sharpe_ratio, abs=1e-7)

    def test_infinite_bounds_are_dropped(self) -> None:
        """Open rows add nothing and have no shadow price; the result equals the finite row alone."""
        rows = constraint.LinearConstraints(
            np.vstack([INDICATORS, BETA]),
            lower=[-np.inf, -np.inf, 0.9],
            upper=[0.4, np.inf, np.inf],
            names=["x", "open", "beta"],
        )
        linear = optimize(MODEL, GOAL, [*BUDGET, rows])
        expected = optimize(
            MODEL,
            GOAL,
            [*BUDGET, constraint.GroupLimits(GROUPS, {"x": (None, 0.4)}), constraint.BetaBounds(BETA, lower=0.9)],
        )
        np.testing.assert_allclose(weights(linear), weights(expected), atol=1e-6)
        assert set(price(linear, "LinearConstraints(")) == {"x", "beta"}

    @pytest.mark.parametrize("row", [0, 1])
    def test_shadow_prices_match_finite_differences(self, row: int) -> None:
        """Each row's price is the gain per unit relaxation of its binding side (zero if slack)."""
        matrix = np.array([[1.0, 0.5, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0, -1.0]])
        bounds = {"lower": np.array([0.4, 0.3]), "upper": np.array([0.5, 0.35])}

        def solve(side: str, step: float) -> PortfolioResult:
            """Mean-variance with the ``side`` bound of ``row`` moved by ``step``."""
            moved = {key: value.copy() for key, value in bounds.items()}
            moved[side][row] += step
            rows = constraint.LinearConstraints(matrix, names=["p", "q"], **moved)
            return optimize(MODEL, GOAL, [*BUDGET, rows])

        result = solve("upper", 0.0)
        cost = price(result, "LinearConstraints(")[["p", "q"][row]]
        level = matrix[row] @ weights(result)
        # Relaxing an upper bound raises it; relaxing a lower bound lowers it.
        for side, direction in (("upper", 1.0), ("lower", -1.0)):
            if abs(level - bounds[side][row]) < 1e-6:
                slope = (mean_variance_value(solve(side, H)) - mean_variance_value(solve(side, -H))) / (2 * H)
                assert cost == pytest.approx(direction * slope, abs=TOL)
                assert abs(cost) > 1e-3
                return
        assert cost == pytest.approx(0.0, abs=1e-7)

    def test_columns_are_matched_by_label(self) -> None:
        """``assets=`` reorders the columns onto the risk model's assets."""
        order = ["e", "d", "c", "b", "a"]
        reversed_rows = constraint.LinearConstraints(INDICATORS[:, ::-1], upper=[0.3, 0.8], assets=order)
        plain = constraint.LinearConstraints(INDICATORS, upper=[0.3, 0.8])
        np.testing.assert_allclose(
            weights(optimize(MODEL, GOAL, [*BUDGET, reversed_rows])),
            weights(optimize(MODEL, GOAL, [*BUDGET, plain])),
            atol=1e-7,
        )

    def test_wrong_columns_fail(self) -> None:
        """Unknown labels or a wrong column count fail when the problem is built."""
        with pytest.raises(ValueError, match=r"LinearConstraints\.assets does not match"):
            optimize(MODEL, GOAL, [*BUDGET, constraint.LinearConstraints(np.ones(5), upper=1.0, assets="abcdz")])
        with pytest.raises(ValueError, match="one column per asset"):
            optimize(MODEL, GOAL, [*BUDGET, constraint.LinearConstraints(np.ones(4), upper=1.0)])

    def test_infeasible_rows_are_named(self) -> None:
        """Rows that the budget can't meet are reported among the conflicting constraints."""
        impossible = constraint.LinearConstraints(INDICATORS, upper=[0.3, 0.4], names=["x", "y"])
        irrelevant = constraint.LinearConstraints(BETA, upper=5.0, names=["beta"])
        with pytest.raises(OptimizationError) as caught:
            optimize(MODEL, GOAL, [*BUDGET, irrelevant, impossible])
        assert set(map(id, caught.value.conflicting)) == {id(BUDGET[1]), id(impossible)}
        assert "names=('x', 'y')" in str(caught.value)

    def test_frontier_and_multiperiod(self) -> None:
        """The rows hold at every frontier point and in every period of a plan."""
        rows = constraint.LinearConstraints(INDICATORS[0], upper=0.3)
        points = frontier(MODEL, GOAL, [*BUDGET, rows], risk_aversions=[0.5, 4.0])
        plan = multiperiod.optimize(
            [multiperiod.Period(MODEL, GOAL, [*BUDGET, rows]) for _ in range(2)], initial_weights=np.full(5, 0.2)
        )
        for result in (*points, *plan.periods):
            assert weights(result)[:2].sum() <= 0.3 + 1e-7


@pytest.mark.usefixtures("mosek_license")
class TestPerAssetMinPosition:
    """``MinPosition`` with one size per asset."""

    BOUNDS = (constraint.LongOnly(), constraint.FullyInvested(), constraint.PositionBounds(upper=0.6))

    def test_equal_sizes_match_the_scalar(self) -> None:
        """An array of equal sizes gives the scalar's portfolio."""
        scalar = optimize(MODEL, GOAL, [*self.BOUNDS, constraint.MinPosition(0.15)])
        vector = optimize(MODEL, GOAL, [*self.BOUNDS, constraint.MinPosition(np.full(5, 0.15))])
        np.testing.assert_allclose(weights(vector), weights(scalar), atol=1e-6)

    def test_each_asset_meets_its_own_size(self) -> None:
        """Sizes by label: held weights reach their own threshold, a zero size sets none."""
        sizes = {"e": 0.3, "d": 0.25, "c": 0.0, "b": 0.3, "a": 0.3}
        result = optimize(MODEL, GOAL, [*self.BOUNDS, constraint.MinPosition(sizes)])
        w = weights(result)
        threshold = np.array([sizes[asset] for asset in ASSETS])
        assert not np.any((w > 1e-6) & (w < threshold - 1e-6))
        # Without its threshold, c takes a small position the others could not.
        unconstrained = weights(optimize(MODEL, GOAL, list(self.BOUNDS)))
        assert 1e-3 < unconstrained[2] < 0.25
        assert w[2] > 1e-3
