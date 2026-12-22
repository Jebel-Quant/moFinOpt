# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Tests for the solver settings of ``optimize``/``frontier``: time limit, MIO gap, unproven solutions (#78)."""

from __future__ import annotations

import numpy as np
import pytest

from mofinopt import OptimizationError, constraint, frontier, objective, optimize, risk


def _hard_instance() -> tuple[risk.SampleCovariance, objective.MeanVariance, list[constraint.Constraint]]:
    """A cardinality-constrained mean-variance problem MOSEK needs minutes to prove optimal.

    60 assets, at most 8 holdings, each at most 30%. Without limits the solver takes about
    four minutes (234 s on an Apple M-series laptop) to close the gap, but finds its first
    integer solution within a fraction of a second.
    """
    rng = np.random.default_rng(0)
    n = 60
    a = rng.normal(size=(n, n))
    model = risk.SampleCovariance(a @ a.T / n + 0.01 * np.eye(n))
    goal = objective.MeanVariance(rng.normal(0.05, 0.03, n), risk_aversion=5.0)
    limits = [
        constraint.LongOnly(),
        constraint.FullyInvested(),
        constraint.PositionBounds(0.0, 0.3),
        constraint.MaxPositions(8),
    ]
    return model, goal, limits


def _first_solution_only(context: constraint.FusionContext) -> None:
    """Stop MOSEK at its first integer solution: a deterministic stand-in for a time limit."""
    context.model.setSolverParam("mioMaxNumSolutions", 1)


SMALL = risk.SampleCovariance(np.diag([0.04, 0.09, 0.0625]))
LONG_ONLY = [constraint.LongOnly(), constraint.FullyInvested()]


class TestCallSite:
    """The settings are checked before anything is built."""

    @pytest.mark.parametrize("value", [0.0, -1.0, float("inf"), float("nan")])
    def test_time_limit_must_be_positive_and_finite(self, value: float) -> None:
        """A time limit is a positive number of seconds."""
        with pytest.raises(ValueError, match="time_limit must be a positive, finite number of seconds"):
            optimize(SMALL, objective.MinimizeRisk(), LONG_ONLY, time_limit=value)

    @pytest.mark.parametrize("value", [-1e-3, float("inf"), float("nan")])
    def test_mip_gap_must_be_non_negative_and_finite(self, value: float) -> None:
        """A gap is a non-negative relative tolerance."""
        with pytest.raises(ValueError, match="mip_gap must be a non-negative, finite relative gap"):
            optimize(SMALL, objective.MinimizeRisk(), LONG_ONLY, mip_gap=value)

    def test_accept_feasible_must_be_a_bool(self) -> None:
        """A truthy non-bool is refused rather than guessed at."""
        with pytest.raises(TypeError, match="accept_feasible must be True or False"):
            optimize(SMALL, objective.MinimizeRisk(), LONG_ONLY, accept_feasible=1)  # type: ignore[arg-type]

    def test_frontier_checks_them_too(self) -> None:
        """Frontier validates the same settings."""
        with pytest.raises(ValueError, match="time_limit"):
            frontier(SMALL, objective.MeanVariance([0.1, 0.1, 0.1]), LONG_ONLY, risk_aversions=[1.0], time_limit=0)


@pytest.mark.usefixtures("mosek_license")
class TestContinuous:
    """Problems without integer variables behave as before."""

    def test_defaults_are_unchanged(self) -> None:
        """Status optimal, no gap, the same weights with and without settings."""
        plain = optimize(SMALL, objective.MinimizeRisk(), LONG_ONLY)
        tuned = optimize(SMALL, objective.MinimizeRisk(), LONG_ONLY, time_limit=60, mip_gap=1e-6)
        assert plain.status == tuned.status == "optimal"
        assert plain.mip_gap is None
        assert tuned.mip_gap is None
        assert plain.weights == pytest.approx(tuned.weights, abs=1e-9)

    def test_infeasible_still_raises_with_accept_feasible(self) -> None:
        """accept_feasible only concerns unproven integer solutions, not infeasibility."""
        infeasible = [*LONG_ONLY, constraint.PositionBounds(0.0, 0.2)]
        with pytest.raises(OptimizationError, match="infeasible"):
            optimize(SMALL, objective.MinimizeRisk(), infeasible, accept_feasible=True)


@pytest.mark.usefixtures("mosek_license")
class TestInteger:
    """Integer problems report their gap and, on request, an unproven solution."""

    def test_optimal_integer_solution_reports_its_gap(self) -> None:
        """A small cardinality problem is solved to optimality; its gap is within MOSEK's tolerance."""
        result = optimize(
            SMALL,
            objective.MinimizeRisk(),
            [*LONG_ONLY, constraint.PositionBounds(0.0, 1.0), constraint.MaxPositions(2)],
        )
        assert result.status == "optimal"
        assert result.mip_gap is not None
        assert 0.0 <= result.mip_gap <= 1e-4

    def test_mip_gap_is_passed_to_the_solver(self) -> None:
        """A loose gap counts the hard instance as solved at once, its gap within the one asked for.

        The first integer solution's gap is about 1.5, so ``mip_gap=10`` ends the search
        there instead of after minutes; the default gap would not.
        """
        model, goal, limits = _hard_instance()
        result = optimize(model, goal, limits, mip_gap=10.0)
        assert result.status == "optimal"
        assert result.mip_gap is not None
        assert 1e-4 < result.mip_gap <= 10.0

    def test_time_limit_with_accept_feasible_returns_the_best_solution(self) -> None:
        """Stopped at the time limit: status "feasible", a positive gap, a valid portfolio."""
        model, goal, limits = _hard_instance()
        result = optimize(model, goal, limits, time_limit=2.0, accept_feasible=True)
        assert result.status == "feasible"
        assert result.mip_gap is not None
        assert result.mip_gap > 1e-4
        w = np.array(list(result.weights.values()))
        assert w.sum() == pytest.approx(1.0, abs=1e-6)
        assert np.count_nonzero(w > 1e-6) <= 8
        assert np.all(w >= -1e-8)
        assert np.all(w <= 0.3 + 1e-8)

    def test_unproven_solution_raises_by_default(self) -> None:
        """Without accept_feasible the stop is an error that names the gap and the options."""
        model, goal, limits = _hard_instance()
        stop = constraint.Custom(_first_solution_only)
        with pytest.raises(OptimizationError, match=r"before proving .* \(relative gap .*accept_feasible=True"):
            optimize(model, goal, [*limits, stop])

    def test_first_solution_with_accept_feasible(self) -> None:
        """The deterministic stop (first integer solution) is reported the same way as a time limit."""
        model, goal, limits = _hard_instance()
        result = optimize(model, goal, [*limits, constraint.Custom(_first_solution_only)], accept_feasible=True)
        assert result.status == "feasible"
        assert result.mip_gap is not None
        assert result.mip_gap > 1e-4

    def test_no_solution_within_the_time_limit(self) -> None:
        """A limit too short to find any integer solution says so and suggests raising it."""
        model, goal, limits = _hard_instance()
        with pytest.raises(OptimizationError, match=r"no solution within time_limit=0\.001s; raise time_limit"):
            optimize(model, goal, limits, time_limit=0.001, accept_feasible=True)

    def test_frontier_passes_the_settings_through(self) -> None:
        """Each frontier point reports its own status under the same limits."""
        model, goal, limits = _hard_instance()
        points = frontier(model, goal, limits, risk_aversions=[2.0, 8.0], time_limit=1.0, accept_feasible=True)
        assert [p.status for p in points] == ["feasible", "feasible"]
        assert all(p.mip_gap is not None and p.mip_gap > 1e-4 for p in points)
