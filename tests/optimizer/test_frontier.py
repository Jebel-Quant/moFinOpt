# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Tests for mofinopt.frontier: one model re-solved over risk aversions or volatility limits."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from api_data import factor_model, sample_model, values

from mofinopt import OptimizationError, constraint, frontier, objective, optimize

LONG_ONLY = [constraint.LongOnly(), constraint.FullyInvested()]


class TestArguments:
    """Argument checks; no license needed (they fail before solving)."""

    def test_exactly_one_sweep(self) -> None:
        """Neither or both sweeps is an error."""
        model, mean = sample_model()
        with pytest.raises(ValueError, match="exactly one"):
            frontier(model, objective.MeanVariance(mean), LONG_ONLY)
        with pytest.raises(ValueError, match="exactly one"):
            frontier(model, objective.MeanVariance(mean), LONG_ONLY, risk_aversions=[1.0], max_volatilities=[0.1])

    def test_values_needed(self) -> None:
        """An empty sweep is an error."""
        model, mean = sample_model()
        with pytest.raises(ValueError, match="no risk_aversion values"):
            frontier(model, objective.MeanVariance(mean), LONG_ONLY, risk_aversions=[])

    @pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
    def test_values_positive(self, bad: float) -> None:
        """Every value must be positive and finite."""
        model, mean = sample_model()
        with pytest.raises(ValueError, match="max_volatility must be positive"):
            frontier(model, objective.MaximizeReturn(mean), LONG_ONLY, max_volatilities=[0.1, bad])

    def test_risk_aversions_need_mean_variance(self) -> None:
        """Sweeping risk aversion only makes sense for MeanVariance."""
        model, mean = sample_model()
        with pytest.raises(TypeError, match="MeanVariance"):
            frontier(model, objective.MaximizeReturn(mean), LONG_ONLY, risk_aversions=[1.0])

    def test_argument_types_checked(self) -> None:
        """The same type checks as optimize apply."""
        model, _ = sample_model()
        with pytest.raises(TypeError, match="constraints"):
            frontier(model, objective.MinimizeRisk(), ["long only"], max_volatilities=[0.1])  # type: ignore[list-item]


@pytest.mark.usefixtures("mosek_license")
class TestSolve:
    """Sweeps against repeated optimize calls; they need a MOSEK license."""

    def test_risk_aversions_match_optimize(self) -> None:
        """Each point equals optimize with that risk aversion, in the order given."""
        model, mean = sample_model()
        gammas = [20.0, 1.0, 5.0]
        points = frontier(model, objective.MeanVariance(mean), LONG_ONLY, risk_aversions=gammas)

        assert len(points) == len(gammas)
        for gamma, point in zip(gammas, points, strict=True):
            single = optimize(model, objective.MeanVariance(mean, gamma), LONG_ONLY)
            np.testing.assert_allclose(values(point.weights), values(single.weights), atol=1e-4)
            assert point.expected_return == pytest.approx(single.expected_return, abs=1e-5)

    def test_risk_aversions_keep_penalties(self) -> None:
        """Penalties on the MeanVariance objective stay in every point."""
        model, mean = sample_model()
        x0 = dict.fromkeys(model.assets, 1 / model.n_assets)
        penalised = objective.MeanVariance(mean) - objective.L1Penalty(0.002, target=x0)
        points = frontier(model, penalised, LONG_ONLY, risk_aversions=[2.0, 8.0], initial_weights=x0)

        for gamma, point in zip([2.0, 8.0], points, strict=True):
            single = optimize(
                model,
                objective.MeanVariance(mean, gamma) - objective.L1Penalty(0.002, target=x0),
                LONG_ONLY,
                initial_weights=x0,
            )
            np.testing.assert_allclose(values(point.weights), values(single.weights), atol=1e-4)
            assert point.turnover == pytest.approx(single.turnover, abs=1e-4)

    def test_max_volatilities_match_optimize(self) -> None:
        """Each point equals optimize with model.max_volatility(value)."""
        model, mean = factor_model()
        limits = [0.05, 0.10, 0.20]
        base = [constraint.CashNeutral(), constraint.MaxLeverage(3.0)]
        points = frontier(model, objective.MaximizeReturn(mean), base, max_volatilities=limits)

        for limit, point in zip(limits, points, strict=True):
            single = optimize(model, objective.MaximizeReturn(mean), [*base, model.max_volatility(limit)])
            np.testing.assert_allclose(values(point.weights), values(single.weights), atol=1e-4)
            assert point.volatility <= limit + 1e-6

    def test_frontier_is_monotone(self) -> None:
        """Higher risk aversion never raises volatility or expected return."""
        model, mean = sample_model()
        points = frontier(model, objective.MeanVariance(mean), LONG_ONLY, risk_aversions=np.geomspace(0.5, 50, 8))
        vols = [point.volatility for point in points]
        rets = [point.expected_return for point in points]

        assert all(a >= b - 1e-6 for a, b in itertools.pairwise(vols))
        assert all(a >= b - 1e-6 for a, b in itertools.pairwise(rets))  # type: ignore[operator]

    def test_infeasible_value_is_named(self) -> None:
        """A value with no portfolio raises, naming that value."""
        model, mean = sample_model()
        with pytest.raises(OptimizationError, match=r"at max_volatility=0\.001"):
            frontier(model, objective.MaximizeReturn(mean), LONG_ONLY, max_volatilities=[0.5, 0.001])
