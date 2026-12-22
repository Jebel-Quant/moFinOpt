# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Tests for objective.Custom, a user's own Fusion objective (#179)."""

from __future__ import annotations

import mosek.fusion as mf
import numpy as np
import pytest
from api_data import sample_model, values

from mofinopt import constraint, frontier, multiperiod, objective, optimize, risk

LONG_ONLY = [constraint.LongOnly(), constraint.FullyInvested()]


def _nothing(context: constraint.FusionContext) -> mf.Expression:
    """Return a constant objective."""
    return mf.Expr.constTerm(0.0)


class TestCallSite:
    """Construction and validation; no license needed."""

    def test_needs_a_callable(self) -> None:
        """A non-callable fails where it is written."""
        with pytest.raises(TypeError, match="callable"):
            objective.Custom(0.5)  # type: ignore[arg-type]

    def test_needs_a_known_sense(self) -> None:
        """Only 'maximize' and 'minimize'."""
        with pytest.raises(ValueError, match="sense"):
            objective.Custom(_nothing, sense="max")  # type: ignore[arg-type]

    def test_direction_follows_sense(self) -> None:
        """Maximised by default, minimised on request."""
        assert objective.Custom(_nothing)._maximizes()
        assert not objective.Custom(_nothing, sense="minimize")._maximizes()

    def test_penalties_follow_the_direction(self) -> None:
        """Subtract from a maximised Custom, add to a minimised one; the other way is refused."""
        penalty = objective.L1Penalty(0.01)
        assert isinstance(objective.Custom(_nothing) - penalty, objective.Penalized)
        assert isinstance(objective.Custom(_nothing, sense="minimize") + penalty, objective.Penalized)
        with pytest.raises(TypeError, match="maximised"):
            objective.Custom(_nothing) + penalty
        with pytest.raises(TypeError, match="minimised"):
            objective.Custom(_nothing, sense="minimize") - penalty


@pytest.mark.usefixtures("mosek_license")
class TestSolve:
    """Custom objectives inside an optimisation; they need a MOSEK license."""

    def test_linear_objective_matches_maximize_return(self) -> None:
        """``mu' w`` written in Fusion equals MaximizeReturn, and expected_returns is reported."""
        model, mean = sample_model()
        constraints = [*LONG_ONLY, model.max_volatility(0.08)]

        def expected_return(context: constraint.FusionContext) -> mf.Expression:
            """``mu' w``, aligned by label."""
            return mf.Expr.dot(context.align(mean, "mean"), context.weights)

        custom = optimize(model, objective.Custom(expected_return, expected_returns=mean), constraints)
        builtin = optimize(model, objective.MaximizeReturn(mean), constraints)

        np.testing.assert_allclose(values(custom.weights), values(builtin.weights), atol=1e-5)
        assert custom.expected_return == pytest.approx(builtin.expected_return, abs=1e-7)
        assert custom.shadow_prices is not None

    def test_minimised_cone_matches_minimize_risk(self) -> None:
        """A volatility bound built in a quadratic cone equals MinimizeRisk."""
        model, _ = sample_model()
        factor = np.linalg.cholesky(model.covariance())

        def volatility(context: constraint.FusionContext) -> mf.Expression:
            """``t >= ||L' w||``."""
            t = context.model.variable(1)
            context.model.constraint(
                mf.Expr.vstack(t, mf.Expr.mul(mf.Matrix.dense(factor.T), context.weights)), mf.Domain.inQCone()
            )
            return t

        custom = optimize(model, objective.Custom(volatility, sense="minimize"), LONG_ONLY)
        builtin = optimize(model, objective.MinimizeRisk(), LONG_ONLY)

        np.testing.assert_allclose(values(custom.weights), values(builtin.weights), atol=1e-4)
        assert custom.volatility == pytest.approx(builtin.volatility, abs=1e-6)

    def test_penalty_matches_builtin(self) -> None:
        """A penalty charged to a Custom objective acts as on MaximizeReturn."""
        model, mean = sample_model()
        constraints = [*LONG_ONLY, model.max_volatility(0.08)]
        penalty = objective.L2Penalty(0.05)

        def expected_return(context: constraint.FusionContext) -> mf.Expression:
            """``mu' w``."""
            return mf.Expr.dot(context.align(mean, "mean"), context.weights)

        custom = optimize(model, objective.Custom(expected_return) - penalty, constraints)
        builtin = optimize(model, objective.MaximizeReturn(mean) - penalty, constraints)

        np.testing.assert_allclose(values(custom.weights), values(builtin.weights), atol=1e-5)

    def test_log_growth(self) -> None:
        """The Kelly portfolio from the docstring's exponential cones matches a grid search."""
        returns = np.array([[0.30, -0.05], [-0.20, 0.02], [0.10, 0.04], [-0.05, 0.01]])
        p = np.array([0.3, 0.2, 0.3, 0.2])
        model = risk.ScenarioRiskModel(returns, probabilities=p, assets=["stock", "bond"])
        n = len(returns)

        def log_growth(context: constraint.FusionContext) -> mf.Expression:
            """``sum_s p_s log(1 + r_s' w)``, one exponential cone per scenario."""
            t = context.model.variable(n)
            wealth = mf.Expr.add(mf.Expr.constTerm(n, 1.0), mf.Expr.mul(mf.Matrix.dense(returns), context.weights))
            context.model.constraint(mf.Expr.hstack(wealth, mf.Expr.constTerm(n, 1.0), t), mf.Domain.inPExpCone())
            return mf.Expr.dot(p, t)

        result = optimize(model, objective.Custom(log_growth), LONG_ONLY)

        grid = np.linspace(0.0, 1.0, 100_001)
        growth = (p[:, None] * np.log1p(np.outer(returns[:, 0], grid) + np.outer(returns[:, 1], 1 - grid))).sum(0)
        assert result.weights["stock"] == pytest.approx(grid[growth.argmax()], abs=1e-4)

    def test_must_return_an_expression(self) -> None:
        """A non-expression or a vector is refused with the function's name."""
        model, _ = sample_model()

        def number(context: constraint.FusionContext) -> mf.Expression:
            """Return a float, wrongly."""
            return 1.0  # type: ignore[return-value]

        def vector(context: constraint.FusionContext) -> mf.Expression:
            """Return the weights, wrongly."""
            return context.weights

        with pytest.raises(TypeError, match="number must return a Fusion expression"):
            optimize(model, objective.Custom(number), LONG_ONLY)
        with pytest.raises(ValueError, match="vector must return a scalar"):
            optimize(model, objective.Custom(vector), LONG_ONLY)

    def test_frontier_over_volatilities(self) -> None:
        """``frontier(max_volatilities=)`` takes it; ``risk_aversions=`` needs MeanVariance."""
        model, mean = sample_model()

        def expected_return(context: constraint.FusionContext) -> mf.Expression:
            """``mu' w``."""
            return mf.Expr.dot(context.align(mean, "mean"), context.weights)

        goal = objective.Custom(expected_return, expected_returns=mean)
        points = frontier(model, goal, LONG_ONLY, max_volatilities=[0.06, 0.08])
        builtin = frontier(model, objective.MaximizeReturn(mean), LONG_ONLY, max_volatilities=[0.06, 0.08])
        for ours, theirs in zip(points, builtin, strict=True):
            np.testing.assert_allclose(values(ours.weights), values(theirs.weights), atol=1e-5)
        with pytest.raises(TypeError, match="MeanVariance"):
            frontier(model, goal, LONG_ONLY, risk_aversions=[1.0])

    def test_multiperiod_runs_it_per_period(self) -> None:
        """Each period's function sees that period's weights."""
        model, mean = sample_model()
        seen: list[mf.Variable] = []

        def expected_return(context: constraint.FusionContext) -> mf.Expression:
            """``mu' w`` for this period."""
            seen.append(context.weights)
            return mf.Expr.dot(context.align(mean, "mean"), context.weights)

        limits = [*LONG_ONLY, model.max_volatility(0.08)]
        plan = multiperiod.optimize([multiperiod.Period(model, objective.Custom(expected_return), limits)] * 2)
        builtin = multiperiod.optimize([multiperiod.Period(model, objective.MaximizeReturn(mean), limits)] * 2)

        assert len(seen) == 2
        assert seen[0] is not seen[1]
        for ours, theirs in zip(plan.periods, builtin.periods, strict=True):
            np.testing.assert_allclose(values(ours.weights), values(theirs.weights), atol=1e-5)
