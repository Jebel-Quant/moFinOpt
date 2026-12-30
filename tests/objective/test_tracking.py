# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Tests for ``objective.MinimizeTrackingError``: least-squares index tracking over scenarios."""

from __future__ import annotations

import mosek.fusion as mf
import numpy as np
import pytest
from api_data import tickers, values

from mofinopt import constraint, objective, optimize, risk

LONG_ONLY = [constraint.LongOnly(), constraint.FullyInvested()]


def scenario_data(seed: int = 0, n_scenarios: int = 120, n: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Random asset return scenarios (``T x n``) and a noisy benchmark built from them."""
    rng = np.random.default_rng(seed)
    market = rng.normal(0.01, 0.04, n_scenarios)
    returns = market[:, None] * rng.uniform(0.6, 1.4, n) + rng.normal(0.0, 0.02, (n_scenarios, n))
    benchmark = market + rng.normal(0.0, 0.005, n_scenarios)
    return returns, benchmark


def model_for(returns: np.ndarray) -> risk.SampleCovariance:
    """A risk model over the scenario columns, labelled with tickers."""
    return risk.SampleCovariance(np.cov(returns, rowvar=False), assets=tickers(returns.shape[1]))


def cookbook_12_18(
    returns: np.ndarray, benchmark: np.ndarray, x0: np.ndarray, lambda_1: float, lambda_2: float
) -> np.ndarray:
    """The cookbook's ``MinTrackingError`` (section 12.3, eq. 12.18), written directly in Fusion."""
    n = returns.shape[1]
    with mf.Model("cookbook") as m:
        x = m.variable("x", n, mf.Domain.greaterThan(0.0))
        xt = mf.Expr.sub(x, x0)
        t = m.variable("t", 1, mf.Domain.unbounded())
        u = m.variable("u", 1, mf.Domain.unbounded())
        v = m.variable("v", n, mf.Domain.unbounded())
        m.constraint(mf.Expr.sum(x), mf.Domain.equalsTo(1.0))
        z = m.variable(n, mf.Domain.greaterThan(0.0))
        m.constraint(mf.Expr.sub(z, xt), mf.Domain.greaterThan(0.0))
        m.constraint(mf.Expr.add(z, xt), mf.Domain.greaterThan(0.0))
        m.constraint(mf.Expr.sub(mf.Expr.sum(z), u), mf.Domain.equalsTo(0.0))
        m.constraint(mf.Expr.hstack(v, mf.Expr.constTerm(n, 1.0), xt), mf.Domain.inPPowerCone(1.0 / 1.5))
        residual = mf.Expr.sub(mf.Expr.mul(mf.Matrix.dense(returns), x), benchmark)
        m.constraint(mf.Expr.vstack(t, mf.Expr.constTerm(0.5), residual), mf.Domain.inRotatedQCone())
        objective_value = mf.Expr.add(
            [mf.Expr.sum(t), mf.Expr.mul(lambda_1, mf.Expr.sum(u)), mf.Expr.mul(lambda_2, mf.Expr.sum(v))]
        )
        m.objective(mf.ObjectiveSense.Minimize, objective_value)
        m.solve()
        return np.asarray(x.level())


class TestCallSite:
    """Validation when the objective is made; no license needed."""

    def test_is_minimised_and_takes_penalties_with_plus(self) -> None:
        """Penalties attach with +, like MinimizeRisk."""
        returns, benchmark = scenario_data()
        goal = objective.MinimizeTrackingError(returns, benchmark) + objective.L1Penalty(1e-4)
        assert isinstance(goal, objective.Penalized)
        assert goal.expected_returns is None
        with pytest.raises(TypeError, match=r"add a penalty with \+"):
            objective.MinimizeTrackingError(returns, benchmark) - objective.L1Penalty(1e-4)

    @pytest.mark.parametrize("scenarios", [np.zeros(5), np.zeros((0, 3)), np.zeros((4, 0))])
    def test_scenarios_must_be_a_matrix(self, scenarios: np.ndarray) -> None:
        """Scenarios are a non-empty T x n matrix."""
        with pytest.raises(ValueError, match="T x n matrix"):
            objective.MinimizeTrackingError(scenarios, np.zeros(len(scenarios)))

    def test_benchmark_has_one_return_per_scenario(self) -> None:
        """The benchmark has one entry per row."""
        with pytest.raises(ValueError, match=r"one return per scenario \(4\)"):
            objective.MinimizeTrackingError(np.zeros((4, 3)), np.zeros(5))

    def test_inputs_must_be_finite(self) -> None:
        """NaN in either input fails at the call site."""
        with pytest.raises(ValueError, match="finite"):
            objective.MinimizeTrackingError(np.full((4, 3), np.nan), np.zeros(4))
        with pytest.raises(ValueError, match="finite"):
            objective.MinimizeTrackingError(np.zeros((4, 3)), [0.0, 0.0, np.inf, 0.0])

    def test_asset_labels_are_checked(self) -> None:
        """One unique label per column."""
        with pytest.raises(ValueError, match="3 labels"):
            objective.MinimizeTrackingError(np.zeros((4, 3)), np.zeros(4), assets=["a", "b"])
        with pytest.raises(ValueError, match="unique"):
            objective.MinimizeTrackingError(np.zeros((4, 3)), np.zeros(4), assets=["a", "a", "b"])


@pytest.mark.usefixtures("mosek_license")
class TestSolve:
    """Solved portfolios."""

    def test_replicable_benchmark_is_tracked_exactly(self) -> None:
        """A benchmark that is a long-only mix of the assets is recovered, with zero tracking error."""
        returns, _ = scenario_data()
        mix = np.array([0.4, 0.0, 0.25, 0.0, 0.35, 0.0])
        result = optimize(model_for(returns), objective.MinimizeTrackingError(returns, returns @ mix), LONG_ONLY)

        np.testing.assert_allclose(values(result.weights), mix, atol=1e-3)

    def test_matches_least_squares_without_constraints(self) -> None:
        """With only a budget, the optimum is the equality-constrained least-squares solution."""
        returns, benchmark = scenario_data()
        n = returns.shape[1]
        kkt = np.block([[2 * returns.T @ returns, np.ones((n, 1))], [np.ones((1, n)), np.zeros((1, 1))]])
        expected = np.linalg.solve(kkt, np.append(2 * returns.T @ benchmark, 1.0))[:n]

        result = optimize(
            model_for(returns), objective.MinimizeTrackingError(returns, benchmark), [constraint.FullyInvested()]
        )

        np.testing.assert_allclose(values(result.weights), expected, atol=1e-5)

    def test_cookbook_12_18(self) -> None:
        """Tracking error plus L1 and 3/2 trade penalties from x0 equals the cookbook's Fusion model."""
        returns, benchmark = scenario_data(seed=3, n=8)
        scale = np.sqrt(returns.shape[0] - 1)
        returns, benchmark = returns / scale, benchmark / scale
        x0 = np.full(8, 1 / 8)
        lam = 1e-4

        goal = (
            objective.MinimizeTrackingError(returns, benchmark)
            + objective.L1Penalty(lam, target=x0)
            + objective.MarketImpact(lam)
        )
        result = optimize(model_for(returns), goal, LONG_ONLY, initial_weights=x0)

        np.testing.assert_allclose(values(result.weights), cookbook_12_18(returns, benchmark, x0, lam, lam), atol=1e-5)
        assert result.turnover is not None

    def test_columns_are_matched_by_label(self) -> None:
        """Scenario columns in another order, labelled, give the same portfolio."""
        returns, benchmark = scenario_data()
        model = model_for(returns)
        names = list(model.assets)
        order = [3, 0, 5, 1, 4, 2]

        plain = optimize(model, objective.MinimizeTrackingError(returns, benchmark), LONG_ONLY)
        shuffled = optimize(
            model,
            objective.MinimizeTrackingError(returns[:, order], benchmark, assets=[names[i] for i in order]),
            LONG_ONLY,
        )

        np.testing.assert_allclose(values(shuffled.weights), values(plain.weights), atol=1e-6)

    def test_column_labels_must_match_the_model(self) -> None:
        """A label the risk model doesn't have is named."""
        returns, benchmark = scenario_data()
        goal = objective.MinimizeTrackingError(returns, benchmark, assets=[*tickers(5), "ZZZ"])
        with pytest.raises(ValueError, match="ZZZ"):
            optimize(model_for(returns), goal, LONG_ONLY)

    def test_column_count_must_match_without_labels(self) -> None:
        """Unlabelled scenarios need one column per asset."""
        returns, benchmark = scenario_data()
        with pytest.raises(ValueError, match="one column per asset"):
            optimize(model_for(returns), objective.MinimizeTrackingError(returns[:, :5], benchmark), LONG_ONLY)

    def test_cash_earns_its_rate_in_every_scenario(self) -> None:
        """A flat benchmark at the cash rate is tracked exactly by holding only cash."""
        returns, _ = scenario_data()
        rate = 0.002
        goal = objective.MinimizeTrackingError(returns, np.full(returns.shape[0], rate))
        result = optimize(model_for(returns), goal, [constraint.Cash(rate), *LONG_ONLY])

        assert result.cash == pytest.approx(1.0, abs=1e-3)
        np.testing.assert_allclose(values(result.weights), 0.0, atol=1e-3)
