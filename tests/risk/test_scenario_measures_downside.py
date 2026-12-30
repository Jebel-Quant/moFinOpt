# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Downside (semi-)deviation on ``risk.ScenarioRiskModel`` (MOSEK Portfolio Cookbook, section 8.1.2)."""

from __future__ import annotations

import mosek.fusion as mf
import numpy as np
import pytest

from mofinopt import constraint, objective, optimize, risk

LONG_ONLY = [constraint.LongOnly(), constraint.FullyInvested()]


def _scenarios(t: int = 250, seed: int = 0) -> np.ndarray:
    """Skewed scenario returns for four assets, so downside and volatility differ."""
    rng = np.random.default_rng(seed)
    normal = rng.normal(0.001, 0.02, size=(t, 4)) * np.array([1.0, 1.5, 0.7, 1.2])
    crash = rng.exponential(0.01, size=(t, 1)) * np.array([[1.0, 0.2, 1.5, 0.5]])
    return normal - crash


def _brute(scenarios: np.ndarray, p: np.ndarray, w: np.ndarray, target: float | None) -> float:
    """Downside deviation by a plain loop over the scenarios."""
    returns = [float(row @ w) for row in scenarios]
    tau = sum(pk * rk for pk, rk in zip(p, returns, strict=True)) if target is None else target
    return float(np.sqrt(sum(pk * max(tau - rk, 0.0) ** 2 for pk, rk in zip(p, returns, strict=True))))


def _reference(
    scenarios: np.ndarray,
    p: np.ndarray,
    target: float | None,
    *,
    mu: np.ndarray | None = None,
    risk_aversion: float = 0.0,
) -> np.ndarray:
    """Long-only, fully invested min downside deviation (or mean-downside) as a separate Fusion model."""
    t, n = scenarios.shape
    with mf.Model() as model:
        w = model.variable(n, mf.Domain.greaterThan(0.0))
        model.constraint(mf.Expr.sum(w), mf.Domain.equalsTo(1.0))
        r = mf.Expr.mul(mf.Matrix.dense(scenarios), w)
        tau = mf.Expr.repeat(mf.Expr.dot(p, r), t, 0) if target is None else mf.Expr.constTerm(t, target)
        u = model.variable(t, mf.Domain.greaterThan(0.0))
        model.constraint(mf.Expr.sub(mf.Expr.add(u, r), tau), mf.Domain.greaterThan(0.0))
        s = model.variable(1)
        model.constraint(mf.Expr.vstack(s, mf.Expr.mulElm(np.sqrt(p), u)), mf.Domain.inQCone())
        if mu is None:
            model.objective(mf.ObjectiveSense.Minimize, s)
        else:
            model.objective(mf.ObjectiveSense.Maximize, mf.Expr.sub(mf.Expr.dot(mu, w), mf.Expr.mul(risk_aversion, s)))
        model.solve()
        return np.asarray(w.level())


def _weights(result) -> np.ndarray:
    """The result's weights in asset order."""
    return np.array(list(result.weights.values()))


class TestEvaluator:
    """``model.semi_deviation`` against a brute-force loop."""

    @pytest.mark.parametrize("target", [None, 0.0, -0.01, 0.005])
    def test_matches_brute_force(self, target: float | None) -> None:
        """Equal and unequal probabilities, mean and fixed targets."""
        scenarios = _scenarios(60)
        rng = np.random.default_rng(1)
        p = rng.uniform(0.5, 1.5, size=60)
        p /= p.sum()
        w = np.array([0.4, -0.1, 0.5, 0.2])
        for probabilities in (None, p):
            model = risk.ScenarioRiskModel(scenarios, probabilities)
            expected = _brute(scenarios, model.probabilities, w, target)
            assert model.semi_deviation(w, target) == pytest.approx(expected, rel=1e-12, abs=1e-15)

    def test_symmetric_scenarios(self) -> None:
        """Scenarios symmetric about the mean: semi-deviation is volatility / sqrt(2)."""
        half = _scenarios(40)
        mean = half.mean(axis=0)
        model = risk.ScenarioRiskModel(np.vstack([half, 2 * mean - half]))
        w = np.array([0.1, 0.2, 0.3, 0.4])
        assert model.semi_deviation(w) == pytest.approx(model.volatility(w) / np.sqrt(2), rel=1e-12)

    def test_no_shortfall_below_a_low_target(self) -> None:
        """A target below every outcome has no downside."""
        model = risk.ScenarioRiskModel([[0.01, 0.02], [0.03, 0.01]])
        assert model.semi_deviation([0.5, 0.5], target=-1.0) == 0.0

    def test_labelled_weights(self) -> None:
        """Weights are aligned by asset label."""
        model = risk.ScenarioRiskModel(_scenarios(30), assets=list("abcd"))
        by_label = model.semi_deviation({"d": 0.4, "c": 0.3, "b": 0.2, "a": 0.1})
        assert by_label == pytest.approx(model.semi_deviation([0.1, 0.2, 0.3, 0.4]), rel=1e-15)


class TestCallSite:
    """Mistakes fail where they are made."""

    def test_evaluator_target(self) -> None:
        """The evaluator needs a finite target."""
        model = risk.ScenarioRiskModel(_scenarios(10))
        with pytest.raises(ValueError, match="semi_deviation: target must be a finite return"):
            model.semi_deviation([0.25] * 4, target=float("nan"))

    @pytest.mark.parametrize("limit", [0.0, -0.1, float("inf"), float("nan")])
    def test_limit_must_be_positive_and_finite(self, limit: float) -> None:
        """A non-positive or infinite limit is refused."""
        with pytest.raises(ValueError, match="max_semi_deviation: limit must be positive and finite"):
            risk.ScenarioRiskModel(_scenarios(10)).max_semi_deviation(limit)

    def test_limit_target(self) -> None:
        """The limit needs a finite target."""
        with pytest.raises(ValueError, match="max_semi_deviation: target must be a finite return"):
            risk.ScenarioRiskModel(_scenarios(10)).max_semi_deviation(0.1, target=float("inf"))

    def test_limit_repr(self) -> None:
        """The limit reads like the call that made it."""
        limit = risk.ScenarioRiskModel(_scenarios(10)).max_semi_deviation(0.1, target=0.0)
        assert repr(limit) == "ScenarioRiskModel.max_semi_deviation(0.1, target=0.0)"

    @pytest.mark.parametrize(
        ("make", "message"),
        [
            (lambda: objective.MinimizeSemiDeviation(float("nan")), "MinimizeSemiDeviation: target"),
            (lambda: objective.MeanSemiDeviation([0.1], target=float("inf")), "MeanSemiDeviation: target"),
            (lambda: objective.MeanSemiDeviation([0.1], risk_aversion=-1.0), "MeanSemiDeviation: risk_aversion"),
            (lambda: objective.MeanSemiDeviation([0.1], risk_aversion=float("inf")), "MeanSemiDeviation: risk_a"),
        ],
    )
    def test_objective_arguments(self, make, message: str) -> None:
        """Objectives validate their arguments when they are made."""
        with pytest.raises(ValueError, match=message):
            make()

    @pytest.mark.parametrize(
        "goal", [objective.MinimizeSemiDeviation(), objective.MeanSemiDeviation([0.1, 0.1, 0.1, 0.1])]
    )
    def test_objectives_need_a_scenario_model(self, goal: objective.Objective) -> None:
        """Other risk models have no scenarios to measure the downside on."""
        with pytest.raises(TypeError, match=r"needs a risk\.ScenarioRiskModel, got SampleCovariance"):
            optimize(risk.SampleCovariance(np.eye(4)), goal, LONG_ONLY)

    def test_limit_from_another_model(self) -> None:
        """A limit made by a different model is refused."""
        scenarios = _scenarios(20)
        other = risk.ScenarioRiskModel(scenarios).max_semi_deviation(0.1)
        with pytest.raises(ValueError, match="max_semi_deviation was created by a different risk model"):
            optimize(risk.ScenarioRiskModel(scenarios), objective.MinimizeRisk(), [*LONG_ONLY, other])


@pytest.mark.usefixtures("mosek_license")
class TestOptimize:
    """Optimised portfolios against a separately written Fusion model."""

    @pytest.mark.parametrize("target", [None, 0.0])
    def test_minimize_matches_reference(self, target: float | None) -> None:
        """Min downside deviation, long-only and fully invested."""
        scenarios = _scenarios()
        model = risk.ScenarioRiskModel(scenarios)
        result = optimize(model, objective.MinimizeSemiDeviation(target), LONG_ONLY)
        w = _weights(result)
        reference = _reference(scenarios, model.probabilities, target)
        assert np.allclose(w, reference, atol=1e-5)
        assert model.semi_deviation(w, target) == pytest.approx(model.semi_deviation(reference, target), rel=1e-6)

    def test_mean_semi_deviation_matches_reference(self) -> None:
        """Return minus downside deviation, at the scenario means."""
        scenarios = _scenarios()
        model = risk.ScenarioRiskModel(scenarios)
        mu = np.array(list(model.expected_returns().values())) + np.array([0.002, 0.004, 0.0, 0.003])
        result = optimize(model, objective.MeanSemiDeviation(mu, risk_aversion=0.3), LONG_ONLY)
        reference = _reference(scenarios, model.probabilities, None, mu=mu, risk_aversion=0.3)
        assert np.allclose(_weights(result), reference, atol=1e-5)
        assert result.expected_return == pytest.approx(float(mu @ reference), abs=1e-7)

    def test_limit_binds(self) -> None:
        """Max return under a downside-deviation cap reaches the cap."""
        model = risk.ScenarioRiskModel(_scenarios())
        floor = model.semi_deviation(_weights(optimize(model, objective.MinimizeSemiDeviation(), LONG_ONLY)))
        limit = 1.2 * floor
        result = optimize(
            model, objective.MaximizeReturn(model.expected_returns()), [*LONG_ONLY, model.max_semi_deviation(limit)]
        )
        assert model.semi_deviation(_weights(result)) == pytest.approx(limit, rel=1e-5)

    def test_objective_and_limit_share_variables(self) -> None:
        """An objective and a limit at the same target build one cone, and the limit still holds."""
        model = risk.ScenarioRiskModel(_scenarios())
        floor = optimize(model, objective.MinimizeSemiDeviation(0.0), LONG_ONLY)
        cap = 1.1 * model.semi_deviation(_weights(floor), target=0.0)
        mu = model.expected_returns()
        limit = model.max_semi_deviation(cap, target=0.0)
        result = optimize(model, objective.MeanSemiDeviation(mu, 0.1, target=0.0), [*LONG_ONLY, limit])
        assert model.semi_deviation(_weights(result), target=0.0) <= cap * (1 + 1e-7)

    def test_close_to_min_variance_for_symmetric_scenarios(self) -> None:
        """Symmetric about the mean, the downside deviation is volatility / sqrt(2)."""
        half = np.random.default_rng(3).multivariate_normal(
            np.zeros(4), np.diag([1.0, 2.0, 0.5, 1.5]) * 1e-4 + 2e-5, size=200
        )
        model = risk.ScenarioRiskModel(np.vstack([half, -half]))
        semi = _weights(optimize(model, objective.MinimizeSemiDeviation(), LONG_ONLY))
        variance = _weights(optimize(model, objective.MinimizeRisk(), LONG_ONLY))
        # Same optimum value; near a flat optimum the weights are pinned down only to
        # about the square root of the solver's relative gap, hence the looser check.
        assert model.semi_deviation(semi) == pytest.approx(model.volatility(variance) / np.sqrt(2), rel=1e-6)
        assert np.allclose(semi, variance, atol=1e-3)

    def test_cash_counts_in_every_scenario(self) -> None:
        """With cash the portfolio return includes the interest, as in ``Problem.scenario_returns``.

        Cash earning 0.1% never falls below a zero target, so the optimum has no shortfall.
        """
        scenarios = _scenarios()
        model = risk.ScenarioRiskModel(scenarios)
        result = optimize(
            model,
            objective.MinimizeSemiDeviation(target=0.0),
            [constraint.LongOnly(), constraint.Cash(rate=0.001), constraint.FullyInvested()],
        )
        assert result.cash is not None
        outcomes = scenarios @ _weights(result) + 0.001 * result.cash
        assert outcomes.min() >= -1e-7

    def test_limit_below_the_mean_binds_with_cash(self) -> None:
        """Cash shifts every scenario equally, so it cancels below the portfolio's mean and the cap binds."""
        model = risk.ScenarioRiskModel(_scenarios())
        floor = model.semi_deviation(_weights(optimize(model, objective.MinimizeSemiDeviation(), LONG_ONLY)))
        limit = 1.2 * floor
        # The scenario means are negative; lift them above the cash rate so the assets are worth holding.
        mu = np.array(list(model.expected_returns().values())) + 0.01
        result = optimize(
            model,
            objective.MaximizeReturn(mu),
            [
                constraint.LongOnly(),
                constraint.Cash(rate=0.001),
                constraint.FullyInvested(),
                model.max_semi_deviation(limit),
            ],
        )
        assert model.semi_deviation(_weights(result)) == pytest.approx(limit, rel=1e-5)

    def test_below_the_mean_scales_to_many_scenarios(self) -> None:
        """100,000 scenarios: the mean is a constant, not ``p' R w`` repeated in every row (#138).

        Repeating it gave ``T^2 x n`` nonzeros, which MOSEK could not allocate at this size.
        """
        scenarios = _scenarios(t=100_000)
        model = risk.ScenarioRiskModel(scenarios)
        w = _weights(optimize(model, objective.MinimizeSemiDeviation(), LONG_ONLY))
        assert model.semi_deviation(w) == pytest.approx(_brute(scenarios, model.probabilities, w, None), rel=1e-9)
        assert model.semi_deviation(w) <= model.semi_deviation(np.full(4, 0.25))
