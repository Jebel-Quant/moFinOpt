# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Tests for the entropic value at risk on ``risk.ScenarioRiskModel`` (cookbook 8.2.3)."""

from __future__ import annotations

import math

import mosek.fusion as mf
import numpy as np
import pytest

from mofinopt import constraint, objective, optimize, risk

LONG_ONLY = [constraint.LongOnly(), constraint.FullyInvested()]


def _scenarios(t: int = 300, seed: int = 0) -> np.ndarray:
    """Fat-tailed (Student-t) returns for four assets with different scales."""
    rng = np.random.default_rng(seed)
    return 0.001 + 0.02 * rng.standard_t(4, size=(t, 4)) * np.array([1.0, 1.5, 2.0, 0.7])


def _grid_evar(losses: np.ndarray, p: np.ndarray, confidence: float) -> float:
    """EVaR by brute force: the objective on a dense log-spaced grid of ``z``, plus ``z -> 0``."""
    best = float(losses.max())
    for z in np.exp(np.linspace(np.log(1e-7), np.log(10.0), 40_001)):
        shift = losses.max()
        value = shift + z * (np.log(p @ np.exp((losses - shift) / z)) - math.log(1 - confidence))
        best = min(best, float(value))
    return best


def _var(losses: np.ndarray, p: np.ndarray, confidence: float) -> float:
    """Value at risk: the smallest loss ``l`` with ``P(L <= l) >= confidence``."""
    order = np.argsort(losses)
    cumulative = np.cumsum(p[order])
    return float(losses[order][np.searchsorted(cumulative, confidence - 1e-12)])


def _reference_min_evar(scenarios: np.ndarray, p: np.ndarray, confidence: float) -> tuple[np.ndarray, float]:
    """Long-only, fully invested min-EVaR, written directly in Fusion from the cookbook's (8.2.3) model."""
    t, n = scenarios.shape
    with mf.Model() as model:
        x = model.variable(n, mf.Domain.greaterThan(0.0))
        model.constraint(mf.Expr.sum(x), mf.Domain.equalsTo(1.0))
        level = model.variable(1)
        scale = model.variable(1, mf.Domain.greaterThan(0.0))
        u = model.variable(t, mf.Domain.greaterThan(0.0))
        loss = mf.Expr.neg(mf.Expr.mul(mf.Matrix.dense(scenarios), x))
        for s in range(t):
            model.constraint(
                mf.Expr.vstack(u.index(s), scale, mf.Expr.sub(loss.index(s), level)),
                mf.Domain.inPExpCone(),
            )
        model.constraint(mf.Expr.sub(scale, mf.Expr.dot(p, u)), mf.Domain.greaterThan(0.0))
        model.objective(
            mf.ObjectiveSense.Minimize,
            mf.Expr.add(level, mf.Expr.mul(-math.log(1 - confidence), scale)),
        )
        model.solve()
        return np.asarray(x.level()), float(model.primalObjValue())


class TestEvaluator:
    """``model.evar`` in numpy, against brute force and the other risk measures."""

    @pytest.mark.parametrize("confidence", [0.5, 0.9, 0.95, 0.99])
    def test_matches_grid_search(self, confidence: float) -> None:
        """The golden-section search agrees with a dense grid over ``z``."""
        scenarios = _scenarios()
        model = risk.ScenarioRiskModel(scenarios)
        w = np.array([0.4, 0.1, 0.2, 0.3])
        p = np.full(len(scenarios), 1 / len(scenarios))
        expected = _grid_evar(-(scenarios @ w), p, confidence)
        assert model.evar(w, confidence) == pytest.approx(expected, rel=1e-6)

    def test_bounds_cvar_and_var(self) -> None:
        """``VaR <= CVaR <= EVaR <= worst loss`` on random portfolios and probabilities."""
        rng = np.random.default_rng(1)
        scenarios = _scenarios(200, seed=1)
        p = rng.dirichlet(np.ones(200))
        model = risk.ScenarioRiskModel(scenarios, p)
        for _ in range(20):
            w = rng.normal(size=4)
            losses = -(scenarios @ w)
            for confidence in (0.8, 0.95):
                evar = model.evar(w, confidence)
                cvar = model.cvar(w, confidence)
                assert _var(losses, p, confidence) <= cvar + 1e-12
                assert cvar <= evar + 1e-12
                assert evar <= losses.max() + 1e-12

    def test_normal_closed_form(self) -> None:
        """Normal losses: ``EVaR = m + s sqrt(-2 log(1 - confidence))``.

        With 100,000 scenarios the sample EVaR is within 0.05 standard deviations; over
        ten seeds the largest error seen was 0.022.
        """
        mu = np.array([0.01, 0.005])
        cov = np.array([[0.04, 0.01], [0.01, 0.02]])
        w = np.array([0.6, 0.4])
        scenarios = np.random.default_rng(2).multivariate_normal(mu, cov, size=100_000)
        sd = math.sqrt(w @ cov @ w)
        expected = -mu @ w + sd * math.sqrt(-2 * math.log(1 - 0.9))
        assert abs(risk.ScenarioRiskModel(scenarios).evar(w, 0.9) - expected) < 0.05 * sd

    def test_riskless_portfolio(self) -> None:
        """Equal losses in every scenario: the EVaR is that loss."""
        model = risk.ScenarioRiskModel([[0.01, 0.03], [0.02, 0.02], [0.03, 0.01]])
        assert model.evar([0.5, 0.5]) == pytest.approx(-0.02, abs=1e-15)

    def test_zero_probability_scenarios_are_ignored(self) -> None:
        """A scenario of probability zero cannot move the EVaR, however bad it is."""
        scenarios = _scenarios(50)
        crash = np.vstack([scenarios, -np.ones(4)])
        p = np.append(np.full(50, 1 / 50), 0.0)
        w = np.full(4, 0.25)
        with_crash = risk.ScenarioRiskModel(crash, p).evar(w)
        assert with_crash == pytest.approx(risk.ScenarioRiskModel(scenarios).evar(w), rel=1e-12)


class TestCallSite:
    """Arguments are checked before MOSEK is involved."""

    @pytest.mark.parametrize("confidence", [0.0, 1.0, -0.1, 1.5])
    def test_confidence_range(self, confidence: float) -> None:
        """Every entry point needs a confidence level in (0, 1)."""
        model = risk.ScenarioRiskModel(_scenarios(10))
        with pytest.raises(ValueError, match=r"evar: confidence must be between 0 and 1"):
            model.evar(np.full(4, 0.25), confidence)
        with pytest.raises(ValueError, match=r"max_evar: confidence must be between 0 and 1"):
            model.max_evar(0.1, confidence)
        with pytest.raises(ValueError, match=r"MinimizeEVaR: confidence must be between 0 and 1"):
            objective.MinimizeEVaR(confidence)

    @pytest.mark.parametrize("limit", [math.inf, -math.inf, math.nan])
    def test_limit_must_be_finite(self, limit: float) -> None:
        """A limit must be a number; a negative one is allowed."""
        model = risk.ScenarioRiskModel(_scenarios(10))
        with pytest.raises(ValueError, match=r"max_evar: limit must be finite"):
            model.max_evar(limit)
        assert model.max_evar(-0.01).limit == -0.01

    def test_repr(self) -> None:
        """The limit reads like the call that made it."""
        limit = risk.ScenarioRiskModel(_scenarios(10)).max_evar(0.05, confidence=0.9)
        assert repr(limit) == "ScenarioRiskModel.max_evar(0.05, confidence=0.9)"

    def test_objective_needs_a_scenario_model(self) -> None:
        """MinimizeEVaR refuses a covariance-only risk model."""
        with pytest.raises(
            TypeError,
            match=r"MinimizeEVaR needs a risk\.ScenarioRiskModel or a risk\.GaussianMixture, got SampleCovariance",
        ):
            optimize(risk.SampleCovariance(np.eye(2)), objective.MinimizeEVaR(), LONG_ONLY)

    def test_limit_refuses_another_model(self) -> None:
        """A limit is bound to the model that made it."""
        scenarios = _scenarios(10)
        limit = risk.ScenarioRiskModel(scenarios).max_evar(0.05)
        with pytest.raises(ValueError, match=r"max_evar was created by a different risk model"):
            optimize(risk.ScenarioRiskModel(scenarios), objective.MinimizeRisk(), [*LONG_ONLY, limit])

    def test_minimised_objective_takes_penalties_with_plus(self) -> None:
        """Like the other minimised objectives, a penalty is added, not subtracted."""
        with pytest.raises(TypeError, match=r"MinimizeEVaR is minimised"):
            objective.MinimizeEVaR() - objective.L1Penalty(0.1)


@pytest.mark.usefixtures("mosek_license")
class TestOptimize:
    """Solved portfolios against a separate Fusion model and the numpy evaluator."""

    @pytest.mark.parametrize("confidence", [0.9, 0.95])
    def test_min_evar_matches_reference(self, confidence: float) -> None:
        """Same weights and EVaR as the cookbook's model written out in Fusion."""
        scenarios = _scenarios()
        p = np.full(len(scenarios), 1 / len(scenarios))
        model = risk.ScenarioRiskModel(scenarios)
        result = optimize(model, objective.MinimizeEVaR(confidence), LONG_ONLY)
        weights, value = _reference_min_evar(scenarios, p, confidence)
        w = np.array(list(result.weights.values()))
        assert np.allclose(w, weights, atol=1e-5)
        assert model.evar(w, confidence) == pytest.approx(value, rel=1e-6)

    def test_min_evar_beats_random_portfolios(self) -> None:
        """No random long-only portfolio has a lower EVaR than the optimum."""
        scenarios = _scenarios(seed=3)
        model = risk.ScenarioRiskModel(scenarios)
        w = np.array(list(optimize(model, objective.MinimizeEVaR(), LONG_ONLY).weights.values()))
        best = model.evar(w)
        for candidate in np.random.default_rng(3).dirichlet(np.ones(4), size=200):
            assert best <= model.evar(candidate) + 1e-7

    def test_max_evar_limit_binds(self) -> None:
        """Maximising return under an EVaR cap lands on the cap, and shares the cones with the objective's level."""
        scenarios = _scenarios(seed=4)
        model = risk.ScenarioRiskModel(scenarios)
        floor = model.evar(np.array(list(optimize(model, objective.MinimizeEVaR(), LONG_ONLY).weights.values())))
        cap = 1.2 * floor
        result = optimize(model, objective.MaximizeReturn(model.expected_returns()), [*LONG_ONLY, model.max_evar(cap)])
        w = np.array(list(result.weights.values()))
        assert model.evar(w) == pytest.approx(cap, rel=1e-5)
        # The same level in an objective and a limit reuses one set of cones.
        capped = optimize(model, objective.MinimizeEVaR(), [*LONG_ONLY, model.max_evar(cap)])
        assert model.evar(np.array(list(capped.weights.values()))) == pytest.approx(floor, rel=1e-5)

    def test_zero_probability_scenarios_are_left_out(self) -> None:
        """A zero-probability crash scenario does not change the optimum."""
        scenarios = _scenarios(60, seed=5)
        crash = np.vstack([scenarios, [-1.0, 0.0, 0.0, 0.0]])
        p = np.append(np.full(60, 1 / 60), 0.0)
        plain = optimize(risk.ScenarioRiskModel(scenarios), objective.MinimizeEVaR(), LONG_ONLY)
        crashed = optimize(risk.ScenarioRiskModel(crash, p), objective.MinimizeEVaR(), LONG_ONLY)
        assert np.allclose(list(plain.weights.values()), list(crashed.weights.values()), atol=1e-5)
