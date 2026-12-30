# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Tests for scenario-based risk: risk.ScenarioRiskModel, CVaR limits and objectives (cookbook ch. 8)."""

from __future__ import annotations

import mosek.fusion as mf
import numpy as np
import pytest

from mofinopt import constraint, objective, optimize, risk

LONG_ONLY = [constraint.LongOnly(), constraint.FullyInvested()]


def _scenarios(t: int = 200, n: int = 4, seed: int = 3) -> np.ndarray:
    """Fat-tailed simulated returns: a common shock plus asset noise, with different scales."""
    rng = np.random.default_rng(seed)
    market = rng.standard_t(4, size=(t, 1)) * 0.02
    noise = rng.standard_t(5, size=(t, n)) * np.linspace(0.01, 0.04, n)
    return 0.002 + market * np.linspace(0.5, 1.5, n) + noise


def _brute_cvar(losses: np.ndarray, p: np.ndarray, confidence: float) -> float:
    """Rockafellar-Uryasev ``min_t t + E[(L - t)+] / (1 - a)``; the minimiser is one of the losses."""
    return min(t + p @ np.maximum(losses - t, 0.0) / (1 - confidence) for t in losses)


def _reference_lp(r: np.ndarray, p: np.ndarray, confidence: float, mu: np.ndarray | None = None, delta: float = 0.0):
    """Long-only, fully invested min-CVaR (or max ``mu'w - delta CVaR``) written out in Fusion."""
    t_count, n = r.shape
    with mf.Model() as m:
        w = m.variable(n, mf.Domain.greaterThan(0.0))
        m.constraint(mf.Expr.sum(w), mf.Domain.equalsTo(1.0))
        t = m.variable(1)
        u = m.variable(t_count, mf.Domain.greaterThan(0.0))
        loss = mf.Expr.neg(mf.Expr.mul(mf.Matrix.dense(r), w))
        m.constraint(mf.Expr.sub(mf.Expr.add(u, mf.Expr.repeat(t, t_count, 0)), loss), mf.Domain.greaterThan(0.0))
        cvar = mf.Expr.add(t, mf.Expr.mul(1 / (1 - confidence), mf.Expr.dot(p, u)))
        if mu is None:
            m.objective(mf.ObjectiveSense.Minimize, cvar)
        else:
            m.objective(mf.ObjectiveSense.Maximize, mf.Expr.sub(mf.Expr.dot(mu, w), mf.Expr.mul(delta, cvar)))
        m.solve()
        return np.array(w.level()), m.primalObjValue()


class TestCallSite:
    """Mistakes fail where they are made."""

    @pytest.mark.parametrize(
        ("scenarios", "probabilities", "match"),
        [
            ([1.0, 2.0], None, "T x n"),
            (np.zeros((0, 2)), None, "T x n"),
            ([[np.nan, 0.0]], None, "finite"),
            ([[0.0, 0.0], [1.0, 1.0]], [1.0], "one entry per scenario"),
            ([[0.0, 0.0], [1.0, 1.0]], [0.7, 0.7], "add up to one"),
            ([[0.0, 0.0], [1.0, 1.0]], [1.5, -0.5], "non-negative"),
        ],
    )
    def test_model_inputs(self, scenarios, probabilities, match):
        """Shape, finiteness and probabilities are checked."""
        with pytest.raises(ValueError, match=match):
            risk.ScenarioRiskModel(scenarios, probabilities)

    def test_labels(self):
        """Asset labels follow ``assets=`` and must match the column count."""
        model = risk.ScenarioRiskModel([[0.01, 0.02]], assets=["a", "b"])
        assert model.assets == ("a", "b")
        with pytest.raises(ValueError, match="2 labels"):
            risk.ScenarioRiskModel([[0.01, 0.02]], assets=["a"])

    @pytest.mark.parametrize("confidence", [0.0, 1.0, -0.1, 1.5])
    def test_confidence(self, confidence):
        """Every CVaR entry point wants a confidence strictly between 0 and 1."""
        model = risk.ScenarioRiskModel([[0.01, 0.02]])
        with pytest.raises(ValueError, match="confidence"):
            model.cvar([1, 0], confidence)
        with pytest.raises(ValueError, match="confidence"):
            model.max_cvar(0.1, confidence)
        with pytest.raises(ValueError, match="confidence"):
            objective.MinimizeCVaR(confidence)
        with pytest.raises(ValueError, match="confidence"):
            objective.MeanCVaR([0.0, 0.0], confidence=confidence)

    def test_limit_and_risk_aversion(self):
        """The CVaR limit must be finite (it may be negative); risk aversion non-negative."""
        model = risk.ScenarioRiskModel([[0.01, 0.02]])
        with pytest.raises(ValueError, match="finite"):
            model.max_cvar(float("inf"))
        assert repr(model.max_cvar(-0.01, 0.9)) == "ScenarioRiskModel.max_cvar(-0.01, confidence=0.9)"
        with pytest.raises(ValueError, match="risk_aversion"):
            objective.MeanCVaR([0.0, 0.0], risk_aversion=-1.0)


class TestEvaluation:
    """CVaR, mean and covariance from the scenarios, checked against direct formulas."""

    @pytest.mark.parametrize("confidence", [0.5, 0.9, 0.95, 0.99, 0.973])
    def test_cvar_matches_brute_force(self, confidence):
        """The sorted-tail CVaR equals the Rockafellar-Uryasev minimum, with unequal probabilities too."""
        r = _scenarios(t=150)
        rng = np.random.default_rng(1)
        p = rng.uniform(0.2, 1.0, size=150)
        p /= p.sum()
        w = np.array([0.4, 0.3, 0.2, 0.1])
        for probabilities in (None, p):
            model = risk.ScenarioRiskModel(r, probabilities)
            weights = model.probabilities
            assert model.cvar(w, confidence) == pytest.approx(_brute_cvar(-(r @ w), weights, confidence), abs=1e-12)

    def test_cvar_of_one_scenario_is_its_loss(self):
        """With a single scenario every tail is that scenario."""
        model = risk.ScenarioRiskModel([[0.01, -0.03]])
        assert model.cvar([0.5, 0.5]) == pytest.approx(0.01)

    def test_moments(self):
        """``expected_returns`` and ``covariance`` are the probability-weighted moments."""
        r = _scenarios(t=50)
        p = np.linspace(1, 2, 50)
        p /= p.sum()
        model = risk.ScenarioRiskModel(r, p, assets=list("abcd"))
        mean = p @ r
        assert list(model.expected_returns()) == list("abcd")
        np.testing.assert_allclose(list(model.expected_returns().values()), mean)
        np.testing.assert_allclose(model.covariance(), np.cov(r, rowvar=False, aweights=p, bias=True), atol=1e-15)
        np.testing.assert_array_equal(model.scenarios, r)


@pytest.mark.usefixtures("mosek_license")
class TestOptimize:
    """CVaR objectives and limits through ``optimize``, against a hand-written LP."""

    def test_minimize_cvar_matches_reference_lp(self):
        """Weights and optimum agree with the reference LP; the result's CVaR is the brute-force CVaR."""
        r = _scenarios()
        model = risk.ScenarioRiskModel(r)
        result = optimize(model, objective.MinimizeCVaR(0.9), LONG_ONLY)
        w = np.array(list(result.weights.values()))
        expected_w, expected_cvar = _reference_lp(r, model.probabilities, 0.9)
        np.testing.assert_allclose(w, expected_w, atol=1e-5)
        assert model.cvar(w, 0.9) == pytest.approx(expected_cvar, abs=1e-7)
        assert model.cvar(w, 0.9) == pytest.approx(_brute_cvar(-(r @ w), model.probabilities, 0.9), abs=1e-12)
        assert model.cvar(w, 0.9) < model.cvar(np.full(4, 0.25), 0.9)

    def test_mean_cvar_matches_reference_lp(self):
        """Mean-CVaR (eq. 8.37) agrees with the reference LP."""
        r = _scenarios()
        model = risk.ScenarioRiskModel(r)
        mu = np.array([0.001, 0.003, 0.005, 0.007])
        result = optimize(model, objective.MeanCVaR(mu, risk_aversion=0.5, confidence=0.95), LONG_ONLY)
        w = np.array(list(result.weights.values()))
        expected_w, expected_value = _reference_lp(r, model.probabilities, 0.95, mu, 0.5)
        np.testing.assert_allclose(w, expected_w, atol=1e-5)
        assert mu @ w - 0.5 * model.cvar(w, 0.95) == pytest.approx(expected_value, abs=1e-7)
        assert result.expected_return == pytest.approx(mu @ w)

    def test_max_cvar_binds(self):
        """Maximising return under a CVaR limit (eq. 8.15) lands on the limit."""
        r = _scenarios()
        model = risk.ScenarioRiskModel(r)
        lowest = optimize(model, objective.MinimizeCVaR(), LONG_ONLY)
        floor = model.cvar(lowest.weights)
        limit = floor + 0.005
        mu = model.expected_returns()
        result = optimize(model, objective.MaximizeReturn(mu), [*LONG_ONLY, model.max_cvar(limit)])
        assert model.cvar(result.weights) == pytest.approx(limit, abs=1e-6)
        assert result.expected_return >= sum(mu[a] * lowest.weights[a] for a in model.assets) - 1e-9

    def test_objective_and_limit_share_variables(self):
        """A CVaR limit and a CVaR objective at the same level reuse one set of variables."""
        r = _scenarios()
        model = risk.ScenarioRiskModel(r)
        free = optimize(model, objective.MinimizeCVaR(), LONG_ONLY)
        capped = optimize(model, objective.MinimizeCVaR(), [*LONG_ONLY, model.max_cvar(1.0)])
        assert model.cvar(capped.weights) == pytest.approx(model.cvar(free.weights), abs=1e-7)

    def test_normal_scenarios_approach_min_variance(self):
        """For normal scenarios, min-CVaR and min-variance choose nearly the same portfolio."""
        rng = np.random.default_rng(11)
        a = rng.normal(size=(4, 4)) * 0.01
        cov = a @ a.T + np.diag([1e-4, 2e-4, 3e-4, 4e-4])
        r = rng.multivariate_normal(np.zeros(4), cov, size=20000)
        model = risk.ScenarioRiskModel(r)
        by_cvar = optimize(model, objective.MinimizeCVaR(0.95), LONG_ONLY)
        by_variance = optimize(risk.SampleCovariance(cov), objective.MinimizeRisk(), LONG_ONLY)
        np.testing.assert_allclose(list(by_cvar.weights.values()), list(by_variance.weights.values()), atol=0.03)

    def test_min_risk_uses_scenario_covariance(self):
        """``MinimizeRisk`` on a scenario model is min-variance under the scenario covariance."""
        r = _scenarios()
        model = risk.ScenarioRiskModel(r)
        result = optimize(model, objective.MinimizeRisk(), LONG_ONLY)
        reference = optimize(risk.SampleCovariance(model.covariance()), objective.MinimizeRisk(), LONG_ONLY)
        # The variance is flat near its minimum, so compare the optimum tightly, the weights loosely.
        assert result.volatility == pytest.approx(reference.volatility, rel=1e-6)
        np.testing.assert_allclose(list(result.weights.values()), list(reference.weights.values()), atol=1e-4)

    def test_cvar_needs_scenario_model(self):
        """CVaR objectives refuse a covariance-only model; a non-CVaR limit refuses a different model."""
        with pytest.raises(TypeError, match="ScenarioRiskModel"):
            optimize(risk.SampleCovariance(np.eye(2)), objective.MinimizeCVaR(), LONG_ONLY)
        with pytest.raises(TypeError, match="ScenarioRiskModel"):
            optimize(risk.SampleCovariance(np.eye(2)), objective.MeanCVaR([0.0, 0.0]), LONG_ONLY)
        other = risk.ScenarioRiskModel(_scenarios())
        with pytest.raises(ValueError, match="different risk model"):
            optimize(risk.ScenarioRiskModel(_scenarios()), objective.MinimizeCVaR(), [*LONG_ONLY, other.max_mad(0.1)])
