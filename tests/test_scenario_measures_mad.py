# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Tests for the deviation measures of cookbook 8.1.1 on risk.ScenarioRiskModel: MAD, alpha-shortfall, Huber."""

from __future__ import annotations

import math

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


def _probabilities(t: int, seed: int = 1) -> np.ndarray:
    """Unequal scenario probabilities."""
    p = np.random.default_rng(seed).uniform(0.2, 1.0, size=t)
    return p / p.sum()


# Brute-force references, written from the definitions with plain loops.


def _brute_mad(y: np.ndarray, p: np.ndarray) -> float:
    """``sum_s p_s |y_s - mean|``."""
    mean = sum(ps * ys for ps, ys in zip(p, y, strict=True))
    return sum(ps * abs(ys - mean) for ps, ys in zip(p, y, strict=True))


def _brute_alpha_shortfall(y: np.ndarray, p: np.ndarray, alpha: float) -> float:
    """``min_q E[alpha (y - q)+ + (1 - alpha) (q - y)+]``; piecewise linear, so the minimiser is one of the y."""
    return min(
        sum(ps * (alpha * max(ys - q, 0.0) + (1 - alpha) * max(q - ys, 0.0)) for ps, ys in zip(p, y, strict=True))
        for q in y
    )


def _huber_loss(z: float, c: float) -> float:
    """``z^2`` for ``|z| <= c``, ``2c|z| - c^2`` beyond."""
    return z * z if abs(z) <= c else 2 * c * abs(z) - c * c


def _brute_huber(y: np.ndarray, p: np.ndarray, c: float) -> float:
    """``min_q E h(y - q)`` by golden-section search: the objective is convex in q."""

    def f(q: float) -> float:
        """Expected Huber loss of the deviations from ``q``."""
        return sum(ps * _huber_loss(ys - q, c) for ps, ys in zip(p, y, strict=True))

    low, high = float(min(y)), float(max(y))
    ratio = (math.sqrt(5) - 1) / 2
    for _ in range(120):
        a, b = high - ratio * (high - low), low + ratio * (high - low)
        if f(a) <= f(b):
            high = b
        else:
            low = a
    return f(0.5 * (low + high))


def _reference(r: np.ndarray, p: np.ndarray, measure: str, parameter: float = 0.0, mu=None, delta: float = 0.0):
    """Long-only, fully invested min-measure (or max ``mu'w - delta measure``) written out in Fusion.

    Follows the cookbook formulations directly: eq. 8.6 with ``q`` the mean for MAD,
    eq. 8.4 for the alpha-shortfall and eq. 8.8 for Huber.
    """
    t_count, n = r.shape
    with mf.Model() as m:
        w = m.variable(n, mf.Domain.greaterThan(0.0))
        m.constraint(mf.Expr.sum(w), mf.Domain.equalsTo(1.0))
        y = mf.Expr.mul(mf.Matrix.dense(r), w)
        a = m.variable(t_count, mf.Domain.greaterThan(0.0))
        if measure == "mad":
            dev = mf.Expr.mul(mf.Matrix.dense(r - p @ r), w)
            m.constraint(mf.Expr.add(a, dev), mf.Domain.greaterThan(0.0))
            m.constraint(mf.Expr.sub(a, dev), mf.Domain.greaterThan(0.0))
            value = mf.Expr.dot(p, a)
        elif measure == "alpha_shortfall":
            q = m.variable(1)
            m.constraint(mf.Expr.sub(mf.Expr.add(a, y), mf.Expr.repeat(q, t_count, 0)), mf.Domain.greaterThan(0.0))
            value = mf.Expr.add(mf.Expr.mul(parameter, mf.Expr.sub(mf.Expr.dot(p, y), q)), mf.Expr.dot(p, a))
        else:
            q = m.variable(1)
            u = m.variable(t_count)
            res = mf.Expr.sub(mf.Expr.sub(y, mf.Expr.repeat(q, t_count, 0)), u)
            m.constraint(mf.Expr.add(a, res), mf.Domain.greaterThan(0.0))
            m.constraint(mf.Expr.sub(a, res), mf.Domain.greaterThan(0.0))
            s = m.variable(1)
            m.constraint(mf.Expr.vstack(s, 0.5, mf.Expr.mulElm(np.sqrt(p), u)), mf.Domain.inRotatedQCone())
            value = mf.Expr.add(s, mf.Expr.mul(2 * parameter, mf.Expr.dot(p, a)))
        if mu is None:
            m.objective(mf.ObjectiveSense.Minimize, value)
        else:
            m.objective(mf.ObjectiveSense.Maximize, mf.Expr.sub(mf.Expr.dot(mu, w), mf.Expr.mul(delta, value)))
        m.solve()
        return np.array(w.level()), m.primalObjValue()


def _w(result) -> np.ndarray:
    """The result's weights as an array."""
    return np.array(list(result.weights.values()))


class TestCallSite:
    """Mistakes fail where they are made."""

    @pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, 1.5])
    def test_alpha(self, alpha):
        """Every alpha-shortfall entry point wants alpha strictly between 0 and 1."""
        model = risk.ScenarioRiskModel([[0.01, 0.02]])
        with pytest.raises(ValueError, match="alpha"):
            model.alpha_shortfall([1, 0], alpha)
        with pytest.raises(ValueError, match="alpha"):
            model.max_alpha_shortfall(0.1, alpha)
        with pytest.raises(ValueError, match="alpha"):
            objective.MinimizeAlphaShortfall(alpha)
        with pytest.raises(ValueError, match="alpha"):
            objective.MeanAlphaShortfall([0.0, 0.0], alpha=alpha)

    @pytest.mark.parametrize("threshold", [0.0, -0.01, float("inf"), float("nan")])
    def test_threshold(self, threshold):
        """Every Huber entry point wants a positive, finite threshold."""
        model = risk.ScenarioRiskModel([[0.01, 0.02]])
        with pytest.raises(ValueError, match="threshold"):
            model.huber([1, 0], threshold)
        with pytest.raises(ValueError, match="threshold"):
            model.max_huber(0.1, threshold)
        with pytest.raises(ValueError, match="threshold"):
            objective.MinimizeHuber(threshold)

    def test_limits_and_risk_aversion(self):
        """Limits are positive (the measures are non-negative); risk aversions finite and non-negative."""
        model = risk.ScenarioRiskModel([[0.01, 0.02]])
        for make in (model.max_mad, model.max_alpha_shortfall, lambda limit: model.max_huber(limit, 0.01)):
            with pytest.raises(ValueError, match="limit must be positive"):
                make(0.0)
        for cls in (objective.MeanMAD, objective.MeanAlphaShortfall):
            with pytest.raises(ValueError, match="risk_aversion"):
                cls([0.0, 0.0], risk_aversion=-1.0)
            with pytest.raises(ValueError, match="risk_aversion"):
                cls([0.0, 0.0], risk_aversion=float("inf"))

    def test_reprs(self):
        """Limits read like the calls that made them."""
        model = risk.ScenarioRiskModel([[0.01, 0.02]])
        assert repr(model.max_mad(0.1)) == "ScenarioRiskModel.max_mad(0.1)"
        assert repr(model.max_alpha_shortfall(0.1, 0.2)) == "ScenarioRiskModel.max_alpha_shortfall(0.1, alpha=0.2)"
        assert repr(model.max_huber(0.1, 0.02)) == "ScenarioRiskModel.max_huber(0.1, threshold=0.02)"


class TestEvaluation:
    """The evaluators against brute force and against known identities."""

    w = np.array([0.4, 0.3, 0.2, 0.1])

    def test_mad_matches_brute_force(self):
        """Equal and unequal probabilities."""
        r = _scenarios(t=150)
        for p in (None, _probabilities(150)):
            model = risk.ScenarioRiskModel(r, p)
            assert model.mad(self.w) == pytest.approx(_brute_mad(r @ self.w, model.probabilities), abs=1e-14)

    @pytest.mark.parametrize("alpha", [0.01, 0.05, 0.3, 0.5, 0.9])
    def test_alpha_shortfall_matches_brute_force(self, alpha):
        """The sorted closed form equals the minimum over every candidate quantile."""
        r = _scenarios(t=150)
        for p in (None, _probabilities(150)):
            model = risk.ScenarioRiskModel(r, p)
            y = r @ self.w
            expected = _brute_alpha_shortfall(y, model.probabilities, alpha)
            assert model.alpha_shortfall(self.w, alpha) == pytest.approx(expected, abs=1e-14)

    @pytest.mark.parametrize("alpha", [0.05, 0.25])
    def test_alpha_shortfall_is_scaled_mean_plus_cvar(self, alpha):
        """``alpha-shortfall = alpha * (mean + CVaR at confidence 1 - alpha)``."""
        r = _scenarios(t=120)
        model = risk.ScenarioRiskModel(r, _probabilities(120))
        mean = model.probabilities @ (r @ self.w)
        expected = alpha * (mean + model.cvar(self.w, 1 - alpha))
        assert model.alpha_shortfall(self.w, alpha) == pytest.approx(expected, abs=1e-14)

    def test_half_shortfall_is_half_mad_from_the_median(self):
        """With alpha = 1/2 the shortfall is half the mean absolute deviation from the median."""
        y = np.array([0.03, -0.01, 0.02, 0.0, -0.04])
        model = risk.ScenarioRiskModel(y[:, None])
        assert model.alpha_shortfall([1.0], 0.5) == pytest.approx(0.5 * np.mean(np.abs(y - np.median(y))), abs=1e-15)

    @pytest.mark.parametrize("threshold", [0.005, 0.02, 0.1])
    def test_huber_matches_brute_force(self, threshold):
        """The bisection agrees with a golden-section search on the definition."""
        r = _scenarios(t=150)
        for p in (None, _probabilities(150)):
            model = risk.ScenarioRiskModel(r, p)
            expected = _brute_huber(r @ self.w, model.probabilities, threshold)
            assert model.huber(self.w, threshold) == pytest.approx(expected, rel=1e-10)

    def test_huber_limits(self):
        """A threshold beyond every deviation gives the variance; a tiny one ``2c`` times the MAD from the median."""
        r = _scenarios(t=150)
        model = risk.ScenarioRiskModel(r, _probabilities(150))
        assert model.huber(self.w, 10.0) == pytest.approx(model.variance(self.w), rel=1e-12)
        c = 1e-7
        median_mad = 2 * model.alpha_shortfall(self.w, 0.5)
        assert model.huber(self.w, c) / (2 * c) == pytest.approx(median_mad, rel=1e-4)


@pytest.mark.usefixtures("mosek_license")
class TestOptimize:
    """Objectives and limits through ``optimize``, against reference models written out in Fusion."""

    @pytest.mark.parametrize(
        ("goal", "measure", "parameter"),
        [
            (objective.MinimizeMAD(), "mad", 0.0),
            (objective.MinimizeAlphaShortfall(0.1), "alpha_shortfall", 0.1),
            (objective.MinimizeHuber(0.02), "huber", 0.02),
        ],
    )
    def test_minimize_matches_reference(self, goal, measure, parameter):
        """Weights and optimum agree with the reference; the optimum is the evaluator's value."""
        r = _scenarios()
        model = risk.ScenarioRiskModel(r, _probabilities(200))
        w = _w(optimize(model, goal, LONG_ONLY))
        expected_w, expected_value = _reference(r, model.probabilities, measure, parameter)
        # The two LPs have vertex optima and agree to 1e-5. The Huber optimum is flat: a
        # solver tolerance of ~1e-8 on a risk of ~3e-4 pins its weights down to ~1e-4 only
        # (CI on Linux differs from macOS by 2e-5), so the optimum is checked exactly below.
        np.testing.assert_allclose(w, expected_w, atol=1e-4 if measure == "huber" else 1e-5)
        evaluate = {
            "mad": model.mad,
            "alpha_shortfall": lambda v: model.alpha_shortfall(v, parameter),
            "huber": lambda v: model.huber(v, parameter),
        }[measure]
        # Both optima evaluated exactly; the reference's reported objective carries the
        # solver's absolute tolerance (~1e-8), which is large next to a Huber risk of ~3e-4.
        assert evaluate(w) == pytest.approx(evaluate(expected_w), rel=1e-6)
        assert evaluate(w) == pytest.approx(expected_value, abs=1e-8)
        assert evaluate(w) < evaluate(np.full(4, 0.25))

    @pytest.mark.parametrize(
        ("goal", "measure", "parameter"),
        [
            (objective.MeanMAD([0.001, 0.003, 0.005, 0.007], risk_aversion=0.5), "mad", 0.0),
            (
                objective.MeanAlphaShortfall([0.001, 0.003, 0.005, 0.007], risk_aversion=2.0, alpha=0.1),
                "alpha_shortfall",
                0.1,
            ),
        ],
    )
    def test_mean_objectives_match_reference(self, goal, measure, parameter):
        """Mean-MAD and mean-alpha-shortfall agree with the reference."""
        r = _scenarios()
        model = risk.ScenarioRiskModel(r)
        mu = np.array(goal.expected_returns)
        result = optimize(model, goal, LONG_ONLY)
        expected_w, expected_value = _reference(r, model.probabilities, measure, parameter, mu, goal.risk_aversion)
        np.testing.assert_allclose(_w(result), expected_w, atol=1e-5)
        assert result.expected_return == pytest.approx(mu @ _w(result))
        risk_value = model.mad(_w(result)) if measure == "mad" else model.alpha_shortfall(_w(result), parameter)
        assert mu @ _w(result) - goal.risk_aversion * risk_value == pytest.approx(expected_value, abs=1e-7)

    @pytest.mark.parametrize("measure", ["mad", "alpha_shortfall", "huber"])
    def test_limits_bind(self, measure):
        """Maximising return under a limit lands on the limit."""
        r = _scenarios()
        model = risk.ScenarioRiskModel(r)
        evaluate, limit_of, lowest_goal = {
            "mad": (model.mad, model.max_mad, objective.MinimizeMAD()),
            "alpha_shortfall": (
                lambda v: model.alpha_shortfall(v, 0.1),
                lambda limit: model.max_alpha_shortfall(limit, 0.1),
                objective.MinimizeAlphaShortfall(0.1),
            ),
            "huber": (
                lambda v: model.huber(v, 0.02),
                lambda limit: model.max_huber(limit, 0.02),
                objective.MinimizeHuber(0.02),
            ),
        }[measure]
        floor = evaluate(optimize(model, lowest_goal, LONG_ONLY).weights)
        limit = floor * 1.2
        mu = model.expected_returns()
        result = optimize(model, objective.MaximizeReturn(mu), [*LONG_ONLY, limit_of(limit)])
        assert evaluate(result.weights) == pytest.approx(limit, rel=1e-6)

    def test_objective_and_limit_share_variables(self):
        """A limit and an objective on the same measure reuse one set of variables and stay consistent."""
        model = risk.ScenarioRiskModel(_scenarios())
        free = optimize(model, objective.MinimizeHuber(0.02), LONG_ONLY)
        capped = optimize(model, objective.MinimizeHuber(0.02), [*LONG_ONLY, model.max_huber(1.0, 0.02)])
        # The same problem solved twice (the cap never binds): equal to the solver's precision,
        # ~1e-6 relative; Linux CI differed by 2.6e-7.
        assert model.huber(capped.weights, 0.02) == pytest.approx(model.huber(free.weights, 0.02), rel=1e-6)

    def test_cash_is_riskless(self):
        """A risk-free position deviates in no scenario, so minimising any measure leaves no risk."""
        model = risk.ScenarioRiskModel(_scenarios())
        holdings = [constraint.LongOnly(), constraint.Cash(0.0001), constraint.FullyInvested()]
        for goal in (objective.MinimizeMAD(), objective.MinimizeAlphaShortfall()):
            assert optimize(model, goal, holdings).cash == pytest.approx(1.0, abs=1e-6)
        # Huber is quadratic near zero: a 0.05% risky position costs ~2e-10, inside the
        # solver's tolerance, so check the risk rather than the cash.
        result = optimize(model, objective.MinimizeHuber(0.02), holdings)
        assert model.huber(result.weights, 0.02) < 1e-9

    def test_normal_scenarios_approach_min_variance(self):
        """For normal scenarios, min-MAD and min-alpha-shortfall choose nearly the min-variance portfolio."""
        rng = np.random.default_rng(11)
        a = rng.normal(size=(4, 4)) * 0.01
        cov = a @ a.T + np.diag([1e-4, 2e-4, 3e-4, 4e-4])
        r = rng.multivariate_normal(np.zeros(4), cov, size=20000)
        model = risk.ScenarioRiskModel(r)
        by_variance = _w(optimize(risk.SampleCovariance(cov), objective.MinimizeRisk(), LONG_ONLY))
        for goal in (objective.MinimizeMAD(), objective.MinimizeAlphaShortfall(0.2)):
            np.testing.assert_allclose(_w(optimize(model, goal, LONG_ONLY)), by_variance, atol=0.03)

    def test_huber_with_wide_threshold_is_min_variance(self):
        """When no scenario reaches the threshold, the Huber risk is the variance."""
        model = risk.ScenarioRiskModel(_scenarios())
        by_huber = optimize(model, objective.MinimizeHuber(10.0), LONG_ONLY)
        by_variance = optimize(model, objective.MinimizeRisk(), LONG_ONLY)
        assert by_huber.volatility == pytest.approx(by_variance.volatility, rel=1e-6)

    def test_measures_need_scenario_model(self):
        """The objectives refuse a covariance-only model; a limit refuses a different model."""
        plain = risk.SampleCovariance(np.eye(2))
        for goal in (
            objective.MinimizeMAD(),
            objective.MeanMAD([0.0, 0.0]),
            objective.MinimizeAlphaShortfall(),
            objective.MeanAlphaShortfall([0.0, 0.0]),
            objective.MinimizeHuber(0.01),
        ):
            with pytest.raises(TypeError, match="ScenarioRiskModel"):
                optimize(plain, goal, LONG_ONLY)
        other = risk.ScenarioRiskModel(_scenarios())
        model = risk.ScenarioRiskModel(_scenarios())
        for limit in (other.max_mad(0.1), other.max_alpha_shortfall(0.1), other.max_huber(0.1, 0.01)):
            with pytest.raises(ValueError, match="different risk model"):
                optimize(model, objective.MinimizeMAD(), [*LONG_ONLY, limit])
