# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Tests for ``risk.GaussianMixture`` with expected utility and EVaR (cookbook 8.3)."""

from __future__ import annotations

import math

import mosek.fusion as mf
import numpy as np
import pytest

from mofinopt import constraint, frontier, objective, optimize, risk

LONG_ONLY = [constraint.LongOnly(), constraint.FullyInvested()]


def _two_regimes() -> risk.GaussianMixture:
    """A calm regime (85%) and a crash regime (15%) over four assets, seeded."""
    rng = np.random.default_rng(0)
    means = np.array([[0.08, 0.06, 0.05, 0.03], [-0.15, -0.05, -0.02, 0.01]])
    covariances = []
    for _ in range(2):
        a = rng.normal(size=(4, 4)) * 0.1
        covariances.append(a @ a.T + 0.01 * np.eye(4))
    return risk.GaussianMixture([0.85, 0.15], means, covariances, assets=list("abcd"))


def _weights(result) -> np.ndarray:
    """The result's weights as an array in asset order."""
    return np.array(list(result.weights.values()))


def _single(mu: list[float], sigma: list[list[float]]) -> risk.GaussianMixture:
    """A one-component mixture, i.e. a single Gaussian."""
    return risk.GaussianMixture([1.0], [mu], [sigma])


def _discrete_evar(losses: np.ndarray, p: np.ndarray, confidence: float) -> float:
    """EVaR of a discrete loss by a dense grid over ``s`` in its definition (eq. 8.30)."""
    s = np.exp(np.linspace(-12, 8, 400001))
    exponents = np.log(p)[None, :] + s[:, None] * losses[None, :]
    top = exponents.max(axis=1)
    cgf = top + np.log(np.exp(exponents - top[:, None]).sum(axis=1))
    return float(((cgf - math.log(1 - confidence)) / s).min())


def _reference_utility(model: risk.GaussianMixture, d: float) -> np.ndarray:
    """Long-only, fully invested max expected utility, written directly in Fusion (eq. 8.28).

    Uses Cholesky factors and an explicit log-sum-exp ``sum_k exp(y_k + log p_k - z) <= 1``.
    """
    p, mu, sigma = model.probabilities, model.means, model.covariances
    k, n = mu.shape
    with mf.Model() as m:
        w = m.variable(n, mf.Domain.greaterThan(0.0))
        m.constraint(mf.Expr.sum(w), mf.Domain.equalsTo(1.0))
        z = m.variable(1)
        v = m.variable(k)
        m.constraint(mf.Expr.sum(v), mf.Domain.lessThan(1.0))
        for i in range(k):
            chol = np.linalg.cholesky(sigma[i])
            s = m.variable(1)
            m.constraint(
                mf.Expr.vstack([s, mf.Expr.constTerm(1.0), mf.Expr.mul(chol.T, w)]), mf.Domain.inRotatedQCone()
            )
            y = mf.Expr.add(mf.Expr.mul(-d, mf.Expr.dot(mu[i], w)), mf.Expr.mul(d * d, s))
            arg = mf.Expr.sub(mf.Expr.add(y, mf.Expr.constTerm(math.log(p[i]))), z)
            m.constraint(mf.Expr.vstack([v.index(i), mf.Expr.constTerm(1.0), arg]), mf.Domain.inPExpCone())
        m.objective(mf.ObjectiveSense.Minimize, z)
        m.solve()
        return np.asarray(w.level())


def _reference_evar(model: risk.GaussianMixture, confidence: float) -> np.ndarray:
    """Long-only, fully invested min EVaR, written directly in Fusion from eq. 8.33.

    The perspective ``t log sum_k p_k exp(-mu_k' w / t + w' S_k w / (2 t^2))`` is modelled
    with ``r_k >= ||L_k' w||^2 / (2 t)`` and ``sum_k exp(log p_k + (r_k - mu_k' w - z) / t) <= 1``.
    """
    p, mu, sigma = model.probabilities, model.means, model.covariances
    k, n = mu.shape
    with mf.Model() as m:
        w = m.variable(n, mf.Domain.greaterThan(0.0))
        m.constraint(mf.Expr.sum(w), mf.Domain.equalsTo(1.0))
        z = m.variable(1)
        t = m.variable(1, mf.Domain.greaterThan(0.0))
        v = m.variable(k)
        m.constraint(mf.Expr.sub(mf.Expr.sum(v), t), mf.Domain.lessThan(0.0))
        for i in range(k):
            chol = np.linalg.cholesky(sigma[i])
            r = m.variable(1)
            m.constraint(mf.Expr.vstack([r, t, mf.Expr.mul(chol.T, w)]), mf.Domain.inRotatedQCone())
            arg = mf.Expr.add(mf.Expr.sub(mf.Expr.sub(r, mf.Expr.dot(mu[i], w)), z), mf.Expr.mul(math.log(p[i]), t))
            m.constraint(mf.Expr.vstack([v.index(i), t, arg]), mf.Domain.inPExpCone())
        m.objective(mf.ObjectiveSense.Minimize, mf.Expr.sub(z, mf.Expr.mul(math.log(1 - confidence), t)))
        m.solve()
        return np.asarray(w.level())


class TestModel:
    """The mixture's moments and its evaluators, without the solver."""

    def test_covariance_matches_monte_carlo(self) -> None:
        """Law of total variance, checked against 400,000 seeded draws."""
        model = _two_regimes()
        rng = np.random.default_rng(1)
        regime = rng.choice(2, size=400_000, p=model.probabilities)
        draws = np.empty((regime.size, 4))
        for k in range(2):
            rows = regime == k
            draws[rows] = rng.multivariate_normal(model.means[k], model.covariances[k], rows.sum())
        assert np.allclose(model.covariance(), np.cov(draws.T), atol=2e-3)
        assert np.allclose(list(model.expected_returns().values()), draws.mean(axis=0), atol=2e-3)

    def test_single_component_is_its_gaussian(self) -> None:
        """K = 1: the covariance and mean are the component's."""
        sigma = [[0.04, 0.01], [0.01, 0.09]]
        model = _single([0.05, 0.03], sigma)
        assert np.allclose(model.covariance(), sigma)
        assert model.expected_returns() == {0: 0.05, 1: 0.03}

    def test_accessors_return_copies(self) -> None:
        """Mutating what the accessors return leaves the model alone."""
        model = _two_regimes()
        for name in ("probabilities", "means", "covariances"):
            getattr(model, name)[...] = 0.0
        model.covariance()[...] = 0.0
        assert model.probabilities.sum() == pytest.approx(1.0)
        assert model.means.any()
        assert model.covariances.any()
        assert model.covariance().any()

    def test_certainty_equivalent_of_a_single_gaussian(self) -> None:
        """K = 1: ``mu' w - d w' S w / 2``."""
        sigma = np.array([[0.04, 0.01], [0.01, 0.09]])
        model = _single([0.05, 0.03], sigma.tolist())
        w = np.array([0.6, 0.4])
        expected = 0.05 * 0.6 + 0.03 * 0.4 - 1.5 * w @ sigma @ w
        assert model.certainty_equivalent(w, risk_aversion=3.0) == pytest.approx(expected, abs=1e-14)

    def test_evar_of_a_single_gaussian(self) -> None:
        """K = 1: ``-mu' w + sqrt(2 log(1 / (1 - confidence))) sigma``."""
        sigma = np.array([[0.04, 0.01], [0.01, 0.09]])
        model = _single([0.05, 0.03], sigma.tolist())
        w = np.array([0.6, 0.4])
        expected = -(0.05 * 0.6 + 0.03 * 0.4) + math.sqrt(2 * math.log(20)) * math.sqrt(w @ sigma @ w)
        assert model.evar(w, confidence=0.95) == pytest.approx(expected, rel=1e-10)

    def test_evar_of_scenarios(self) -> None:
        """Zero covariances make a scenario distribution; EVaR matches a grid search."""
        rng = np.random.default_rng(2)
        means = rng.normal(0.01, 0.05, size=(6, 3))
        p = rng.dirichlet(np.ones(6))
        model = risk.GaussianMixture(p, means, np.zeros((6, 3, 3)))
        w = np.array([0.5, 0.3, 0.2])
        assert model.evar(w, 0.9) == pytest.approx(_discrete_evar(-(means @ w), p, 0.9), rel=1e-6)

    def test_evar_of_nothing_is_zero(self) -> None:
        """A zero portfolio has no loss, so no EVaR."""
        assert _two_regimes().evar([0, 0, 0, 0]) == pytest.approx(0.0, abs=1e-12)

    def test_evar_bounds_the_mean_loss(self) -> None:
        """EVaR is at least the expected loss and grows with the confidence."""
        model = _two_regimes()
        w = np.full(4, 0.25)
        mean_loss = -float(np.dot(list(model.expected_returns().values()), w))
        levels = [model.evar(w, c) for c in (0.5, 0.9, 0.99)]
        assert mean_loss < levels[0] < levels[1] < levels[2]


class TestCallSite:
    """Arguments are checked when the model, limit or objective is made."""

    @pytest.mark.parametrize(
        ("probabilities", "match"),
        [
            ([], "non-empty vector"),
            ([[0.5, 0.5]], "non-empty vector"),
            ([0.5, 0.6], "positive and add up to one"),
            ([1.0, 0.0], "positive and add up to one"),
            ([np.nan, 1.0], "positive and add up to one"),
        ],
    )
    def test_probabilities(self, probabilities: list, match: str) -> None:
        """Probabilities are a positive vector adding up to one."""
        with pytest.raises(ValueError, match=match):
            risk.GaussianMixture(probabilities, [[0.0]] * max(len(probabilities), 1), [[[1.0]]] * 2)

    @pytest.mark.parametrize("means", [[0.0, 0.0], [[0.0, 0.0]], np.zeros((2, 0))])
    def test_means_shape(self, means: object) -> None:
        """Means are K x n."""
        with pytest.raises(ValueError, match="means must be a K x n matrix"):
            risk.GaussianMixture([0.5, 0.5], means, np.zeros((2, 2, 2)))

    def test_covariances_shape(self) -> None:
        """Covariances are K x n x n."""
        with pytest.raises(ValueError, match=r"covariances must have shape \(2, 2, 2\)"):
            risk.GaussianMixture([0.5, 0.5], np.zeros((2, 2)), np.zeros((2, 3, 3)))

    def test_finite(self) -> None:
        """Means and covariances are finite."""
        with pytest.raises(ValueError, match="must be finite"):
            risk.GaussianMixture([1.0], [[np.inf]], [[[1.0]]])

    def test_component_covariance_is_psd(self) -> None:
        """Each component covariance is symmetric PSD, and the message names it."""
        with pytest.raises(ValueError, match="covariance 1 must be positive semi-definite"):
            risk.GaussianMixture([0.5, 0.5], np.zeros((2, 1)), [[[1.0]], [[-1.0]]])

    def test_evaluator_arguments(self) -> None:
        """The evaluators check risk aversion and confidence."""
        model = _two_regimes()
        with pytest.raises(ValueError, match="certainty_equivalent: risk_aversion must be positive"):
            model.certainty_equivalent(np.full(4, 0.25), risk_aversion=0.0)
        with pytest.raises(ValueError, match="evar: confidence must be between 0 and 1"):
            model.evar(np.full(4, 0.25), confidence=1.0)

    def test_max_evar_arguments(self) -> None:
        """The limit is finite and the confidence in (0, 1); the repr reads like the call."""
        model = _two_regimes()
        with pytest.raises(ValueError, match="max_evar: limit must be finite"):
            model.max_evar(math.inf)
        with pytest.raises(ValueError, match="max_evar: confidence"):
            model.max_evar(0.1, confidence=0.0)
        assert repr(model.max_evar(-0.01, 0.9)) == "GaussianMixture.max_evar(-0.01, confidence=0.9)"

    @pytest.mark.parametrize("risk_aversion", [0.0, -1.0, math.inf, math.nan])
    def test_utility_risk_aversion(self, risk_aversion: float) -> None:
        """The utility objective needs a positive, finite risk aversion."""
        with pytest.raises(ValueError, match="MaximizeExpectedUtility: risk_aversion"):
            objective.MaximizeExpectedUtility(risk_aversion)

    def test_evar_objective_confidence(self) -> None:
        """MinimizeEVaR needs a confidence level in (0, 1)."""
        with pytest.raises(ValueError, match="MinimizeEVaR: confidence"):
            objective.MinimizeEVaR(1.5)


@pytest.mark.usefixtures("mosek_license")
class TestOptimize:
    """Optima against separately written Fusion models and closed forms."""

    def test_utility_matches_a_reference_model(self) -> None:
        """MaximizeExpectedUtility agrees with a direct Fusion model of eq. 8.28."""
        model = _two_regimes()
        for d in (1.0, 5.0, 20.0):
            w = _weights(optimize(model, objective.MaximizeExpectedUtility(d), LONG_ONLY))
            reference = _reference_utility(model, d)
            # Near a flat optimum a 1e-8 gap pins the objective, not the weights (to ~1e-4).
            assert model.certainty_equivalent(w, d) == pytest.approx(model.certainty_equivalent(reference, d), abs=1e-8)
            assert np.allclose(w, reference, atol=1e-3)

    def test_utility_of_a_single_gaussian_is_mean_variance(self) -> None:
        """K = 1: the same portfolio as MeanVariance with the same risk aversion."""
        sigma = [[0.04, 0.006, 0.01], [0.006, 0.09, 0.012], [0.01, 0.012, 0.0625]]
        mu = [0.08, 0.04, 0.07]
        mixture = _single(mu, sigma)
        utility = optimize(mixture, objective.MaximizeExpectedUtility(4.0), LONG_ONLY)
        mean_variance = optimize(risk.SampleCovariance(sigma), objective.MeanVariance(mu, 4.0), LONG_ONLY)
        w, reference = _weights(utility), _weights(mean_variance)
        assert mixture.certainty_equivalent(w, 4.0) == pytest.approx(
            mixture.certainty_equivalent(reference, 4.0), abs=1e-8
        )
        assert np.allclose(w, reference, atol=1e-3)

    def test_utility_optimum_beats_other_portfolios(self) -> None:
        """No random long-only portfolio has a higher certainty equivalent."""
        model = _two_regimes()
        best = model.certainty_equivalent(
            _weights(optimize(model, objective.MaximizeExpectedUtility(3.0), LONG_ONLY)), 3.0
        )
        others = np.random.default_rng(3).dirichlet(np.ones(4), size=2000)
        assert max(model.certainty_equivalent(w, 3.0) for w in others) <= best + 1e-9

    def test_evar_matches_a_reference_model_and_the_evaluator(self) -> None:
        """MinimizeEVaR agrees with a direct Fusion model; the optimum's EVaR beats random portfolios."""
        model = _two_regimes()
        for confidence in (0.9, 0.95, 0.99):
            w = _weights(optimize(model, objective.MinimizeEVaR(confidence), LONG_ONLY))
            reference = _reference_evar(model, confidence)
            assert model.evar(w, confidence) == pytest.approx(model.evar(reference, confidence), abs=1e-8)
            assert np.allclose(w, reference, atol=1e-3)
            others = np.random.default_rng(4).dirichlet(np.ones(4), size=2000)
            assert min(model.evar(o, confidence) for o in others) >= model.evar(w, confidence) - 1e-9

    def test_evar_of_a_single_gaussian(self) -> None:
        """K = 1: the minimum matches the closed form at the optimal weights."""
        sigma = np.array([[0.04, 0.006], [0.006, 0.09]])
        model = _single([0.06, 0.08], sigma.tolist())
        result = optimize(model, objective.MinimizeEVaR(0.95), LONG_ONLY)
        w = _weights(result)
        closed = -(0.06 * w[0] + 0.08 * w[1]) + math.sqrt(2 * math.log(20)) * math.sqrt(w @ sigma @ w)
        assert model.evar(w, 0.95) == pytest.approx(closed, rel=1e-9)
        grid = np.linspace(0, 1, 100001)
        values = -(0.06 * grid + 0.08 * (1 - grid)) + math.sqrt(2 * math.log(20)) * np.sqrt(
            sigma[0, 0] * grid**2 + 2 * sigma[0, 1] * grid * (1 - grid) + sigma[1, 1] * (1 - grid) ** 2
        )
        assert closed == pytest.approx(values.min(), abs=1e-8)

    def test_max_evar_binds(self) -> None:
        """MaximizeReturn under max_evar spends the whole EVaR budget."""
        model = _two_regimes()
        mu = model.expected_returns()
        loose = optimize(model, objective.MaximizeReturn(mu), LONG_ONLY)
        limit = 0.5 * model.evar(_weights(loose), 0.95)
        capped = optimize(model, objective.MaximizeReturn(mu), [*LONG_ONLY, model.max_evar(limit, 0.95)])
        assert model.evar(_weights(capped), 0.95) == pytest.approx(limit, abs=1e-6)
        assert capped.expected_return < loose.expected_return

    def test_objective_and_limit_share_one_bound(self) -> None:
        """Minimising EVaR under an EVaR limit at the same level is feasible and unchanged."""
        model = _two_regimes()
        free = optimize(model, objective.MinimizeEVaR(0.95), LONG_ONLY)
        capped = optimize(model, objective.MinimizeEVaR(0.95), [*LONG_ONLY, model.max_evar(1.0, 0.95)])
        assert model.evar(capped.weights, 0.95) == pytest.approx(model.evar(free.weights, 0.95), abs=1e-8)

    def test_cash_is_a_sure_return(self) -> None:
        """A risk-free position adds its rate to every regime's mean: a very cautious investor holds only cash."""
        model = _two_regimes()
        result = optimize(
            model,
            objective.MaximizeExpectedUtility(1000.0),
            [constraint.LongOnly(), constraint.Cash(rate=0.02), constraint.FullyInvested()],
        )
        assert result.cash is not None
        assert result.cash > 0.99

    def test_penalties_combine(self) -> None:
        """Penalties subtract from the utility and add to the EVaR, in units of return."""
        model = _two_regimes()
        plain = optimize(model, objective.MaximizeExpectedUtility(2.0), LONG_ONLY)
        spread = optimize(model, objective.MaximizeExpectedUtility(2.0) - objective.L2Penalty(1.0), LONG_ONLY)
        assert np.sum(_weights(spread) ** 2) < np.sum(_weights(plain) ** 2)
        optimize(model, objective.MinimizeEVaR() + objective.L2Penalty(0.1), LONG_ONLY)

    def test_covariance_based_tools_still_work(self) -> None:
        """MinimizeRisk, max_volatility and frontier use the mixture covariance."""
        model = _two_regimes()
        minimum = optimize(model, objective.MinimizeRisk(), LONG_ONLY)
        reference = optimize(risk.SampleCovariance(model.covariance()), objective.MinimizeRisk(), LONG_ONLY)
        assert minimum.volatility == pytest.approx(reference.volatility, rel=1e-6)
        limits = [1.05 * minimum.volatility, 1.1 * minimum.volatility]
        points = frontier(model, objective.MaximizeReturn(model.expected_returns()), LONG_ONLY, max_volatilities=limits)
        assert [p.volatility for p in points] == pytest.approx(limits, abs=1e-6)

    @pytest.mark.parametrize(
        ("goal", "needs"),
        [
            (objective.MaximizeExpectedUtility(), r"needs a risk\.GaussianMixture"),
            (objective.MinimizeEVaR(), r"needs a risk\.ScenarioRiskModel or a risk\.GaussianMixture"),
        ],
    )
    def test_other_risk_models_are_refused(self, goal: objective.Objective, needs: str) -> None:
        """The mixture objectives refuse a covariance-only model."""
        with pytest.raises(TypeError, match=needs + ", got SampleCovariance"):
            optimize(risk.SampleCovariance(np.eye(2)), goal, LONG_ONLY)

    def test_limit_from_another_model_is_refused(self) -> None:
        """max_evar is bound to the model that made it."""
        with pytest.raises(ValueError, match="max_evar"):
            optimize(_two_regimes(), objective.MinimizeRisk(), [*LONG_ONLY, _two_regimes().max_evar(0.1)])
