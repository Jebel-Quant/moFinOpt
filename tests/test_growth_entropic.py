# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Tests for log growth (Kelly) and entropic risk on ``risk.ScenarioRiskModel`` (#178)."""

from __future__ import annotations

import math

import mosek.fusion as mf
import numpy as np
import pytest

from mofinopt import constraint, objective, optimize, risk

LONG_ONLY = [constraint.LongOnly(), constraint.FullyInvested()]


def _scenarios(t: int = 200, seed: int = 0) -> np.ndarray:
    """Fat-tailed (Student-t) returns for three assets with different means and scales."""
    rng = np.random.default_rng(seed)
    return np.array([0.01, 0.02, 0.0]) + 0.05 * rng.standard_t(5, size=(t, 3)) * np.array([1.0, 1.5, 0.7])


def _simplex(steps: int) -> np.ndarray:
    """Every long-only, fully invested portfolio of three assets on a grid of ``1 / steps``."""
    points = [(a, b, steps - a - b) for a in range(steps + 1) for b in range(steps + 1 - a)]
    return np.array(points, dtype=np.float64) / steps


def _weights(result: object) -> np.ndarray:
    """The result's weights as an array in asset order."""
    return np.array(list(result.weights.values()))  # type: ignore[attr-defined]


def _bet(win: float, loss: float, p: float) -> risk.ScenarioRiskModel:
    """One asset that returns ``win`` with probability ``p`` and ``loss`` otherwise."""
    return risk.ScenarioRiskModel([[win], [loss]], [p, 1.0 - p])


class TestGrowthEvaluator:
    """``model.growth`` in numpy."""

    def test_by_hand(self) -> None:
        """Two scenarios, two assets: ``sum_s p_s log(1 + r_s' w)``."""
        model = risk.ScenarioRiskModel([[0.1, -0.2], [-0.05, 0.3]], [0.25, 0.75])
        expected = 0.25 * math.log(1 + 0.05 - 0.1) + 0.75 * math.log(1 - 0.025 + 0.15)
        assert model.growth([0.5, 0.5]) == pytest.approx(expected, rel=1e-14)

    def test_nothing_invested_grows_nothing(self) -> None:
        """Zero weights keep the wealth at one in every scenario."""
        assert risk.ScenarioRiskModel(_scenarios()).growth(np.zeros(3)) == 0.0

    def test_ruin_is_minus_infinity(self) -> None:
        """A scenario that loses all the wealth gives ``-inf``."""
        model = _bet(1.0, -0.5, 0.5)
        assert model.growth([2.0]) == -math.inf
        assert model.growth([2.5]) == -math.inf

    def test_zero_probability_scenarios_are_ignored(self) -> None:
        """A ruinous scenario of probability zero cannot move the growth."""
        scenarios = _scenarios(50)
        crash = np.vstack([scenarios, -np.ones(3)])
        p = np.append(np.full(50, 1 / 50), 0.0)
        w = np.array([0.5, 0.3, 0.2])
        with_crash = risk.ScenarioRiskModel(crash, p).growth(w)
        assert with_crash == pytest.approx(risk.ScenarioRiskModel(scenarios).growth(w), rel=1e-12)


class TestEntropicEvaluator:
    """``model.entropic_risk`` in numpy."""

    def test_by_hand(self) -> None:
        """``(1 / d) log sum_s p_s exp(-d r_s' w)`` on two scenarios."""
        model = risk.ScenarioRiskModel([[0.1], [-0.2]], [0.4, 0.6])
        expected = math.log(0.4 * math.exp(-0.3) + 0.6 * math.exp(0.6)) / 3.0
        assert model.entropic_risk([1.0], 3.0) == pytest.approx(expected, rel=1e-14)

    def test_between_mean_and_worst_loss(self) -> None:
        """Increasing in ``d``, from the mean loss (``d -> 0``) to the worst loss (``d -> inf``)."""
        scenarios = _scenarios()
        model = risk.ScenarioRiskModel(scenarios)
        w = np.array([0.4, 0.4, 0.2])
        losses = -(scenarios @ w)
        values = [model.entropic_risk(w, d) for d in (1e-8, 0.1, 1.0, 10.0, 100.0, 1e8)]
        assert values == sorted(values)
        assert values[0] == pytest.approx(losses.mean(), abs=1e-9)
        assert values[-1] == pytest.approx(losses.max(), abs=1e-6)

    def test_large_risk_aversion_is_stable(self) -> None:
        """No overflow: ``exp(1e4 * loss)`` would overflow without the log-sum-exp shift."""
        model = risk.ScenarioRiskModel([[0.1], [-0.2]])
        assert model.entropic_risk([1.0], 1e4) == pytest.approx(0.2 - math.log(2) / 1e4, rel=1e-12)

    def test_normal_closed_form(self) -> None:
        """Normal returns: ``-m + d s^2 / 2``."""
        mu = np.array([0.01, 0.005])
        cov = np.array([[0.04, 0.01], [0.01, 0.02]])
        w = np.array([0.6, 0.4])
        scenarios = np.random.default_rng(2).multivariate_normal(mu, cov, size=200_000)
        expected = -mu @ w + 2.0 * (w @ cov @ w) / 2
        assert risk.ScenarioRiskModel(scenarios).entropic_risk(w, 2.0) == pytest.approx(expected, abs=2e-3)

    def test_zero_probability_scenarios_are_ignored(self) -> None:
        """A scenario of probability zero cannot move the entropic risk."""
        scenarios = _scenarios(50)
        crash = np.vstack([scenarios, -np.ones(3)])
        p = np.append(np.full(50, 1 / 50), 0.0)
        w = np.array([0.5, 0.3, 0.2])
        with_crash = risk.ScenarioRiskModel(crash, p).entropic_risk(w, 4.0)
        assert with_crash == pytest.approx(risk.ScenarioRiskModel(scenarios).entropic_risk(w, 4.0), rel=1e-12)

    @pytest.mark.parametrize("risk_aversion", [0.0, -1.0, math.inf, math.nan])
    def test_rejects_bad_risk_aversion(self, risk_aversion: float) -> None:
        """The risk aversion must be positive and finite."""
        model = risk.ScenarioRiskModel(_scenarios(10))
        with pytest.raises(ValueError, match="entropic_risk: risk_aversion"):
            model.entropic_risk([1.0, 0.0, 0.0], risk_aversion)
        with pytest.raises(ValueError, match="max_entropic_risk: risk_aversion"):
            model.max_entropic_risk(0.1, risk_aversion)


class TestCallSite:
    """Mistakes fail where the objective or limit is written."""

    @pytest.mark.parametrize("risk_aversion", [0.0, -1.0, math.inf, math.nan])
    def test_entropic_objective_rejects_bad_risk_aversion(self, risk_aversion: float) -> None:
        """``MinimizeEntropicRisk`` needs a positive, finite risk aversion."""
        with pytest.raises(ValueError, match="MinimizeEntropicRisk: risk_aversion"):
            objective.MinimizeEntropicRisk(risk_aversion)

    def test_limit_rejects_infinite_limit(self) -> None:
        """The cap must be finite."""
        with pytest.raises(ValueError, match="max_entropic_risk: limit must be finite"):
            risk.ScenarioRiskModel(_scenarios(10)).max_entropic_risk(math.inf, 1.0)

    def test_limit_repr(self) -> None:
        """The limit reads like the call that made it."""
        limit = risk.ScenarioRiskModel(_scenarios(10)).max_entropic_risk(0.02, 3.0)
        assert repr(limit) == "ScenarioRiskModel.max_entropic_risk(0.02, risk_aversion=3.0)"

    def test_penalty_directions(self) -> None:
        """Growth is maximised (penalties with ``-``), entropic risk minimised (``+``)."""
        assert isinstance(objective.MaximizeGrowth() - objective.L1Penalty(0.01), objective.Penalized)
        assert isinstance(objective.MinimizeEntropicRisk(2.0) + objective.L2Penalty(0.1), objective.Penalized)
        with pytest.raises(TypeError, match="add a penalty with \\+"):
            objective.MinimizeEntropicRisk(2.0) - objective.L1Penalty(0.01)
        with pytest.raises(TypeError, match="subtract a penalty with -"):
            objective.MaximizeGrowth() + objective.L1Penalty(0.01)


class TestMaximizeGrowth:
    """``objective.MaximizeGrowth`` against closed forms, grids and first-order conditions."""

    @pytest.mark.parametrize(("win", "loss", "p"), [(1.0, -1.0, 0.6), (0.5, -0.3, 0.55), (2.0, -1.0, 0.4)])
    def test_kelly_fraction(self, win: float, loss: float, p: float, mosek_license: None) -> None:
        """One bet, nothing else: the Kelly fraction ``-(p win + q loss) / (win loss)``."""
        result = optimize(_bet(win, loss, p), objective.MaximizeGrowth())
        expected = -(p * win + (1 - p) * loss) / (win * loss)
        assert _weights(result)[0] == pytest.approx(expected, abs=1e-4)

    def test_never_ruinous(self, mosek_license: None) -> None:
        """An unfavourable bet is shorted, but never so far that a scenario wipes the wealth out."""
        model = _bet(1.0, -0.5, 0.2)
        w = _weights(optimize(model, objective.MaximizeGrowth()))
        assert w[0] < 0
        assert 1 + w[0] > 0
        assert model.growth(w) > 0

    def test_matches_grid_search(self, mosek_license: None) -> None:
        """Long-only and fully invested: at least as good as the best of a fine grid, and close to it."""
        model = risk.ScenarioRiskModel(_scenarios())
        w = _weights(optimize(model, objective.MaximizeGrowth(), LONG_ONLY))
        best = max(model.growth(point) for point in _simplex(200))
        assert model.growth(w) >= best - 1e-9
        assert model.growth(w) - best < 1e-5

    def test_first_order_conditions(self, mosek_license: None) -> None:
        """Unconstrained, the gradient ``sum_s p_s r_s / (1 + r_s' w)`` vanishes."""
        scenarios = _scenarios(seed=3) / 2
        p = np.random.default_rng(4).dirichlet(np.ones(len(scenarios)))
        w = _weights(optimize(risk.ScenarioRiskModel(scenarios, p), objective.MaximizeGrowth()))
        gradient = (p / (1 + scenarios @ w)) @ scenarios
        np.testing.assert_allclose(gradient, 0.0, atol=1e-6)

    def test_cash_earns_its_rate(self, mosek_license: None) -> None:
        """With cash at rate ``c``, fully invested: wealth ``1 + c + (r - c) w``, a closed form for one bet."""
        win, loss, p, c = 0.3, -0.2, 0.55, 0.02
        constraints = [constraint.Cash(rate=c), constraint.FullyInvested()]
        result = optimize(_bet(win, loss, p), objective.MaximizeGrowth(), constraints)
        a, b = win - c, loss - c
        expected = -(1 + c) * (p * a + (1 - p) * b) / (a * b)
        assert _weights(result)[0] == pytest.approx(expected, abs=1e-4)
        assert result.cash == pytest.approx(1 - expected, abs=1e-4)

    def test_zero_probability_ruin_does_not_bind(self, mosek_license: None) -> None:
        """A scenario of probability zero places no ruin constraint on the weights."""
        model = risk.ScenarioRiskModel([[1.0], [-1.0], [-10.0]], [0.6, 0.4, 0.0])
        assert _weights(optimize(model, objective.MaximizeGrowth()))[0] == pytest.approx(0.2, abs=1e-4)

    def test_penalty_shrinks_the_bet(self, mosek_license: None) -> None:
        """``MaximizeGrowth() - L2Penalty(k)`` solves ``max growth - k w^2``: its first-order condition holds."""
        win, loss, p, k = 1.0, -1.0, 0.6, 0.5
        w = _weights(optimize(_bet(win, loss, p), objective.MaximizeGrowth() - objective.L2Penalty(k)))[0]
        assert 0 < w < 0.2
        derivative = p * win / (1 + win * w) + (1 - p) * loss / (1 + loss * w) - 2 * k * w
        assert derivative == pytest.approx(0.0, abs=1e-4)

    def test_needs_a_scenario_model(self, mosek_license: None) -> None:
        """Any other risk model is refused by name."""
        with pytest.raises(TypeError, match=r"MaximizeGrowth needs a risk\.ScenarioRiskModel, got SampleCovariance"):
            optimize(risk.SampleCovariance(np.eye(2)), objective.MaximizeGrowth(), LONG_ONLY)


def _reference_min_entropic(scenarios: np.ndarray, p: np.ndarray, d: float) -> np.ndarray:
    """Long-only, fully invested minimum entropic risk, written directly in Fusion (log-sum-exp cones)."""
    t, n = scenarios.shape
    with mf.Model() as model:
        x = model.variable(n, mf.Domain.greaterThan(0.0))
        model.constraint(mf.Expr.sum(x), mf.Domain.equalsTo(1.0))
        z = model.variable(1)
        u = model.variable(t)
        exponent = mf.Expr.mul(-d, mf.Expr.mul(mf.Matrix.dense(scenarios), x))
        model.constraint(
            mf.Expr.hstack(u, mf.Expr.constTerm(t, 1.0), mf.Expr.sub(exponent, mf.Expr.repeat(z, t, 0))),
            mf.Domain.inPExpCone(),
        )
        model.constraint(mf.Expr.dot(p, u), mf.Domain.lessThan(1.0))
        model.objective(mf.ObjectiveSense.Minimize, z)
        model.solve()
        return np.asarray(x.level())


class TestMinimizeEntropicRisk:
    """``objective.MinimizeEntropicRisk`` against an independent model, grids and first-order conditions."""

    @pytest.mark.parametrize("risk_aversion", [0.5, 5.0, 50.0])
    def test_matches_grid_search(self, risk_aversion: float, mosek_license: None) -> None:
        """Long-only and fully invested: no worse than the best of a fine grid, and close to it."""
        model = risk.ScenarioRiskModel(_scenarios())
        w = _weights(optimize(model, objective.MinimizeEntropicRisk(risk_aversion), LONG_ONLY))
        best = min(model.entropic_risk(point, risk_aversion) for point in _simplex(200))
        assert model.entropic_risk(w, risk_aversion) <= best + 1e-9
        assert best - model.entropic_risk(w, risk_aversion) < 1e-5

    def test_matches_reference_model(self, mosek_license: None) -> None:
        """The same weights as a hand-written Fusion model with unequal probabilities."""
        scenarios = _scenarios(seed=5)
        p = np.random.default_rng(6).dirichlet(np.ones(len(scenarios)))
        result = optimize(risk.ScenarioRiskModel(scenarios, p), objective.MinimizeEntropicRisk(8.0), LONG_ONLY)
        reference = _reference_min_entropic(scenarios, p, 8.0)
        np.testing.assert_allclose(_weights(result), reference, atol=1e-4)
        model = risk.ScenarioRiskModel(scenarios, p)
        assert model.entropic_risk(result.weights, 8.0) == pytest.approx(model.entropic_risk(reference, 8.0), abs=1e-8)

    def test_first_order_conditions(self, mosek_license: None) -> None:
        """Fully invested, shorts allowed: every asset has the same mean under the tilted probabilities.

        The gradient of the entropic risk is ``-E_q[r]``, with ``q_s`` proportional to
        ``p_s exp(-d r_s' w)``; a budget alone makes its entries equal at the optimum.
        """
        scenarios = _scenarios(seed=7)
        d = 3.0
        w = _weights(
            optimize(risk.ScenarioRiskModel(scenarios), objective.MinimizeEntropicRisk(d), [constraint.FullyInvested()])
        )
        exponent = -d * (scenarios @ w)
        q = np.exp(exponent - exponent.max())
        tilted = (q / q.sum()) @ scenarios
        np.testing.assert_allclose(tilted, tilted.mean(), atol=1e-6)

    def test_cash_earns_its_rate(self, mosek_license: None) -> None:
        """Cash adds ``rate * cash`` to every scenario: all in cash, the entropic risk is ``-rate``."""
        model = risk.ScenarioRiskModel(_scenarios() - 0.05)
        constraints = [constraint.Cash(rate=0.01), *LONG_ONLY]
        result = optimize(model, objective.MinimizeEntropicRisk(2.0), constraints)
        assert result.cash == pytest.approx(1.0, abs=1e-6)

    def test_limit_binds(self, mosek_license: None) -> None:
        """``max_entropic_risk`` caps the measure; maximising return makes the cap bind."""
        model = risk.ScenarioRiskModel(_scenarios())
        mu = model.expected_returns()
        limit = model.max_entropic_risk(-0.004, 5.0)
        result = optimize(model, objective.MaximizeReturn(mu), [*LONG_ONLY, limit])
        assert model.entropic_risk(result.weights, 5.0) == pytest.approx(-0.004, abs=1e-6)
        assert result.shadow_prices is not None
        assert result.shadow_prices[repr(limit)] > 0

    def test_penalty_charges_the_trades(self, mosek_license: None) -> None:
        """An L1 penalty on trades keeps the start weights when it costs more than it saves."""
        model = risk.ScenarioRiskModel(_scenarios())
        start = {0: 0.2, 1: 0.3, 2: 0.5}
        goal = objective.MinimizeEntropicRisk(5.0) + objective.L1Penalty(1.0, target=start)
        result = optimize(model, goal, LONG_ONLY, initial_weights=start)
        np.testing.assert_allclose(_weights(result), [0.2, 0.3, 0.5], atol=1e-6)

    def test_needs_a_scenario_model(self, mosek_license: None) -> None:
        """Any other risk model is refused by name."""
        with pytest.raises(TypeError, match=r"MinimizeEntropicRisk needs a risk\.ScenarioRiskModel"):
            optimize(risk.SampleCovariance(np.eye(2)), objective.MinimizeEntropicRisk(), LONG_ONLY)


def _worst_growth(w: np.ndarray, scenarios: np.ndarray, p: np.ndarray, radius: float, norm: str) -> float:
    """The worst expected ``log sum_i w_i exp(r_i)`` over the Wasserstein ball, solved in the primal.

    An independent model of the inner problem: the log-return atoms ``r_s`` move, at a
    mean cost ``sum_s p_s ||r_s - log(1 + R_s)|| <= radius``. For a loss concave in the
    returns that is the whole ball (Mohajerin Esfahani and Kuhn 2018, Theorem 4.2), so
    it must equal the dual that ``MaximizeGrowth(radius=)`` optimises.
    """
    w = np.clip(w, 0.0, None)
    centre = np.log1p(scenarios)
    t, n = centre.shape
    with mf.Model() as model:
        r = model.variable([t, n])
        log_wealth = model.variable(t)
        u = model.variable([t, n])
        cost = model.variable(t, mf.Domain.greaterThan(0.0))
        for s in range(t):
            for i in range(n):
                shifted = mf.Expr.sub(r.index(s, i), log_wealth.index(s))
                model.constraint(mf.Expr.vstack(u.index(s, i), mf.Expr.constTerm(1.0), shifted), mf.Domain.inPExpCone())
            model.constraint(mf.Expr.dot(w, mf.Expr.flatten(u.slice([s, 0], [s + 1, n]))), mf.Domain.lessThan(1.0))
            move = mf.Expr.sub(mf.Expr.flatten(r.slice([s, 0], [s + 1, n])), centre[s])
            if norm == "l2":
                model.constraint(mf.Expr.vstack(cost.index(s), move), mf.Domain.inQCone())
            else:
                size = mf.Expr.repeat(cost.index(s), n, 0)
                if norm == "l1":
                    a = model.variable(n)
                    model.constraint(mf.Expr.sub(a, move), mf.Domain.greaterThan(0.0))
                    model.constraint(mf.Expr.add(a, move), mf.Domain.greaterThan(0.0))
                    model.constraint(mf.Expr.sub(cost.index(s), mf.Expr.sum(a)), mf.Domain.greaterThan(0.0))
                else:
                    model.constraint(mf.Expr.sub(size, move), mf.Domain.greaterThan(0.0))
                    model.constraint(mf.Expr.add(size, move), mf.Domain.greaterThan(0.0))
        model.constraint(mf.Expr.dot(p, cost), mf.Domain.lessThan(radius))
        model.objective(mf.ObjectiveSense.Minimize, mf.Expr.dot(p, log_wealth))
        model.solve()
        return float(model.primalObjValue())


class TestRobustGrowthCallSite:
    """Validation of the Wasserstein-Kelly arguments; no license needed."""

    @pytest.mark.parametrize("radius", [-0.1, math.inf, math.nan])
    def test_radius(self, radius: float) -> None:
        """The radius must be finite and non-negative."""
        with pytest.raises(ValueError, match="radius"):
            objective.MaximizeGrowth(radius=radius)

    def test_norm(self) -> None:
        """Only the three Wasserstein norms."""
        with pytest.raises(ValueError, match="norm"):
            objective.MaximizeGrowth(radius=0.1, norm="l3")


@pytest.mark.usefixtures("mosek_license")
class TestRobustGrowth:
    """``MaximizeGrowth(radius=, norm=)``: the Wasserstein-Kelly portfolio (Li 2023)."""

    @staticmethod
    def _model() -> tuple[risk.ScenarioRiskModel, np.ndarray, np.ndarray]:
        """Forty scenarios of a risky, a middling and a safe asset, equally likely."""
        rng = np.random.default_rng(1)
        scenarios = rng.normal([0.06, 0.03, 0.01], [0.25, 0.10, 0.02], size=(40, 3))
        p = np.full(40, 1 / 40)
        return risk.ScenarioRiskModel(scenarios, probabilities=p), scenarios, p

    @pytest.mark.parametrize("norm", ["l1", "l2", "linf"])
    @pytest.mark.parametrize("radius", [0.02, 0.1])
    def test_dual_equals_the_worst_case(self, norm: str, radius: float) -> None:
        """The optimised dual value equals the primal worst case at the optimal weights."""
        from mofinopt import to_fusion

        model, scenarios, p = self._model()
        goal = objective.MaximizeGrowth(radius=radius, norm=norm)
        namespace: dict[str, object] = {}
        exec(to_fusion(model, goal, [constraint.FullyInvested()]), namespace)  # noqa: S102
        weights = np.asarray(namespace["weights"])
        assert namespace["value"] == pytest.approx(_worst_growth(weights, scenarios, p, radius, norm), abs=1e-6)
        assert (weights >= -1e-8).all()
        np.testing.assert_allclose(weights, _weights(optimize(model, goal, [constraint.FullyInvested()])), atol=1e-7)

    @pytest.mark.parametrize("norm", ["l1", "l2"])
    def test_optimal_on_a_grid(self, norm: str) -> None:
        """With two assets, no fully invested mix has a better worst case."""
        _, scenarios, p = self._model()
        scenarios = scenarios[:, :2]
        model = risk.ScenarioRiskModel(scenarios, probabilities=p)
        w = _weights(optimize(model, objective.MaximizeGrowth(radius=0.05, norm=norm), [constraint.FullyInvested()]))
        grid = np.linspace(0.0, 1.0, 101)
        best = max(_worst_growth(np.array([g, 1 - g]), scenarios, p, 0.05, norm) for g in grid)
        assert _worst_growth(w, scenarios, p, 0.05, norm) >= best - 1e-7

    def test_linf_shifts_the_growth(self) -> None:
        """In ``linf`` the worst case lowers every log return by the radius: same portfolio, growth less radius."""
        model, scenarios, p = self._model()
        nominal = _weights(optimize(model, objective.MaximizeGrowth(), LONG_ONLY))
        robust = _weights(optimize(model, objective.MaximizeGrowth(radius=0.03, norm="linf"), LONG_ONLY))
        np.testing.assert_allclose(robust, nominal, atol=1e-4)
        assert _worst_growth(robust, scenarios, p, 0.03, "linf") == pytest.approx(model.growth(robust) - 0.03, abs=1e-6)

    def test_the_ball_diversifies(self) -> None:
        """A larger ``l1`` ball moves weight from the risky asset to the others."""
        model, _, _ = self._model()
        fully = [constraint.FullyInvested()]
        small = _weights(optimize(model, objective.MaximizeGrowth(radius=0.02), fully))
        large = _weights(optimize(model, objective.MaximizeGrowth(radius=0.1), fully))
        assert large[0] < small[0]
        assert large.min() > small.min()

    def test_needs_a_budget_of_one_and_no_cash(self) -> None:
        """Without FullyInvested, or with Cash, the radius is refused."""
        model, _, _ = self._model()
        goal = objective.MaximizeGrowth(radius=0.05)
        with pytest.raises(ValueError, match="FullyInvested"):
            optimize(model, goal, [constraint.LongOnly()])
        with pytest.raises(ValueError, match="FullyInvested"):
            optimize(model, goal, [constraint.Budget(0.5)])
        with pytest.raises(ValueError, match="Cash"):
            optimize(model, goal, [constraint.Cash(), constraint.FullyInvested()])

    def test_needs_returns_above_minus_one(self) -> None:
        """Log returns need every scenario return above -100%."""
        model = risk.ScenarioRiskModel([[0.1, 0.02], [-1.0, 0.01]])
        with pytest.raises(ValueError, match="-100%"):
            optimize(model, objective.MaximizeGrowth(radius=0.05), [constraint.FullyInvested()])

    def test_penalty(self) -> None:
        """A penalty still subtracts: an L2 penalty spreads the weights further."""
        model, _, _ = self._model()
        fully = [constraint.FullyInvested()]
        plain = _weights(optimize(model, objective.MaximizeGrowth(radius=0.02), fully))
        penalised = _weights(optimize(model, objective.MaximizeGrowth(radius=0.02) - objective.L2Penalty(0.5), fully))
        assert float(penalised @ penalised) < float(plain @ plain)
