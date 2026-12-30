# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Tests for the robust factor model (MOSEK Portfolio Cookbook, section 10.3)."""

from __future__ import annotations

from typing import Any

import mosek.fusion as mf
import numpy as np
import pytest
from api_data import factor_data, values

from mofinopt import constraint, frontier, multiperiod, objective, optimize, risk, risk_budgeting

N, K = 8, 2
LONG_ONLY = [constraint.LongOnly(), constraint.FullyInvested()]


def data(seed: int = 0) -> dict[str, Any]:
    """Labelled factor-model inputs and expected returns."""
    return factor_data(seed, N, K)


def robust(d: dict[str, Any], radius: float | object = 0.3, **kwargs: Any) -> risk.RobustFactorRiskModel:
    """A robust factor model on :func:`data`'s inputs."""
    return risk.RobustFactorRiskModel(
        d["exposures"],
        d["factor_covariance"],
        d["specific_variance"],
        exposure_radius=radius,
        assets=d["assets"],
        factors=d["factors"],
        **kwargs,
    )


def nominal(d: dict[str, Any]) -> risk.FactorRiskModel:
    """The ordinary factor model on the same inputs."""
    return risk.FactorRiskModel(
        d["exposures"], d["factor_covariance"], d["specific_variance"], assets=d["assets"], factors=d["factors"]
    )


def sqrtm(matrix: np.ndarray, power: float) -> np.ndarray:
    """``matrix ** power`` for a symmetric positive definite matrix."""
    w, v = np.linalg.eigh(matrix)
    return (v * w**power) @ v.T


def brute_force_factor_variance(
    b: np.ndarray, q: np.ndarray, g: np.ndarray, rho: np.ndarray, w: np.ndarray, points: int = 200_000
) -> float:
    """``max ||Q^(1/2) (B'w + delta)||^2`` over the boundary ``||delta||_G = rho'|w|`` (two factors)."""
    angle = np.linspace(0.0, 2 * np.pi, points, endpoint=False)
    unit = np.vstack([np.cos(angle), np.sin(angle)])
    delta = sqrtm(g, -0.5) @ unit * float(rho @ np.abs(w))
    z = (b.T @ w)[:, None] + delta
    return float(np.max(np.einsum("ip,ij,jp->p", z, q, z)))


def reference_variance(
    d: dict[str, Any], rho: float, g: np.ndarray, mean: np.ndarray | None = None, delta: float = 0.0
) -> tuple[float, np.ndarray]:
    """The Cookbook's eq. 10.13 written out in Fusion: long-only, fully invested.

    Minimises the worst-case variance ``t1 + t2`` (or maximises ``mean' x - delta/2 (t1 + t2)``).
    """
    b, q = d["exposures"], d["factor_covariance"]
    sd = values(d["specific_variance"])
    h = sqrtm(g, -0.5) @ q @ sqrtm(g, -0.5)
    lam, v = np.linalg.eigh(h)
    lam = np.clip(lam, 0.0, None)
    transform = v.T @ sqrtm(h, 0.5) @ sqrtm(g, 0.5) @ b.T
    with mf.Model("reference") as m:
        x = m.variable("x", N, mf.Domain.greaterThan(0.0))
        z = m.variable("z", N, mf.Domain.greaterThan(0.0))
        t1, t2 = m.variable("t1", 1), m.variable("t2", 1)
        tau, s = m.variable("tau", 1, mf.Domain.greaterThan(0.0)), m.variable("s", 1, mf.Domain.greaterThan(0.0))
        u = m.variable("u", K, mf.Domain.greaterThan(0.0))
        m.constraint(mf.Expr.sum(x), mf.Domain.equalsTo(1.0))
        m.constraint(mf.Expr.sub(z, x), mf.Domain.greaterThan(0.0))
        m.constraint(mf.Expr.add(z, x), mf.Domain.greaterThan(0.0))
        m.constraint(
            mf.Expr.vstack([t2, mf.Expr.constTerm(0.5), mf.Expr.mulElm(np.sqrt(sd), x)]), mf.Domain.inRotatedQCone()
        )
        m.constraint(mf.Expr.sub(t1, mf.Expr.add(tau, mf.Expr.sum(u))), mf.Domain.greaterThan(0.0))
        m.constraint(s, mf.Domain.lessThan(1.0 / lam.max()))
        m.constraint(
            mf.Expr.vstack([mf.Expr.mul(0.5, s), tau, mf.Expr.dot(np.full(N, rho), z)]), mf.Domain.inRotatedQCone()
        )
        w = mf.Expr.mul(mf.Matrix.dense(transform), x)
        for i in range(K):
            first = mf.Expr.mul(0.5, mf.Expr.sub(mf.Expr.constTerm(1.0), mf.Expr.mul(float(lam[i]), s)))
            m.constraint(mf.Expr.vstack([first, u.index(i), w.index(i)]), mf.Domain.inRotatedQCone())
        risk_term = mf.Expr.add(t1, t2)
        if mean is None:
            m.objective(mf.ObjectiveSense.Minimize, risk_term)
        else:
            m.objective(
                mf.ObjectiveSense.Maximize, mf.Expr.sub(mf.Expr.dot(mean, x), mf.Expr.mul(delta / 2, risk_term))
            )
        m.solve()
        return float(t1.level()[0] + t2.level()[0]), np.asarray(x.level())


class TestWorstCase:
    """The numpy worst case against closed forms and brute force."""

    def test_no_uncertainty_is_the_factor_model(self) -> None:
        """With every radius zero the volatility, covariance and contributions are the factor model's."""
        d = data()
        model, plain = robust(d, 0.0), nominal(d)
        rng = np.random.default_rng(1)
        for _ in range(5):
            w = rng.normal(size=N)
            assert model.volatility(w) == pytest.approx(plain.volatility(w), rel=1e-12)
            assert values(model.risk_contributions(w)) == pytest.approx(values(plain.risk_contributions(w)), rel=1e-10)
        np.testing.assert_allclose(model.covariance(), plain.covariance())
        assert model.factors == plain.factors

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_matches_brute_force(self, seed: int) -> None:
        """The worst case over the loading ellipsoids matches a dense search of its boundary."""
        d = data(seed)
        rng = np.random.default_rng(seed)
        g = np.array([[2.0, 0.3], [0.3, 0.5]])
        rho = rng.uniform(0.1, 0.5, N)
        model = robust(d, rho, exposure_shape=g)
        w = rng.normal(size=N)
        factor = brute_force_factor_variance(d["exposures"], d["factor_covariance"], g, rho, w)
        specific = float(values(d["specific_variance"]) @ w**2)
        assert model.variance(w) == pytest.approx(factor + specific, rel=1e-8)

    @pytest.mark.parametrize("seed", range(8))
    def test_worst_case_loadings_lie_on_the_boundary(self, seed: int) -> None:
        """The worst-case loadings sit exactly on each asset's ellipsoid, not just to the bisection's accuracy."""
        d = data()
        g = np.array([[1.5, -0.2], [-0.2, 0.8]])
        rho = np.linspace(0.1, 0.4, N)
        model = robust(d, rho, exposure_shape=g)
        moves = model.worst_case_exposures(np.random.default_rng(seed).normal(size=N)) - d["exposures"]
        assert np.sqrt(np.einsum("ik,kl,il->i", moves, g, moves)) == pytest.approx(rho, rel=1e-12)

    def test_worst_case_loadings_attain_it(self) -> None:
        """The reported worst-case loadings lie in the uncertainty set and attain the worst case."""
        d = data()
        g = np.array([[1.5, -0.2], [-0.2, 0.8]])
        rho = np.linspace(0.1, 0.4, N)
        model = robust(d, rho, exposure_shape=g)
        w = np.random.default_rng(3).normal(size=N)
        beta = model.worst_case_exposures(w)
        moves = beta - d["exposures"]
        assert np.sqrt(np.einsum("ik,kl,il->i", moves, g, moves)) == pytest.approx(rho, rel=1e-10)
        y = beta.T @ w
        variance = y @ d["factor_covariance"] @ y + values(d["specific_variance"]) @ w**2
        assert variance == pytest.approx(model.variance(w), rel=1e-10)
        assert sum(model.risk_contributions(w).values()) == pytest.approx(model.volatility(w), rel=1e-10)

    def test_spherical_closed_form(self) -> None:
        """``G = I`` and ``Q = q I``: the worst case is ``q (||B'w|| + rho'|w|)^2``."""
        b = np.array([[1.0, 0.5], [0.2, -0.4], [0.7, 0.1]])
        model = risk.RobustFactorRiskModel(b, 0.04 * np.eye(2), np.zeros(3), exposure_radius=[0.1, 0.2, 0.3])
        w = np.array([0.5, -0.3, 0.8])
        expected = 0.04 * (np.linalg.norm(b.T @ w) + np.array([0.1, 0.2, 0.3]) @ np.abs(w)) ** 2
        assert model.variance(w) == pytest.approx(expected, rel=1e-12)

    def test_hard_case(self) -> None:
        """Exposure orthogonal to the top eigenvector: the worst case is ``2 r^2 + 2``, at ``s = 1/lambda_max``."""
        model = risk.RobustFactorRiskModel([[0.0, 1.0]], np.diag([2.0, 1.0]), [0.0], exposure_radius=1.5)
        assert model.variance([1.0]) == pytest.approx(2 * 1.5**2 + 2, rel=1e-12)
        beta = model.worst_case_exposures([1.0])
        assert float(beta[0] @ np.diag([2.0, 1.0]) @ beta[0]) == pytest.approx(2 * 1.5**2 + 2, rel=1e-12)

    def test_zero_factor_covariance_and_zero_portfolio(self) -> None:
        """Without factor risk only the specific part is left; a zero portfolio has no risk."""
        model = risk.RobustFactorRiskModel([[1.0], [2.0]], [[0.0]], [0.01, 0.04], exposure_radius=0.5)
        assert model.variance([1.0, 1.0]) == pytest.approx(0.05)
        assert model.volatility([0.0, 0.0]) == 0.0
        assert model.risk_contributions([0.0, 0.0]) == {0: 0.0, 1: 0.0}
        np.testing.assert_allclose(model.worst_case_exposures([0.0, 0.0]), [[1.0], [2.0]])

    def test_uncertain_factor_covariance(self) -> None:
        """``zeta`` and ``N`` act as the worst-case factor covariance ``Q0 + zeta N`` (eq. 10.15)."""
        d = data()
        shape = np.diag([1e-3, 2e-3])
        model = robust(d, 0.2, factor_covariance_radius=0.5, factor_covariance_shape=shape)
        same = robust({**d, "factor_covariance": d["factor_covariance"] + 0.5 * shape}, 0.2)
        default = robust(d, 0.2, factor_covariance_radius=0.5)
        scaled = robust({**d, "factor_covariance": 1.5 * d["factor_covariance"]}, 0.2)
        w = np.random.default_rng(5).normal(size=N)
        assert model.volatility(w) == pytest.approx(same.volatility(w), rel=1e-12)
        assert default.volatility(w) == pytest.approx(scaled.volatility(w), rel=1e-12)
        # The nominal covariance stays Q0.
        np.testing.assert_allclose(model.covariance(), robust(d, 0.2).covariance())


@pytest.mark.usefixtures("mosek_license")
class TestOptimize:
    """Optimised portfolios against the Cookbook's own conic model."""

    def test_no_uncertainty_optimum_is_the_factor_models(self) -> None:
        """Zero radius: the minimum-risk and mean-variance portfolios equal the factor model's."""
        d = data()
        mean = values(d["mean"])
        for aversion in (None, 4.0):
            goal = objective.MinimizeRisk() if aversion is None else objective.MeanVariance(d["mean"], aversion)
            got = optimize(robust(d, 0.0), goal, LONG_ONLY)
            want = optimize(nominal(d), goal, LONG_ONLY)

            def utility(result: Any, a: float | None = aversion) -> float:
                """The objective's value at ``result`` (to be maximised)."""
                gain = 0.0 if a is None else float(mean @ values(result.weights))
                return gain - (1.0 if a is None else a / 2) * result.volatility**2

            assert utility(got) == pytest.approx(utility(want), rel=1e-6)
            # The minimum is flat: weights agree to about the square root of the solver's gap.
            np.testing.assert_allclose(values(got.weights), values(want.weights), atol=1e-4)

    def test_minimum_risk_matches_eq_10_13(self) -> None:
        """The minimum worst-case variance equals the Cookbook's formulation (eq. 10.13)."""
        d = data()
        g = np.array([[2.0, 0.3], [0.3, 0.5]])
        result = optimize(robust(d, 0.3, exposure_shape=g), objective.MinimizeRisk(), LONG_ONLY)
        model = robust(d, 0.3, exposure_shape=g)
        variance, x = reference_variance(d, 0.3, g)
        # Its optimum is no worse than the reference's, whose t1 + t2 bounds it from above.
        assert model.variance(result.weights) == pytest.approx(model.variance(x), rel=1e-7)
        assert model.variance(x) == pytest.approx(variance, rel=1e-5)
        assert model.volatility(result.weights) == pytest.approx(result.volatility, rel=1e-12)
        np.testing.assert_allclose(values(result.weights), x, atol=1e-4)

    def test_mean_variance_matches_eq_10_13(self) -> None:
        """Robust mean-variance (``mu' x - delta/2 worst-case variance``) matches the reference model."""
        d = data()
        mean = values(d["mean"])
        result = optimize(robust(d, 0.3), objective.MeanVariance(d["mean"], 4.0), LONG_ONLY)
        model = robust(d, 0.3)
        _, x = reference_variance(d, 0.3, np.eye(K), mean, 4.0)
        w = values(result.weights)
        ours, reference = mean @ w - 2.0 * model.variance(w), mean @ x - 2.0 * model.variance(x)
        assert ours == pytest.approx(reference, rel=1e-6)
        assert ours >= reference - 1e-9
        np.testing.assert_allclose(w, x, atol=1e-4)

    def test_more_uncertainty_is_more_conservative(self) -> None:
        """A larger loading radius lowers leverage and the nominal expected return of mean-variance."""
        d = data()
        goal = objective.MeanVariance(d["mean"], 2.0)
        results = [optimize(robust(d, r), goal, [constraint.FullyInvested()]) for r in (0.0, 0.3, 1.0)]
        leverage = [np.abs(values(result.weights)).sum() for result in results]
        returns = [result.expected_return for result in results]
        assert leverage[0] > leverage[1] > leverage[2]
        assert returns[0] > returns[1] > returns[2]

    def test_volatility_limit_binds_at_the_worst_case(self) -> None:
        """``max_volatility`` caps the worst-case volatility, and ``MeanVolatility`` penalises it."""
        d = data()
        model = robust(d, 0.3)
        floor = optimize(model, objective.MinimizeRisk(), LONG_ONLY).volatility
        limit = 1.2 * floor
        capped = optimize(model, objective.MaximizeReturn(d["mean"]), [*LONG_ONLY, model.max_volatility(limit)])
        assert capped.volatility == pytest.approx(limit, rel=1e-6)
        assert model.volatility(capped.weights) == pytest.approx(limit, rel=1e-6)
        penalised = optimize(model, objective.MeanVolatility(d["mean"], 0.5), LONG_ONLY)
        assert model.volatility(penalised.weights) == pytest.approx(penalised.volatility, rel=1e-6)

    def test_frontier(self) -> None:
        """Both frontier sweeps work and agree with single solves."""
        d = data()
        model = robust(d, 0.3)
        floor = optimize(model, objective.MinimizeRisk(), LONG_ONLY).volatility
        limits = [1.1 * floor, 1.3 * floor]
        swept = frontier(model, objective.MaximizeReturn(d["mean"]), LONG_ONLY, max_volatilities=limits)
        for limit, point in zip(limits, swept, strict=True):
            single = optimize(model, objective.MaximizeReturn(d["mean"]), [*LONG_ONLY, model.max_volatility(limit)])
            assert point.expected_return == pytest.approx(single.expected_return, rel=1e-6)
        aversions = frontier(model, objective.MeanVariance(d["mean"], 1.0), LONG_ONLY, risk_aversions=[1.0, 10.0])
        assert aversions[0].volatility > aversions[1].volatility

    def test_tracking_error_is_the_worst_case_of_the_active_weights(self) -> None:
        """The minimum worst-case tracking error is zero at the benchmark, and limits bind at the worst case."""
        d = data()
        model = robust(d, 0.3)
        benchmark = np.full(N, 1.0 / N)
        tracked = optimize(model, objective.MinimizeActiveRisk(benchmark), LONG_ONLY)
        np.testing.assert_allclose(values(tracked.weights), benchmark, atol=1e-5)
        capped = optimize(
            model, objective.MaximizeReturn(d["mean"]), [*LONG_ONLY, model.max_tracking_error(benchmark, 0.02)]
        )
        assert model.tracking_error(capped.weights, benchmark) == pytest.approx(0.02, rel=1e-5)

    def test_multi_period_plan(self) -> None:
        """The model's auxiliary variables are unnamed, so every period of a plan can use it."""
        d = data()
        model = robust(d, 0.3)
        goal = objective.MeanVariance(d["mean"], 4.0) - objective.TradingCost(0.001)
        plan = multiperiod.optimize([multiperiod.Period(model, goal, LONG_ONLY)] * 2, initial_weights=np.full(N, 1 / N))
        assert len(plan.periods) == 2
        assert model.volatility(plan.first.weights) == pytest.approx(plan.first.volatility, rel=1e-6)

    def test_one_factor_prints_nothing(self, capfd: pytest.CaptureFixture[str]) -> None:
        """A single factor solves silently: ``Var.repeat(x, 1)`` made Fusion print ``drepeat ...``."""
        b = np.linspace(0.5, 1.5, N).reshape(N, 1)
        model = risk.RobustFactorRiskModel(b, [[0.04]], np.full(N, 0.01), exposure_radius=0.1)
        result = optimize(model, objective.MinimizeRisk(), LONG_ONLY)
        assert result.volatility > 0
        assert "drepeat" not in capfd.readouterr().out


class TestCallSite:
    """Arguments are checked when the model is made."""

    def test_radius_by_label(self) -> None:
        """A mapping radius is aligned by asset label."""
        d = data()
        radius = dict(zip(reversed(d["assets"]), np.linspace(0.1, 0.8, N), strict=True))
        model = robust(d, radius)
        w = np.random.default_rng(0).normal(size=N)
        assert model.volatility(w) == pytest.approx(robust(d, np.linspace(0.8, 0.1, N)).volatility(w), rel=1e-12)

    @pytest.mark.parametrize("radius", [-0.1, float("nan"), float("inf")])
    def test_radius_must_be_finite_and_non_negative(self, radius: float) -> None:
        """A negative or non-finite radius is refused."""
        with pytest.raises(ValueError, match="exposure_radius"):
            robust(data(), radius)

    @pytest.mark.parametrize(
        ("shape", "message"),
        [
            (np.eye(3), "shape"),
            (np.array([[1.0, 0.5], [0.0, 1.0]]), "symmetric"),
            (np.array([[1.0, 1.0], [1.0, 1.0]]), "positive definite"),
        ],
    )
    def test_exposure_shape(self, shape: np.ndarray, message: str) -> None:
        """``G`` must be ``k x k``, symmetric and positive definite."""
        with pytest.raises(ValueError, match=message):
            robust(data(), 0.1, exposure_shape=shape)

    @pytest.mark.parametrize("zeta", [-1.0, float("inf")])
    def test_factor_covariance_radius(self, zeta: float) -> None:
        """``zeta`` must be finite and non-negative."""
        with pytest.raises(ValueError, match="factor_covariance_radius"):
            robust(data(), 0.1, factor_covariance_radius=zeta)

    @pytest.mark.parametrize(
        ("shape", "message"), [(np.eye(3), "must have shape"), (-np.eye(2), "positive semi-definite")]
    )
    def test_factor_covariance_shape(self, shape: np.ndarray, message: str) -> None:
        """``N`` must be ``k x k`` and PSD."""
        with pytest.raises(ValueError, match=message):
            robust(data(), 0.1, factor_covariance_shape=shape)

    def test_factor_covariance_must_be_psd(self) -> None:
        """The nominal factor covariance must be PSD, like the factor model's."""
        with pytest.raises(ValueError, match="factor_covariance must be positive semi-definite"):
            risk.RobustFactorRiskModel(np.ones((2, 2)), -np.eye(2), [0.0, 0.0], exposure_radius=0.1)

    def test_risk_budgeting_refuses_it(self) -> None:
        """The worst case is not a quadratic form, so it has no risk budgets."""
        with pytest.raises(TypeError, match="RobustFactorRiskModel"):
            risk_budgeting(robust(data(), 0.1))
