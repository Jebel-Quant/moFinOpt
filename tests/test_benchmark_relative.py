# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Tests for benchmark-relative optimisation: tracking error and active risk (cookbook ch. 7)."""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from typing import TYPE_CHECKING

import mosek.fusion as mf
import numpy as np
import pytest

from mofinopt import constraint, objective, optimize, risk

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

    from mofinopt._problem import Problem

ASSETS = ("a", "b", "c", "d", "e")
LONG_ONLY = [constraint.LongOnly(), constraint.FullyInvested()]


def _factor_inputs() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Seeded two-factor inputs ``(B, F, d)`` over five assets."""
    rng = np.random.default_rng(7)
    b = rng.normal(1.0, 0.4, size=(5, 2))
    b[:, 1] = rng.normal(0.0, 0.5, size=5)
    f = np.array([[0.03, 0.004], [0.004, 0.01]])
    d = rng.uniform(0.005, 0.02, size=5)
    return b, f, d


def _factor_model() -> risk.FactorRiskModel:
    """The factor model of :func:`_factor_inputs`, labelled."""
    b, f, d = _factor_inputs()
    return risk.FactorRiskModel(b, f, d, assets=ASSETS, factors=("market", "style"))


def _sample_model() -> risk.SampleCovariance:
    """A sample covariance with the factor model's ``Sigma``."""
    return risk.SampleCovariance(_factor_model().covariance(), assets=ASSETS)


BENCHMARK = {"a": 0.3, "b": 0.25, "c": 0.2, "d": 0.15, "e": 0.1}
ALPHA = np.array([0.02, -0.01, 0.015, 0.0, 0.01])


def _array(weights: dict) -> np.ndarray:
    """Weights as an array in ``ASSETS`` order."""
    return np.array([weights[asset] for asset in ASSETS])


def _reference_max_alpha(sigma: np.ndarray, bm: np.ndarray, alpha: np.ndarray, limit: float) -> float:
    """Max ``alpha' w``, long-only and fully invested, with ``||G'(w - bm)|| <= limit``, in Fusion (eq. 7.5)."""
    g = np.linalg.cholesky(sigma)
    with mf.Model() as m:
        w = m.variable(len(bm), mf.Domain.greaterThan(0.0))
        m.constraint(mf.Expr.sum(w), mf.Domain.equalsTo(1.0))
        active = mf.Expr.sub(w, bm)
        m.constraint(mf.Expr.vstack(mf.Expr.constTerm(limit), mf.Expr.mul(g.T, active)), mf.Domain.inQCone())
        m.objective(mf.ObjectiveSense.Maximize, mf.Expr.dot(alpha, w))
        m.solve()
        return float(m.primalObjValue())


def _reference_min_te(sigma: np.ndarray, bm: np.ndarray, upper: float) -> float:
    """Min tracking error, long-only, fully invested, every weight at most ``upper``, in Fusion."""
    g = np.linalg.cholesky(sigma)
    with mf.Model() as m:
        w = m.variable(len(bm), mf.Domain.inRange(0.0, upper))
        m.constraint(mf.Expr.sum(w), mf.Domain.equalsTo(1.0))
        t = m.variable(1)
        m.constraint(mf.Expr.vstack(t, mf.Expr.mul(g.T, mf.Expr.sub(w, bm))), mf.Domain.inQCone())
        m.objective(mf.ObjectiveSense.Minimize, t)
        m.solve()
        return float(m.primalObjValue())


class _DenseModel(risk.RiskModel):
    """A user-defined risk model with only ``covariance`` and ``_risk_vector``."""

    def __init__(self, covariance: ArrayLike, assets: Iterable[Hashable]) -> None:
        """Keep the matrix and its Cholesky factor."""
        super().__init__(tuple(assets))
        self._sigma = np.asarray(covariance, dtype=np.float64)
        self._chol = np.linalg.cholesky(self._sigma)

    def covariance(self) -> NDArray[np.float64]:
        """The covariance matrix."""
        return self._sigma.copy()

    def _risk_vector(self, problem: Problem) -> mf.Expression:
        """``L' w``."""
        return mf.Expr.mul(mf.Matrix.dense(self._chol.T), problem.weights)


# --- evaluation (no solver) ---


def test_tracking_error_matches_numpy() -> None:
    """``tracking_error`` is ``sqrt((w - bm)' Sigma (w - bm))``, with a mapping or an array benchmark."""
    model = _factor_model()
    sigma = model.covariance()
    w = np.array([0.1, 0.2, 0.3, 0.25, 0.15])
    active = w - _array(BENCHMARK)
    expected = float(np.sqrt(active @ sigma @ active))
    assert model.tracking_error(w, BENCHMARK) == pytest.approx(expected, rel=1e-12)
    assert model.tracking_error(dict(zip(ASSETS, w, strict=True)), _array(BENCHMARK)) == pytest.approx(expected)
    assert model.tracking_error(BENCHMARK, BENCHMARK) == 0.0


def test_tracking_error_validates_the_benchmark() -> None:
    """A benchmark with wrong labels, wrong length or non-finite entries fails."""
    model = _sample_model()
    with pytest.raises(ValueError, match="benchmark_weights does not match"):
        model.tracking_error(BENCHMARK, {"a": 1.0})
    with pytest.raises(ValueError, match="benchmark_weights must have one entry per asset"):
        model.tracking_error(BENCHMARK, [0.5, 0.5])
    with pytest.raises(ValueError, match="benchmark_weights must be finite"):
        model.tracking_error(BENCHMARK, [np.nan, 0, 0, 0, 1])


def test_max_tracking_error_validates_at_the_call_site() -> None:
    """The limit must be positive and the benchmark must match the model, when the limit is made."""
    model = _sample_model()
    with pytest.raises(ValueError, match="max_tracking_error: limit must be positive"):
        model.max_tracking_error(BENCHMARK, 0.0)
    with pytest.raises(ValueError, match="benchmark_weights does not match"):
        model.max_tracking_error({"a": 1.0}, 0.02)
    assert repr(model.max_tracking_error(BENCHMARK, 0.02)) == "SampleCovariance.max_tracking_error(..., 0.02)"


@pytest.mark.parametrize(
    "benchmark",
    [[], [[0.5, 0.5]], [np.inf, 0.0], {"a": np.nan}],
)
def test_minimize_active_risk_validates_at_the_call_site(benchmark: object) -> None:
    """``MinimizeActiveRisk`` needs a non-empty, finite vector."""
    with pytest.raises(ValueError, match="MinimizeActiveRisk: benchmark_weights must be a non-empty, finite vector"):
        objective.MinimizeActiveRisk(benchmark)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"beta": [1.0, 1.0]}, "give a lower bound, an upper bound, or both"),
        ({"beta": [1.0, 1.0], "lower": 1.1, "upper": 0.9}, "lower bound 1.1 exceeds upper bound 0.9"),
        ({"beta": [], "lower": 0.9}, "beta must be a non-empty, finite vector"),
        ({"beta": {"a": np.nan}, "upper": 1.0}, "beta must be a non-empty, finite vector"),
    ],
)
def test_beta_bounds_validates_at_the_call_site(kwargs: dict, message: str) -> None:
    """``BetaBounds`` needs a bound and finite betas."""
    with pytest.raises(ValueError, match=message):
        constraint.BetaBounds(**kwargs)


# --- optimisation ---


@pytest.mark.usefixtures("mosek_license")
@pytest.mark.parametrize("make", [_sample_model, _factor_model])
def test_minimum_tracking_error_is_the_benchmark(make) -> None:
    """Acceptance: with no other constraints, the minimum-tracking-error portfolio is the benchmark."""
    model = make()
    result = optimize(model, objective.MinimizeActiveRisk(BENCHMARK))
    np.testing.assert_allclose(_array(result.weights), _array(BENCHMARK), atol=1e-6)
    assert model.tracking_error(result.weights, BENCHMARK) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.usefixtures("mosek_license")
def test_index_tracking_under_a_position_cap_matches_fusion() -> None:
    """Passive management (7.4.2) under a 25% cap equals a separately written Fusion model."""
    model = _factor_model()
    result = optimize(
        model, objective.MinimizeActiveRisk(BENCHMARK), [*LONG_ONLY, constraint.PositionBounds(upper=0.25)]
    )
    reference = _reference_min_te(model.covariance(), _array(BENCHMARK), 0.25)
    assert reference > 1e-3
    assert model.tracking_error(result.weights, BENCHMARK) == pytest.approx(reference, rel=1e-5)
    assert max(result.weights.values()) <= 0.25 + 1e-7


@pytest.mark.usefixtures("mosek_license")
@pytest.mark.parametrize("make", [_sample_model, _factor_model])
def test_max_alpha_under_a_tracking_error_limit_matches_fusion(make) -> None:
    """Max active return with ``sigma(w - bm) <= 2%`` (7.3): the limit binds and the optimum matches Fusion."""
    model = make()
    limit = 0.02
    result = optimize(model, objective.MaximizeReturn(ALPHA), [*LONG_ONLY, model.max_tracking_error(BENCHMARK, limit)])
    reference = _reference_max_alpha(model.covariance(), _array(BENCHMARK), ALPHA, limit)
    assert result.expected_return == pytest.approx(reference, rel=1e-6)
    assert model.tracking_error(result.weights, BENCHMARK) == pytest.approx(limit, rel=1e-5)


@pytest.mark.usefixtures("mosek_license")
def test_factor_and_sample_models_agree() -> None:
    """The factor-structured cone (eq. 7.6) and the dense one give the same optimum on the same ``Sigma``."""
    limit = 0.015
    results = [
        optimize(m, objective.MaximizeReturn(ALPHA), [*LONG_ONLY, m.max_tracking_error(BENCHMARK, limit)])
        for m in (_sample_model(), _factor_model())
    ]
    assert results[0].expected_return == pytest.approx(results[1].expected_return, rel=1e-6)


@pytest.mark.usefixtures("mosek_license")
def test_a_loose_limit_does_not_bind() -> None:
    """With a tracking-error limit above the unconstrained optimum's, the limit is slack."""
    model = _sample_model()
    free = optimize(model, objective.MaximizeReturn(ALPHA), LONG_ONLY)
    loose = model.tracking_error(free.weights, BENCHMARK) + 0.01
    capped = optimize(model, objective.MaximizeReturn(ALPHA), [*LONG_ONLY, model.max_tracking_error(BENCHMARK, loose)])
    assert capped.expected_return == pytest.approx(free.expected_return, rel=1e-6)


@pytest.mark.usefixtures("mosek_license")
def test_tracking_error_and_total_volatility_limits_together() -> None:
    """Section 7.4.1: a volatility cap between the benchmark's and the TE-only optimum's binds; both limits hold."""
    model = _sample_model()
    te_limit = 0.05
    te_only = [*LONG_ONLY, model.max_tracking_error(BENCHMARK, te_limit)]
    only_te = optimize(model, objective.MaximizeReturn(ALPHA), te_only)
    assert only_te.volatility > model.volatility(BENCHMARK)
    vol_limit = 0.5 * (only_te.volatility + model.volatility(BENCHMARK))
    result = optimize(model, objective.MaximizeReturn(ALPHA), [*te_only, model.max_volatility(vol_limit)])
    assert model.tracking_error(result.weights, BENCHMARK) <= te_limit + 1e-6
    assert result.volatility == pytest.approx(vol_limit, rel=1e-5)
    assert result.expected_return < only_te.expected_return


@pytest.mark.usefixtures("mosek_license")
def test_active_holding_and_beta_bounds() -> None:
    """Section 7.3: active holdings ``|w - bm| <= 5%`` via ``PositionBounds`` and active beta within ``+-1%``."""
    model = _factor_model()
    beta = np.array([1.4, 1.2, 1.0, 0.8, 0.6])
    bm = _array(BENCHMARK)
    bm_beta = float(beta @ bm)
    result = optimize(
        model,
        objective.MaximizeReturn(ALPHA),
        [
            *LONG_ONLY,
            model.max_tracking_error(BENCHMARK, 0.03),
            constraint.PositionBounds(lower=bm - 0.05, upper=bm + 0.05),
            constraint.BetaBounds(dict(zip(ASSETS, beta, strict=True)), lower=bm_beta - 0.01, upper=bm_beta + 0.01),
        ],
    )
    w = _array(result.weights)
    assert np.all(np.abs(w - bm) <= 0.05 + 1e-7)
    assert abs(beta @ w - bm_beta) <= 0.01 + 1e-7
    unbounded = optimize(
        model, objective.MaximizeReturn(ALPHA), [*LONG_ONLY, model.max_tracking_error(BENCHMARK, 0.03)]
    )
    free = _array(unbounded.weights)
    assert abs(beta @ free - bm_beta) > 0.02
    assert np.max(np.abs(free - bm)) > 0.1


@pytest.mark.usefixtures("mosek_license")
def test_beta_bounds_one_sided_and_equal() -> None:
    """An upper-only beta bound binds; equal bounds pin the beta."""
    model = _sample_model()
    beta = np.array([1.4, 1.2, 1.0, 0.8, 0.6])
    free = optimize(model, objective.MaximizeReturn(ALPHA), LONG_ONLY)
    cap = float(beta @ _array(free.weights)) - 0.1
    capped = optimize(model, objective.MaximizeReturn(ALPHA), [*LONG_ONLY, constraint.BetaBounds(beta, upper=cap)])
    assert float(beta @ _array(capped.weights)) == pytest.approx(cap, abs=1e-7)
    pinned = optimize(model, objective.MinimizeRisk(), [*LONG_ONLY, constraint.BetaBounds(beta, lower=1.0, upper=1.0)])
    assert float(beta @ _array(pinned.weights)) == pytest.approx(1.0, abs=1e-7)


@pytest.mark.usefixtures("mosek_license")
def test_scenario_mixture_and_user_models() -> None:
    """Scenario models, Gaussian mixtures and a user-defined model (dense default) all track to the benchmark."""
    rng = np.random.default_rng(3)
    scenarios = rng.normal(0.01, 0.05, size=(60, 5))
    sigma = _sample_model().covariance()
    models = [
        risk.ScenarioRiskModel(scenarios, assets=ASSETS),
        risk.GaussianMixture([1.0], [np.zeros(5)], [sigma], assets=ASSETS),
        _DenseModel(sigma, ASSETS),
    ]
    for model in models:
        tracked = optimize(model, objective.MinimizeActiveRisk(BENCHMARK), LONG_ONLY)
        np.testing.assert_allclose(_array(tracked.weights), _array(BENCHMARK), atol=1e-6)
        capped = optimize(
            model, objective.MaximizeReturn(ALPHA), [*LONG_ONLY, model.max_tracking_error(BENCHMARK, 0.01)]
        )
        assert model.tracking_error(capped.weights, BENCHMARK) == pytest.approx(0.01, rel=1e-5)
    user = models[2]
    reference = _reference_max_alpha(sigma, _array(BENCHMARK), ALPHA, 0.01)
    result = optimize(user, objective.MaximizeReturn(ALPHA), [*LONG_ONLY, user.max_tracking_error(BENCHMARK, 0.01)])
    assert result.expected_return == pytest.approx(reference, rel=1e-6)


@pytest.mark.usefixtures("mosek_license")
def test_active_risk_with_a_penalty_and_a_shared_cone() -> None:
    """``MinimizeActiveRisk`` takes penalties; its limit on the same benchmark reuses the cached active vector."""
    model = _factor_model()
    target = dict.fromkeys(ASSETS, 0.2)
    result = optimize(
        model,
        objective.MinimizeActiveRisk(BENCHMARK) + objective.L1Penalty(1.0, target=target),
        [*LONG_ONLY, model.max_tracking_error(BENCHMARK, 0.05)],
    )
    assert 1e-3 < model.tracking_error(result.weights, BENCHMARK) <= 0.05 + 1e-7


def test_limit_from_another_model_is_refused() -> None:
    """A tracking-error limit made by a different model is refused."""
    other = _sample_model()
    with pytest.raises(ValueError, match="max_tracking_error was created by a different risk model"):
        optimize(_sample_model(), objective.MinimizeRisk(), [other.max_tracking_error(BENCHMARK, 0.02)])
