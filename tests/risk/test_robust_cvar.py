# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Tests for the Wasserstein-robust CVaR on risk.ScenarioRiskModel (#150)."""

from __future__ import annotations

import itertools

import mosek.fusion as mf
import numpy as np
import pytest

from mofinopt import constraint, objective, optimize, risk

ASSETS = ("a", "b", "c", "d")
NORMS = ("l1", "linf", "l2")
BUDGET = [constraint.FullyInvested(), constraint.PositionBounds(-0.5, 1.5)]


def _scenarios(t: int = 120, seed: int = 4) -> np.ndarray:
    """Fat-tailed simulated returns, the riskier assets earning more."""
    rng = np.random.default_rng(seed)
    market = rng.standard_t(4, size=(t, 1)) * 0.02
    return 0.005 + market * np.linspace(0.5, 1.5, 4) + rng.normal(size=(t, 4)) * np.linspace(0.01, 0.04, 4)


def _model() -> risk.ScenarioRiskModel:
    """A labelled scenario model."""
    return risk.ScenarioRiskModel(_scenarios(), assets=ASSETS)


def _array(weights: dict) -> np.ndarray:
    """Weights in ``ASSETS`` order."""
    return np.array([weights[a] for a in ASSETS])


def _dual(w: np.ndarray, norm: str) -> float:
    """The dual norm of ``w`` written out: l1 -> max, linf -> sum, l2 -> Euclidean."""
    return {"l1": np.abs(w).max(), "linf": np.abs(w).sum(), "l2": np.sqrt(w @ w)}[norm]


def _reference(scenarios: np.ndarray, confidence: float, radius: float, norm: str) -> tuple[np.ndarray, float]:
    """Minimise the worst-case CVaR in a separate Fusion model, with the dual norm written per norm."""
    t, n = scenarios.shape
    with mf.Model() as model:
        w = model.variable(n)
        tau = model.variable(1)
        u = model.variable(t, mf.Domain.greaterThan(0.0))
        model.constraint(mf.Expr.sum(w), mf.Domain.equalsTo(1.0))
        model.constraint(w, mf.Domain.inRange(-0.5, 1.5))
        loss = mf.Expr.neg(mf.Expr.mul(mf.Matrix.dense(scenarios), w))
        model.constraint(mf.Expr.sub(u, mf.Expr.sub(loss, mf.Expr.repeat(tau, t, 0))), mf.Domain.greaterThan(0.0))
        s = model.variable(1)
        if norm == "l2":
            model.constraint(mf.Expr.vstack(s, w), mf.Domain.inQCone())
        else:
            a = model.variable(n)
            model.constraint(mf.Expr.hstack(a, w), mf.Domain.inQCone(n, 2))
            bound = mf.Expr.sum(a) if norm == "linf" else None
            if bound is None:
                model.constraint(mf.Expr.sub(mf.Expr.repeat(s, n, 0), a), mf.Domain.greaterThan(0.0))
            else:
                model.constraint(mf.Expr.sub(s, bound), mf.Domain.greaterThan(0.0))
        tail = mf.Expr.mul(1.0 / (t * (1.0 - confidence)), mf.Expr.sum(u))
        robust = mf.Expr.mul(radius / (1.0 - confidence), s)
        model.objective(mf.ObjectiveSense.Minimize, mf.Expr.add(mf.Expr.add(tau, tail), robust))
        model.solve()
        return np.asarray(w.level()), float(model.primalObjValue())


class TestEvaluator:
    """robust_cvar is the CVaR plus the radius times the dual norm."""

    @pytest.mark.parametrize("norm", NORMS)
    def test_radius_zero_is_the_cvar(self, norm: str) -> None:
        """A zero radius gives the plain CVaR back."""
        model = _model()
        w = np.array([0.4, 0.3, 0.2, 0.1])
        assert model.robust_cvar(w, 0.9, radius=0.0, norm=norm) == pytest.approx(model.cvar(w, 0.9), abs=1e-15)

    @pytest.mark.parametrize("norm", NORMS)
    def test_closed_form(self, norm: str) -> None:
        """CVaR + radius * ||w||_* / (1 - confidence)."""
        model = _model()
        w = np.array([0.7, -0.2, 0.3, 0.2])
        expected = model.cvar(w, 0.9) + 0.01 * _dual(w, norm) / 0.1
        assert model.robust_cvar(w, 0.9, radius=0.01, norm=norm) == pytest.approx(expected, abs=1e-12)

    @pytest.mark.parametrize("norm", NORMS)
    def test_non_decreasing_in_the_radius(self, norm: str) -> None:
        """A larger ball never lowers the worst case."""
        model = _model()
        w = np.array([0.4, 0.3, 0.2, 0.1])
        values = [model.robust_cvar(w, 0.95, radius=r, norm=norm) for r in (0.0, 0.001, 0.01, 0.1)]
        assert all(b >= a for a, b in _pairs(values))

    def test_default_norm_is_l1(self) -> None:
        """Without ``norm`` the ball is in l1, so the dual is the largest |w_i|."""
        model = _model()
        w = np.array([0.4, 0.3, 0.2, 0.1])
        assert model.robust_cvar(w, radius=0.02) == pytest.approx(model.robust_cvar(w, radius=0.02, norm="l1"))

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"radius": -0.1}, "radius must be finite and non-negative"),
            ({"radius": float("inf")}, "radius must be finite and non-negative"),
            ({"radius": 0.1, "norm": "l3"}, "norm must be one of"),
            ({"radius": 0.1, "confidence": 1.0}, "confidence must be between 0 and 1"),
        ],
    )
    def test_rejects_bad_arguments(self, kwargs: dict, match: str) -> None:
        """Negative or infinite radii, unknown norms and bad confidence levels fail at the call."""
        with pytest.raises(ValueError, match=match):
            _model().robust_cvar([0.25] * 4, **kwargs)


def _pairs(values: list[float]) -> list[tuple[float, float]]:
    """Consecutive pairs of ``values``."""
    return list(itertools.pairwise(values))


class TestArguments:
    """The limit and the objective check their arguments where they are made."""

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"limit": float("nan"), "radius": 0.1}, "limit must be finite"),
            ({"limit": 0.1, "radius": -1.0}, "radius must be finite and non-negative"),
            ({"limit": 0.1, "radius": 0.1, "norm": "l0"}, "norm must be one of"),
            ({"limit": 0.1, "radius": 0.1, "confidence": 0.0}, "confidence must be between 0 and 1"),
        ],
    )
    def test_limit(self, kwargs: dict, match: str) -> None:
        """max_robust_cvar refuses what robust_cvar refuses, and a non-finite limit."""
        with pytest.raises(ValueError, match=match):
            _model().max_robust_cvar(**kwargs)

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"radius": -1.0}, "radius must be finite and non-negative"),
            ({"radius": 0.1, "norm": "l0"}, "norm must be one of"),
            ({"radius": 0.1, "confidence": 1.5}, "confidence must be between 0 and 1"),
        ],
    )
    def test_objective(self, kwargs: dict, match: str) -> None:
        """MinimizeRobustCVaR refuses the same arguments."""
        with pytest.raises(ValueError, match=match):
            objective.MinimizeRobustCVaR(**kwargs)

    def test_repr(self) -> None:
        """The limit reads like the call that made it."""
        limit = _model().max_robust_cvar(0.05, 0.9, radius=0.01, norm="l2")
        assert repr(limit) == "ScenarioRiskModel.max_robust_cvar(0.05, confidence=0.9, radius=0.01, norm='l2')"


@pytest.mark.usefixtures("mosek_license")
class TestOptimize:
    """Minimising and limiting the worst-case CVaR."""

    @pytest.mark.parametrize("norm", NORMS)
    def test_matches_a_separate_fusion_model(self, norm: str) -> None:
        """MinimizeRobustCVaR finds the same portfolio and value as a hand-written model."""
        model = _model()
        result = optimize(model, objective.MinimizeRobustCVaR(0.02, 0.9, norm), BUDGET)
        w_ref, value_ref = _reference(model.scenarios, 0.9, 0.02, norm)
        w = _array(result.weights)
        assert model.robust_cvar(w, 0.9, radius=0.02, norm=norm) == pytest.approx(value_ref, abs=1e-6)
        assert np.allclose(w, w_ref, atol=1e-3)

    @pytest.mark.parametrize("norm", NORMS)
    def test_radius_zero_is_minimize_cvar(self, norm: str) -> None:
        """At radius 0 the robust objective is MinimizeCVaR."""
        model = _model()
        robust = optimize(model, objective.MinimizeRobustCVaR(0.0, 0.9, norm), BUDGET)
        plain = optimize(model, objective.MinimizeCVaR(0.9), BUDGET)
        assert model.cvar(robust.weights, 0.9) == pytest.approx(model.cvar(plain.weights, 0.9), abs=1e-7)

    def test_the_ball_spreads_the_weights(self) -> None:
        """A larger l1 ball penalises the largest |w_i|, so the biggest position shrinks."""
        model = _model()
        largest = [
            np.abs(_array(optimize(model, objective.MinimizeRobustCVaR(r, 0.9), BUDGET).weights)).max()
            for r in (0.0, 0.005, 0.05)
        ]
        assert largest[0] >= largest[1] - 1e-7 >= largest[2] - 2e-7
        assert largest[2] < largest[0] - 0.05

    @pytest.mark.parametrize("norm", NORMS)
    def test_limit_binds(self, norm: str) -> None:
        """Maximising return under max_robust_cvar puts the worst case at the limit."""
        model = _model()
        mu = model.expected_returns()
        floor = optimize(model, objective.MinimizeRobustCVaR(0.01, 0.9, norm), BUDGET).weights
        cap = model.robust_cvar(floor, 0.9, radius=0.01, norm=norm) + 0.01
        limit = model.max_robust_cvar(cap, 0.9, radius=0.01, norm=norm)
        result = optimize(model, objective.MaximizeReturn(mu), [*BUDGET, limit])
        assert model.robust_cvar(result.weights, 0.9, radius=0.01, norm=norm) == pytest.approx(cap, abs=1e-6)

    def test_limit_and_objective_share_the_cvar(self) -> None:
        """A robust limit next to MinimizeCVaR at the same confidence builds one set of CVaR variables."""
        model = _model()
        result = optimize(
            model, objective.MinimizeCVaR(0.9), [*BUDGET, model.max_robust_cvar(1.0, 0.9, radius=0.01, norm="linf")]
        )
        assert result.status == "optimal"

    def test_needs_a_scenario_model(self) -> None:
        """MinimizeRobustCVaR refuses a risk model without scenarios."""
        sample = risk.SampleCovariance(np.eye(4))
        with pytest.raises(TypeError, match=r"MinimizeRobustCVaR needs a risk\.ScenarioRiskModel"):
            optimize(sample, objective.MinimizeRobustCVaR(0.01), [constraint.FullyInvested()])

    def test_refuses_a_limit_of_another_model(self) -> None:
        """A max_robust_cvar made by another model is refused."""
        other = risk.ScenarioRiskModel(_scenarios(seed=9), assets=ASSETS)
        with pytest.raises(ValueError, match="different"):
            optimize(_model(), objective.MinimizeCVaR(), [*BUDGET, other.max_robust_cvar(0.1, radius=0.01)])
