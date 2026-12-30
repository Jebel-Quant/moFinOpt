# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Tests for ``objective.MaximizeDiversification``: the most-diversified portfolio (#149)."""

from __future__ import annotations

from typing import Any

import mosek.fusion as mf
import numpy as np
import pytest

from mofinopt import constraint, frontier, multiperiod, objective, optimize, risk
from mofinopt._linalg import psd_factor
from mofinopt.errors import OptimizationError

N = 6
FULLY = constraint.FullyInvested()
LONG_ONLY = [constraint.LongOnly(), FULLY]


def _covariance(seed: int = 0) -> np.ndarray:
    """A random covariance with distinct volatilities."""
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(N, N))
    correlation = a @ a.T + N * np.eye(N)
    d = 1 / np.sqrt(np.diag(correlation))
    vols = np.linspace(0.1, 0.35, N)
    return np.outer(vols, vols) * (correlation * np.outer(d, d))


def _model(seed: int = 0) -> risk.SampleCovariance:
    """A labelled sample-covariance model."""
    return risk.SampleCovariance(_covariance(seed), assets=tuple("abcdef"))


def _ratio(sigma: np.ndarray, w: np.ndarray) -> float:
    """``w' sigma / sqrt(w' Sigma w)``."""
    return float(np.sqrt(np.diag(sigma)) @ w / np.sqrt(w @ sigma @ w))


def _reference(sigma: np.ndarray, upper: float | None = None) -> np.ndarray:
    """Long-only, fully invested most-diversified weights from a direct Fusion model (``y = z w``)."""
    with mf.Model("reference") as m:
        y = m.variable(N, mf.Domain.greaterThan(0.0))
        z = m.variable(1, mf.Domain.greaterThan(0.0))
        m.constraint(mf.Expr.sub(mf.Expr.sum(y), z), mf.Domain.equalsTo(0.0))
        if upper is not None:
            m.constraint(mf.Expr.sub(mf.Expr.mul(upper, mf.Expr.repeat(z, N, 0)), y), mf.Domain.greaterThan(0.0))
        m.constraint(mf.Expr.dot(np.sqrt(np.diag(sigma)), y), mf.Domain.equalsTo(1.0))
        s = m.variable(1)
        m.constraint(mf.Expr.vstack(s, mf.Expr.mul(mf.Matrix.dense(psd_factor(sigma).T), y)), mf.Domain.inQCone())
        m.objective(mf.ObjectiveSense.Minimize, s)
        m.solve()
        return np.array(y.level()) / z.level()[0]


def _weights(result: Any) -> np.ndarray:
    """The result's weights in model order."""
    return np.array(list(result.weights.values()))


@pytest.mark.usefixtures("mosek_license")
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_matches_a_direct_fusion_model(seed: int) -> None:
    """Long-only, with and without position caps, the optimum is the reference's, and the ratio is reported."""
    sigma = _covariance(seed)
    for upper, extra in ((None, []), (0.3, [constraint.PositionBounds(upper=0.3)])):
        result = optimize(_model(seed), objective.MaximizeDiversification(), [*LONG_ONLY, *extra])
        w, expected = _weights(result), _reference(sigma, upper)
        assert _ratio(sigma, w) == pytest.approx(_ratio(sigma, expected), rel=1e-7)
        np.testing.assert_allclose(w, expected, atol=1e-4)
        assert result.diversification_ratio == pytest.approx(_ratio(sigma, w), rel=1e-12)
        assert result.expected_return is None
        assert result.sharpe_ratio is None
        assert result.shadow_prices is None


@pytest.mark.usefixtures("mosek_license")
def test_equal_volatilities_and_correlations_give_equal_weights() -> None:
    """By symmetry, every asset gets ``1/n``; the ratio is ``1 / sqrt(rho + (1 - rho) / n)``."""
    rho, vol = 0.3, 0.2
    sigma = vol**2 * ((1 - rho) * np.eye(N) + rho)
    result = optimize(risk.SampleCovariance(sigma), objective.MaximizeDiversification(), LONG_ONLY)
    np.testing.assert_allclose(_weights(result), np.full(N, 1 / N), atol=1e-6)
    assert result.diversification_ratio == pytest.approx(1 / np.sqrt(rho + (1 - rho) / N), rel=1e-8)


@pytest.mark.usefixtures("mosek_license")
@pytest.mark.parametrize("seed", [0, 1])
def test_no_sampled_portfolio_does_better(seed: int) -> None:
    """The optimum's ratio is at least that of 2000 random long-only and 130/30 portfolios."""
    model, sigma = _model(seed), _covariance(seed)
    rng = np.random.default_rng(seed)
    best = optimize(model, objective.MaximizeDiversification(), LONG_ONLY).diversification_ratio
    assert best is not None
    assert all(_ratio(sigma, w) <= best + 1e-9 for w in rng.dirichlet(np.ones(N), 2000))
    bounds = [FULLY, constraint.MaxShort(0.3), constraint.PositionBounds(-0.2, 0.6)]
    levered = optimize(model, objective.MaximizeDiversification(), bounds).diversification_ratio
    assert levered is not None
    assert levered >= best - 1e-9
    for w in rng.dirichlet(np.ones(N), 2000) * 1.3 - rng.dirichlet(np.ones(N), 2000) * 0.3:
        if w.min() >= -0.2 and w.max() <= 0.6:
            assert _ratio(sigma, w) <= levered + 1e-9


@pytest.mark.usefixtures("mosek_license")
def test_budget_scales_the_portfolio() -> None:
    """``Budget(100)`` gives 100 times the fully invested weights; the ratio is unchanged."""
    model = _model()
    one = optimize(model, objective.MaximizeDiversification(), LONG_ONLY)
    hundred = optimize(model, objective.MaximizeDiversification(), [constraint.LongOnly(), constraint.Budget(100.0)])
    np.testing.assert_allclose(_weights(hundred), 100 * _weights(one), atol=1e-2)
    assert hundred.diversification_ratio == pytest.approx(one.diversification_ratio, rel=1e-7)


@pytest.mark.usefixtures("mosek_license")
def test_factor_model_uses_its_covariance() -> None:
    """Under a factor model, sigma comes from its full covariance (factor plus specific)."""
    rng = np.random.default_rng(4)
    model = risk.FactorRiskModel(rng.normal(size=(N, 2)), np.diag([0.04, 0.02]), rng.uniform(0.01, 0.03, N))
    result = optimize(model, objective.MaximizeDiversification(), LONG_ONLY)
    expected = _reference(model.covariance())
    np.testing.assert_allclose(_weights(result), expected, atol=1e-4)


@pytest.mark.usefixtures("mosek_license")
def test_minimise_risk_reports_no_ratio() -> None:
    """Only ``MaximizeDiversification`` fills the ratio in."""
    assert optimize(_model(), objective.MinimizeRisk(), LONG_ONLY).diversification_ratio is None


class TestRefusals:
    """The same rules as ``MaximizeSharpe``, under its own name."""

    def test_penalties(self) -> None:
        """A ratio less a cost has no conic form."""
        goal = objective.MaximizeDiversification()
        with pytest.raises(TypeError, match="MaximizeDiversification takes no penalties"):
            goal - objective.L1Penalty(0.01)
        with pytest.raises(TypeError, match="MaximizeDiversification takes no penalties"):
            goal + objective.L1Penalty(0.01)

    def test_frontier(self) -> None:
        """A single optimum."""
        with pytest.raises(TypeError, match=r"frontier does not take objective\.MaximizeDiversification"):
            frontier(_model(), objective.MaximizeDiversification(), [FULLY], max_volatilities=[0.1])

    def test_multiperiod(self) -> None:
        """A sum of ratios has no conic form."""
        with pytest.raises(TypeError, match=r"does not support objective\.MaximizeDiversification"):
            multiperiod.Period(_model(), objective.MaximizeDiversification(), [FULLY])

    @pytest.mark.usefixtures("mosek_license")
    def test_cash(self) -> None:
        """Cash has no volatility, so it is refused with its own message."""
        with pytest.raises(TypeError, match=r"MaximizeDiversification does not take constraint\.Cash: cash has no"):
            optimize(_model(), objective.MaximizeDiversification(), [constraint.Cash(0.01), *LONG_ONLY])

    @pytest.mark.usefixtures("mosek_license")
    @pytest.mark.parametrize(
        "item", [constraint.MaxPositions(3), constraint.MaxConcentration(0.3)], ids=lambda item: type(item).__name__
    )
    def test_non_homogeneous_constraint_by_name(self, item: Any) -> None:
        """A constraint that doesn't scale with the portfolio is refused by its repr."""
        with pytest.raises(TypeError, match=r"objective\.MaximizeDiversification cannot use") as caught:
            optimize(_model(), objective.MaximizeDiversification(), [*LONG_ONLY, item])
        assert repr(item) in str(caught.value)

    @pytest.mark.usefixtures("mosek_license")
    def test_needs_a_positive_budget(self) -> None:
        """Without one, the scale is undetermined."""
        with pytest.raises(ValueError, match="MaximizeDiversification needs a budget with a positive total"):
            optimize(_model(), objective.MaximizeDiversification(), [constraint.LongOnly()])

    @pytest.mark.usefixtures("mosek_license")
    def test_infeasible_constraints_explain_the_ratio(self) -> None:
        """Contradictory bounds are reported with the ratio's own reason."""
        bounds = [constraint.LongOnly(), FULLY, constraint.PositionBounds(upper=0.1)]
        with pytest.raises(OptimizationError, match=r"positive w' sigma, or the constraints are infeasible"):
            optimize(_model(), objective.MaximizeDiversification(), bounds)
