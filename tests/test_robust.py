# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Tests for robust expected returns, ``mofinopt.uncertainty`` (cookbook chapter 10)."""

from __future__ import annotations

import itertools
import math

import mosek.fusion as mf
import numpy as np
import pytest

from mofinopt import constraint, frontier, objective, optimize, risk, uncertainty

ASSETS = ["a", "b", "c", "d"]
MU = np.array([0.10, 0.08, 0.06, 0.03])
_A = np.array(
    [
        [0.20, 0.02, 0.01, 0.00],
        [0.05, 0.15, 0.03, 0.01],
        [0.02, 0.04, 0.10, 0.02],
        [0.00, 0.01, 0.02, 0.05],
    ]
)
SIGMA = _A @ _A.T
#: Covariance of the mean estimate over 60 periods: the shape of the ellipsoid.
Q = SIGMA / 60
RADII = np.array([0.003, 0.002, 0.001, 0.0005])
LONG_ONLY = [constraint.LongOnly(), constraint.FullyInvested()]
#: Optima are flat: a relative duality gap of 1e-8 pins the objective tightly but the
#: weights only to about its square root. Values are compared at VALUE, weights at WEIGHT.
VALUE = 1e-7
WEIGHT = 1e-3


def _model() -> risk.SampleCovariance:
    """The four-asset test model."""
    return risk.SampleCovariance(SIGMA, assets=ASSETS)


def _weights(result) -> np.ndarray:
    """The result's weights as an array in asset order."""
    return np.array(list(result.weights.values()))


def _box_worst(w: np.ndarray, radius: np.ndarray) -> float:
    """Closed-form worst-case return over the box: ``mu' w - radius' |w|``."""
    return float(MU @ w - radius @ np.abs(w))


def _ellipsoid_worst(w: np.ndarray, gamma: float) -> float:
    """Closed-form worst-case return over the ellipsoid: ``mu' w - gamma sqrt(w' Q w)``."""
    return float(MU @ w - gamma * math.sqrt(w @ Q @ w))


def _box_value(w: np.ndarray, delta: float, radius: np.ndarray) -> float:
    """Robust mean-variance objective over a box, in closed form."""
    return _box_worst(w, radius) - 0.5 * delta * float(w @ SIGMA @ w)


def _ellipsoid_value(w: np.ndarray, delta: float, gamma: float) -> float:
    """Robust mean-variance objective over an ellipsoid (eq. 10.17), in closed form."""
    return _ellipsoid_worst(w, gamma) - 0.5 * delta * float(w @ SIGMA @ w)


def _reference_box(delta: float, radius: np.ndarray, leverage: float) -> np.ndarray:
    """Robust mean-variance over a box, fully invested with a leverage cap, written directly in Fusion."""
    g = np.linalg.cholesky(SIGMA)
    with mf.Model() as m:
        w = m.variable(4)
        z = m.variable(4, mf.Domain.greaterThan(0.0))
        m.constraint(mf.Expr.sub(z, w), mf.Domain.greaterThan(0.0))
        m.constraint(mf.Expr.add(z, w), mf.Domain.greaterThan(0.0))
        m.constraint(mf.Expr.sum(w), mf.Domain.equalsTo(1.0))
        m.constraint(mf.Expr.sum(z), mf.Domain.lessThan(leverage))
        s = m.variable(1, mf.Domain.greaterThan(0.0))
        m.constraint(mf.Expr.vstack(s, 1.0, mf.Expr.mul(g.T, w)), mf.Domain.inRotatedQCone())
        wc_return = mf.Expr.sub(mf.Expr.dot(MU, w), mf.Expr.dot(radius, z))
        m.objective(mf.ObjectiveSense.Maximize, mf.Expr.sub(wc_return, mf.Expr.mul(delta, s)))
        m.solve()
        return np.array(w.level())


def _reference_ellipsoid(delta: float, gamma: float) -> np.ndarray:
    """The cookbook's robust example (eq. 10.17, section 10.5): long-only, fully invested."""
    g = np.linalg.cholesky(SIGMA)
    gq = np.linalg.cholesky(Q)
    with mf.Model() as m:
        x = m.variable(4, mf.Domain.greaterThan(0.0))
        s = m.variable(1, mf.Domain.greaterThan(0.0))
        sq = m.variable(1, mf.Domain.greaterThan(0.0))
        m.constraint(mf.Expr.sum(x), mf.Domain.equalsTo(1.0))
        wc_return = mf.Expr.sub(mf.Expr.dot(MU, x), mf.Expr.mul(gamma, sq))
        m.objective(mf.ObjectiveSense.Maximize, mf.Expr.sub(wc_return, mf.Expr.mul(delta, s)))
        m.constraint(mf.Expr.vstack(sq, mf.Expr.mul(gq.T, x)), mf.Domain.inQCone())
        m.constraint(mf.Expr.vstack(s, 1.0, mf.Expr.mul(g.T, x)), mf.Domain.inRotatedQCone())
        m.solve()
        return np.array(x.level())


@pytest.mark.usefixtures("mosek_license")
class TestSolve:
    """Robust portfolios against references, closed forms and the nominal problem."""

    def test_box_matches_direct_fusion(self) -> None:
        """Robust mean-variance over a box equals the hand-written model, long-short."""
        result = optimize(
            _model(),
            objective.MeanVariance(MU, 3.0, uncertainty=uncertainty.Box(RADII)),
            [constraint.FullyInvested(), constraint.MaxLeverage(2.0)],
        )
        w, reference = _weights(result), _reference_box(3.0, RADII, 2.0)
        assert _box_value(w, 3.0, RADII) == pytest.approx(_box_value(reference, 3.0, RADII), abs=VALUE)
        np.testing.assert_allclose(w, reference, atol=WEIGHT)
        assert np.min(w) < -0.01  # the box charges a short position too

    def test_ellipsoid_matches_cookbook_model(self) -> None:
        """Robust mean-variance over an ellipsoid equals the cookbook's Fusion example (eq. 10.17)."""
        for delta in (0.5, 2.0, 10.0):
            result = optimize(
                _model(), objective.MeanVariance(MU, delta, uncertainty=uncertainty.Ellipsoid(Q, 2.0)), LONG_ONLY
            )
            w, reference = _weights(result), _reference_ellipsoid(delta, 2.0)
            assert _ellipsoid_value(w, delta, 2.0) == pytest.approx(_ellipsoid_value(reference, delta, 2.0), abs=VALUE)
            np.testing.assert_allclose(w, reference, atol=WEIGHT)

    def test_box_worst_case_floor_is_closed_form(self) -> None:
        """Minimum risk under a worst-case return floor: the closed-form worst case meets it."""
        floor = constraint.MinReturn(MU, 0.05, uncertainty=uncertainty.Box(RADII))
        result = optimize(_model(), objective.MinimizeRisk(), [constraint.FullyInvested(), floor])
        w = _weights(result)
        assert _box_worst(w, RADII) == pytest.approx(0.05, abs=1e-6)
        nominal = optimize(
            _model(), objective.MinimizeRisk(), [constraint.FullyInvested(), constraint.MinReturn(MU, 0.05)]
        )
        assert result.volatility > nominal.volatility + 1e-3

    def test_ellipsoid_worst_case_floor_is_closed_form(self) -> None:
        """The ellipsoidal floor binds at ``mu' w - gamma sqrt(w' Q w) = target``."""
        floor = constraint.MinReturn(
            dict(zip(ASSETS, MU, strict=True)), 0.06, uncertainty=uncertainty.Ellipsoid(Q, 1.5)
        )
        result = optimize(_model(), objective.MinimizeRisk(), [*LONG_ONLY, floor])
        assert _ellipsoid_worst(_weights(result), 1.5) == pytest.approx(0.06, abs=1e-6)

    def test_maximize_worst_case_return(self) -> None:
        """Worst-case return under a volatility cap, against a brute-force check of the box form."""
        model = _model()
        robust = objective.MaximizeReturn(MU, uncertainty=uncertainty.Box(0.02))
        result = optimize(model, robust, [constraint.FullyInvested(), model.max_volatility(0.25)])
        w = _weights(result)
        assert result.volatility == pytest.approx(0.25, abs=1e-6)
        # Another portfolio on the same constraints has no better worst case.
        nominal = optimize(
            model, objective.MaximizeReturn(MU), [constraint.FullyInvested(), model.max_volatility(0.25)]
        )
        assert _box_worst(w, np.full(4, 0.02)) >= _box_worst(_weights(nominal), np.full(4, 0.02)) - 1e-7
        assert np.abs(w).sum() < nominal.gross_leverage

    @pytest.mark.parametrize("zero", [uncertainty.Box(0.0), uncertainty.Ellipsoid(Q, 0.0)])
    def test_zero_radius_is_nominal(self, zero: uncertainty.UncertaintySet) -> None:
        """A zero radius gives back the nominal portfolio, for every place a set goes."""
        model = _model()
        long_short = [constraint.FullyInvested(), constraint.MaxLeverage(2.0)]
        cases = [
            (objective.MeanVariance(MU, 3.0), objective.MeanVariance(MU, 3.0, uncertainty=zero), long_short),
            (objective.MeanVolatility(MU, 0.5), objective.MeanVolatility(MU, 0.5, uncertainty=zero), long_short),
            (
                objective.MaximizeReturn(MU),
                objective.MaximizeReturn(MU, uncertainty=zero),
                [*long_short, model.max_volatility(0.2)],
            ),
        ]
        for nominal, robust, constraints in cases:
            expected = optimize(model, nominal, constraints)
            got = optimize(model, robust, constraints)
            np.testing.assert_allclose(_weights(got), _weights(expected), atol=1e-6)
        floor = [constraint.FullyInvested(), constraint.MinReturn(MU, 0.07)]
        robust_floor = [constraint.FullyInvested(), constraint.MinReturn(MU, 0.07, uncertainty=zero)]
        expected = optimize(model, objective.MinimizeRisk(), floor)
        got = optimize(model, objective.MinimizeRisk(), robust_floor)
        np.testing.assert_allclose(_weights(got), _weights(expected), atol=1e-6)

    def test_larger_box_cuts_leverage(self) -> None:
        """A wider box charges every position, so gross leverage and nominal return fall."""
        leverage, returns = [], []
        for radius in (0.0, 0.001, 0.002, 0.004):
            mv = objective.MeanVariance(MU, 3.0, uncertainty=uncertainty.Box(radius))
            result = optimize(_model(), mv, [constraint.FullyInvested()])
            leverage.append(result.gross_leverage)
            returns.append(result.expected_return)
        assert all(later < earlier - 0.1 for earlier, later in itertools.pairwise(leverage))
        assert all(later < earlier - 1e-3 for earlier, later in itertools.pairwise(returns))

    def test_uniform_box_is_inert_when_long_only(self) -> None:
        """Long-only and fully invested, a uniform box lowers every portfolio's return by the radius alike."""
        nominal = optimize(_model(), objective.MeanVariance(MU, 3.0), LONG_ONLY)
        robust = optimize(_model(), objective.MeanVariance(MU, 3.0, uncertainty=uncertainty.Box(0.05)), LONG_ONLY)
        np.testing.assert_allclose(_weights(robust), _weights(nominal), atol=1e-6)

    def test_larger_ellipsoid_is_more_conservative(self) -> None:
        """A larger ellipsoid trades nominal return for lower volatility."""
        vols, returns = [], []
        for gamma in (0.0, 1.0, 2.0, 4.0):
            mv = objective.MeanVariance(MU, 2.0, uncertainty=uncertainty.Ellipsoid(Q, gamma))
            result = optimize(_model(), mv, LONG_ONLY)
            vols.append(result.volatility)
            returns.append(result.expected_return)
        assert all(later < earlier - 1e-3 for earlier, later in itertools.pairwise(vols))
        assert all(later < earlier - 1e-3 for earlier, later in itertools.pairwise(returns))

    def test_ellipsoid_on_sigma_adds_to_volatility_penalty(self) -> None:
        """With ``Q = Sigma`` the robustness term is a volatility penalty: risk aversion ``delta + gamma``."""
        robust = objective.MeanVolatility(MU, 0.2, uncertainty=uncertainty.Ellipsoid(SIGMA, 0.3))
        got = optimize(_model(), robust, [constraint.FullyInvested(), constraint.MaxLeverage(1.5)])
        capped = [constraint.FullyInvested(), constraint.MaxLeverage(1.5)]
        expected = optimize(_model(), objective.MeanVolatility(MU, 0.5), capped)

        def value(result) -> float:
            """``mu' w - 0.5 * volatility``, the objective both share."""
            return float(MU @ _weights(result)) - 0.5 * result.volatility

        assert value(got) == pytest.approx(value(expected), abs=VALUE)
        np.testing.assert_allclose(_weights(got), _weights(expected), atol=WEIGHT)

    def test_ellipsoid_labels_reorder(self) -> None:
        """A labelled ellipsoid in another order gives the same portfolio."""
        order = [3, 1, 0, 2]
        shuffled = uncertainty.Ellipsoid(Q[np.ix_(order, order)], 2.0, assets=[ASSETS[i] for i in order])
        got = optimize(_model(), objective.MeanVariance(MU, 2.0, uncertainty=shuffled), LONG_ONLY)
        expected = optimize(
            _model(), objective.MeanVariance(MU, 2.0, uncertainty=uncertainty.Ellipsoid(Q, 2.0)), LONG_ONLY
        )
        np.testing.assert_allclose(_weights(got), _weights(expected), atol=1e-6)

    def test_cash_rate_is_certain(self) -> None:
        """Cash earns its rate in the worst case: a box wider than every excess return leaves all cash."""
        robust = objective.MaximizeReturn(MU, uncertainty=uncertainty.Box(0.09))
        result = optimize(_model(), robust, [constraint.Cash(rate=0.02), *LONG_ONLY])
        assert result.cash == pytest.approx(1.0, abs=1e-6)
        assert result.expected_return == pytest.approx(0.02, abs=1e-6)

    def test_frontier_matches_optimize(self) -> None:
        """Sweeping the risk aversion of a robust mean-variance objective equals solving each point."""
        mv = objective.MeanVariance(MU, uncertainty=uncertainty.Ellipsoid(Q, 2.0))
        swept = frontier(_model(), mv, LONG_ONLY, risk_aversions=[0.5, 5.0])
        for delta, point in zip([0.5, 5.0], swept, strict=True):
            w, reference = _weights(point), _reference_ellipsoid(delta, 2.0)
            assert _ellipsoid_value(w, delta, 2.0) == pytest.approx(_ellipsoid_value(reference, delta, 2.0), abs=VALUE)
            np.testing.assert_allclose(w, reference, atol=WEIGHT)

    def test_box_radius_by_label(self) -> None:
        """A box radius given as a mapping is aligned by label."""
        by_label = dict(zip(reversed(ASSETS), reversed(RADII), strict=True))
        got = optimize(
            _model(),
            objective.MeanVariance(MU, 3.0, uncertainty=uncertainty.Box(by_label)),
            [constraint.FullyInvested(), constraint.MaxLeverage(2.0)],
        )
        w, reference = _weights(got), _reference_box(3.0, RADII, 2.0)
        assert _box_value(w, 3.0, RADII) == pytest.approx(_box_value(reference, 3.0, RADII), abs=VALUE)

    def test_ellipsoid_size_mismatch(self) -> None:
        """An unlabelled ellipsoid of the wrong size fails when the problem is built."""
        with pytest.raises(ValueError, match=r"one row per asset \(4\), got 3"):
            optimize(_model(), objective.MaximizeReturn(MU, uncertainty=uncertainty.Ellipsoid(np.eye(3))), LONG_ONLY)

    def test_ellipsoid_label_mismatch(self) -> None:
        """A labelled ellipsoid must name exactly the model's assets."""
        wrong = uncertainty.Ellipsoid(Q, 1.0, assets=["a", "b", "c", "e"])
        with pytest.raises(ValueError, match=r"Ellipsoid\.assets"):
            optimize(_model(), objective.MaximizeReturn(MU, uncertainty=wrong), LONG_ONLY)


class TestValidation:
    """Arguments are checked where they are written."""

    @pytest.mark.parametrize("radius", [-0.01, math.nan, math.inf, [0.01, -0.01], {"a": -1.0}])
    def test_box_radius(self, radius: object) -> None:
        """Box radii must be finite and non-negative."""
        with pytest.raises(ValueError, match="Box: radius must be finite and non-negative"):
            uncertainty.Box(radius)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("covariance", "match"),
        [
            (np.ones(3), "non-empty square matrix"),
            (np.ones((2, 3)), "non-empty square matrix"),
            (np.zeros((0, 0)), "non-empty square matrix"),
            (np.array([[1.0, np.nan], [np.nan, 1.0]]), "must be finite"),
            (np.array([[1.0, 0.5], [0.0, 1.0]]), "must be symmetric"),
            (np.array([[1.0, 2.0], [2.0, 1.0]]), "positive semi-definite"),
        ],
    )
    def test_ellipsoid_covariance(self, covariance: np.ndarray, match: str) -> None:
        """The shape matrix must be square, finite, symmetric and PSD."""
        with pytest.raises(ValueError, match=match):
            uncertainty.Ellipsoid(covariance)

    @pytest.mark.parametrize("radius", [-1.0, math.nan, math.inf])
    def test_ellipsoid_radius(self, radius: float) -> None:
        """The ellipsoid radius must be finite and non-negative."""
        with pytest.raises(ValueError, match="Ellipsoid: radius must be finite and non-negative"):
            uncertainty.Ellipsoid(np.eye(2), radius)

    def test_ellipsoid_labels(self) -> None:
        """Ellipsoid labels must be unique and one per row."""
        with pytest.raises(ValueError, match="Ellipsoid: asset"):
            uncertainty.Ellipsoid(np.eye(2), assets=["a", "a"])
        with pytest.raises(ValueError, match="Ellipsoid: asset"):
            uncertainty.Ellipsoid(np.eye(2), assets=["a"])

    def test_wrong_uncertainty_type(self) -> None:
        """Every place that takes ``uncertainty=`` refuses anything but a set or ``None``."""
        makers = {
            "MaximizeReturn": lambda u: objective.MaximizeReturn(MU, uncertainty=u),
            "MeanVariance": lambda u: objective.MeanVariance(MU, uncertainty=u),
            "MeanVolatility": lambda u: objective.MeanVolatility(MU, uncertainty=u),
            "MinReturn": lambda u: constraint.MinReturn(MU, 0.05, uncertainty=u),
        }
        for who, make in makers.items():
            with pytest.raises(TypeError, match=rf"{who}: uncertainty must be a set from mofinopt\.uncertainty"):
                make(0.01)

    def test_repr(self) -> None:
        """Sets print their radius; the ellipsoid leaves its matrix out."""
        assert repr(uncertainty.Box(0.01)) == "Box(radius=0.01)"
        assert repr(uncertainty.Ellipsoid(np.eye(2), 1.5)) == "Ellipsoid(radius=1.5, assets=None)"
        assert uncertainty.Ellipsoid(np.eye(2), assets=["x", "y"]).assets == ("x", "y")

    def test_robust_reprs(self) -> None:
        """A set shows in the repr of what carries it; without one the repr is as before."""
        box = uncertainty.Box(0.01)
        assert repr(objective.MaximizeReturn([0.1])) == "MaximizeReturn(expected_returns=[0.1])"
        assert (
            repr(objective.MeanVariance([0.1], 2.0, uncertainty=box))
            == "MeanVariance(expected_returns=[0.1], risk_aversion=2.0, uncertainty=Box(radius=0.01))"
        )
        assert repr(constraint.MinReturn([0.1], 0.05)) == "MinReturn(expected_returns=[0.1], target=0.05)"
