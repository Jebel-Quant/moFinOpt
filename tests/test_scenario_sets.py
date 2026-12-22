# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""CVaR limits on scenario sets other than the optimised model, and their weighted average (#181).

Wen, Peng, Liu, Sun and Bai (2013) cap the Basel III market-risk charge, a CVaR on each
of many stressed scenario sets and their weighted average, while the objective uses yet
another model. ``ScenarioRiskModel.max_cvar`` therefore caps the CVaR of a portfolio
optimised under any model with the same assets, and ``max_average_cvar`` caps
``sum_k c_k CVaR_k``. Both are checked against the same Rockafellar-Uryasev rows written
by hand through ``constraint.Custom``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import mosek.fusion as mf
import numpy as np
import pytest

from mofinopt import OptimizationError, constraint, frontier, multiperiod, objective, optimize, risk

ASSETS = ("a", "b", "c", "d")
BUDGET = [constraint.LongOnly(), constraint.FullyInvested()]
MU = np.array([0.02, 0.05, 0.01, 0.04])
LEVEL = 0.9


def _scenarios(t: int, seed: int, shift: float = 0.0, scale: float = 1.0) -> np.ndarray:
    """Fat-tailed returns: a common shock plus asset noise; ``shift`` and ``scale`` make a stressed set."""
    rng = np.random.default_rng(seed)
    market = rng.standard_t(4, size=(t, 1)) * 0.02
    noise = rng.standard_t(5, size=(t, len(ASSETS))) * np.linspace(0.01, 0.04, len(ASSETS))
    return shift + scale * (market * np.linspace(0.5, 2.0, len(ASSETS)) + noise)


BASE = risk.ScenarioRiskModel(_scenarios(200, 1), assets=ASSETS)
COV = risk.SampleCovariance(BASE.covariance(), assets=ASSETS)
STRESSED = [
    risk.ScenarioRiskModel(_scenarios(80, 10 + k, shift=-0.002 * k, scale=1.5 + 0.5 * k), assets=ASSETS)
    for k in range(3)
]
GOAL = objective.MeanVariance(dict(zip(ASSETS, MU, strict=True)), 2.0)


def _weights(result: Any) -> np.ndarray:
    """The result's weights as an array in asset order."""
    return np.array([result.weights[a] for a in ASSETS])


def _custom_cvar(sets: Sequence[risk.ScenarioRiskModel], coefficients: Sequence[float], limit: float) -> Any:
    """``sum_k c_k CVaR_k <= limit`` written out in Fusion, one Rockafellar-Uryasev LP per set."""

    def add(ctx: constraint.FusionContext) -> None:
        """Add the rows to the model being built."""
        bounds = []
        for model in sets:
            r, p = model.scenarios, model.probabilities
            t = ctx.model.variable(1)
            u = ctx.model.variable(r.shape[0], mf.Domain.greaterThan(0.0))
            loss = mf.Expr.neg(mf.Expr.mul(mf.Matrix.dense(r), ctx.weights))
            above = mf.Expr.sub(mf.Expr.add(u, mf.Expr.repeat(t, r.shape[0], 0)), loss)
            ctx.model.constraint(above, mf.Domain.greaterThan(0.0))
            bounds.append(mf.Expr.add(t, mf.Expr.mul(1.0 / (1.0 - LEVEL), mf.Expr.dot(p, u))))
        total = mf.Expr.add([mf.Expr.mul(c, b) for c, b in zip(coefficients, bounds, strict=True)])
        ctx.model.constraint(total, mf.Domain.lessThan(limit))

    return constraint.Custom(add)


def _free() -> np.ndarray:
    """The unconstrained mean-variance portfolio."""
    return _weights(optimize(COV, GOAL, BUDGET))


class TestValidation:
    """Arguments are checked where the limit is written."""

    def test_average_cvar_arguments(self):
        """Models, coefficients, limit and confidence are validated; the repr counts the models."""
        cap = risk.ScenarioRiskModel.max_average_cvar
        with pytest.raises(TypeError, match="non-empty sequence of ScenarioRiskModel"):
            cap([], 0.1)
        with pytest.raises(TypeError, match="ScenarioRiskModel"):
            cap([STRESSED[0], COV], 0.1)  # type: ignore[list-item]
        other = risk.ScenarioRiskModel(_scenarios(10, 0), assets=("a", "b", "c", "e"))
        with pytest.raises(ValueError, match="same assets"):
            cap([STRESSED[0], other], 0.1)
        with pytest.raises(ValueError, match="one entry per model"):
            cap(STRESSED, 0.1, coefficients=[1.0, 1.0])
        with pytest.raises(ValueError, match="non-negative"):
            cap(STRESSED, 0.1, coefficients=[1.0, -1.0, 1.0])
        with pytest.raises(ValueError, match="not all zero"):
            cap(STRESSED, 0.1, coefficients=[0.0, 0.0, 0.0])
        with pytest.raises(ValueError, match="finite"):
            cap(STRESSED, float("nan"))
        with pytest.raises(ValueError, match="confidence"):
            cap(STRESSED, 0.1, confidence=1.0)
        with pytest.raises(ValueError, match="confidence"):
            risk.ScenarioRiskModel.average_cvar(STRESSED, np.full(4, 0.25), confidence=0.0)
        expected = "ScenarioRiskModel.max_average_cvar(<3 models>, 0.1, confidence=0.95)"
        assert repr(cap(STRESSED, 0.1)) == expected

    def test_average_cvar_is_the_weighted_sum(self):
        """``average_cvar`` is ``sum_k c_k CVaR_k``, equal coefficients by default."""
        w = np.array([0.1, 0.4, 0.3, 0.2])
        each = np.array([model.cvar(w, LEVEL) for model in STRESSED])
        average = risk.ScenarioRiskModel.average_cvar(STRESSED, w, LEVEL)
        assert average == pytest.approx(each.mean())
        weighted = risk.ScenarioRiskModel.average_cvar(STRESSED, w, LEVEL, coefficients=[0.2, 0.0, 1.5])
        assert weighted == pytest.approx(0.2 * each[0] + 1.5 * each[2])


class TestForeignCVaR:
    """``max_cvar`` of one scenario model caps a portfolio optimised under another."""

    def test_binds_under_a_covariance_model(self, mosek_license):
        """Under a sample covariance, the stressed CVaR lands on the limit."""
        stressed = STRESSED[1]
        limit = 0.8 * stressed.cvar(_free(), LEVEL)
        result = optimize(COV, GOAL, [*BUDGET, stressed.max_cvar(limit, LEVEL)])
        assert stressed.cvar(result.weights, LEVEL) == pytest.approx(limit, abs=1e-6)
        reference = optimize(COV, GOAL, [*BUDGET, _custom_cvar([stressed], [1.0], limit)])
        np.testing.assert_allclose(_weights(result), _weights(reference), atol=1e-6)

    def test_shadow_price_is_named_and_matches_a_finite_difference(self, mosek_license):
        """The cap's shadow price, keyed by its repr, is the derivative of the optimal objective."""
        stressed = STRESSED[0]
        limit = 0.8 * stressed.cvar(_free(), LEVEL)
        cap = stressed.max_cvar(limit, LEVEL)
        result = optimize(COV, GOAL, [*BUDGET, cap])
        price = result.shadow_prices[repr(cap)]
        assert price > 0
        h = 1e-4

        def value(bound: float) -> float:
            """The optimal objective with the cap at ``bound``."""
            w = _weights(optimize(COV, GOAL, [*BUDGET, stressed.max_cvar(bound, LEVEL)]))
            return float(MU @ w - w @ COV.covariance() @ w)

        assert price == pytest.approx((value(limit + h) - value(limit - h)) / (2 * h), rel=1e-3)

    def test_several_sets_have_their_own_variables(self, mosek_license):
        """Caps on two sets at one confidence level each hold, as with separate hand-written LPs."""
        free = _free()
        limits = [0.85 * model.cvar(free, LEVEL) for model in STRESSED[:2]]
        caps = [model.max_cvar(limit, LEVEL) for model, limit in zip(STRESSED[:2], limits, strict=True)]
        result = optimize(COV, GOAL, [*BUDGET, *caps])
        reference = optimize(
            COV,
            GOAL,
            [*BUDGET, *(_custom_cvar([m], [1.0], lim) for m, lim in zip(STRESSED[:2], limits, strict=True))],
        )
        np.testing.assert_allclose(_weights(result), _weights(reference), atol=1e-6)
        realised = [model.cvar(result.weights, LEVEL) for model in STRESSED[:2]]
        assert all(r <= lim + 1e-6 for r, lim in zip(realised, limits, strict=True))
        assert any(r == pytest.approx(lim, abs=1e-6) for r, lim in zip(realised, limits, strict=True))

    def test_own_objective_and_foreign_cap_stay_apart(self, mosek_license):
        """Minimising the base CVaR under a stressed cap at the same level keeps the two CVaRs separate."""
        free = optimize(BASE, objective.MinimizeCVaR(LEVEL), BUDGET)
        stressed = risk.ScenarioRiskModel(STRESSED[2].scenarios * [6.0, 1.0, 1.0, 1.0], assets=ASSETS)  # a crashes
        floor = stressed.cvar(optimize(stressed, objective.MinimizeCVaR(LEVEL), BUDGET).weights, LEVEL)
        limit = 0.5 * (floor + stressed.cvar(free.weights, LEVEL))
        result = optimize(BASE, objective.MinimizeCVaR(LEVEL), [*BUDGET, stressed.max_cvar(limit, LEVEL)])
        assert stressed.cvar(result.weights, LEVEL) == pytest.approx(limit, abs=1e-6)
        custom = [*BUDGET, _custom_cvar([stressed], [1.0], limit)]
        reference = optimize(BASE, objective.MinimizeCVaR(LEVEL), custom)
        np.testing.assert_allclose(_weights(result), _weights(reference), atol=1e-6)

    def test_assets_are_matched_by_label(self, mosek_license):
        """A scenario set with its columns in another order caps the same portfolio."""
        stressed = STRESSED[1]
        order = [3, 1, 0, 2]
        shuffled = risk.ScenarioRiskModel(
            stressed.scenarios[:, order], stressed.probabilities, assets=[ASSETS[i] for i in order]
        )
        limit = 0.8 * stressed.cvar(_free(), LEVEL)
        direct = optimize(COV, GOAL, [*BUDGET, stressed.max_cvar(limit, LEVEL)])
        relabelled = optimize(COV, GOAL, [*BUDGET, shuffled.max_cvar(limit, LEVEL)])
        np.testing.assert_allclose(_weights(direct), _weights(relabelled), atol=1e-7)

    def test_asset_mismatch_is_refused(self):
        """Different labels or a different number of assets are refused at build time."""
        relabelled = risk.ScenarioRiskModel(STRESSED[0].scenarios, assets=("a", "b", "c", "e"))
        with pytest.raises(ValueError, match="max_cvar: the scenario model's assets must match"):
            optimize(COV, GOAL, [*BUDGET, relabelled.max_cvar(0.1)])
        fewer = risk.ScenarioRiskModel(STRESSED[0].scenarios[:, :3], assets=ASSETS[:3])
        with pytest.raises(ValueError, match="max_average_cvar: the scenario model's assets must match"):
            optimize(COV, GOAL, [*BUDGET, risk.ScenarioRiskModel.max_average_cvar([fewer], 0.1)])

    def test_other_limits_from_a_different_model_are_still_refused(self):
        """Covariance limits, and the other scenario limits, stay bound to the optimised model."""
        other = risk.SampleCovariance(COV.covariance(), assets=ASSETS)
        with pytest.raises(ValueError, match="max_volatility was created by a different risk model"):
            optimize(COV, GOAL, [*BUDGET, other.max_volatility(0.2)])
        with pytest.raises(ValueError, match="max_mad was created by a different risk model"):
            optimize(COV, GOAL, [*BUDGET, STRESSED[0].max_mad(0.2)])

    def test_infeasible_cap_is_named(self, mosek_license):
        """A cap below every portfolio's CVaR is reported as conflicting with the budget."""
        cap = STRESSED[0].max_cvar(-1.0, LEVEL)
        with pytest.raises(OptimizationError) as caught:
            optimize(COV, GOAL, [*BUDGET, cap])
        assert any(item is cap for item in caught.value.conflicting)


class TestAverageCVaR:
    """``max_average_cvar`` caps ``sum_k c_k CVaR_k`` over several scenario sets."""

    @pytest.mark.parametrize("coefficients", [None, [0.5, 0.2, 0.9]])
    def test_binds_and_matches_custom(self, coefficients, mosek_license):
        """The realised weighted sum equals the limit, and the weights match the hand-written LPs."""
        c = np.full(3, 1.0 / 3) if coefficients is None else np.array(coefficients)
        free = _free()
        limit = 0.8 * risk.ScenarioRiskModel.average_cvar(STRESSED, free, LEVEL, coefficients)
        cap = risk.ScenarioRiskModel.max_average_cvar(STRESSED, limit, LEVEL, coefficients)
        result = optimize(COV, GOAL, [*BUDGET, cap])
        realised = risk.ScenarioRiskModel.average_cvar(STRESSED, result.weights, LEVEL, coefficients)
        assert realised == pytest.approx(limit, abs=1e-6)
        reference = optimize(COV, GOAL, [*BUDGET, _custom_cvar(STRESSED, list(c), limit)])
        np.testing.assert_allclose(_weights(result), _weights(reference), atol=1e-6)
        assert result.shadow_prices[repr(cap)] > 0

    def test_basel_charge(self, mosek_license):
        """Both terms of the Basel III charge: one stressed set and the scaled sum over the rest."""
        free = _free()
        multiplier = 3.0
        coefficients = np.full(2, multiplier / 2)
        first = 0.9 * STRESSED[0].cvar(free, LEVEL)
        second = 0.9 * risk.ScenarioRiskModel.average_cvar(STRESSED[1:], free, LEVEL, coefficients)
        caps = [
            STRESSED[0].max_cvar(first, LEVEL),
            risk.ScenarioRiskModel.max_average_cvar(STRESSED[1:], second, LEVEL, coefficients),
        ]
        result = optimize(COV, GOAL, [*BUDGET, *caps])
        assert STRESSED[0].cvar(result.weights, LEVEL) <= first + 1e-6
        assert risk.ScenarioRiskModel.average_cvar(STRESSED[1:], result.weights, LEVEL, coefficients) <= second + 1e-6
        assert set(result.shadow_prices) >= {repr(item) for item in caps}

    def test_frontier(self, mosek_license):
        """The caps hold at every point of a frontier."""
        free = _free()
        limit = 0.8 * risk.ScenarioRiskModel.average_cvar(STRESSED, free, LEVEL)
        cap = risk.ScenarioRiskModel.max_average_cvar(STRESSED, limit, LEVEL)
        points = frontier(COV, GOAL, [*BUDGET, cap], risk_aversions=[0.5, 2.0, 8.0])
        for point in points:
            assert risk.ScenarioRiskModel.average_cvar(STRESSED, point.weights, LEVEL) <= limit + 1e-6

    def test_multiperiod(self, mosek_license):
        """Each period of a plan builds the stressed rows on its own weights."""
        free = _free()
        limit = 0.8 * STRESSED[0].cvar(free, LEVEL)
        cap = risk.ScenarioRiskModel.max_average_cvar(STRESSED[:1], limit, LEVEL)
        periods = [multiperiod.Period(COV, GOAL, [*BUDGET, cap]) for _ in range(2)]
        plan = multiperiod.optimize(periods)
        single = optimize(COV, GOAL, [*BUDGET, cap])
        for period in plan.periods:
            np.testing.assert_allclose(_weights(period), _weights(single), atol=1e-6)
