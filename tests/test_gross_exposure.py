"""Tests for ``constraint.GrossExposure``: exact or minimum ``sum(|w|)`` (Modeling Cookbook 9.1.7)."""

from __future__ import annotations

from itertools import product

import mosek.fusion as mf
import numpy as np
import pytest
from api_data import sample_model, values

from mofinopt import OptimizationError, PortfolioResult, constraint, multiperiod, objective, optimize, risk

#: MOSEK stops a mixed-integer search within a relative gap of 1e-4 by default.
MIO_GAP = 1e-4

#: Bounds used by the solver tests: every weight in [-BOUND, BOUND], so big-M = BOUND.
BOUND = 0.6

#: A part whose binary is "off" may still be big-M x mioTolAbsRelaxInt (1e-5) away from
#: zero (#100). Each asset can then hold a little of the other side, which makes
#: ``sum(|w|)`` fall short of ``sum(long + short)`` by up to 2 * BOUND * 1e-5 per asset.
INTEGRALITY_NOISE = 1e-5


def gross_tolerance(n: int) -> float:
    """How far the solved ``sum(|w|)`` may sit from the target: integrality noise plus solver tolerance."""
    return 2 * n * BOUND * INTEGRALITY_NOISE + 1e-7


def mean_variance(model: risk.SampleCovariance, mean: dict, result: PortfolioResult, risk_aversion: float) -> float:
    """The mean-variance objective ``mu' w - (gamma / 2) w' Sigma w`` of a result."""
    w = values(result.weights)
    return float(values(mean) @ w - 0.5 * risk_aversion * model.variance(w))


def presolve_off(context: constraint.FusionContext) -> None:
    """Switch MOSEK's presolve off for a reference solve (see the brute-force test)."""
    context.model.setSolverParam("presolveUse", "off")


def long_short() -> list[constraint.Constraint]:
    """Fully invested, every weight in ``[-BOUND, BOUND]``."""
    return [constraint.FullyInvested(), constraint.PositionBounds(-BOUND, BOUND)]


class TestCallSite:
    """Validation where the constraint is written; no license needed."""

    def test_value_alone_is_exact(self) -> None:
        """``GrossExposure(1.6)`` keeps the value and no band."""
        limit = constraint.GrossExposure(1.6)
        assert (limit.value, limit.minimum, limit.maximum) == (1.6, None, None)

    def test_value_and_band_are_exclusive(self) -> None:
        """A value with a minimum or maximum is ambiguous."""
        with pytest.raises(ValueError, match="not both"):
            constraint.GrossExposure(1.6, minimum=1.5)
        with pytest.raises(ValueError, match="not both"):
            constraint.GrossExposure(1.6, maximum=2.0)

    def test_needs_value_or_minimum(self) -> None:
        """Nothing at all, or only a maximum (that is MaxLeverage), fails."""
        with pytest.raises(ValueError, match=r"give value or minimum$"):
            constraint.GrossExposure()
        with pytest.raises(ValueError, match="use MaxLeverage"):
            constraint.GrossExposure(maximum=2.0)

    @pytest.mark.parametrize("name", ["value", "minimum", "maximum"])
    @pytest.mark.parametrize("limit", [0.0, -1.0, float("inf"), float("nan")])
    def test_limits_are_finite_and_positive(self, name: str, limit: float) -> None:
        """Zero, negative, infinite and NaN limits fail, naming the argument."""
        arguments = {name: limit} if name != "maximum" else {"minimum": 1.0, "maximum": limit}
        with pytest.raises(ValueError, match=f"{name} must be finite and positive"):
            constraint.GrossExposure(**arguments)

    def test_minimum_not_above_maximum(self) -> None:
        """An empty band fails."""
        with pytest.raises(ValueError, match=r"minimum 2\.0 is above maximum 1\.5"):
            constraint.GrossExposure(minimum=2.0, maximum=1.5)


@pytest.mark.usefixtures("mosek_license")
class TestSolve:
    """Solved portfolios: the gross exposure is real, and optimal against brute force."""

    def test_exact_gross_exposure_is_held_by_the_weights(self) -> None:
        """Minimum variance wants little leverage; 130/30 forces sum(|w|) = 1.6 in the weights themselves.

        Without the binaries, the cheapest way to meet ``sum(long + short) = 1.6`` is to hold
        both sides of one asset, which leaves ``sum(|w|)`` well below 1.6. So the realised
        gross exposure equal to the target shows no asset holds both parts.
        """
        model, _ = sample_model(n=6)
        unconstrained = optimize(model, objective.MinimizeRisk(), long_short())
        assert np.sum(np.abs(values(unconstrained.weights))) < 1.5
        result = optimize(model, objective.MinimizeRisk(), [*long_short(), constraint.GrossExposure(1.6)])
        w = values(result.weights)
        assert np.sum(np.abs(w)) == pytest.approx(1.6, abs=gross_tolerance(6))
        assert np.sum(w[w > 0]) == pytest.approx(1.3, abs=gross_tolerance(6))
        assert result.mip_gap is not None

    @pytest.mark.parametrize("seed", range(8))
    @pytest.mark.parametrize("value", [1.4, 2.0])
    def test_exact_target_holds_across_problems(self, seed: int, value: float) -> None:
        """Regression for MOSEK 11.2.9: an exact target written as sum(long + short) came back broken.

        Its mixed-integer optimizer called solutions optimal that missed this row by up to 0.6
        in most random problems; the form GrossExposure uses holds in every one of them.
        """
        model, mean = sample_model(seed=seed, n=6)
        for goal in (objective.MinimizeRisk(), objective.MeanVariance(mean, 5.0)):
            result = optimize(model, goal, [*long_short(), constraint.GrossExposure(value)])
            assert np.sum(np.abs(values(result.weights))) == pytest.approx(value, abs=gross_tolerance(6))

    @pytest.mark.parametrize("seed", range(4))
    @pytest.mark.parametrize("value", [1.4, 1.6, 2.0])
    def test_matches_brute_force_over_sign_patterns(self, seed: int, value: float) -> None:
        """The mixed-integer optimum equals the best of all 2^n orthants, each solved continuously.

        In an orthant whose signs are all equal, the gross exposure row is parallel to the
        budget row, and MOSEK 11.2.9's presolve calls that infeasible pair optimal. So the
        orthants are solved with presolve off, and any answer off the target is rejected.
        """
        n = 5
        model, mean = sample_model(seed=seed, n=n)
        goal = objective.MeanVariance(mean, 5.0)
        result = optimize(model, goal, [*long_short(), constraint.GrossExposure(value)])
        best = -np.inf
        for signs in product((1.0, -1.0), repeat=n):
            s = np.array(signs)
            orthant = constraint.PositionBounds(np.where(s > 0, 0.0, -BOUND), np.where(s > 0, BOUND, 0.0))
            budget = [constraint.FullyInvested(), orthant, constraint.Custom(presolve_off)]
            try:
                point = optimize(model, goal, [*budget, constraint.GrossExposure(value)])
            except OptimizationError:
                continue
            if abs(np.sum(np.abs(values(point.weights))) - value) <= 1e-6:
                best = max(best, mean_variance(model, mean, point, 5.0))
        assert np.isfinite(best)
        assert mean_variance(model, mean, result, 5.0) == pytest.approx(best, rel=MIO_GAP, abs=1e-7)

    def test_minimum_is_a_floor(self) -> None:
        """``minimum=1.6`` holds at least 1.6 gross; a low-leverage optimum is pushed up to it."""
        model, _ = sample_model(n=6)
        result = optimize(model, objective.MinimizeRisk(), [*long_short(), constraint.GrossExposure(minimum=1.6)])
        assert np.sum(np.abs(values(result.weights))) >= 1.6 - gross_tolerance(6)

    def test_band_upper_side_binds(self) -> None:
        """Maximising return levers up as far as the band's maximum allows."""
        model, mean = sample_model(n=6)
        result = optimize(
            model,
            objective.MaximizeReturn(mean),
            [*long_short(), constraint.GrossExposure(minimum=1.2, maximum=1.8)],
        )
        gross = np.sum(np.abs(values(result.weights)))
        assert 1.2 - gross_tolerance(6) <= gross <= 1.8 + 1e-7

    def test_sign_fixed_bounds_need_no_binaries(self) -> None:
        """With every sign fixed by bounds the model is continuous and equals the linear constraint ``s'w = value``."""
        model, mean = sample_model(n=6)
        signs = np.array([1.0, 1.0, 1.0, 1.0, -1.0, -1.0])
        orthant = constraint.PositionBounds(np.where(signs > 0, 0.0, -BOUND), np.where(signs > 0, BOUND, 0.0))
        goal = objective.MeanVariance(mean, 5.0)
        budget = [constraint.FullyInvested(), orthant]
        result = optimize(model, goal, [*budget, constraint.GrossExposure(1.6)])
        assert result.mip_gap is None

        def linear(context: constraint.FusionContext) -> None:
            """The continuous model: ``signs' w = 1.6``."""
            context.model.constraint(mf.Expr.dot(signs, context.weights), mf.Domain.equalsTo(1.6))

        reference = optimize(model, goal, [*budget, constraint.Custom(linear)])
        np.testing.assert_allclose(values(result.weights), values(reference.weights), atol=1e-9)
        assert mean_variance(model, mean, result, 5.0) == pytest.approx(
            mean_variance(model, mean, reference, 5.0), rel=1e-9
        )

    def test_long_only_needs_no_upper_bound(self) -> None:
        """LongOnly alone fixes every sign, so no finite upper bound (no big-M) is needed."""
        model, mean = sample_model(n=4)
        result = optimize(
            model,
            objective.MeanVariance(mean),
            [constraint.LongOnly(), constraint.Budget(1.0), constraint.GrossExposure(1.0)],
        )
        assert result.mip_gap is None
        assert np.sum(np.abs(values(result.weights))) == pytest.approx(1.0, abs=1e-7)

    @pytest.mark.parametrize(
        "bounds",
        [[constraint.FullyInvested()], [constraint.PositionBounds(upper=0.5), constraint.MaxLeverage(2.0)]],
    )
    def test_needs_finite_bounds(self, bounds: list[constraint.Constraint]) -> None:
        """Signs not fixed and a bound missing: the same error as MaxPositions."""
        model, mean = sample_model(n=4)
        with pytest.raises(ValueError, match="GrossExposure needs a finite lower and upper bound on every weight"):
            optimize(model, objective.MeanVariance(mean), [*bounds, constraint.GrossExposure(1.6)])

    def test_shares_binaries_with_max_positions(self) -> None:
        """With MaxPositions too, both constraints hold on the same binaries."""
        model, _ = sample_model(n=6)
        result = optimize(
            model,
            objective.MinimizeRisk(),
            [*long_short(), constraint.GrossExposure(1.6), constraint.MaxPositions(4)],
        )
        w = values(result.weights)
        assert np.sum(np.abs(w) > 2 * BOUND * INTEGRALITY_NOISE) <= 4
        assert np.sum(np.abs(w)) == pytest.approx(1.6, abs=gross_tolerance(6))

    def test_every_period_of_a_plan(self) -> None:
        """In a multi-period plan each period holds its own gross exposure."""
        model, mean = sample_model(n=5)
        period = multiperiod.Period(
            model, objective.MeanVariance(mean, 5.0), [*long_short(), constraint.GrossExposure(1.6)]
        )
        plan = multiperiod.optimize([period, period, period], initial_weights=np.full(5, 0.2))
        for result in plan.periods:
            assert np.sum(np.abs(values(result.weights))) == pytest.approx(1.6, abs=gross_tolerance(5))
