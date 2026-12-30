# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Tests for estimate.entropy_pooling and its views (#150)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mofinopt import constraint, estimate, objective, optimize, risk
from mofinopt.estimate import _views


def _scenarios(t: int = 250, seed: int = 0) -> np.ndarray:
    """Simulated returns of three assets."""
    return np.random.default_rng(seed).normal([0.01, 0.005, 0.0], [0.05, 0.03, 0.02], size=(t, 3))


def _closed_form(returns: np.ndarray, prior: np.ndarray, target: float) -> np.ndarray:
    """``q ∝ p exp(lambda r)`` with ``lambda`` found by bisection so that ``q' r = target`` (Meucci 2008)."""

    def tilted(lam: float) -> np.ndarray:
        """The prior exponentially tilted by ``lam``."""
        logits = np.log(prior) + lam * returns
        q = np.exp(logits - logits.max())
        return q / q.sum()

    lo, hi = -1e3, 1e3
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if tilted(mid) @ returns < target:
            lo = mid
        else:
            hi = mid
    return tilted(0.5 * (lo + hi))


class TestViews:
    """The view helpers check their arguments and build rows from the scenarios."""

    def test_reprs(self) -> None:
        """Views read like the calls that made them."""
        assert repr(estimate.mean_view("A", ">=", 0.01)) == "mean_view('A', '>=', 0.01)"
        assert repr(estimate.variance_view("A", 0.002, 0.01)) == "variance_view('A', 0.002, mean=0.01, relation='==')"
        mask = np.array([True, False, True])
        assert repr(estimate.probability_view(mask, "<=", 0.1)) == "probability_view(<2 of 3 scenarios>, '<=', 0.1)"

    @pytest.mark.parametrize(
        ("make", "match"),
        [
            (lambda: estimate.mean_view(0, "=", 0.1), "relation must be one of"),
            (lambda: estimate.mean_view(0, "==", float("nan")), "value must be finite"),
            (lambda: estimate.variance_view(0, -0.1, 0.0), "value must be non-negative"),
            (lambda: estimate.variance_view(0, 0.1, float("inf")), "value must be finite"),
            (lambda: estimate.probability_view([1, 0], "==", 0.5), "mask must be a one-dimensional boolean array"),
        ],
    )
    def test_rejects_bad_arguments(self, make: object, match: str) -> None:
        """Bad relations, values and masks fail at the call."""
        with pytest.raises(ValueError, match=match):
            make()  # type: ignore[operator]

    def test_unknown_asset(self) -> None:
        """A view on an asset the scenarios do not have names it."""
        with pytest.raises(ValueError, match="mean_view: unknown asset 'Z'"):
            estimate.entropy_pooling(_scenarios(), views=[estimate.mean_view("Z", "==", 0.0)], assets="ABC")

    def test_mask_length(self) -> None:
        """A probability view needs one entry per scenario."""
        with pytest.raises(ValueError, match="mask has 3 entries for 250 scenarios"):
            estimate.entropy_pooling(_scenarios(), views=[estimate.probability_view(np.ones(3, bool), "==", 0.5)])

    @pytest.mark.parametrize(
        ("view", "error", "match"),
        [
            ("mean", TypeError, r"views\[0\] must be a View or a \(coefficients, relation, value\) tuple"),
            ((np.ones(4), "==", 1.0), ValueError, r"views\[0\] must give 250 finite coefficients"),
            ((np.ones(250), "!=", 1.0), ValueError, "relation must be one of"),
            ((np.ones(250), "==", float("inf")), ValueError, "value must be finite"),
        ],
    )
    def test_rejects_bad_rows(self, view: object, error: type[Exception], match: str) -> None:
        """Rows must be tuples of finite coefficients, one per scenario, a relation and a finite value."""
        with pytest.raises(error, match=match):
            estimate.entropy_pooling(_scenarios(), views=[view])  # type: ignore[list-item]


class TestInputs:
    """Scenarios and prior probabilities are checked."""

    @pytest.mark.parametrize("scenarios", [np.ones(5), np.empty((0, 2)), np.array([[np.nan, 1.0]])])
    def test_scenarios(self, scenarios: np.ndarray) -> None:
        """Scenarios must be a finite, non-empty matrix."""
        with pytest.raises(ValueError, match="scenarios must be a finite, non-empty T x n matrix"):
            estimate.entropy_pooling(scenarios, views=[])

    @pytest.mark.parametrize("prior", [np.full(250, 0.5), -np.full(250, 1 / 250), np.ones(3) / 3])
    def test_prior(self, prior: np.ndarray) -> None:
        """The prior must be T probabilities adding up to one."""
        with pytest.raises(ValueError, match="prior_probabilities must be 250 non-negative numbers"):
            estimate.entropy_pooling(_scenarios(), prior, views=[])

    def test_no_views_returns_the_prior(self) -> None:
        """Without views the posterior is the prior and nothing is solved."""
        prior = np.random.default_rng(1).dirichlet(np.ones(250))
        model = estimate.entropy_pooling(_scenarios(), prior, views=[])
        assert np.array_equal(model.probabilities, prior)
        assert np.array_equal(model.prior_probabilities, prior)
        assert model.relative_entropy == pytest.approx(0.0, abs=1e-15)
        multipliers = model.view_multipliers
        assert multipliers is not None
        assert multipliers.shape == (0,)

    def test_dataframe_lends_its_columns(self) -> None:
        """A DataFrame's columns become the assets, and views name them."""
        frame = pd.DataFrame(_scenarios(), columns=["x", "y", "z"])
        model = estimate.entropy_pooling(frame, views=[])
        assert model.assets == ("x", "y", "z")
        assert isinstance(model, risk.ScenarioRiskModel)


@pytest.mark.usefixtures("mosek_license")
class TestPosterior:
    """The posterior satisfies the views and matches the closed form."""

    def test_single_mean_view_matches_the_closed_form(self) -> None:
        """One mean view: q ∝ p exp(lambda r) (Meucci 2008), here with an uneven prior."""
        r = _scenarios()
        prior = np.random.default_rng(2).dirichlet(np.full(250, 5.0))
        model = estimate.entropy_pooling(r, prior, views=[estimate.mean_view(0, "==", 0.02)])
        assert np.allclose(model.probabilities, _closed_form(r[:, 0], prior, 0.02), atol=1e-10, rtol=0)
        q = model.probabilities
        assert model.relative_entropy == pytest.approx(float(q @ np.log(q / prior)), abs=1e-14)

    def test_equality_views_hold_to_1e_8(self) -> None:
        """Means, a variance around a fixed mean and an event probability, all held exactly."""
        r = _scenarios()
        crash = r[:, 2] < -0.02
        views = [
            estimate.mean_view(0, "==", 0.02),
            estimate.mean_view(1, "==", 0.0),
            estimate.variance_view(1, 0.0012, 0.0),
            estimate.probability_view(crash, "==", 0.3),
        ]
        q = estimate.entropy_pooling(r, views=views).probabilities
        assert abs(q @ r[:, 0] - 0.02) < 1e-8
        assert abs(q @ r[:, 1]) < 1e-8
        assert abs(q @ r[:, 1] ** 2 - 0.0012) < 1e-8
        assert abs(q[crash].sum() - 0.3) < 1e-8
        assert abs(q.sum() - 1.0) < 1e-12
        assert (q >= 0).all()

    def test_inequality_views(self) -> None:
        """A binding inequality acts like an equality; a slack one leaves the posterior alone."""
        r = _scenarios()
        binding = estimate.entropy_pooling(r, views=[estimate.mean_view(0, ">=", 0.02)]).probabilities
        equal = estimate.entropy_pooling(r, views=[estimate.mean_view(0, "==", 0.02)]).probabilities
        assert np.allclose(binding, equal, atol=1e-9)
        slack = estimate.entropy_pooling(r, views=[estimate.mean_view(0, "<=", 0.5)])
        assert np.allclose(slack.probabilities, 1 / 250, atol=1e-15)
        upper = estimate.entropy_pooling(r, views=[estimate.mean_view(0, "<=", 0.0)]).probabilities
        assert upper @ r[:, 0] <= 1e-12

    def test_rows_match_the_helpers(self) -> None:
        """A raw (coefficients, relation, value) row is the same view as the helper."""
        r = _scenarios()
        helper = estimate.entropy_pooling(r, views=[estimate.mean_view(1, "==", 0.01)]).probabilities
        row = estimate.entropy_pooling(r, views=[(r[:, 1], "==", 0.01)]).probabilities
        assert np.allclose(helper, row, atol=1e-12)

    def test_zero_prior_scenarios_stay_zero(self) -> None:
        """A scenario the prior rules out stays ruled out."""
        r = _scenarios()
        prior = np.full(250, 1 / 200)
        prior[:50] = 0.0
        q = estimate.entropy_pooling(r, prior, views=[estimate.mean_view(0, "==", 0.015)]).probabilities
        assert (q[:50] == 0).all()
        assert abs(q @ r[:, 0] - 0.015) < 1e-8

    def test_the_posterior_is_a_scenario_model(self) -> None:
        """The result goes straight into optimize, with its views priced into the scenarios."""
        r = _scenarios()
        model = estimate.entropy_pooling(r, views=[estimate.mean_view("C", "==", 0.03)], assets="ABC")
        result = optimize(model, objective.MinimizeCVaR(0.9), [constraint.FullyInvested(), constraint.LongOnly()])
        assert result.status == "optimal"
        assert model.expected_returns()["C"] == pytest.approx(0.03, abs=1e-8)

    def test_infeasible_views_are_named(self) -> None:
        """Contradictory views raise and name a smallest conflicting set, leaving the innocent one out."""
        r = _scenarios()
        views = [
            estimate.mean_view(0, ">=", 0.03),
            estimate.mean_view(1, "==", 0.0),
            estimate.mean_view(0, "<=", 0.02),
        ]
        with pytest.raises(ValueError, match="no probabilities satisfy these views together") as caught:
            estimate.entropy_pooling(r, views=views)
        message = str(caught.value)
        assert "mean_view(0, '>=', 0.03)" in message
        assert "mean_view(0, '<=', 0.02)" in message
        assert "mean_view(1" not in message

    def test_a_view_beyond_every_scenario(self) -> None:
        """A mean above the best scenario is infeasible alone."""
        r = _scenarios()
        with pytest.raises(ValueError, match=r"\[mean_view\(0, '==', 1.0\)\]"):
            estimate.entropy_pooling(r, views=[estimate.mean_view(0, "==", 1.0), estimate.mean_view(1, "==", 0.0)])


def _tilt_residual(model: _views.PosteriorScenarios, rows: np.ndarray) -> float:
    """The spread of ``log(q / p) - a' lambda`` over the scenarios with positive prior (0 if the identity holds)."""
    multipliers = model.view_multipliers
    assert multipliers is not None
    p = model.prior_probabilities
    used = p > 0
    q = model.probabilities[used]
    return float(np.ptp(np.log(q / p[used]) - multipliers @ rows[:, used]))


@pytest.mark.usefixtures("mosek_license")
class TestMultipliers:
    """``view_multipliers``: ``q_s ∝ p_s exp(sum_k lambda_k a_{k,s})``, one multiplier per view (#182)."""

    def test_equality_views(self) -> None:
        """Several equality views of each kind: the tilt reproduces the posterior to 1e-8."""
        r = _scenarios()
        crash = r[:, 2] < -0.02
        views = [
            estimate.mean_view(0, "==", 0.02),
            estimate.mean_view(1, "==", 0.0),
            estimate.variance_view(1, 0.0012, 0.0),
            estimate.probability_view(crash, "==", 0.3),
        ]
        model = estimate.entropy_pooling(r, views=views)
        rows = np.vstack([r[:, 0], r[:, 1], r[:, 1] ** 2, crash.astype(float)])
        multipliers = model.view_multipliers
        assert multipliers is not None
        assert multipliers.shape == (4,)
        assert _tilt_residual(model, rows) < 1e-8
        # Raising the mean of asset 0 above its prior mean needs a positive tilt on it.
        assert multipliers[0] > 0

    def test_single_view_matches_the_closed_form(self) -> None:
        """One mean view: the multiplier is the ``lambda`` of the bisection in the closed form."""
        r = _scenarios()
        model = estimate.entropy_pooling(r, views=[estimate.mean_view(0, "==", 0.02)])
        multipliers = model.view_multipliers
        assert multipliers is not None
        q = _closed_form(r[:, 0], np.full(250, 1 / 250), 0.02)
        slope = np.polyfit(r[:, 0], np.log(q), 1)[0]
        assert multipliers[0] == pytest.approx(slope, rel=1e-8)

    def test_inequality_views(self) -> None:
        """Binding ``>=`` views get a multiplier >= 0, binding ``<=`` ones <= 0, slack ones exactly 0."""
        r = _scenarios()
        views = [
            estimate.mean_view(0, ">=", 0.02),
            estimate.mean_view(1, "<=", 0.0),
            estimate.mean_view(2, "<=", 0.5),
            estimate.mean_view(2, ">=", -0.5),
        ]
        model = estimate.entropy_pooling(r, views=views)
        multipliers = model.view_multipliers
        assert multipliers is not None
        assert multipliers[0] > 0
        assert multipliers[1] < 0
        assert multipliers[2:].tolist() == [0.0, 0.0]
        assert _tilt_residual(model, np.vstack([r.T, r[:, 2]])) < 1e-8

    def test_only_slack_views(self) -> None:
        """No view binds: the posterior is the prior and every multiplier is 0."""
        model = estimate.entropy_pooling(_scenarios(), views=[estimate.mean_view(0, "<=", 0.5)])
        multipliers = model.view_multipliers
        assert multipliers is not None
        assert multipliers.tolist() == [0.0]

    def test_zero_prior_scenarios(self) -> None:
        """Scenarios the prior rules out stay at zero; the identity holds on the others."""
        r = _scenarios()
        prior = np.full(250, 1 / 200)
        prior[:50] = 0.0
        model = estimate.entropy_pooling(r, prior, views=[estimate.mean_view(0, "==", 0.015)])
        assert (model.probabilities[:50] == 0).all()
        assert _tilt_residual(model, r[:, :1].T) < 1e-8

    def test_minimum_entropy_sdf(self) -> None:
        """Zero mean excess returns: ``M_s ∝ exp(theta' R_s)`` prices every asset (Ghosh, Julliard and Taylor 2016)."""
        r = _scenarios()
        model = estimate.entropy_pooling(r, views=[estimate.mean_view(a, "==", 0.0) for a in range(3)])
        theta = model.view_multipliers
        assert theta is not None
        sdf = np.exp(r @ theta)
        sdf /= sdf.mean()
        assert np.allclose(sdf / 250, model.probabilities, atol=1e-12, rtol=0)
        assert np.abs(sdf @ r / 250).max() < 1e-12
        # The SDF is the information portfolio's gross return, decreasing in the asset
        # with the highest premium.
        assert theta[0] < 0

    def test_a_copy(self) -> None:
        """Changing the returned array leaves the model alone."""
        model = estimate.entropy_pooling(_scenarios(), views=[estimate.mean_view(0, "==", 0.02)])
        multipliers = model.view_multipliers
        assert multipliers is not None
        multipliers[0] = 1e9
        assert model.view_multipliers[0] != 1e9  # type: ignore[index]

    def test_when_the_polish_fails(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Without a Newton step the multipliers fit the solver's posterior by least squares."""
        monkeypatch.setattr(_views, "_POLISH_STEPS", 0)
        r = _scenarios()
        model = estimate.entropy_pooling(r, views=[estimate.mean_view(0, "==", 0.02), estimate.mean_view(1, "<=", 0.5)])
        multipliers = model.view_multipliers
        assert multipliers is not None
        assert multipliers[1] == 0.0
        q = model.probabilities
        assert multipliers[0] == pytest.approx(np.polyfit(r[:, 0], np.log(q), 1)[0], abs=1e-12)
        assert _tilt_residual(model, r[:, :2].T) < 1e-4

    def test_none_when_the_posterior_has_zeros(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A solver posterior with a zero has no logarithm, so no multipliers."""
        r = _scenarios(t=4)
        solved = np.array([0.0, 0.5, 0.25, 0.25])
        monkeypatch.setattr(_views, "_solve", lambda prior, rows, views: solved)
        model = estimate.entropy_pooling(r, views=[estimate.mean_view(0, "==", float(solved @ r[:, 0]))])
        assert model.view_multipliers is None
        assert np.array_equal(model.probabilities, solved)


class TestPolish:
    """The Newton polish keeps the solver's answer when it cannot improve on it."""

    def test_keeps_a_posterior_with_zeros(self) -> None:
        """A posterior with a zero has no logarithm to fit."""
        q = np.array([0.0, 0.5, 0.5])
        rows = np.array([[1.0, 2.0, 3.0]])
        view = estimate.mean_view(0, "==", 2.5)
        polished, multipliers = _views._polish(q, np.full(3, 1 / 3), rows, [view])
        assert polished is q
        assert multipliers is None

    def test_without_binding_views_gives_the_prior(self) -> None:
        """Only slack inequalities: the exact posterior is the prior."""
        q = np.array([0.25, 0.25, 0.5])
        prior = np.array([0.2, 0.3, 0.5])
        rows = np.array([[1.0, 2.0, 3.0]])
        view = estimate.mean_view(0, "<=", 10.0)
        polished, multipliers = _views._polish(q, prior, rows, [view])
        assert np.allclose(polished, prior, atol=1e-15)
        assert multipliers is not None
        assert multipliers.tolist() == [0.0]

    def test_keeps_a_posterior_when_newton_fails(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Without enough Newton steps the solver's answer stands."""
        monkeypatch.setattr(_views, "_POLISH_STEPS", 0)
        q = np.array([0.2, 0.3, 0.5])
        rows = np.array([[1.0, 2.0, 3.0]])
        view = estimate.mean_view(0, "==", 2.3)
        polished, multipliers = _views._polish(q, np.full(3, 1 / 3), rows, [view])
        assert polished is q
        # The least-squares multiplier of log(q / p) on the view's coefficients.
        fit = np.polyfit(rows[0], np.log(q * 3), 1)[0]
        assert multipliers is not None
        assert multipliers == pytest.approx([fit], abs=1e-12)

    def test_keeps_a_posterior_when_a_slack_view_would_break(self) -> None:
        """If sharpening the binding views pushes a slack view across its bound, the solver's answer stands."""
        q = np.array([0.2, 0.3, 0.5])
        rows = np.array([[1.0, 2.0, 3.0], [1.0, 0.0, 0.0]])
        views = [estimate.mean_view(0, "==", 2.3), estimate.mean_view(1, ">=", 0.25)]
        polished, multipliers = _views._polish(q, np.full(3, 1 / 3), rows, views)
        assert polished is q
        assert multipliers is not None
        assert multipliers[1] == 0.0

    def test_polishes_a_rough_posterior(self) -> None:
        """A posterior a little off its view is moved onto it."""
        r = np.array([1.0, 2.0, 3.0])
        prior = np.full(3, 1 / 3)
        exact = _closed_form(r, prior, 2.3)
        rough = exact + np.array([1e-7, -2e-7, 1e-7])
        polished, multipliers = _views._polish(rough, prior, r[None, :], [estimate.mean_view(0, "==", 2.3)])
        assert abs(polished @ r - 2.3) < 1e-12
        assert multipliers is not None
        assert np.ptp(np.log(polished / prior) - multipliers[0] * r) < 1e-12
        lower, below = _views._polish(rough, prior, r[None, :], [estimate.mean_view(0, "<=", 2.3)])
        assert abs(lower @ r - 2.3) < 1e-12
        assert below is not None


@pytest.mark.usefixtures("mosek_license")
def test_solver_failure_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """A status that is neither optimal nor infeasible raises OptimizationError."""
    from mofinopt.errors import OptimizationError

    def stop_early(model: object) -> None:
        """Stop the solver before it finishes."""
        model.setSolverParam("intpntMaxIterations", 1)  # type: ignore[attr-defined]
        model.solve()  # type: ignore[attr-defined]

    monkeypatch.setattr(_views, "_run", stop_early)
    with pytest.raises(OptimizationError, match="entropy_pooling: the solver found no optimal posterior"):
        estimate.entropy_pooling(_scenarios(), views=[estimate.mean_view(0, "==", 0.02)])
