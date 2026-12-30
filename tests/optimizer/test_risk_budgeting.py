# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Tests for ``mofinopt.risk_budgeting`` and ``RiskModel.risk_contributions`` (cookbook ch. 9)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from mofinopt import OptimizationError, estimate, risk, risk_budgeting
from mofinopt._newton import polish_weights


def _weights(result) -> np.ndarray:
    """The result's weights as an array in asset order."""
    return np.array(list(result.weights.values()))


def _shares(model: risk.RiskModel, w: np.ndarray) -> np.ndarray:
    """Variance contributions ``w_i (Sigma w)_i``, normalised to sum to one."""
    contributions = w * (model.covariance() @ w)
    return contributions / contributions.sum()


def _dense(n: int, seed: int) -> np.ndarray:
    """A random, well-conditioned covariance matrix with mixed-sign correlations."""
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, n))
    return a @ a.T / n + 0.01 * np.eye(n)


class TestRiskContributions:
    """The Euler decomposition reported by every risk model."""

    def test_contributions_add_up_to_the_volatility(self) -> None:
        """``sum_i w_i (Sigma w)_i / vol = vol`` for any weights."""
        model = risk.SampleCovariance(_dense(5, 1), assets=list("abcde"))
        w = np.array([0.3, -0.1, 0.4, 0.2, 0.2])
        contributions = model.risk_contributions(w)
        assert list(contributions) == list("abcde")
        assert sum(contributions.values()) == pytest.approx(model.volatility(w), rel=1e-12)

    def test_zero_portfolio_contributes_nothing(self) -> None:
        """No division by a zero volatility."""
        model = risk.SampleCovariance(np.eye(2))
        assert model.risk_contributions([0.0, 0.0]) == {0: 0.0, 1: 0.0}

    def test_factor_model_matches_its_covariance(self) -> None:
        """A factor model decomposes its implied covariance."""
        model = risk.FactorRiskModel(np.array([[1.0], [0.5], [-0.2]]), [[0.04]], [0.01, 0.02, 0.03])
        w = np.array([0.5, 0.3, 0.2])
        expected = w * (model.covariance() @ w) / model.volatility(w)
        assert np.allclose(list(model.risk_contributions(w).values()), expected, rtol=1e-12)


class TestCallSite:
    """Arguments are checked before MOSEK is involved."""

    def test_rejects_a_non_model(self) -> None:
        """The first argument must be a risk model."""
        with pytest.raises(TypeError, match=r"risk_model must be a mofinopt\.risk model"):
            risk_budgeting(np.eye(2))  # type: ignore[arg-type]

    @pytest.mark.parametrize("budgets", [[1.0, 0.0], [1.0, -1.0], [1.0, np.inf], [np.nan, 1.0]])
    def test_rejects_non_positive_budgets(self, budgets: list[float]) -> None:
        """Every budget must be positive and finite."""
        with pytest.raises(ValueError, match="every budget must be positive and finite"):
            risk_budgeting(risk.SampleCovariance(np.eye(2)), budgets)

    def test_rejects_budgets_for_other_assets(self) -> None:
        """Labelled budgets must name exactly the model's assets."""
        with pytest.raises(ValueError, match="budgets"):
            risk_budgeting(risk.SampleCovariance(np.eye(2), assets=["a", "b"]), {"a": 1.0, "c": 1.0})


@pytest.mark.usefixtures("mosek_license")
class TestSolve:
    """Solutions checked against the closed form and against their own contributions."""

    def test_diagonal_covariance_has_the_closed_form(self) -> None:
        """Uncorrelated assets: ``w_i`` is proportional to ``sqrt(b_i) / sigma_i``."""
        sigma = np.array([0.1, 0.2, 0.3, 0.4])
        budgets = np.array([1.0, 2.0, 3.0, 4.0])
        result = risk_budgeting(risk.SampleCovariance(np.diag(sigma**2)), budgets)
        expected = np.sqrt(budgets) / sigma
        assert np.allclose(_weights(result), expected / expected.sum(), rtol=1e-9)

    def test_risk_parity_by_default(self) -> None:
        """Without budgets every asset contributes the same share."""
        model = risk.SampleCovariance(_dense(8, 2))
        result = risk_budgeting(model)
        w = _weights(result)
        assert np.all(w > 0)
        assert w.sum() == pytest.approx(1.0, abs=1e-12)
        assert np.allclose(_shares(model, w), 1 / 8, rtol=1e-9)

    def test_contributions_follow_labelled_budgets(self) -> None:
        """Mapping budgets are aligned by label; only their proportions matter."""
        model = risk.SampleCovariance(_dense(4, 3), assets=["a", "b", "c", "d"])
        budgets = {"d": 40.0, "c": 30.0, "b": 20.0, "a": 10.0}
        result = risk_budgeting(model, budgets)
        assert np.allclose(_shares(model, _weights(result)), [0.1, 0.2, 0.3, 0.4], rtol=1e-9)

    def test_result_statistics(self) -> None:
        """Volatility and exposures are those of the normalised weights."""
        model = risk.SampleCovariance(_dense(3, 4))
        result = risk_budgeting(model)
        w = _weights(result)
        assert result.volatility == pytest.approx(model.volatility(w), rel=1e-12)
        assert result.net_exposure == pytest.approx(1.0, abs=1e-12)
        assert result.gross_leverage == pytest.approx(1.0, abs=1e-12)
        assert result.expected_return is None
        assert result.factor_exposures is None

    def test_factor_model(self) -> None:
        """Works through ``_risk_vector``, without forming the covariance in the solver."""
        rng = np.random.default_rng(5)
        returns = rng.normal(size=(200, 2)) @ rng.normal(size=(2, 10)) * 0.01 + rng.normal(size=(200, 10)) * 0.01
        model = estimate.pca_factor_model(returns, 2)
        budgets = np.linspace(1.0, 2.0, 10)
        result = risk_budgeting(model, budgets)
        assert result.factor_exposures is not None
        assert np.allclose(_shares(model, _weights(result)), budgets / budgets.sum(), rtol=1e-9)

    def test_daily_scale_covariance(self) -> None:
        """Small variances (daily returns) give large raw weights; the result is still normalised."""
        model = risk.SampleCovariance(_dense(5, 6) * 1e-4)
        result = risk_budgeting(model)
        assert np.allclose(_shares(model, _weights(result)), 0.2, rtol=1e-9)

    def test_zero_variance_asset_has_no_solution(self) -> None:
        """A riskless asset would need an infinite weight to reach its budget."""
        with pytest.raises(OptimizationError, match="No optimal portfolio"):
            risk_budgeting(risk.SampleCovariance(np.diag([0.04, 0.0])))

    def test_zero_covariance_has_no_solution(self) -> None:
        """Without any risk the log term pushes every weight to infinity."""
        with pytest.raises(OptimizationError, match="No optimal portfolio"):
            risk_budgeting(risk.SampleCovariance(np.zeros((2, 2))))


def test_polish_keeps_weights_positive() -> None:
    """A Newton step that would push a weight to zero or below is not taken."""
    covariance = np.array([[1.266, 1.372], [1.372, 1.894]])
    start = np.array([0.264, 2.02])
    assert np.array_equal(polish_weights(covariance, np.array([0.5, 0.5]), start), start)


class TestSignsCallSite:
    """``signs`` is checked before MOSEK is involved."""

    @pytest.mark.parametrize("signs", [[1.0, 0.0], [1.0, 2.0], [-1.0, np.nan]])
    def test_rejects_signs_other_than_plus_minus_one(self, signs: list[float]) -> None:
        """Each sign is +1 or -1."""
        with pytest.raises(ValueError, match=r"every sign must be \+1 or -1"):
            risk_budgeting(risk.SampleCovariance(np.eye(2)), signs=signs)

    def test_rejects_signs_for_other_assets(self) -> None:
        """Labelled signs must name exactly the model's assets."""
        with pytest.raises(ValueError, match="signs"):
            risk_budgeting(risk.SampleCovariance(np.eye(2), assets=["a", "b"]), signs={"a": 1.0, "c": -1.0})

    def test_rejects_an_unknown_string(self) -> None:
        """The only string is ``"auto"``."""
        with pytest.raises(ValueError, match="signs must be None, 'auto'"):
            risk_budgeting(risk.SampleCovariance(np.eye(2)), signs="long")  # type: ignore[arg-type]

    def test_auto_needs_a_positive_definite_covariance(self) -> None:
        """The big-M bound divides by the smallest eigenvalue."""
        with pytest.raises(ValueError, match="positive definite"):
            risk_budgeting(risk.SampleCovariance(np.ones((2, 2))), signs="auto")


@pytest.mark.usefixtures("mosek_license")
class TestLongShort:
    """Budgets in a given orthant (cookbook 9.3.2) and the mixed-integer choice of orthant (9.3.3)."""

    def test_diagonal_covariance_has_the_signed_closed_form(self) -> None:
        """Uncorrelated assets: ``w_i = s_i sqrt(b_i) / sigma_i``, scaled to gross exposure one."""
        sigma = np.array([0.1, 0.2, 0.3, 0.4])
        budgets = np.array([1.0, 2.0, 3.0, 4.0])
        signs = np.array([1.0, -1.0, -1.0, 1.0])
        result = risk_budgeting(risk.SampleCovariance(np.diag(sigma**2)), budgets, signs=signs)
        expected = signs * np.sqrt(budgets) / sigma
        assert np.allclose(_weights(result), expected / np.abs(expected).sum(), rtol=1e-9)

    @pytest.mark.parametrize("seed", [2, 3, 4])
    def test_contributions_follow_the_budgets_in_the_orthant(self, seed: int) -> None:
        """Every weight keeps its sign and contributes its budget; gross exposure is one."""
        model = risk.SampleCovariance(_dense(6, seed))
        budgets = np.arange(1.0, 7.0)
        signs = np.array([1.0, -1.0, 1.0, -1.0, -1.0, 1.0])
        w = _weights(risk_budgeting(model, budgets, signs=signs))
        assert np.array_equal(np.sign(w), signs)
        assert np.abs(w).sum() == pytest.approx(1.0, abs=1e-12)
        assert np.allclose(_shares(model, w), budgets / budgets.sum(), rtol=1e-9)

    def test_all_long_signs_give_the_long_only_portfolio(self) -> None:
        """``signs`` of all +1 is the default problem."""
        model = risk.SampleCovariance(_dense(5, 7))
        budgets = np.linspace(1.0, 3.0, 5)
        signed = _weights(risk_budgeting(model, budgets, signs=np.ones(5)))
        assert np.allclose(signed, _weights(risk_budgeting(model, budgets)), rtol=1e-9)

    def test_labelled_signs_are_aligned(self) -> None:
        """Mapping signs are matched to the assets by label."""
        model = risk.SampleCovariance(_dense(3, 8), assets=["a", "b", "c"])
        result = risk_budgeting(model, signs={"c": 1.0, "a": -1.0, "b": 1.0})
        w = _weights(result)
        assert np.array_equal(np.sign(w), [-1.0, 1.0, 1.0])
        assert result.gross_leverage == pytest.approx(1.0, abs=1e-12)
        assert np.allclose(_shares(model, w), 1 / 3, rtol=1e-9)

    @pytest.mark.parametrize("seed", [1, 2])
    def test_auto_picks_the_best_orthant(self, seed: int) -> None:
        """The mixed-integer result is the orthant solution with the lowest objective, by brute force.

        At the solution of any orthant ``w' Sigma w = sum(b)``; scaled to that variance, the
        objective is ``-b' log|w|``. The first asset is long, which removes the ``w``/``-w`` twin.
        """
        n = 5
        model = risk.SampleCovariance(_dense(n, seed))
        budgets = np.arange(1.0, n + 1.0) / np.arange(1.0, n + 1.0).sum()

        def objective(w: np.ndarray) -> float:
            """``-b' log|w|`` at unit volatility."""
            return float(-budgets @ np.log(np.abs(w / model.volatility(w))))

        candidates = [
            _weights(risk_budgeting(model, budgets, signs=np.array((1.0, *rest))))
            for rest in itertools.product([1.0, -1.0], repeat=n - 1)
        ]
        values = sorted(objective(w) for w in candidates)
        assert values[1] - values[0] > 1e-2  # a clear winner
        best = min(candidates, key=objective)
        auto = _weights(risk_budgeting(model, budgets, signs="auto"))
        assert auto[0] > 0
        assert np.allclose(auto, best, rtol=1e-9, atol=1e-12)
        assert np.allclose(_shares(model, auto), budgets, rtol=1e-9)
