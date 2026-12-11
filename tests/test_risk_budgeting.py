"""Tests for ``pymosek.risk_budgeting`` and ``RiskModel.risk_contributions`` (cookbook ch. 9)."""

from __future__ import annotations

import numpy as np
import pytest

from pymosek import OptimizationError, estimate, risk, risk_budgeting
from pymosek.optimizer import _polish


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
        with pytest.raises(TypeError, match=r"risk_model must be a pymosek\.risk model"):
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
    assert np.array_equal(_polish(covariance, np.array([0.5, 0.5]), start), start)
