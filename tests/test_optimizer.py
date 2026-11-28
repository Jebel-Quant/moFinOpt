"""Tests for pymosek.optimize: inputs, labels, results and failures."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from api_data import factor_model, sample_model

from pymosek import OptimizationError, constraint, objective, optimize, risk


class TestArguments:
    """Type checks; no license needed (they fail before solving)."""

    def test_risk_model_type(self) -> None:
        """A raw matrix is not a risk model."""
        with pytest.raises(TypeError, match="risk_model"):
            optimize(np.eye(2), objective.MinimizeRisk())  # type: ignore[arg-type]

    def test_objective_type(self) -> None:
        """A raw vector is not an objective."""
        model, mean = sample_model()
        with pytest.raises(TypeError, match="objective"):
            optimize(model, mean)  # type: ignore[arg-type]

    def test_constraint_type(self) -> None:
        """Only constraint objects are accepted."""
        model, _ = sample_model()
        with pytest.raises(TypeError, match="constraints"):
            optimize(model, objective.MinimizeRisk(), ["long only"])  # type: ignore[list-item]

    def test_expected_returns_must_match_assets(self) -> None:
        """Missing and unexpected tickers are both named."""
        model, mean = sample_model()
        wrong = mean.rename(index={mean.index[0]: "ZZZ"})
        with pytest.raises(ValueError, match=r"missing .*unexpected"):
            optimize(model, objective.MaximizeReturn(wrong), [model.max_volatility(0.1)])

    def test_expected_returns_array_length(self) -> None:
        """Arrays need one entry per asset."""
        model, _ = sample_model()
        with pytest.raises(ValueError, match="one entry per asset"):
            optimize(model, objective.MaximizeReturn([0.1, 0.2]), [model.max_volatility(0.1)])


@pytest.mark.usefixtures("mosek_license")
class TestSolve:
    """End-to-end behaviour; needs a MOSEK license."""

    def test_result_statistics(self) -> None:
        """The result's statistics agree with the weights."""
        model, mean = factor_model()
        result = optimize(model, objective.MaximizeReturn(mean), [constraint.CashNeutral(), model.max_volatility(0.10)])
        w = result.weights

        assert list(w.index) == list(model.assets)
        assert result.expected_return == pytest.approx(float(mean @ w))
        assert result.volatility == pytest.approx(model.volatility(w))
        assert result.gross_leverage == pytest.approx(float(w.abs().sum()))
        assert result.net_exposure == pytest.approx(float(w.sum()))
        assert result.factor_exposures is not None
        pd.testing.assert_series_equal(result.factor_exposures, model.factor_exposures(w))

    def test_sample_model_has_no_factor_exposures(self) -> None:
        """factor_exposures is None for a sample covariance."""
        model, _ = sample_model()
        assert optimize(model, objective.MinimizeRisk(), [constraint.FullyInvested()]).factor_exposures is None

    def test_labels_matched_regardless_of_order(self) -> None:
        """Shuffled expected returns give the same portfolio."""
        model, mean = sample_model()
        constraints = [constraint.LongOnly(), constraint.FullyInvested()]
        a = optimize(model, objective.MeanVariance(mean, 5.0), constraints)
        b = optimize(model, objective.MeanVariance(mean.iloc[::-1], 5.0), constraints)

        pd.testing.assert_series_equal(a.weights, b.weights, atol=1e-8)

    def test_numpy_inputs(self) -> None:
        """Plain arrays work and give 0..n-1 labels."""
        model = risk.SampleCovariance(np.diag([0.04, 0.09, 0.16]))
        result = optimize(model, objective.MinimizeRisk(), [constraint.FullyInvested()])

        assert list(result.weights.index) == [0, 1, 2]
        inverse = 1 / np.array([0.04, 0.09, 0.16])
        np.testing.assert_allclose(result.weights.to_numpy(), inverse / inverse.sum(), atol=1e-6)

    def test_infeasible(self) -> None:
        """Contradictory constraints raise a readable OptimizationError."""
        model, mean = sample_model()
        with pytest.raises(OptimizationError, match="infeasible"):
            optimize(
                model,
                objective.MaximizeReturn(mean),
                [constraint.LongOnly(), constraint.CashNeutral(), constraint.Budget(1.0)],
            )

    def test_unbounded(self) -> None:
        """Maximising return without a limit explains what is missing."""
        model, mean = sample_model()
        with pytest.raises(OptimizationError, match="unbounded"):
            optimize(model, objective.MaximizeReturn(mean), [constraint.CashNeutral()])
