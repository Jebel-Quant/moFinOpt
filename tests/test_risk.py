"""Tests for pymosek.risk: evaluation, validation and the risk-model limits."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from api_data import factor_data, factor_model, sample_model

from pymosek import constraint, objective, optimize, risk


class TestEvaluation:
    """Risk numbers for a given portfolio; no license needed."""

    def test_factor_covariance_matches_formula(self) -> None:
        """covariance() is B F B' + diag(d), labelled by ticker."""
        data = factor_data()
        model, _ = factor_model()
        b, f, d = data["exposures"], data["factor_covariance"], data["specific_variance"]
        expected = b.to_numpy() @ f.to_numpy() @ b.to_numpy().T + np.diag(d.to_numpy())

        np.testing.assert_allclose(model.covariance().to_numpy(), expected)
        assert list(model.covariance().index) == list(b.index)

    @pytest.mark.parametrize("make", [factor_model, sample_model])
    def test_variance_and_volatility_match_dense(self, make: object) -> None:
        """variance() and volatility() agree with w' Sigma w for both models."""
        model, _ = make()  # type: ignore[operator]
        w = pd.Series(np.linspace(-1, 1, model.n_assets), index=model.assets)
        expected = float(w @ model.covariance() @ w)

        assert model.variance(w) == pytest.approx(expected)
        assert model.volatility(w) == pytest.approx(np.sqrt(expected))

    def test_weights_are_matched_by_label(self) -> None:
        """A reordered weight Series gives the same risk."""
        model, _ = factor_model()
        w = pd.Series(np.arange(model.n_assets, dtype=float), index=model.assets)

        assert model.variance(w.iloc[::-1]) == pytest.approx(model.variance(w))

    def test_factor_exposures(self) -> None:
        """factor_exposures() is B' w, labelled by factor."""
        data = factor_data()
        model, _ = factor_model()
        w = np.ones(model.n_assets)

        exposures = model.factor_exposures(w)
        np.testing.assert_allclose(exposures.to_numpy(), data["exposures"].to_numpy().T @ w)
        assert list(exposures.index) == ["market", "value", "momentum"]

    def test_arrays_get_default_labels(self) -> None:
        """Numpy inputs are labelled 0..n-1."""
        model = risk.FactorRiskModel(np.ones((3, 1)), [[0.01]], [0.01, 0.02, 0.03])

        assert list(model.assets) == [0, 1, 2]
        assert list(model.factors) == [0]

    def test_factor_covariance_aligned_by_factor_name(self) -> None:
        """A factor covariance with permuted labels is reordered to the exposures' factors."""
        data = factor_data()
        shuffled = data["factor_covariance"].loc[["momentum", "market", "value"], ["momentum", "market", "value"]]
        a = risk.FactorRiskModel(data["exposures"], data["factor_covariance"], data["specific_variance"])
        b = risk.FactorRiskModel(data["exposures"], shuffled, data["specific_variance"])

        np.testing.assert_allclose(a.covariance(), b.covariance())


class TestValidation:
    """Input checks; no license needed."""

    def test_sample_covariance_labels_must_agree(self) -> None:
        """Rows and columns must carry the same tickers."""
        with pytest.raises(ValueError, match="same labels"):
            risk.SampleCovariance(pd.DataFrame(np.eye(2), index=["a", "b"], columns=["a", "c"]))

    @pytest.mark.parametrize("matrix", [np.ones(3), np.ones((2, 3)), np.zeros((0, 0))])
    def test_sample_covariance_must_be_square(self, matrix: np.ndarray) -> None:
        """Non-square or empty matrices are rejected."""
        with pytest.raises(ValueError, match="square"):
            risk.SampleCovariance(matrix)

    def test_sample_covariance_must_be_psd(self) -> None:
        """Indefinite matrices are rejected."""
        with pytest.raises(ValueError, match="positive semi-definite"):
            risk.SampleCovariance([[1.0, 2.0], [2.0, 1.0]])

    def test_asset_labels_must_be_unique(self) -> None:
        """Duplicate tickers are rejected."""
        with pytest.raises(ValueError, match="unique"):
            risk.SampleCovariance(pd.DataFrame(np.eye(2), index=["a", "a"], columns=["a", "a"]))

    def test_factor_labels_must_be_unique(self) -> None:
        """Duplicate factor names are rejected."""
        with pytest.raises(ValueError, match="factor labels"):
            risk.FactorRiskModel(pd.DataFrame(np.ones((2, 2)), columns=["m", "m"]), np.eye(2), [0.1, 0.1])

    def test_exposures_shape(self) -> None:
        """Exposures must be a non-empty matrix."""
        with pytest.raises(ValueError, match="exposures"):
            risk.FactorRiskModel(np.ones(3), [[0.01]], [0.01, 0.01, 0.01])

    def test_factor_covariance_shape(self) -> None:
        """F must be k x k."""
        with pytest.raises(ValueError, match="factor_covariance must have shape"):
            risk.FactorRiskModel(np.ones((3, 1)), np.eye(2), [0.01, 0.01, 0.01])

    def test_factor_covariance_labels(self) -> None:
        """A labelled F must contain every factor of the exposures."""
        data = factor_data()
        with pytest.raises(ValueError, match="factor_covariance labels"):
            risk.FactorRiskModel(data["exposures"], data["factor_covariance"].iloc[:2, :2], data["specific_variance"])

    def test_specific_variance_labels(self) -> None:
        """Specific variances are matched by ticker."""
        data = factor_data()
        with pytest.raises(ValueError, match="missing"):
            risk.FactorRiskModel(data["exposures"], data["factor_covariance"], data["specific_variance"].iloc[1:])

    def test_specific_variance_non_negative(self) -> None:
        """Negative specific variance is rejected."""
        with pytest.raises(ValueError, match="non-negative"):
            risk.FactorRiskModel(np.ones((2, 1)), [[0.01]], [0.01, -0.01])

    @pytest.mark.parametrize("limit", [0.0, -0.1, float("nan")])
    def test_max_volatility_positive(self, limit: float) -> None:
        """The volatility cap must be positive, checked at the call."""
        model, _ = sample_model()
        with pytest.raises(ValueError, match="max_volatility"):
            model.max_volatility(limit)

    def test_exposure_bounds_unknown_factor(self) -> None:
        """Unknown factor names fail at the call, listing the model's factors."""
        model, _ = factor_model()
        with pytest.raises(ValueError, match="unknown factors"):
            model.exposure_bounds({"beta": (0, 0)})

    @pytest.mark.parametrize("bound", [(None, None), (0.2, 0.1), (float("nan"), 0.1)])
    def test_exposure_bounds_invalid(self, bound: tuple[float | None, float | None]) -> None:
        """Open, inverted or NaN bounds are rejected."""
        model, _ = factor_model()
        with pytest.raises(ValueError, match="exposure_bounds"):
            model.exposure_bounds({"market": bound})

    def test_exposure_bounds_empty(self) -> None:
        """At least one factor must be bounded."""
        model, _ = factor_model()
        with pytest.raises(ValueError, match="at least one factor"):
            model.exposure_bounds({})

    def test_sample_covariance_has_no_exposure_bounds(self) -> None:
        """Exposure bounds only exist on factor models."""
        model, _ = sample_model()
        assert not hasattr(model, "exposure_bounds")

    def test_reprs(self) -> None:
        """Risk limits print like the call that made them."""
        model, _ = factor_model()
        assert repr(model.max_volatility(0.1)) == "FactorRiskModel.max_volatility(0.1)"
        assert repr(model.exposure_bounds({"market": (0, 0)})) == "FactorRiskModel.exposure_bounds({'market': (0, 0)})"


@pytest.mark.usefixtures("mosek_license")
class TestLimits:
    """The risk model's limits in an optimisation; they need a MOSEK license."""

    @pytest.mark.parametrize("make", [factor_model, sample_model])
    def test_max_volatility_binds(self, make: object) -> None:
        """Maximising return uses the full risk budget."""
        model, mean = make()  # type: ignore[operator]
        result = optimize(model, objective.MaximizeReturn(mean), [constraint.CashNeutral(), model.max_volatility(0.05)])

        assert result.volatility == pytest.approx(0.05, abs=1e-6)

    def test_market_neutral(self) -> None:
        """exposure_bounds({"market": (0, 0)}) gives zero market exposure."""
        model, mean = factor_model()
        result = optimize(
            model,
            objective.MaximizeReturn(mean),
            [constraint.CashNeutral(), model.max_volatility(0.10), model.exposure_bounds({"market": (0, 0)})],
        )

        assert result.factor_exposures is not None
        assert result.factor_exposures["market"] == pytest.approx(0.0, abs=1e-7)

    def test_one_sided_exposure_bounds(self) -> None:
        """Open-ended bounds hold on the bounded side."""
        model, mean = factor_model()
        result = optimize(
            model,
            objective.MaximizeReturn(mean),
            [
                constraint.CashNeutral(),
                model.max_volatility(0.10),
                model.exposure_bounds({"value": (0.05, None), "momentum": (None, -0.05)}),
            ],
        )

        assert result.factor_exposures is not None
        assert result.factor_exposures["value"] >= 0.05 - 1e-7
        assert result.factor_exposures["momentum"] <= -0.05 + 1e-7

    def test_limit_from_other_model_is_refused(self) -> None:
        """A risk limit only applies to the model that created it."""
        model, mean = factor_model()
        other, _ = factor_model(seed=1)
        with pytest.raises(ValueError, match="different risk model"):
            optimize(model, objective.MaximizeReturn(mean), [constraint.CashNeutral(), other.max_volatility(0.1)])

    def test_exposure_bounds_from_other_model_are_refused(self) -> None:
        """Exposure bounds only apply to the model that created them."""
        model, mean = factor_model()
        other, _ = factor_model(seed=1)
        with pytest.raises(ValueError, match="different risk model"):
            optimize(
                model,
                objective.MaximizeReturn(mean),
                [model.max_volatility(0.1), other.exposure_bounds({"market": (0, 0)})],
            )
