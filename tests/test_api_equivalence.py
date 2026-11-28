"""The high-level API reproduces the two cone-level examples exactly."""

from __future__ import annotations

import numpy as np
import pytest
from api_data import factor_data

from pymosek import cash_neutral_factor_portfolio, constraint, long_only_markowitz, objective, optimize, risk

pytestmark = pytest.mark.usefixtures("mosek_license")


@pytest.mark.parametrize("risk_aversion", [0.5, 5.0, 50.0])
def test_long_only_markowitz_twin(risk_aversion: float) -> None:
    """SampleCovariance + MeanVariance + LongOnly + FullyInvested == long_only_markowitz."""
    data = factor_data(seed=2, n=10)
    model = risk.FactorRiskModel(data["exposures"], data["factor_covariance"], data["specific_variance"])
    covariance = model.covariance()
    mean = data["mean"]

    new = optimize(
        risk.SampleCovariance(covariance),
        objective.MeanVariance(mean, risk_aversion),
        [constraint.LongOnly(), constraint.FullyInvested()],
    )
    old = long_only_markowitz(mean.to_numpy(), covariance.to_numpy(), risk_aversion)

    np.testing.assert_allclose(new.weights.to_numpy(), old, atol=1e-3)
    assert new.expected_return == pytest.approx(float(mean.to_numpy() @ old), abs=1e-6)


@pytest.mark.parametrize("max_volatility", [0.05, 0.10, 1.0])
def test_cash_neutral_factor_twin(max_volatility: float) -> None:
    """FactorRiskModel + MaximizeReturn + CashNeutral + MaxLeverage + max_volatility == the old function."""
    data = factor_data(seed=3, n=15)
    model = risk.FactorRiskModel(data["exposures"], data["factor_covariance"], data["specific_variance"])
    mean = data["mean"]

    new = optimize(
        model,
        objective.MaximizeReturn(mean),
        [constraint.CashNeutral(), constraint.MaxLeverage(5), model.max_volatility(max_volatility)],
    )
    old = cash_neutral_factor_portfolio(
        mean.to_numpy(),
        data["exposures"].to_numpy(),
        data["factor_covariance"].to_numpy(),
        data["specific_variance"].to_numpy(),
        max_volatility=max_volatility,
    )

    np.testing.assert_allclose(new.weights.to_numpy(), old, atol=1e-3)
    assert new.expected_return == pytest.approx(float(mean.to_numpy() @ old), rel=1e-6)
    assert new.volatility == pytest.approx(model.volatility(old), abs=1e-6)
