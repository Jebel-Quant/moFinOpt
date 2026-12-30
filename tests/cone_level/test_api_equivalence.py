# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""The high-level API reproduces the two cone-level examples exactly."""

from __future__ import annotations

import numpy as np
import pytest
from api_data import build_factor_model, factor_data, values

from mofinopt import cash_neutral_factor_portfolio, constraint, long_only_markowitz, objective, optimize, risk

pytestmark = pytest.mark.usefixtures("mosek_license")


@pytest.mark.parametrize("risk_aversion", [0.5, 5.0, 50.0])
def test_long_only_markowitz_twin(risk_aversion: float) -> None:
    """SampleCovariance + MeanVariance + LongOnly + FullyInvested == long_only_markowitz."""
    data = factor_data(seed=2, n=10)
    covariance = build_factor_model(data).covariance()
    mean = data["mean"]

    new = optimize(
        risk.SampleCovariance(covariance, assets=data["assets"]),
        objective.MeanVariance(mean, risk_aversion),
        [constraint.LongOnly(), constraint.FullyInvested()],
    )
    old = long_only_markowitz(values(mean), covariance, risk_aversion)

    np.testing.assert_allclose(values(new.weights), old, atol=1e-3)
    assert new.expected_return == pytest.approx(float(values(mean) @ old), abs=1e-6)


@pytest.mark.parametrize("max_volatility", [0.05, 0.10, 1.0])
def test_cash_neutral_factor_twin(max_volatility: float) -> None:
    """FactorRiskModel + MaximizeReturn + CashNeutral + MaxLeverage + max_volatility == the old function."""
    data = factor_data(seed=3, n=15)
    model = build_factor_model(data)
    mean = data["mean"]

    new = optimize(
        model,
        objective.MaximizeReturn(mean),
        [constraint.CashNeutral(), constraint.MaxLeverage(5), model.max_volatility(max_volatility)],
    )
    old = cash_neutral_factor_portfolio(
        values(mean),
        data["exposures"],
        data["factor_covariance"],
        values(data["specific_variance"]),
        max_volatility=max_volatility,
    )

    np.testing.assert_allclose(values(new.weights), old, atol=1e-3)
    assert new.expected_return == pytest.approx(float(values(mean) @ old), rel=1e-6)
    assert new.volatility == pytest.approx(model.volatility(old), abs=1e-6)
