# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""NaN and infinite inputs are refused by name, before MOSEK sees them (#208, #225)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from mofinopt import constraint, objective, optimize, risk

ASSETS = ["a", "b", "c"]
SCENARIOS = 0.02 * np.random.default_rng(0).normal(size=(40, 3))
MODEL = risk.ScenarioRiskModel(SCENARIOS, assets=ASSETS)
BUDGET = [constraint.LongOnly(), constraint.FullyInvested()]

OBJECTIVES = {
    "MaximizeReturn": objective.MaximizeReturn,
    "MeanVariance": lambda mu: objective.MeanVariance(mu, 1.0),
    "MeanVolatility": lambda mu: objective.MeanVolatility(mu, 1.0),
    "MaximizeSharpe": lambda mu: objective.MaximizeSharpe(mu, 0.0),
    "MeanCVaR": lambda mu: objective.MeanCVaR(mu, 1.0),
    "MeanSemiDeviation": lambda mu: objective.MeanSemiDeviation(mu, 1.0),
    "MeanMAD": lambda mu: objective.MeanMAD(mu, 1.0),
    "MeanAlphaShortfall": lambda mu: objective.MeanAlphaShortfall(mu, 1.0),
    "MeanLowerPartialMoment": lambda mu: objective.MeanLowerPartialMoment(mu, 1.0),
}


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("name", OBJECTIVES)
def test_objectives_refuse_expected_returns(name: str, bad: float) -> None:
    """The error names the argument, the value and the asset."""
    goal = OBJECTIVES[name]({"a": 0.1, "b": bad, "c": 0.05})
    with pytest.raises(ValueError, match=rf"^expected_returns must be finite, got {bad} for 'b'$"):
        optimize(MODEL, goal, BUDGET)


@pytest.mark.parametrize("values", [{"a": 0.1, "b": 0.05, "c": np.nan}, [0.1, 0.05, np.nan]])
def test_min_return_refuses_expected_returns(values: Any) -> None:
    """A mapping and a positional array are both checked."""
    with pytest.raises(ValueError, match=r"^MinReturn\.expected_returns must be finite, got nan for 'c'$"):
        optimize(MODEL, objective.MinimizeRisk(), [*BUDGET, constraint.MinReturn(values, 0.05)])


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_initial_weights_are_refused(bad: float) -> None:
    """Holdings are checked, whether or not a constraint uses them."""
    with pytest.raises(ValueError, match=rf"^initial_weights must be finite, got {bad} for 'a'$"):
        optimize(MODEL, objective.MinimizeRisk(), BUDGET, initial_weights={"a": bad, "b": 0.5, "c": 0.5})


def test_infinite_bounds_still_leave_a_side_open(mosek_license: None) -> None:
    """Per-asset bounds may be infinite: only expected returns and holdings are checked."""
    bounds = constraint.PositionBounds(upper={"a": np.inf, "b": 0.2, "c": np.inf})
    result = optimize(MODEL, objective.MinimizeRisk(), [*BUDGET, bounds])
    assert result.weights["b"] <= 0.2 + 1e-6


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("name", ["exposures", "factor_covariance", "specific_variance"])
def test_factor_model_refuses_its_inputs(name: str, bad: float) -> None:
    """One bad entry in any of the three inputs is refused when the model is created."""
    inputs = {
        "exposures": np.array([[1.0, 0.2], [0.8, -0.1], [1.1, 0.3]]),
        "factor_covariance": np.diag([0.04, 0.01]),
        "specific_variance": np.array([0.02, 0.03, 0.01]),
    }
    inputs[name].flat[0] = bad
    with pytest.raises(ValueError, match=rf"^{name} must be finite \(no NaN or infinity\)$"):
        risk.FactorRiskModel(**inputs)
