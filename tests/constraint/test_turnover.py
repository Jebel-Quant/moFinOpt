# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Tests for current holdings (``optimize(..., initial_weights=...)``) and MaxTurnover."""

from __future__ import annotations

import numpy as np
import pytest
from api_data import sample_model, values

from mofinopt import constraint, objective, optimize

LONG_ONLY = [constraint.LongOnly(), constraint.FullyInvested()]


def equal_weights(assets: tuple) -> dict:
    """An equally weighted, fully invested portfolio over ``assets``."""
    return dict.fromkeys(assets, 1 / len(assets))


class TestCallSite:
    """Construction and input checks; no license needed."""

    def test_repr(self) -> None:
        """MaxTurnover prints as written."""
        assert repr(constraint.MaxTurnover(0.2)) == "MaxTurnover(limit=0.2)"

    @pytest.mark.parametrize("limit", [-0.1, float("nan")])
    def test_limit_non_negative(self, limit: float) -> None:
        """Negative and NaN limits fail at the call site; zero is allowed."""
        constraint.MaxTurnover(0)
        with pytest.raises(ValueError, match="MaxTurnover"):
            constraint.MaxTurnover(limit)

    def test_needs_initial_weights(self) -> None:
        """Without current holdings the error says how to pass them."""
        model, _ = sample_model()
        with pytest.raises(ValueError, match="initial_weights="):
            optimize(model, objective.MinimizeRisk(), [constraint.MaxTurnover(0.1)])

    def test_initial_weights_must_match_assets(self) -> None:
        """Current holdings are aligned by label like every per-asset input."""
        model, _ = sample_model()
        with pytest.raises(ValueError, match="initial_weights"):
            optimize(model, objective.MinimizeRisk(), initial_weights={"ZZZ": 1.0})


@pytest.mark.usefixtures("mosek_license")
class TestSolve:
    """Turnover inside an optimisation; needs a MOSEK license."""

    def test_zero_turnover_keeps_holdings(self) -> None:
        """MaxTurnover(0) returns the current portfolio."""
        model, mean = sample_model()
        x0 = equal_weights(model.assets)
        result = optimize(
            model,
            objective.MeanVariance(mean, 1.0),
            [*LONG_ONLY, constraint.MaxTurnover(0)],
            initial_weights=x0,
        )

        np.testing.assert_allclose(values(result.weights), values(x0), atol=1e-6)
        assert result.turnover == pytest.approx(0.0, abs=1e-6)

    def test_loose_limit_matches_unconstrained(self) -> None:
        """A limit that cannot bind changes nothing."""
        model, mean = sample_model()
        x0 = equal_weights(model.assets)
        free = optimize(model, objective.MeanVariance(mean, 5.0), LONG_ONLY)
        loose = optimize(
            model,
            objective.MeanVariance(mean, 5.0),
            [*LONG_ONLY, constraint.MaxTurnover(10.0)],
            initial_weights=x0,
        )

        np.testing.assert_allclose(values(loose.weights), values(free.weights), atol=1e-4)

    def test_limit_binds(self) -> None:
        """A tight limit is met exactly and reported in the result."""
        model, mean = sample_model()
        x0 = equal_weights(model.assets)
        free = optimize(model, objective.MeanVariance(mean, 5.0), LONG_ONLY, initial_weights=x0)
        assert free.turnover is not None
        assert free.turnover > 0.2

        capped = optimize(
            model,
            objective.MeanVariance(mean, 5.0),
            [*LONG_ONLY, constraint.MaxTurnover(0.2)],
            initial_weights=x0,
        )

        assert capped.turnover == pytest.approx(0.2, abs=1e-6)
        assert float(np.abs(values(capped.weights) - values(x0)).sum()) == pytest.approx(0.2, abs=1e-6)

    def test_initial_weights_as_array(self) -> None:
        """An array of holdings in asset order works too."""
        model, mean = sample_model()
        x0 = np.full(model.n_assets, 1 / model.n_assets)
        result = optimize(
            model,
            objective.MeanVariance(mean, 1.0),
            [*LONG_ONLY, constraint.MaxTurnover(0)],
            initial_weights=x0,
        )

        np.testing.assert_allclose(values(result.weights), x0, atol=1e-6)

    def test_no_initial_weights_no_turnover(self) -> None:
        """Turnover is only reported when current holdings were given."""
        model, _ = sample_model()
        assert optimize(model, objective.MinimizeRisk(), [constraint.FullyInvested()]).turnover is None
