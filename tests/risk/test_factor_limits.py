# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Tests for the factor / specific split of FactorRiskModel risk and its separate limits."""

from __future__ import annotations

import numpy as np
import pytest
from api_data import factor_model, values

from mofinopt import constraint, objective, optimize


def base(model: object) -> list:
    """A cash-neutral book with a leverage cap and a loose total volatility limit."""
    return [constraint.CashNeutral(), constraint.MaxLeverage(3.0), model.max_volatility(0.2)]  # type: ignore[attr-defined]


class TestDecomposition:
    """The split of the volatility; no license needed."""

    def test_parts_add_up_in_variance(self) -> None:
        """Factor variance plus specific variance is the total variance."""
        model, _ = factor_model()
        rng = np.random.default_rng(1)
        for _ in range(5):
            w = rng.normal(size=model.n_assets)
            total = model.factor_volatility(w) ** 2 + model.specific_volatility(w) ** 2
            assert total == pytest.approx(model.variance(w), rel=1e-12)

    def test_by_label(self) -> None:
        """Weights given as a mapping are matched by label."""
        model, _ = factor_model()
        w = dict(zip(model.assets, np.linspace(-1, 1, model.n_assets), strict=True))
        reordered = dict(reversed(list(w.items())))
        assert model.factor_volatility(reordered) == pytest.approx(model.factor_volatility(values(w)))
        assert model.specific_volatility(reordered) == pytest.approx(model.specific_volatility(values(w)))

    def test_reprs(self) -> None:
        """The limits print like the calls that made them."""
        model, _ = factor_model()
        assert repr(model.max_factor_volatility(0.05)) == "FactorRiskModel.max_factor_volatility(0.05)"
        assert repr(model.max_specific_volatility(0.05)) == "FactorRiskModel.max_specific_volatility(0.05)"

    @pytest.mark.parametrize("limit", [0.0, -0.1, float("nan")])
    def test_limits_positive(self, limit: float) -> None:
        """Limits must be positive, and the message names the method."""
        model, _ = factor_model()
        with pytest.raises(ValueError, match="max_factor_volatility"):
            model.max_factor_volatility(limit)
        with pytest.raises(ValueError, match="max_specific_volatility"):
            model.max_specific_volatility(limit)

    def test_refuses_another_models_limit(self) -> None:
        """A limit made by one model cannot constrain another."""
        model, mean = factor_model()
        other, _ = factor_model(seed=1)
        for limit in (other.max_factor_volatility(0.05), other.max_specific_volatility(0.05)):
            with pytest.raises(ValueError, match="different risk model"):
                optimize(model, objective.MaximizeReturn(mean), [*base(model), limit])


@pytest.mark.usefixtures("mosek_license")
class TestSolve:
    """The limits inside an optimisation; they need a MOSEK license."""

    def test_factor_limit_binds(self) -> None:
        """Capping factor risk below its free level binds and leaves specific risk free."""
        model, mean = factor_model()
        free = optimize(model, objective.MaximizeReturn(mean), base(model))
        assert model.factor_volatility(free.weights) > 0.03

        capped = optimize(model, objective.MaximizeReturn(mean), [*base(model), model.max_factor_volatility(0.02)])

        assert model.factor_volatility(capped.weights) == pytest.approx(0.02, abs=1e-6)
        assert capped.expected_return < free.expected_return  # type: ignore[operator]

    def test_specific_limit_binds(self) -> None:
        """Capping specific risk below its free level binds."""
        model, mean = factor_model()
        free = optimize(model, objective.MaximizeReturn(mean), base(model))
        assert model.specific_volatility(free.weights) > 0.08

        capped = optimize(model, objective.MaximizeReturn(mean), [*base(model), model.max_specific_volatility(0.05)])

        assert model.specific_volatility(capped.weights) == pytest.approx(0.05, abs=1e-6)

    def test_loose_limits_change_nothing(self) -> None:
        """Limits above the free levels do not bind."""
        model, mean = factor_model()
        free = optimize(model, objective.MaximizeReturn(mean), base(model))
        loose = optimize(
            model,
            objective.MaximizeReturn(mean),
            [*base(model), model.max_factor_volatility(1.0), model.max_specific_volatility(1.0)],
        )

        np.testing.assert_allclose(values(loose.weights), values(free.weights), atol=1e-4)

    def test_both_limits_without_a_total_limit(self) -> None:
        """The cookbook's eq. 5.3: separate caps alone bound the total volatility."""
        model, mean = factor_model()
        result = optimize(
            model,
            objective.MaximizeReturn(mean),
            [
                constraint.CashNeutral(),
                model.max_factor_volatility(0.03),
                model.max_specific_volatility(0.04),
            ],
        )

        assert model.factor_volatility(result.weights) == pytest.approx(0.03, abs=1e-6)
        assert model.specific_volatility(result.weights) == pytest.approx(0.04, abs=1e-6)
        assert result.volatility == pytest.approx(0.05, abs=1e-6)  # sqrt(0.03^2 + 0.04^2)

    def test_factor_limit_with_exposure_bounds(self) -> None:
        """The limit shares the factor exposure variables with exposure_bounds."""
        model, mean = factor_model()
        result = optimize(
            model,
            objective.MaximizeReturn(mean),
            [*base(model), model.exposure_bounds({"market": (0, 0)}), model.max_factor_volatility(0.02)],
        )

        assert result.factor_exposures is not None
        assert result.factor_exposures["market"] == pytest.approx(0.0, abs=1e-7)
        assert model.factor_volatility(result.weights) <= 0.02 + 1e-6
