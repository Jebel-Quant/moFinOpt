# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Tests for penalty terms on objectives (``objective - penalty``, ``objective + penalty``)."""

from __future__ import annotations

import numpy as np
import pytest
from api_data import factor_model, sample_model, values

from mofinopt import constraint, objective, optimize

LONG_ONLY = [constraint.LongOnly(), constraint.FullyInvested()]


class TestCallSite:
    """Construction, operators and validation; no license needed."""

    @pytest.mark.parametrize("penalty", [objective.L1Penalty, objective.L2Penalty])
    @pytest.mark.parametrize("strength", [-0.1, float("nan"), float("inf")])
    def test_strength_checked(self, penalty: type, strength: float) -> None:
        """Strengths must be finite and non-negative; zero is allowed."""
        penalty(0.0)
        with pytest.raises(ValueError, match="strength"):
            penalty(strength)

    def test_subtract_from_maximised(self) -> None:
        """A maximised objective takes penalties with -, and they chain flat."""
        mean = [0.1, 0.2]
        l1, l2 = objective.L1Penalty(0.01), objective.L2Penalty(0.1)
        combined = objective.MeanVariance(mean, 2.0) - l1 - l2

        assert isinstance(combined, objective.Penalized)
        assert isinstance(combined.objective, objective.MeanVariance)
        assert combined.penalties == (l1, l2)
        assert combined.expected_returns is mean

    def test_add_to_minimised(self) -> None:
        """A minimised objective takes penalties with +."""
        l1 = objective.L1Penalty(0.01)
        combined = objective.MinimizeRisk() + l1

        assert combined.penalties == (l1,)
        assert combined.expected_returns is None

    def test_wrong_sign_is_explained(self) -> None:
        """Using - on a minimised objective (or + on a maximised one) says which to use."""
        with pytest.raises(TypeError, match=r"add a penalty with \+"):
            objective.MinimizeRisk() - objective.L1Penalty(0.01)
        with pytest.raises(TypeError, match="subtract a penalty with -"):
            objective.MaximizeReturn([0.1]) + objective.L1Penalty(0.01)

    def test_only_penalties_combine(self) -> None:
        """Numbers and other objectives are not penalties."""
        with pytest.raises(TypeError):
            objective.MinimizeRisk() + 1  # type: ignore[operator]
        with pytest.raises(TypeError):
            objective.MaximizeReturn([0.1]) - objective.MinimizeRisk()  # type: ignore[operator]

    def test_penalized_checks_its_parts(self) -> None:
        """Building Penalized directly still validates."""
        with pytest.raises(TypeError, match="objective"):
            objective.Penalized("risk", (objective.L1Penalty(0.1),))  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="penalties"):
            objective.Penalized(objective.MinimizeRisk(), ())


@pytest.mark.usefixtures("mosek_license")
class TestSolve:
    """Penalties inside an optimisation; they need a MOSEK license."""

    @pytest.mark.parametrize("penalty", [objective.L1Penalty(0.0), objective.L2Penalty(0.0)])
    def test_zero_strength_changes_nothing(self, penalty: objective.Penalty) -> None:
        """A zero-strength penalty reproduces the plain objective."""
        model, mean = sample_model()
        plain = optimize(model, objective.MeanVariance(mean, 5.0), LONG_ONLY)
        penalised = optimize(model, objective.MeanVariance(mean, 5.0) - penalty, LONG_ONLY)

        np.testing.assert_allclose(values(penalised.weights), values(plain.weights), atol=1e-4)
        assert penalised.expected_return == pytest.approx(plain.expected_return, abs=1e-5)

    def test_large_trading_cost_keeps_holdings(self) -> None:
        """An L1 penalty towards the current holdings, when large, stops all trading."""
        model, mean = sample_model()
        x0 = dict.fromkeys(model.assets, 1 / model.n_assets)
        result = optimize(
            model,
            objective.MeanVariance(mean, 1.0) - objective.L1Penalty(1.0, target=x0),
            LONG_ONLY,
            initial_weights=x0,
        )

        np.testing.assert_allclose(values(result.weights), values(x0), atol=1e-6)
        assert result.turnover == pytest.approx(0.0, abs=1e-5)

    def test_trading_cost_reduces_turnover(self) -> None:
        """A moderate trading cost trades less than no cost."""
        model, mean = sample_model()
        x0 = dict.fromkeys(model.assets, 1 / model.n_assets)
        free = optimize(model, objective.MeanVariance(mean, 5.0), LONG_ONLY, initial_weights=x0)
        costly = optimize(
            model,
            objective.MeanVariance(mean, 5.0) - objective.L1Penalty(0.002, target=x0),
            LONG_ONLY,
            initial_weights=x0,
        )

        assert free.turnover is not None
        assert costly.turnover is not None
        assert costly.turnover < free.turnover - 1e-3

    def test_l1_without_target_cuts_leverage(self) -> None:
        """Without a target, the L1 penalty charges gross leverage."""
        model, mean = factor_model()
        constraints = [constraint.CashNeutral(), model.max_volatility(0.10)]
        free = optimize(model, objective.MaximizeReturn(mean), [*constraints, constraint.MaxLeverage(5.0)])
        charged = optimize(model, objective.MaximizeReturn(mean) - objective.L1Penalty(0.005), constraints)

        assert charged.gross_leverage < free.gross_leverage - 1e-3

    def test_large_l2_spreads_weights(self) -> None:
        """A strong ridge penalty with full investment approaches equal weights."""
        model, mean = sample_model()
        n = model.n_assets
        result = optimize(
            model,
            objective.MeanVariance(mean, 1.0) - objective.L2Penalty(100.0),
            [constraint.FullyInvested()],
        )

        np.testing.assert_allclose(values(result.weights), np.full(n, 1 / n), atol=1e-3)

    def test_l2_pulls_towards_target(self) -> None:
        """An L2 penalty with a target, matched by label, pulls the portfolio to it."""
        model, _ = sample_model()
        target = dict.fromkeys(reversed(model.assets), 0.0)
        target[model.assets[0]] = 1.0
        result = optimize(
            model,
            objective.MinimizeRisk() + objective.L2Penalty(100.0, target=target),
            [constraint.FullyInvested()],
        )

        assert result.weights[model.assets[0]] > 0.99

    def test_minimise_risk_with_trading_cost(self) -> None:
        """MinimizeRisk + L1Penalty towards the holdings trades less than MinimizeRisk alone."""
        model, _ = sample_model()
        x0 = dict.fromkeys(model.assets, 1 / model.n_assets)
        free = optimize(model, objective.MinimizeRisk(), LONG_ONLY, initial_weights=x0)
        costly = optimize(
            model,
            objective.MinimizeRisk() + objective.L1Penalty(0.01, target=x0),
            LONG_ONLY,
            initial_weights=x0,
        )

        assert costly.turnover is not None
        assert free.turnover is not None
        assert costly.turnover < free.turnover - 1e-3
        assert costly.volatility >= free.volatility - 1e-7
