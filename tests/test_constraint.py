"""Tests for pymosek.constraint."""

from __future__ import annotations

import numpy as np
import pytest
from api_data import factor_model, sample_model, values

from pymosek import constraint, objective, optimize


class TestCallSite:
    """Construction, validation and repr; no license needed."""

    def test_reprs_read_like_calls(self) -> None:
        """Constraints print as they were written."""
        assert repr(constraint.CashNeutral()) == "CashNeutral()"
        assert repr(constraint.MaxLeverage(5)) == "MaxLeverage(limit=5)"
        assert repr(constraint.Budget(1.0)) == "Budget(total=1.0)"

    @pytest.mark.parametrize("limit", [0.0, -1.0, float("nan")])
    def test_max_leverage_positive(self, limit: float) -> None:
        """Leverage caps must be positive."""
        with pytest.raises(ValueError, match="MaxLeverage"):
            constraint.MaxLeverage(limit)

    def test_budget_not_nan(self) -> None:
        """A NaN budget is rejected."""
        with pytest.raises(ValueError, match="Budget"):
            constraint.Budget(float("nan"))

    def test_position_bounds_need_a_side(self) -> None:
        """At least one side must be given."""
        with pytest.raises(ValueError, match="PositionBounds"):
            constraint.PositionBounds()

    def test_position_bounds_ordered(self) -> None:
        """Scalar bounds must satisfy lower <= upper."""
        with pytest.raises(ValueError, match="exceeds"):
            constraint.PositionBounds(0.2, 0.1)

    def test_group_limits_need_bounds(self) -> None:
        """At least one group must be bounded."""
        with pytest.raises(ValueError, match="at least one group"):
            constraint.GroupLimits(["a", "b"], {})

    def test_group_limits_unknown_group(self) -> None:
        """A bounded group must have members."""
        with pytest.raises(ValueError, match="has no assets"):
            constraint.GroupLimits({"x": "a", "y": "b"}, {"c": (0, 0)})

    @pytest.mark.parametrize("bound", [(None, None), (0.3, 0.1)])
    def test_group_limits_invalid_bound(self, bound: tuple[float | None, float | None]) -> None:
        """Open or inverted group bounds are rejected."""
        with pytest.raises(ValueError, match="GroupLimits"):
            constraint.GroupLimits(["a", "b"], {"a": bound})


@pytest.mark.usefixtures("mosek_license")
class TestSolve:
    """Constraints inside an optimisation; they need a MOSEK license."""

    def test_long_only_and_fully_invested(self) -> None:
        """Weights are non-negative and sum to one."""
        model, mean = sample_model()
        result = optimize(model, objective.MeanVariance(mean, 5.0), [constraint.LongOnly(), constraint.FullyInvested()])

        assert min(result.weights.values()) >= -1e-8
        assert result.net_exposure == pytest.approx(1.0, abs=1e-8)

    def test_budget(self) -> None:
        """A general budget is honoured."""
        model, _ = sample_model()
        result = optimize(model, objective.MinimizeRisk(), [constraint.Budget(0.6)])

        assert result.net_exposure == pytest.approx(0.6, abs=1e-8)

    def test_cash_neutral_and_leverage(self) -> None:
        """Net zero; the leverage cap binds when the risk budget is loose."""
        model, mean = factor_model()
        result = optimize(
            model,
            objective.MaximizeReturn(mean),
            [constraint.CashNeutral(), constraint.MaxLeverage(2.0), model.max_volatility(1.0)],
        )

        assert result.net_exposure == pytest.approx(0.0, abs=1e-7)
        assert result.gross_leverage == pytest.approx(2.0, abs=1e-5)

    def test_scalar_position_cap_binds(self) -> None:
        """A 20% cap per name forces at least five holdings and binds."""
        model, mean = sample_model()
        result = optimize(
            model,
            objective.MeanVariance(mean, 1e-4),
            [constraint.LongOnly(), constraint.FullyInvested(), constraint.PositionBounds(upper=0.2)],
        )

        w = values(result.weights)
        assert w.max() == pytest.approx(0.2, abs=1e-6)
        assert (w > 0.2 - 1e-6).sum() == 5

    def test_per_asset_position_bounds_by_label(self) -> None:
        """Per-asset bounds are matched by ticker, whatever their order."""
        model, mean = sample_model()
        first = model.assets[0]
        upper = {asset: 0.0 if asset == first else 0.5 for asset in reversed(model.assets)}  # exclude the first
        result = optimize(
            model,
            objective.MeanVariance(mean, 1.0),
            [constraint.FullyInvested(), constraint.PositionBounds(lower=-0.1, upper=upper)],
        )

        assert result.weights[first] <= 1e-7
        assert min(result.weights.values()) >= -0.1 - 1e-7
        assert max(result.weights.values()) <= 0.5 + 1e-7

    def test_inconsistent_per_asset_bounds(self) -> None:
        """Lower above upper for some asset is reported."""
        model, _mean = sample_model()
        lower = np.zeros(model.n_assets)
        lower[0] = 0.6
        with pytest.raises(ValueError, match="exceeds"):
            optimize(model, objective.MinimizeRisk(), [constraint.PositionBounds(lower=lower, upper=0.5)])

    def test_group_limits(self) -> None:
        """Sector-neutral and capped sectors hold."""
        model, mean = factor_model(n=12)
        sectors = dict(zip(model.assets, ["Tech", "Energy", "Health"] * 4, strict=True))
        result = optimize(
            model,
            objective.MaximizeReturn(mean),
            [
                constraint.CashNeutral(),
                model.max_volatility(0.10),
                constraint.GroupLimits(sectors, {"Tech": (0, 0), "Energy": (None, -0.1)}),
            ],
        )

        sums = {
            group: sum(w for asset, w in result.weights.items() if sectors[asset] == group)
            for group in ("Tech", "Energy")
        }
        assert sums["Tech"] == pytest.approx(0.0, abs=1e-7)
        assert sums["Energy"] <= -0.1 + 1e-7

    def test_group_limits_with_array_and_unassigned_assets(self) -> None:
        """Groups can be an array in asset order; unassigned assets are unconstrained."""
        model, _ = sample_model(n=4)
        groups = np.array(["x", "x", None, None], dtype=object)
        result = optimize(
            model,
            objective.MinimizeRisk(),
            [constraint.FullyInvested(), constraint.GroupLimits(groups, {"x": (0.5, 0.5)})],
        )

        assert values(result.weights)[:2].sum() == pytest.approx(0.5, abs=1e-7)

    def test_group_limits_reject_unknown_assets(self) -> None:
        """Groups naming assets outside the model are reported."""
        model, _ = sample_model(n=4)
        groups = dict.fromkeys([*model.assets, "ZZZ"], "x")
        with pytest.raises(ValueError, match="unknown assets"):
            optimize(model, objective.MinimizeRisk(), [constraint.GroupLimits(groups, {"x": (0, 1)})])

    def test_group_limits_array_length(self) -> None:
        """An array of groups needs one entry per asset."""
        model, _ = sample_model(n=4)
        with pytest.raises(ValueError, match="one entry per asset"):
            optimize(model, objective.MinimizeRisk(), [constraint.GroupLimits(["x", "x"], {"x": (0, 1)})])

    def test_group_limits_mapping_may_leave_assets_out(self) -> None:
        """Assets missing from a groups mapping are unconstrained."""
        model, _ = sample_model(n=4)
        groups = {model.assets[0]: "x", model.assets[1]: "x"}
        result = optimize(
            model,
            objective.MinimizeRisk(),
            [constraint.FullyInvested(), constraint.GroupLimits(groups, {"x": (0.5, 0.5)})],
        )

        assert result.weights[model.assets[0]] + result.weights[model.assets[1]] == pytest.approx(0.5, abs=1e-7)
