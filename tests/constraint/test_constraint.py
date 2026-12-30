# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Tests for mofinopt.constraint."""

from __future__ import annotations

import numpy as np
import pytest
from api_data import factor_model, sample_model, values

from mofinopt import constraint, objective, optimize


class TestCallSite:
    """Construction, validation and repr; no license needed."""

    def test_reprs_read_like_calls(self) -> None:
        """Constraints print as they were written."""
        assert repr(constraint.CashNeutral()) == "CashNeutral()"
        assert repr(constraint.MaxLeverage(5)) == "MaxLeverage(limit=5, margins=None)"
        assert repr(constraint.MaxTopHoldings(3, 0.5)) == "MaxTopHoldings(count=3, limit=0.5, absolute=False)"
        assert repr(constraint.MaxConcentration(0.1)) == "MaxConcentration(limit=0.1, target=None)"
        assert repr(constraint.Budget(1.0)) == "Budget(total=1.0)"

    @pytest.mark.parametrize("limit", [0.0, -1.0, float("nan")])
    def test_max_leverage_positive(self, limit: float) -> None:
        """Leverage caps must be positive."""
        with pytest.raises(ValueError, match="MaxLeverage"):
            constraint.MaxLeverage(limit)

    @pytest.mark.parametrize(
        "margins",
        [0.5, [0.5, -0.1], [0.5, float("nan")], {"a": 0.5, "b": float("inf")}],
        ids=["scalar", "negative", "nan", "inf-in-mapping"],
    )
    def test_max_leverage_margins_checked(self, margins: object) -> None:
        """Margins must be per asset, finite and non-negative."""
        with pytest.raises(ValueError, match="margins"):
            constraint.MaxLeverage(1, margins=margins)  # type: ignore[arg-type]

    @pytest.mark.parametrize(("count", "limit"), [(0, 0.5), (2.5, 0.5), (True, 0.5), (2, 0.0), (2, float("nan"))])
    def test_max_top_holdings_checked(self, count: int, limit: float) -> None:
        """The count must be a positive whole number and the limit positive."""
        with pytest.raises(ValueError, match="MaxTopHoldings"):
            constraint.MaxTopHoldings(count, limit)

    @pytest.mark.parametrize("limit", [0.0, -1.0, float("nan")])
    def test_max_concentration_positive(self, limit: float) -> None:
        """The concentration limit must be positive."""
        with pytest.raises(ValueError, match="MaxConcentration"):
            constraint.MaxConcentration(limit)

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

    def test_infinite_per_asset_bounds_are_open(self) -> None:
        """An infinite entry leaves that asset unbounded on that side (MOSEK itself rejects infinite bounds)."""
        model, mean = sample_model()
        upper = np.full(model.n_assets, np.inf)
        upper[0] = 0.0
        lower = np.full(model.n_assets, -np.inf)
        lower[1] = 0.05
        result = optimize(
            model,
            objective.MeanVariance(mean, 1.0),
            [constraint.FullyInvested(), constraint.PositionBounds(lower=lower, upper=upper)],
        )

        assert result.weights[model.assets[0]] <= 1e-7
        assert result.weights[model.assets[1]] >= 0.05 - 1e-7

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

    def test_margins_equal_scaled_leverage(self) -> None:
        """A uniform margin of 0.5 under a limit of 1 is MaxLeverage(2) (Regulation T)."""
        model, mean = factor_model()
        base = [constraint.CashNeutral(), model.max_volatility(1.0)]
        plain = optimize(model, objective.MaximizeReturn(mean), [*base, constraint.MaxLeverage(2.0)])
        margined = optimize(
            model,
            objective.MaximizeReturn(mean),
            [*base, constraint.MaxLeverage(1.0, margins=dict.fromkeys(model.assets, 0.5))],
        )

        np.testing.assert_allclose(values(margined.weights), values(plain.weights), atol=1e-5)

    def test_per_asset_margins_bind(self) -> None:
        """A heavy margin on one asset shrinks that position; the weighted sum binds."""
        model, mean = factor_model()
        margins = np.ones(model.n_assets)
        heavy = int(np.argmax(np.abs(values(mean))))
        margins[heavy] = 10.0
        result = optimize(
            model,
            objective.MaximizeReturn(mean),
            [constraint.CashNeutral(), model.max_volatility(1.0), constraint.MaxLeverage(2.0, margins=margins)],
        )

        w = values(result.weights)
        assert float(margins @ np.abs(w)) == pytest.approx(2.0, abs=1e-5)
        assert abs(w[heavy]) <= 0.2 + 1e-6

    def test_top_holdings_bind(self) -> None:
        """The largest positions together stay at the limit."""
        model, mean = sample_model()
        result = optimize(
            model,
            objective.MeanVariance(mean, 1e-4),
            [constraint.LongOnly(), constraint.FullyInvested(), constraint.MaxTopHoldings(3, 0.5)],
        )

        top = np.sort(values(result.weights))[::-1]
        assert top[:3].sum() == pytest.approx(0.5, abs=1e-6)

    def test_top_holdings_absolute_counts_shorts(self) -> None:
        """With absolute=True, short positions count towards the limit."""
        model, mean = factor_model()
        result = optimize(
            model,
            objective.MaximizeReturn(mean),
            [
                constraint.CashNeutral(),
                constraint.MaxLeverage(2.0),
                model.max_volatility(1.0),
                constraint.MaxTopHoldings(2, 0.3, absolute=True),
            ],
        )

        sizes = np.sort(np.abs(values(result.weights)))[::-1]
        assert sizes[:2].sum() <= 0.3 + 1e-6

    def test_top_holdings_count_too_large(self) -> None:
        """Asking for more positions than assets is reported."""
        model, _ = sample_model(n=4)
        with pytest.raises(ValueError, match="exceeds the number of assets"):
            optimize(model, objective.MinimizeRisk(), [constraint.MaxTopHoldings(5, 0.5)])

    def test_concentration_one_over_n_forces_equal_weights(self) -> None:
        """sum(w^2) <= 1/n with full investment leaves only equal weights."""
        model, mean = sample_model()
        n = model.n_assets
        result = optimize(
            model,
            objective.MeanVariance(mean, 1.0),
            [constraint.FullyInvested(), constraint.MaxConcentration(1 / n)],
        )

        np.testing.assert_allclose(values(result.weights), np.full(n, 1 / n), atol=1e-3)

    def test_concentration_binds(self) -> None:
        """A concentrated optimum is pulled back to the limit."""
        model, mean = sample_model()
        result = optimize(
            model,
            objective.MeanVariance(mean, 1e-4),
            [constraint.LongOnly(), constraint.FullyInvested(), constraint.MaxConcentration(0.2)],
        )

        assert float((values(result.weights) ** 2).sum()) == pytest.approx(0.2, abs=1e-6)

    def test_concentration_around_target(self) -> None:
        """With a target, the bound is on the distance to it (matched by label)."""
        model, mean = sample_model()
        target = dict(reversed(list(dict.fromkeys(model.assets, 1 / model.n_assets).items())))
        result = optimize(
            model,
            objective.MaximizeReturn(mean),
            [constraint.FullyInvested(), constraint.MaxConcentration(0.01, target=target)],
        )

        gap = values(result.weights) - 1 / model.n_assets
        assert float(gap @ gap) == pytest.approx(0.01, abs=1e-6)
