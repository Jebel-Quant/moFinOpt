# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Tests for the short-sale limits: constraint.MaxShort and constraint.Collateral."""

from __future__ import annotations

import numpy as np
import pytest
from api_data import factor_model, sample_model, values

from mofinopt import constraint, objective, optimize


def shorts(w: np.ndarray) -> float:
    """The total short position."""
    return float(np.maximum(-w, 0).sum())


def longs(w: np.ndarray) -> float:
    """The total long position."""
    return float(np.maximum(w, 0).sum())


class TestCallSite:
    """Construction and validation; no license needed."""

    def test_reprs(self) -> None:
        """Both print as written."""
        assert repr(constraint.MaxShort(0.3)) == "MaxShort(limit=0.3)"
        assert repr(constraint.Collateral(0.5)) == "Collateral(ratio=0.5)"

    @pytest.mark.parametrize("limit", [-0.1, float("nan"), float("inf")])
    def test_max_short_limit_checked(self, limit: float) -> None:
        """The limit must be finite and non-negative."""
        with pytest.raises(ValueError, match="MaxShort: limit"):
            constraint.MaxShort(limit)

    @pytest.mark.parametrize("ratio", [-0.1, float("nan"), float("inf")])
    def test_collateral_ratio_checked(self, ratio: float) -> None:
        """The ratio must lie in [0, 1]."""
        with pytest.raises(ValueError, match=r"Collateral: ratio must lie in \[0, 1\]"):
            constraint.Collateral(ratio)

    def test_collateral_above_one_explained(self) -> None:
        """A ratio above one is rejected as non-convex."""
        with pytest.raises(ValueError, match="not convex"):
            constraint.Collateral(1.5)


@pytest.mark.usefixtures("mosek_license")
class TestSolve:
    """Short limits inside an optimisation; they need a MOSEK license."""

    @pytest.mark.parametrize("limit", [constraint.MaxShort(0.0), constraint.Collateral(0.0)])
    def test_zero_is_long_only(self, limit: constraint.Constraint) -> None:
        """MaxShort(0) and Collateral(0) give the long-only portfolio."""
        model, mean = sample_model()
        long_only = optimize(
            model, objective.MeanVariance(mean, 2.0), [constraint.FullyInvested(), constraint.LongOnly()]
        )
        result = optimize(model, objective.MeanVariance(mean, 2.0), [constraint.FullyInvested(), limit])

        np.testing.assert_allclose(values(result.weights), values(long_only.weights), atol=1e-5)

    def test_130_30(self) -> None:
        """FullyInvested with MaxShort(0.3): 30% short, 130% long."""
        model, mean = sample_model()
        free = optimize(model, objective.MeanVariance(mean, 0.5), [constraint.FullyInvested()])
        assert shorts(values(free.weights)) > 0.5  # the limit will bind
        result = optimize(
            model, objective.MeanVariance(mean, 0.5), [constraint.FullyInvested(), constraint.MaxShort(0.3)]
        )

        w = values(result.weights)
        assert shorts(w) == pytest.approx(0.3, abs=1e-6)
        assert longs(w) == pytest.approx(1.3, abs=1e-6)

    def test_max_short_shares_the_short_part(self) -> None:
        """Two MaxShort limits reuse one short variable; the tighter one binds."""
        model, mean = sample_model()
        result = optimize(
            model,
            objective.MeanVariance(mean, 0.5),
            [constraint.FullyInvested(), constraint.MaxShort(0.5), constraint.MaxShort(0.2)],
        )

        assert shorts(values(result.weights)) == pytest.approx(0.2, abs=1e-6)

    @pytest.mark.parametrize("ratio", [0.1, 0.25])
    def test_collateral_binds(self, ratio: float) -> None:
        """A long-short book whose free optimum shorts more than ratio * longs shorts exactly that."""
        model, mean = factor_model()
        free = optimize(model, objective.MaximizeReturn(mean), [constraint.MaxLeverage(2.0), model.max_volatility(0.1)])
        assert shorts(values(free.weights)) > ratio * longs(values(free.weights)) + 0.05
        result = optimize(
            model,
            objective.MaximizeReturn(mean),
            [constraint.Collateral(ratio), constraint.MaxLeverage(2.0), model.max_volatility(0.1)],
        )

        w = values(result.weights)
        assert shorts(w) > 0.05
        assert shorts(w) == pytest.approx(ratio * longs(w), abs=1e-5)

    def test_collateral_one_means_net_long(self) -> None:
        """Collateral(1) is a net exposure of at least zero."""
        model, mean = factor_model()
        mean = {asset: -value for asset, value in mean.items()}  # make the free optimum net short
        free = optimize(model, objective.MaximizeReturn(mean), [constraint.MaxLeverage(2.0), model.max_volatility(0.1)])
        result = optimize(
            model,
            objective.MaximizeReturn(mean),
            [constraint.Collateral(1.0), constraint.MaxLeverage(2.0), model.max_volatility(0.1)],
        )

        assert free.net_exposure < -0.05
        assert result.net_exposure == pytest.approx(0.0, abs=1e-6)
