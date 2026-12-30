# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Tests for constraint.Custom and the FusionContext it hands to user code."""

from __future__ import annotations

import mosek.fusion as mf
import numpy as np
import pytest
from api_data import sample_model, values

from mofinopt import constraint, frontier, objective, optimize

LONG_ONLY = [constraint.LongOnly(), constraint.FullyInvested()]


class TestCallSite:
    """Construction and validation; no license needed."""

    def test_needs_a_callable(self) -> None:
        """A non-callable fails where it is written."""
        with pytest.raises(TypeError, match="callable"):
            constraint.Custom(0.5)  # type: ignore[arg-type]

    def test_keeps_the_function(self) -> None:
        """The function is stored as given."""

        def rule(context: constraint.FusionContext) -> None:
            """Do nothing."""

        assert constraint.Custom(rule).function is rule


@pytest.mark.usefixtures("mosek_license")
class TestSolve:
    """Custom constraints inside an optimisation; they need a MOSEK license."""

    def test_linear_constraint_matches_group_limits(self) -> None:
        """A cap on two names, written in Fusion with a label dict, equals GroupLimits."""
        model, mean = sample_model()
        cap = dict.fromkeys(model.assets, 0.0) | {model.assets[0]: 1.0, model.assets[1]: 1.0}

        def pair_cap(context: constraint.FusionContext) -> None:
            """``w[0] + w[1] <= 0.1``, aligned by label."""
            row = context.align(cap, "cap")
            context.model.constraint(mf.Expr.dot(row, context.weights), mf.Domain.lessThan(0.1))

        groups = ["pair", "pair"] + ["rest"] * (model.n_assets - 2)
        goal = objective.MeanVariance(mean, 2.0)
        custom = optimize(model, goal, [*LONG_ONLY, constraint.Custom(pair_cap)])
        builtin = optimize(model, goal, [*LONG_ONLY, constraint.GroupLimits(groups, {"pair": (None, 0.1)})])

        np.testing.assert_allclose(values(custom.weights), values(builtin.weights), atol=1e-5)
        assert sum(values(custom.weights)[:2]) == pytest.approx(0.1, abs=1e-6)

    def test_custom_cone_matches_max_concentration(self) -> None:
        """``sum(w^2) <= c`` in a rotated quadratic cone equals MaxConcentration(c)."""
        model, mean = sample_model()
        limit = 1.5 / model.n_assets

        def concentration(context: constraint.FusionContext) -> None:
            """``(c, 1/2, w)`` in the rotated cone means ``sum(w^2) <= c``."""
            context.model.constraint(
                mf.Expr.vstack(mf.Expr.constTerm(limit), mf.Expr.constTerm(0.5), context.weights),
                mf.Domain.inRotatedQCone(),
            )

        goal = objective.MeanVariance(mean, 1.0)
        custom = optimize(model, goal, [*LONG_ONLY, constraint.Custom(concentration)])
        builtin = optimize(model, goal, [*LONG_ONLY, constraint.MaxConcentration(limit)])

        # Two formulations of the same cone: they agree to the interior-point tolerance.
        np.testing.assert_allclose(values(custom.weights), values(builtin.weights), atol=1e-4)
        assert float(values(custom.weights) @ values(custom.weights)) == pytest.approx(limit, abs=1e-6)

    def test_context_members(self) -> None:
        """The context shows the assets, the cash position and the current holdings."""
        model, mean = sample_model()
        current = dict.fromkeys(model.assets, 1.0 / model.n_assets)
        seen: dict[str, object] = {}

        def record(context: constraint.FusionContext) -> None:
            """Remember what the context shows."""
            seen["assets"] = context.assets
            seen["cash"] = context.cash
            seen["initial"] = context.initial_weights

        optimize(model, objective.MeanVariance(mean), [*LONG_ONLY, constraint.Custom(record)])
        assert seen["assets"] == model.assets
        assert seen["cash"] is None
        assert seen["initial"] is None

        optimize(
            model,
            objective.MeanVariance(mean),
            [*LONG_ONLY, constraint.Custom(record), constraint.Cash(0.01)],
            initial_weights=current,
        )
        assert isinstance(seen["cash"], mf.Variable)
        np.testing.assert_allclose(seen["initial"], values(current))

    def test_cash_can_be_constrained(self) -> None:
        """A custom floor on the cash position binds."""
        model, mean = sample_model()

        def keep_cash(context: constraint.FusionContext) -> None:
            """At least 30% in cash."""
            assert context.cash is not None
            context.model.constraint(context.cash, mf.Domain.greaterThan(0.3))

        result = optimize(
            model,
            objective.MeanVariance(mean, 1.0),
            [constraint.LongOnly(), constraint.FullyInvested(), constraint.Cash(0.0), constraint.Custom(keep_cash)],
        )
        assert result.cash is not None
        assert result.cash >= 0.3 - 1e-6
        assert result.net_exposure + result.cash == pytest.approx(1.0, abs=1e-6)

    def test_frontier_calls_once_and_every_point_complies(self) -> None:
        """With frontier, the function runs once and binds at every risk aversion."""
        model, mean = sample_model()
        calls = []

        def cap_first(context: constraint.FusionContext) -> None:
            """At most 5% in the first asset."""
            calls.append(1)
            context.model.constraint(context.weights.index(0), mf.Domain.lessThan(0.05))

        points = frontier(
            model,
            objective.MeanVariance(mean),
            [*LONG_ONLY, constraint.Custom(cap_first)],
            risk_aversions=[0.5, 2.0, 8.0],
        )
        assert len(calls) == 1
        assert all(point.weights[model.assets[0]] <= 0.05 + 1e-6 for point in points)

    def test_errors_propagate(self) -> None:
        """An exception in the user's function reaches the caller unchanged."""
        model, mean = sample_model()

        def broken(context: constraint.FusionContext) -> None:
            """Fail on purpose."""
            msg = "my rule is broken"
            raise RuntimeError(msg)

        with pytest.raises(RuntimeError, match="my rule is broken"):
            optimize(model, objective.MeanVariance(mean), [*LONG_ONLY, constraint.Custom(broken)])
