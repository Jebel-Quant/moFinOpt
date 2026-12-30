# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Naming the conflicting constraints of an infeasible problem (MOSEK Modeling Cookbook, sections 2.3 and 8.2).

MOSEK's infeasibility certificate proposes the candidates; re-solving without each one
(a deletion filter) checks that the reported set is infeasible and that none of its
constraints can be dropped. The tests confirm both by re-solving the reported set and
each set with one constraint left out.
"""

from __future__ import annotations

from types import SimpleNamespace

import mosek.fusion as mf
import numpy as np
import pytest

from mofinopt import OptimizationError, constraint, frontier, multiperiod, objective, optimize, risk
from mofinopt._diagnosis import _certificate_owners, _diagnosis, _irreducible

ASSETS = ("a", "b", "c", "d", "e")
_A = np.random.default_rng(0).normal(size=(5, 5))
COV = _A @ _A.T / 5 + 0.05 * np.eye(5)
MU = np.array([0.05, 0.08, 0.03, 0.10, 0.06])
MODEL = risk.SampleCovariance(COV, assets=ASSETS)
OBJECTIVE = objective.MeanVariance(MU, 2.0)
LONG_ONLY = constraint.LongOnly()
BUDGET = constraint.FullyInvested()
#: Above the largest expected return: impossible for a long-only, fully invested portfolio.
TOO_HIGH = constraint.MinReturn(MU, 0.2)


def failure(constraints: list, **kwargs: object) -> OptimizationError:
    """The error ``optimize`` raises for ``constraints``."""
    with pytest.raises(OptimizationError) as caught:
        optimize(MODEL, OBJECTIVE, constraints, **kwargs)
    return caught.value


def feasible(constraints: list, **kwargs: object) -> bool:
    """True if ``optimize`` finds a portfolio under ``constraints``."""
    try:
        optimize(MODEL, OBJECTIVE, constraints, **kwargs)
    except OptimizationError:
        return False
    return True


@pytest.mark.usefixtures("mosek_license")
class TestConflicts:
    """The reported constraints conflict, none can be dropped, and irrelevant ones are not named."""

    def test_names_exactly_the_conflict(self) -> None:
        """Long-only, fully invested and a return target above every mu conflict; the rest is left out."""
        irrelevant = [
            constraint.MaxTurnover(5.0),
            constraint.MaxLeverage(3.0),
            MODEL.max_volatility(2.0),
            constraint.GroupLimits(["x", "x", "y", "y", "y"], {"x": (None, 0.9)}),
        ]
        error = failure([*irrelevant, LONG_ONLY, BUDGET, TOO_HIGH], initial_weights=np.full(5, 0.2))
        assert set(map(id, error.conflicting)) == {id(LONG_ONLY), id(BUDGET), id(TOO_HIGH)}
        message = str(error)
        assert "the constraints are infeasible:" in message
        for item in (LONG_ONLY, BUDGET, TOO_HIGH):
            assert repr(item) in message
        for item in irrelevant:
            assert repr(item) not in message

    def test_reported_set_is_irreducible(self) -> None:
        """The certificate may use more limits than needed; the reported set is minimal.

        With ``PositionBounds(upper=0.9)`` and no ``LongOnly``, shorting the low-return
        assets still can't reach 0.2: budget, target and bounds conflict. The
        certificate also leans on ``LongOnly``, which the deletion filter drops.
        """
        bounds = constraint.PositionBounds(upper=0.9)
        error = failure([LONG_ONLY, BUDGET, TOO_HIGH, bounds])
        reported = list(error.conflicting)
        assert set(map(id, reported)) == {id(BUDGET), id(TOO_HIGH), id(bounds)}
        assert not feasible(reported)
        for item in reported:
            assert feasible([other for other in reported if other is not item])

    def test_custom_constraints_are_found_by_re_solving(self) -> None:
        """A Custom row is invisible to the certificate; the fallback search still names it."""

        def at_least_two(context: constraint.FusionContext) -> None:
            """Require the weights to sum to at least two."""
            context.model.constraint(mf.Expr.sum(context.weights), mf.Domain.greaterThan(2.0))

        custom = constraint.Custom(at_least_two)
        error = failure([LONG_ONLY, constraint.MaxTurnover(5.0), BUDGET, custom], initial_weights=np.full(5, 0.2))
        assert set(map(id, error.conflicting)) == {id(BUDGET), id(custom)}

    def test_unhashable_constraints(self) -> None:
        """Per-asset bounds given as a dict (an unhashable dataclass) are reported too."""
        bounds = constraint.PositionBounds(upper=dict.fromkeys(ASSETS, 0.1))
        error = failure([LONG_ONLY, BUDGET, bounds])
        assert set(map(id, error.conflicting)) == {id(BUDGET), id(bounds)}

    def test_constraints_that_cannot_be_dropped_alone_stay(self) -> None:
        """Dropping Cash would leave SelfFinancing unbuildable, so Cash stays in the reported set."""
        cash = constraint.Cash()
        financing = constraint.SelfFinancing([objective.TradingCost(0.001)])
        error = failure([cash, financing, LONG_ONLY, TOO_HIGH], initial_weights=np.full(5, 0.2))
        assert set(map(id, error.conflicting)) == {id(cash), id(financing), id(LONG_ONLY), id(TOO_HIGH)}

    def test_frontier_names_its_cap(self) -> None:
        """A volatility cap below the minimum variance: the budget and the frontier's cap conflict."""
        with pytest.raises(OptimizationError, match=r"at max_volatility=0\.01: .*frontier max_volatility") as caught:
            frontier(MODEL, objective.MaximizeReturn(MU), [BUDGET], max_volatilities=[0.5, 0.01])
        assert caught.value.conflicting == (BUDGET,)

    def test_plan_names_the_period_and_terminal_weights(self) -> None:
        """Short terminal weights conflict with the last period's LongOnly."""
        with pytest.raises(
            OptimizationError, match=r"period 1: LongOnly\(\) and the terminal_weights conflict"
        ) as caught:
            multiperiod.optimize(
                [multiperiod.Period(MODEL, OBJECTIVE, [LONG_ONLY, BUDGET]) for _ in range(2)],
                terminal_weights=np.full(5, -0.1),
            )
        assert caught.value.conflicting == (LONG_ONLY,)

    def test_one_constraint_alone(self) -> None:
        """A constraint impossible on its own 'cannot be met': zero betas bounded below by one."""
        impossible = constraint.BetaBounds(np.zeros(5), lower=1.0)
        error = failure([LONG_ONLY, BUDGET, impossible])
        assert error.conflicting == (impossible,)
        assert str(error).endswith(f"{impossible!r} cannot be met.")

    def test_names_a_drawdown_limit(self) -> None:
        """A drawdown cap (Modeling Cookbook 2.2.7) is a recorded limit, so it can be named."""
        rng = np.random.default_rng(3)
        model = risk.ScenarioRiskModel(rng.normal(MU / 12, 0.04, size=(36, 5)), assets=ASSETS)
        cap = model.max_drawdown(1e-4)
        with pytest.raises(OptimizationError) as caught:
            optimize(model, OBJECTIVE, [LONG_ONLY, BUDGET, constraint.MinReturn(MU, 0.09), cap])
        assert any(item is cap for item in caught.value.conflicting)

    def test_sharpe_keeps_its_own_reason(self) -> None:
        """In the rescaled Sharpe problem infeasible may mean nothing beats risk_free: nothing is named."""
        with pytest.raises(OptimizationError, match="earns more than risk_free") as caught:
            optimize(MODEL, objective.MaximizeSharpe(MU, risk_free=0.5), [LONG_ONLY, BUDGET])
        assert caught.value.conflicting == ()

    def test_integer_problems_keep_the_plain_message(self) -> None:
        """Mixed-integer problems have no certificate: the old message, nothing conflicting."""
        error = failure([LONG_ONLY, BUDGET, constraint.PositionBounds(0.0, 0.3), constraint.MaxPositions(2)])
        assert error.conflicting == ()
        assert "the constraints are infeasible" in str(error)
        assert "conflict" not in str(error)

    def test_other_failures_have_nothing_conflicting(self) -> None:
        """An unbounded problem is not infeasible."""
        with pytest.raises(OptimizationError, match="unbounded") as caught:
            optimize(MODEL, objective.MaximizeReturn(MU), [BUDGET])
        assert caught.value.conflicting == ()


class TestHelpers:
    """The certificate reader and the deletion filter on their own."""

    def test_no_certificate_means_no_candidates(self) -> None:
        """Without a certificate (MOSEK reports none) there is nothing to read."""
        model = SimpleNamespace(getDualSolutionStatus=lambda: mf.SolutionStatus.Undefined)
        assert _certificate_owners(model, []) == []  # type: ignore[arg-type]

    def test_falls_back_to_every_constraint(self) -> None:
        """Candidates that are feasible on their own: search all constraints instead."""
        conflict = {(0, 1), (0, 3)}
        chosen = _irreducible([(0, 0), (0, 1), (0, 2), (0, 3)], [(0, 0)], lambda keys: conflict <= set(keys))
        assert chosen == [(0, 1), (0, 3)]

    def test_nothing_to_name(self) -> None:
        """If even all constraints together are feasible, no user constraint is to blame."""
        assert _irreducible([(0, 0)], [], lambda keys: False) == []

    def test_plain_message_when_nothing_is_found(self) -> None:
        """No certificate and nothing infeasible on re-solving: the plain message, nothing named."""
        model = SimpleNamespace(getDualSolutionStatus=lambda: mf.SolutionStatus.Undefined)
        reason, conflicting = _diagnosis(model, [], lambda keys: False)()  # type: ignore[arg-type]
        assert reason.startswith("the constraints are infeasible (no portfolio")
        assert conflicting == ()

    def test_error_defaults(self) -> None:
        """OptimizationError carries an empty conflicting tuple by default."""
        assert OptimizationError("x").conflicting == ()
