# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Contradictory rows and the check of every reported solution (#129, #193).

MOSEK 11.2.9's conic presolve called a problem with two parallel equality rows of
different right-hand sides optimal; 11.2.11 fixed it. moFinOpt refuses contradictory
budgets when the problem is built, and checks every reported solution against its
constraints, raising when one is violated.
"""

from __future__ import annotations

import mosek
import mosek.fusion as mf
import numpy as np
import pytest

import mofinopt.optimizer as optimizer_module
from mofinopt import OptimizationError, constraint, objective, optimize, risk

ASSETS = ("a", "b", "c", "d", "e", "f")
_A = np.random.default_rng(0).normal(size=(6, 6))
COV = _A @ _A.T / 6 + 0.01 * np.eye(6)
MU = np.random.default_rng(1).normal(0.05, 0.02, 6)
MODEL = risk.SampleCovariance(COV, assets=ASSETS)
OBJECTIVE = objective.MeanVariance(MU, 1.0)


def _two_budgets(model: mf.Model) -> mf.ProblemStatus:
    """Solve the plain-Fusion reproduction of #129: ``sum(w) = 1`` and ``sum(w) = 0.9`` with a cone."""
    n = len(ASSETS)
    g = np.linalg.cholesky(COV)
    w = model.variable(n, mf.Domain.greaterThan(0.0))
    t = model.variable(1)
    model.constraint(mf.Expr.sum(w), mf.Domain.equalsTo(1.0))
    model.constraint(mf.Expr.sum(w), mf.Domain.equalsTo(0.9))
    model.constraint(mf.Expr.vstack(t, mf.Expr.constTerm(0.5), mf.Expr.mul(g.T, w)), mf.Domain.inRotatedQCone())
    model.objective(mf.ObjectiveSense.Maximize, mf.Expr.sub(mf.Expr.dot(MU, w), t))
    model.solve()
    return model.getProblemStatus()


class TestBudgets:
    """Two budgets with different totals are refused before solving."""

    def test_different_totals_are_refused(self) -> None:
        """FullyInvested with Budget(0.9) names both totals."""
        with pytest.raises(ValueError, match=r"Budget\(total=0.9\) contradicts an earlier budget of 1"):
            optimize(MODEL, OBJECTIVE, [constraint.LongOnly(), constraint.FullyInvested(), constraint.Budget(0.9)])

    def test_cash_neutral_and_fully_invested(self) -> None:
        """CashNeutral and FullyInvested are budgets of 0 and 1."""
        with pytest.raises(ValueError, match="contradicts an earlier budget of 0"):
            optimize(MODEL, OBJECTIVE, [constraint.CashNeutral(), constraint.FullyInvested()])

    @pytest.mark.usefixtures("mosek_license")
    def test_identical_budgets_are_allowed(self) -> None:
        """Repeating the same budget is consistent."""
        result = optimize(MODEL, OBJECTIVE, [constraint.LongOnly(), constraint.FullyInvested(), constraint.Budget(1.0)])
        assert sum(result.weights.values()) == pytest.approx(1.0, abs=1e-8)


@pytest.mark.usefixtures("mosek_license")
class TestSolutionCheck:
    """A reported solution that violates its constraints is never returned."""

    def test_the_reproduction_is_infeasible(self) -> None:
        """MOSEK 11.2.11 reports the plain-Fusion reproduction of #129 infeasible, with presolve on."""
        with mf.Model() as model:
            assert _two_budgets(model) == mf.ProblemStatus.PrimalInfeasible

    def test_custom_rows_are_caught_and_named(self) -> None:
        """A Custom budget repeating FullyInvested with another total reaches MOSEK, and is reported infeasible."""

        def other_budget(context: constraint.FusionContext) -> None:
            """``sum(w) = 0.9``, parallel to FullyInvested's row."""
            context.model.constraint(mf.Expr.sum(context.weights), mf.Domain.equalsTo(0.9))

        custom = constraint.Custom(other_budget)
        budget = constraint.FullyInvested()
        with pytest.raises(OptimizationError, match="infeasible") as caught:
            optimize(MODEL, OBJECTIVE, [constraint.LongOnly(), budget, custom])
        assert {id(item) for item in caught.value.conflicting} == {id(budget), id(custom)}

    def test_gross_exposure_with_every_sign_fixed(self) -> None:
        """Long-only, fully invested and a gross exposure of 1.6 can't all hold."""
        with pytest.raises(OptimizationError, match="infeasible"):
            optimize(
                MODEL,
                OBJECTIVE,
                [constraint.LongOnly(), constraint.FullyInvested(), constraint.GrossExposure(1.6)],
            )

    def test_correct_solutions_are_solved_once(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A solution within tolerance is returned after one solve."""
        runs = []
        original = optimizer_module._run
        monkeypatch.setattr(optimizer_module, "_run", lambda model: (runs.append(model), original(model)))
        optimize(MODEL, OBJECTIVE, [constraint.LongOnly(), constraint.FullyInvested()])
        assert len(runs) == 1

    def test_a_violated_solution_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A reported solution that violates its constraints is never returned, nor solved again."""
        runs = []
        original = optimizer_module._run
        monkeypatch.setattr(optimizer_module, "_run", lambda model: (runs.append(model), original(model)))
        monkeypatch.setattr(optimizer_module, "_primal_violation", lambda model: 0.5)
        with pytest.raises(OptimizationError, match=r"violates the constraints by 0\.5"):
            optimize(MODEL, OBJECTIVE, [constraint.LongOnly(), constraint.FullyInvested()])
        assert len(runs) == 1

    def test_integer_solutions_have_their_cones_checked(self) -> None:
        """Getpviolacc works on an integer solution since MOSEK 11.2.11, so cones are checked there too."""
        with mf.Model() as model:
            n = len(ASSETS)
            g = np.linalg.cholesky(COV)
            w = model.variable(n, mf.Domain.inRange(0.0, 1.0))
            y = model.variable(n, mf.Domain.binary())
            t = model.variable(1)
            model.constraint(mf.Expr.sum(w), mf.Domain.equalsTo(1.0))
            model.constraint(mf.Expr.sub(w, y), mf.Domain.lessThan(0.0))
            model.constraint(mf.Expr.sum(y), mf.Domain.lessThan(3.0))
            model.constraint(mf.Expr.vstack(t, mf.Expr.constTerm(0.5), mf.Expr.mul(g.T, w)), mf.Domain.inRotatedQCone())
            model.objective(mf.ObjectiveSense.Maximize, mf.Expr.sub(mf.Expr.dot(MU, w), t))
            model.solve()
            task = model.getTask()
            assert task.solutiondef(mosek.soltype.itg)
            assert task.getnumacc() > 0
            assert optimizer_module._primal_violation(model) <= optimizer_module._VIOLATION_TOLERANCE

    def test_no_solution_means_no_violation(self) -> None:
        """An infeasible solve has no primal solution to check."""
        with mf.Model() as model:
            _two_budgets(model)
            assert optimizer_module._primal_violation(model) == 0.0

    def test_an_unsolved_model_has_nothing_to_check(self) -> None:
        """Before a solve there is no solution, so nothing is violated."""
        with mf.Model() as model:
            model.variable(2, mf.Domain.greaterThan(0.0))
            assert optimizer_module._primal_violation(model) == 0.0
