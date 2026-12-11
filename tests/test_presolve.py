"""Contradictory rows and MOSEK's conic presolve (#129).

MOSEK 11.2.9's presolve can call a conic problem with two parallel equality rows of
different right-hand sides optimal. moFinOpt refuses contradictory budgets when the
problem is built, and checks every reported solution against its constraints,
solving again without presolve when one is violated.
"""

from __future__ import annotations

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


def _two_budgets(model: mf.Model, presolve: str) -> mf.ProblemStatus:
    """Solve the plain-Fusion reproduction of #129: ``sum(w) = 1`` and ``sum(w) = 0.9`` with a cone."""
    n = len(ASSETS)
    g = np.linalg.cholesky(COV)
    w = model.variable(n, mf.Domain.greaterThan(0.0))
    t = model.variable(1)
    model.constraint(mf.Expr.sum(w), mf.Domain.equalsTo(1.0))
    model.constraint(mf.Expr.sum(w), mf.Domain.equalsTo(0.9))
    model.constraint(mf.Expr.vstack(t, mf.Expr.constTerm(0.5), mf.Expr.mul(g.T, w)), mf.Domain.inRotatedQCone())
    model.objective(mf.ObjectiveSense.Maximize, mf.Expr.sub(mf.Expr.dot(MU, w), t))
    model.setSolverParam("presolveUse", presolve)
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

    def test_the_reproduction_is_either_infeasible_or_flagged(self) -> None:
        """With presolve, MOSEK reports the reproduction infeasible or returns a point the check flags.

        Which one depends on the platform: MOSEK 11.2.9 on macOS (arm64) calls it optimal
        with ``sum(w) = 0.9`` violated by 0.1, on Linux (x86-64) it reports it infeasible.
        Without presolve it is infeasible everywhere, which is what ``_solve`` falls back to.
        """
        with mf.Model() as model:
            status = _two_budgets(model, "on")
            if status != mf.ProblemStatus.PrimalInfeasible:
                assert optimizer_module._primal_violation(model) > 0.05
        with mf.Model() as model:
            assert _two_budgets(model, "off") == mf.ProblemStatus.PrimalInfeasible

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
        """Without a violation, presolve stays on and the model is solved once."""
        runs = []
        original = optimizer_module._run
        monkeypatch.setattr(optimizer_module, "_run", lambda model: (runs.append(model), original(model)))
        optimize(MODEL, OBJECTIVE, [constraint.LongOnly(), constraint.FullyInvested()])
        assert len(runs) == 1

    def test_a_violation_that_survives_the_re_solve_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """If the solution still violates its constraints without presolve, nothing is returned."""
        monkeypatch.setattr(optimizer_module, "_primal_violation", lambda model: 0.5)
        with pytest.raises(OptimizationError, match=r"violates the constraints by 0\.5"):
            optimize(MODEL, OBJECTIVE, [constraint.LongOnly(), constraint.FullyInvested()])

    def test_no_solution_means_no_violation(self) -> None:
        """An infeasible solve has no primal solution to check."""
        with mf.Model() as model:
            _two_budgets(model, "off")
            assert optimizer_module._primal_violation(model) == 0.0

    def test_an_unsolved_model_has_nothing_to_check(self) -> None:
        """Before a solve there is no solution, so nothing is violated."""
        with mf.Model() as model:
            model.variable(2, mf.Domain.greaterThan(0.0))
            assert optimizer_module._primal_violation(model) == 0.0
