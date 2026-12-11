"""Logging: named loggers, levels, structured fields, the run id and MOSEK's own log."""

from __future__ import annotations

import logging

import numpy as np
import pytest

import mofinopt.optimizer as optimizer_module
from mofinopt import OptimizationError, constraint, frontier, multiperiod, objective, optimize, risk, risk_budgeting
from mofinopt._logging import _SolverLog, current_run_id, fields, run

MODEL = risk.SampleCovariance(np.diag([0.04, 0.09, 0.16]), assets=("a", "b", "c"))
MU = {"a": 0.05, "b": 0.08, "c": 0.10}
BOOK = [constraint.LongOnly(), constraint.FullyInvested()]


def _records(caplog: pytest.LogCaptureFixture, event: str) -> list[logging.LogRecord]:
    """The captured records of one ``event``."""
    return [record for record in caplog.records if getattr(record, "event", None) == event]


class TestConfiguration:
    """The library adds a NullHandler and configures nothing else."""

    def test_null_handler_and_no_level(self) -> None:
        """``mofinopt`` has a NullHandler, no level of its own, and propagates to the application's handlers."""
        library = logging.getLogger("mofinopt")
        assert any(isinstance(handler, logging.NullHandler) for handler in library.handlers)
        assert library.level == logging.NOTSET
        assert library.propagate

    def test_fields_carry_the_run_id(self) -> None:
        """Inside a run, every record's extra has its id; outside, ``None``."""
        assert fields("x")["run_id"] is None
        with run() as run_id:
            assert current_run_id() == run_id
            assert fields("x", a=1) == {"run_id": run_id, "event": "x", "a": 1}
        assert current_run_id() is None


@pytest.mark.usefixtures("mosek_license")
class TestSolve:
    """One INFO record per solve, DEBUG records for the build."""

    def test_one_info_record_per_solve(self, caplog: pytest.LogCaptureFixture) -> None:
        """The solve record has the status, time and size, and the result's run id."""
        with caplog.at_level(logging.INFO, logger="mofinopt"):
            result = optimize(MODEL, objective.MeanVariance(MU, 2.0), BOOK)
        (record,) = _records(caplog, "solve")
        assert record.levelno == logging.INFO
        assert record.name == "mofinopt.optimizer"
        assert record.status == "optimal"
        assert record.solve_seconds >= 0.0
        assert record.variables > 0
        assert record.mip_gap is None
        assert record.run_id == result.run_id
        assert result.run_id is not None

    def test_nothing_below_info_by_default_level(self, caplog: pytest.LogCaptureFixture) -> None:
        """At INFO there are no build records."""
        with caplog.at_level(logging.INFO, logger="mofinopt"):
            optimize(MODEL, objective.MinimizeRisk(), BOOK)
        assert not _records(caplog, "apply")
        assert not _records(caplog, "build")

    def test_debug_records_each_constraint_and_the_build(self, caplog: pytest.LogCaptureFixture) -> None:
        """Each constraint reports what it added; the build reports the model's size."""
        with caplog.at_level(logging.DEBUG, logger="mofinopt"):
            optimize(MODEL, objective.MinimizeRisk(), BOOK)
        applied = _records(caplog, "apply")
        assert [record.constraint for record in applied] == ["LongOnly", "FullyInvested"]
        assert applied[0].constraints == 3  # one bound row per asset
        (build,) = _records(caplog, "build")
        assert build.objective == "MinimizeRisk"
        assert build.assets == 3

    def test_results_are_not_logged(self, caplog: pytest.LogCaptureFixture) -> None:
        """No record mentions a weight."""
        with caplog.at_level(logging.DEBUG, logger="mofinopt"):
            result = optimize(MODEL, objective.MeanVariance(MU, 2.0), BOOK)
        text = "\n".join(record.getMessage() for record in caplog.records)
        assert all(f"{weight:.4f}" not in text for weight in result.weights.values() if abs(weight) > 1e-3)

    def test_each_call_gets_its_own_run_id(self) -> None:
        """Two calls, two ids."""
        first = optimize(MODEL, objective.MinimizeRisk(), BOOK)
        second = optimize(MODEL, objective.MinimizeRisk(), BOOK)
        assert first.run_id != second.run_id

    def test_frontier_shares_one_run_id(self, caplog: pytest.LogCaptureFixture) -> None:
        """Every point of a frontier has the same id, and one solve record."""
        with caplog.at_level(logging.INFO, logger="mofinopt"):
            results = frontier(MODEL, objective.MeanVariance(MU), BOOK, risk_aversions=[1.0, 2.0, 4.0])
        assert len({result.run_id for result in results}) == 1
        solves = _records(caplog, "solve")
        assert len(solves) == 3
        assert {record.run_id for record in solves} == {results[0].run_id}
        assert "at risk_aversion=2" in solves[1].getMessage()

    def test_risk_budgeting_and_plans_have_run_ids(self) -> None:
        """risk_budgeting and every period of a plan carry the call's id."""
        assert risk_budgeting(MODEL).run_id is not None
        plan = multiperiod.optimize(
            [multiperiod.Period(MODEL, objective.MeanVariance(MU, 2.0), BOOK) for _ in range(2)],
            initial_weights=[1 / 3, 1 / 3, 1 / 3],
        )
        assert plan.periods[0].run_id == plan.periods[1].run_id is not None


@pytest.mark.usefixtures("mosek_license")
class TestWarningsAndDiagnosis:
    """Recoverable surprises are warnings; diagnosing infeasibility is INFO and DEBUG."""

    def test_infeasible_solve_and_diagnosis(self, caplog: pytest.LogCaptureFixture) -> None:
        """The solve record says infeasible, then the diagnosis and its re-solves are logged."""
        tight = [*BOOK, constraint.PositionBounds(0.0, 0.2)]
        with caplog.at_level(logging.DEBUG, logger="mofinopt"), pytest.raises(OptimizationError):
            optimize(MODEL, objective.MinimizeRisk(), tight)
        (solve,) = _records(caplog, "solve")
        assert solve.status == "PrimalInfeasible"
        (diagnosis,) = _records(caplog, "diagnosis")
        assert diagnosis.levelno == logging.INFO
        assert _records(caplog, "diagnosis_solve")
        assert len({record.run_id for record in caplog.records}) == 1

    def test_plan_diagnosis_is_logged(self, caplog: pytest.LogCaptureFixture) -> None:
        """An infeasible plan logs its diagnosis re-solves too."""
        tight = [*BOOK, constraint.PositionBounds(0.0, 0.2)]
        periods = [multiperiod.Period(MODEL, objective.MinimizeRisk(), tight)]
        with caplog.at_level(logging.DEBUG, logger="mofinopt"), pytest.raises(OptimizationError):
            multiperiod.optimize(periods, initial_weights=[1 / 3, 1 / 3, 1 / 3])
        assert any(record.name == "mofinopt.multiperiod" for record in _records(caplog, "diagnosis_solve"))

    def test_resolve_without_presolve_is_a_warning(
        self, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A violated solution (#129) is logged before the second solve."""
        violations = iter([0.5, 0.0])
        monkeypatch.setattr(optimizer_module, "_primal_violation", lambda model: next(violations))
        with caplog.at_level(logging.WARNING, logger="mofinopt"):
            optimize(MODEL, objective.MinimizeRisk(), BOOK)
        (record,) = _records(caplog, "resolve_without_presolve")
        assert record.levelno == logging.WARNING
        assert record.violation == 0.5

    def test_accepting_a_feasible_solution_is_a_warning(self, caplog: pytest.LogCaptureFixture) -> None:
        """accept_feasible returns the unproven solution and says so."""
        rng = np.random.default_rng(0)
        n = 60
        a = rng.normal(size=(n, n))
        model = risk.SampleCovariance(a @ a.T / n + 0.01 * np.eye(n))
        goal = objective.MeanVariance(rng.normal(0.05, 0.03, n), risk_aversion=5.0)
        limits = [*BOOK, constraint.PositionBounds(0.0, 0.3), constraint.MaxPositions(8)]
        with caplog.at_level(logging.INFO, logger="mofinopt"):
            result = optimize(model, goal, limits, time_limit=1.0, accept_feasible=True)
        assert result.status == "feasible"
        (record,) = _records(caplog, "accept_feasible")
        assert record.levelno == logging.WARNING
        assert record.mip_gap == result.mip_gap
        (solve,) = _records(caplog, "solve")
        assert solve.status == "feasible"
        assert solve.integer_variables > 0

    def test_overpayment_returned_to_cash_is_a_warning(self, caplog: pytest.LogCaptureFixture) -> None:
        """At high risk aversion the solver overpays costs; the excess goes back to cash, with a warning."""
        assets = tuple(f"S{i}" for i in range(1, 9))
        mu = np.array([0.0720, 0.1552, 0.1754, 0.0898, 0.4290, 0.3929, 0.3217, 0.1838])
        a = np.random.default_rng(0).normal(size=(8, 8))
        model = risk.SampleCovariance(a @ a.T / 80 + 0.01 * np.eye(8), assets=assets)
        with caplog.at_level(logging.WARNING, logger="mofinopt"):
            optimize(
                model,
                objective.MeanVariance(mu, 100.0),
                [
                    constraint.LongOnly(),
                    constraint.Cash(0.0),
                    constraint.SelfFinancing(objective.TradingCost(0.01, 0.02)),
                ],
                initial_weights=np.full(8, 1 / 8),
            )
        (record,) = _records(caplog, "overpayment_returned")
        assert record.overpaid > 0.1


@pytest.mark.usefixtures("mosek_license")
class TestSolverLog:
    """MOSEK's own log goes to ``mofinopt.solver`` only when asked for."""

    def test_off_unless_debug(self, caplog: pytest.LogCaptureFixture) -> None:
        """At INFO, MOSEK's log is not even attached."""
        with caplog.at_level(logging.INFO, logger="mofinopt"):
            optimize(MODEL, objective.MinimizeRisk(), BOOK)
        assert not _records(caplog, "solver_log")

    def test_lines_at_debug(self, caplog: pytest.LogCaptureFixture) -> None:
        """With ``mofinopt.solver`` at DEBUG every non-blank line of MOSEK's log is a record."""
        with caplog.at_level(logging.DEBUG, logger="mofinopt.solver"):
            result = optimize(MODEL, objective.MinimizeRisk(), BOOK)
        lines = _records(caplog, "solver_log")
        assert lines
        assert all(record.name == "mofinopt.solver" for record in lines)
        assert all(record.getMessage().strip() for record in lines)
        assert {record.run_id for record in lines} == {result.run_id}


class TestSolverStream:
    """The stream splits MOSEK's chunks into lines."""

    def test_buffers_partial_lines_until_flush(self, caplog: pytest.LogCaptureFixture) -> None:
        """Complete lines are logged on write, the rest on flush, blank lines never."""
        stream = _SolverLog()
        with caplog.at_level(logging.DEBUG, logger="mofinopt.solver"):
            stream.write("first\n\nsec")
            assert [record.getMessage() for record in caplog.records] == ["first"]
            stream.write("ond\nthi")
            stream.flush()
            stream.flush()
        assert [record.getMessage() for record in caplog.records] == ["first", "second", "thi"]
