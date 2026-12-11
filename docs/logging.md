# Logging

moFinOpt logs through Python's standard `logging` module and, like any library,
never configures it. It adds a `NullHandler` to the `mofinopt` logger and nothing
else: no handlers, no levels, no output unless your application asks for it.

## Loggers

| Logger | What it logs |
|---|---|
| `mofinopt.optimizer` | builds, solves, warnings and infeasibility diagnosis of `optimize`, `frontier` and `risk_budgeting` |
| `mofinopt.multiperiod` | the diagnosis re-solves of `multiperiod.optimize` (its solves log through `mofinopt.optimizer`) |
| `mofinopt._problem` | what each constraint added to the model |
| `mofinopt.solver` | MOSEK's own log, one record per line |

They all sit under `mofinopt`, so one setting covers them all:
`logging.getLogger("mofinopt").setLevel(...)`.

## Levels

| Level | Records |
|---|---|
| `DEBUG` | one per constraint (rows, variables and integer variables it added), one per build (the model's size), one per re-solve while diagnosing infeasibility; on `mofinopt.solver`, MOSEK's log |
| `INFO` | one per solve: status, solver time and size; the start of an infeasibility diagnosis |
| `WARNING` | recoverable surprises: a solution that violated its constraints and is solved again without presolve (#129), an integer solution accepted without proof of optimality (`accept_feasible=True`), trading costs the solver overpaid and that were returned to cash |

Errors are raised as `OptimizationError` (or `LicenseError`), not logged, so you
handle or report them once, where you catch them.

No record contains results: weights, returns and risk figures stay out of the logs
at every level. Constraint records name the constraint by its `repr`, which includes
the arguments you passed (bounds, limits).

## Structured fields

Every record carries `extra` fields, for JSON or other structured handlers:

| Field | On | Meaning |
|---|---|---|
| `run_id` | every record | one id per call of `optimize`, `frontier`, `risk_budgeting` or `multiperiod.optimize` |
| `event` | every record | `apply`, `build`, `solve`, `diagnosis`, `diagnosis_solve`, `resolve_without_presolve`, `accept_feasible`, `overpayment_returned`, `solver_log` |
| `status` | `solve` | `optimal`, `feasible`, or MOSEK's problem status (`PrimalInfeasible`, ...) |
| `solve_seconds` | `solve` | MOSEK's optimizer time |
| `mip_gap` | `solve`, `accept_feasible` | relative gap for integer problems, else `None` |
| `variables`, `constraints`, `cones`, `integer_variables` | `build`, `solve`, `apply` | model size (for `apply`: what the constraint added) |
| `constraint` | `apply` | the constraint's class name |
| `objective`, `assets` | `build` | the objective's class name, the number of assets |
| `violation` | `resolve_without_presolve` | the largest violation in the first solution |
| `overpaid` | `overpayment_returned` | the amount returned to cash |

The same `run_id` is on every result: `PortfolioResult.run_id`. A `frontier` call's
results share one, as do the periods of a plan. Log records, results and anything
you store alongside them can be matched up later.

## Recipes

Plain text, one line per solve:

```python
import logging

logging.basicConfig(format="%(asctime)s %(levelname)s %(name)s [%(run_id)s] %(message)s")
logging.getLogger("mofinopt").setLevel(logging.INFO)
```

`%(run_id)s` works because every moFinOpt record has the field. If other libraries
log through the same handler, give it a filter or a format without `run_id`.

JSON, for a log pipeline (here with the standard library only):

```python
import json
import logging

FIELDS = ("run_id", "event", "status", "solve_seconds", "mip_gap", "variables", "constraints")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "time": self.formatTime(record),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        payload.update({key: getattr(record, key) for key in FIELDS if hasattr(record, key)})
        return json.dumps(payload)


handler = logging.StreamHandler()
handler.setFormatter(JsonFormatter())
library = logging.getLogger("mofinopt")
library.addHandler(handler)
library.setLevel(logging.INFO)
```

MOSEK's own log, for one investigation:

```python
logging.getLogger("mofinopt.solver").setLevel(logging.DEBUG)
```

The solver log is attached to a model only when `mofinopt.solver` is enabled for
`DEBUG`, so it costs nothing otherwise.

Silence everything but warnings:

```python
logging.getLogger("mofinopt").setLevel(logging.WARNING)
```

## Warnings and logging

Python's `warnings` module is for the developer writing the code (deprecations,
API misuse); `logging` is for what happens at run time. moFinOpt uses logging for
the run-time events above.
