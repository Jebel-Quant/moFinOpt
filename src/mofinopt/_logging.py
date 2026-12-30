# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Logging for moFinOpt: named loggers, structured fields, a run id, and MOSEK's own log.

The library emits records and never configures logging: ``mofinopt/__init__.py`` adds
a :class:`logging.NullHandler` to the ``mofinopt`` logger and nothing else, so the
application chooses handlers, formats and levels. Every record carries ``extra``
fields for structured handlers:

- ``run_id``: one id per call of ``optimize``, ``frontier``, ``risk_budgeting`` or
  ``multiperiod.optimize``, shared by all its records and set on its results;
- ``event``: what happened (``"build"``, ``"solve"``, ``"diagnosis"``,
  ...), plus fields of its own.

Records never contain results such as weights; MOSEK's log (logger
``mofinopt.solver``) is attached only when that logger is enabled for ``DEBUG``.
"""

from __future__ import annotations

import contextvars
import logging
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import mosek.fusion as mf

#: The logger MOSEK's own log goes to, one record per line, at ``DEBUG``.
solver_logger = logging.getLogger("mofinopt.solver")

#: Builds, solves, warnings and diagnoses: one documented logger for the modules behind ``optimizer``.
optimizer_logger = logging.getLogger("mofinopt.optimizer")

_RUN_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar("mofinopt_run_id", default=None)


def current_run_id() -> str | None:
    """The id of the call being run, or ``None`` outside one."""
    return _RUN_ID.get()


@contextmanager
def run() -> Iterator[str]:
    """Give the records of one public call a fresh ``run_id``; yields it."""
    run_id = uuid.uuid4().hex[:12]
    token = _RUN_ID.set(run_id)
    try:
        yield run_id
    finally:
        _RUN_ID.reset(token)


def fields(event: str, **values: Any) -> dict[str, Any]:
    """The ``extra`` of a record: the current ``run_id``, the ``event`` and its own fields."""
    return {"run_id": _RUN_ID.get(), "event": event, **values}


def model_size(model: mf.Model) -> dict[str, int]:
    """The size of ``model``'s task: variables, constraint rows, cones and integer variables."""
    task = model.getTask()
    return {
        "variables": task.getnumvar(),
        "constraints": task.getnumcon(),
        "cones": task.getnumacc(),
        "integer_variables": task.getnumintvar(),
    }


class _SolverLog:
    """A stream for ``Model.setLogHandler`` that forwards MOSEK's log line by line."""

    def __init__(self) -> None:
        """Start with an empty line buffer."""
        self._buffer = ""

    def write(self, text: str) -> None:
        """Buffer ``text`` and log every complete, non-blank line."""
        self._buffer += text
        *lines, self._buffer = self._buffer.split("\n")
        for line in lines:
            self._emit(line)

    def flush(self) -> None:
        """Log what is left in the buffer."""
        self._emit(self._buffer)
        self._buffer = ""

    @staticmethod
    def _emit(line: str) -> None:
        """Log one line of MOSEK's output, unless it is blank."""
        if line.strip():
            solver_logger.debug("%s", line.rstrip(), extra=fields("solver_log"))


def attach_solver_log(model: mf.Model) -> None:
    """Send MOSEK's log for ``model`` to ``mofinopt.solver``, if that logger wants ``DEBUG``."""
    if solver_logger.isEnabledFor(logging.DEBUG):
        model.setLogHandler(_SolverLog())
