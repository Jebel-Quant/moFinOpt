# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Export a problem as a standalone MOSEK Fusion script (``to_fusion``, #175).

``optimize`` builds a real Fusion model; ``to_fusion`` builds the same one while a
tracer records every Fusion call, then prints those calls as Python. Fusion objects stay
real (the library checks ``isinstance(x, mf.Parameter)``): the tracer only keeps a side
table from each object's ``id`` to the statement that made it. It patches the public
static functions of ``Expr``, ``Domain``, ``Var`` and ``Matrix``, the building methods of
``Model`` and the slicing methods of Fusion objects, and skips the calls Fusion makes
internally (a depth counter). The patches are process-wide, so one lock serialises
tracing, and calls from any thread but the exporting one go straight to the original:
another thread's problem never ends up in the script. The patches are removed before
``to_fusion`` returns.

Each recorded call is a statement whose arguments are a small tree: other statements,
constants, named arrays. Pure statements (expressions and domains) used once are inlined
into their user; the rest become named Python variables. Helper variables take their
name from the library function or cache key that created them.

The tracer is in ``_export_trace.py`` and the writer in ``_export_script.py``.
"""

from __future__ import annotations

import contextlib
import dataclasses
import keyword
import numbers
import threading
from collections.abc import Iterable, Iterator, Mapping
from typing import Any

import mosek.fusion as mf
import numpy as np

from mofinopt._build import _build, _check_arguments
from mofinopt._constraint import Constraint
from mofinopt._export_script import _script
from mofinopt._export_trace import _RESERVED, _identifier, _patched, _Tracer, _tracing, _unique
from mofinopt._problem import Problem, Vector, align
from mofinopt._problem._core import ProblemCore
from mofinopt._solver import _SolverOptions
from mofinopt.objective import Objective
from mofinopt.risk import RiskModel

_LOCK = threading.Lock()


# ---- labels for the comments and arrays ------------------------------------------------


def _as_array(value: Any, assets: tuple) -> np.ndarray | None:
    """``value`` as a float array if it is one (more than one entry) or a per-asset mapping, else ``None``."""
    if isinstance(value, np.ndarray):
        return np.asarray(value, dtype=np.float64) if value.dtype.kind == "f" and value.size > 1 else None
    if isinstance(value, Mapping) or (hasattr(value, "keys") and hasattr(value, "__getitem__")):
        with contextlib.suppress(Exception):
            return np.asarray(align(value, assets, "value"), dtype=np.float64)
    return None


def _fields(item: Any) -> Iterator[tuple[str, Any]]:
    """``(name, value)`` of a dataclass's fields, or of an object's attributes."""
    if dataclasses.is_dataclass(item) and not isinstance(item, type):
        for f in dataclasses.fields(item):
            yield f.name, getattr(item, f.name)
    else:
        yield from vars(item).items()


def _find(array: np.ndarray, arrays: Iterable[np.ndarray]) -> bool:
    """Whether ``arrays`` holds one equal to ``array``."""
    return any(known.shape == array.shape and np.array_equal(known, array) for known in arrays)


def _arrays_of(items: Iterable[Any], assets: tuple) -> dict[str, tuple[np.ndarray, str]]:
    """Float arrays held by ``items`` (dataclass fields and attributes) by field name, with their origin."""
    found: dict[str, tuple[np.ndarray, str]] = {}
    for item in items:
        for name, value in _fields(item):
            array = _as_array(value, assets)
            if array is not None and not _find(array, (known for known, _ in found.values())):
                found[_unique(_identifier(name), set(found) | _RESERVED)] = (array, f"{type(item).__name__}.{name}")
    return found


def _describe(item: Any, arrays: Mapping[str, np.ndarray], assets: tuple) -> str:
    """``Name(field=value, ...)`` for a comment, with arrays shown by name; defaults are left out."""
    if not dataclasses.is_dataclass(item) or isinstance(item, type):
        return repr(item) if type(item).__repr__ is not object.__repr__ else type(item).__name__
    parts = [
        f"{f.name}={_show(getattr(item, f.name), arrays, assets)}"
        for f in dataclasses.fields(item)
        if f.repr and (f.default is dataclasses.MISSING or not _same(getattr(item, f.name), f.default))
    ]
    return f"{type(item).__name__}({', '.join(parts)})"


def _show(value: Any, arrays: Mapping[str, np.ndarray], assets: tuple) -> str:
    """One field's value for a comment: arrays by name, nested inputs described."""
    array = _as_array(value, assets)
    if array is not None:
        return _array_name(array, arrays)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _describe(value, arrays, assets)
    if isinstance(value, (list, tuple)) and not all(isinstance(v, numbers.Real) for v in value):
        return _show_items(value, arrays, assets)
    if callable(value):
        return getattr(value, "__name__", "<function>")
    return repr(value)


def _array_name(array: np.ndarray, arrays: Mapping[str, np.ndarray]) -> str:
    """The name of the first of ``arrays`` equal to ``array``, or its shape."""
    names = (name for name, known in arrays.items() if _find(array, [known]))
    return next(names, f"<array {array.shape}>")


def _show_items(value: list | tuple, arrays: Mapping[str, np.ndarray], assets: tuple) -> str:
    """A list or tuple with each item shown."""
    inner = ", ".join(_show(v, arrays, assets) for v in value)
    if isinstance(value, list):
        return f"[{inner}]"
    return f"({inner}{',' if len(value) == 1 else ''})"


def _same(value: Any, default: Any) -> bool:
    """``value == default`` without numpy's elementwise comparison."""
    if isinstance(value, np.ndarray) or isinstance(default, np.ndarray):
        return False
    try:
        return bool(value == default)
    except (TypeError, ValueError):
        return False


# ---- the public function ----------------------------------------------------------------


def to_fusion(
    risk_model: RiskModel,
    objective: Objective,
    constraints: Iterable[Constraint] = (),
    *,
    initial_weights: Vector | None = None,
    time_limit: float | None = None,
    mip_gap: float | None = None,
    data: Mapping[str, Any] | None = None,
    data_module: str | None = None,
) -> str:
    """Return a standalone MOSEK Fusion script for the problem ``optimize`` would solve.

    The script builds the same model ``optimize`` builds, call for call, with a comment
    naming the constraint or objective behind each block; it then solves it and leaves
    ``weights`` (in the risk model's asset order) and ``value`` (the solver's objective)
    behind. Use it to hand a model to someone working in Fusion, to see exactly what
    ``optimize`` solves, or to start a custom model. No license is needed: nothing is
    solved here.

    The model is all of it: what ``optimize`` computes around the solve is not. The
    script does not diagnose infeasibility, check the reported solution's violation,
    report statistics or settle ``constraint.SelfFinancing``'s cost overpayment; ratio
    objectives (``MaximizeSharpe``, ``MaximizeDiversification``) get their ``y / z``
    rescaling. ``constraint.Custom`` and ``objective.Custom`` appear as the Fusion calls
    their functions made.

    >>> from mofinopt import constraint, objective, risk, to_fusion
    >>> model = risk.SampleCovariance([[0.04, 0.01], [0.01, 0.09]], assets=["a", "b"])
    >>> long_only = [constraint.LongOnly(), constraint.FullyInvested()]
    >>> script = to_fusion(model, objective.MinimizeRisk(), long_only)
    >>> for line in script.splitlines():
    ...     if "M.constraint(w" in line or "M.objective" in line:
    ...         print(line.strip())
    M.constraint(w, Domain.greaterThan(0.0))
    M.objective(ObjectiveSense.Minimize, volatility)

    Args:
        risk_model: A model from :mod:`mofinopt.risk`.
        objective: An objective from :mod:`mofinopt.objective`.
        constraints: Constraints and risk limits, as for ``optimize``.
        initial_weights: The current holdings, as for ``optimize``.
        time_limit: Seconds, written as ``M.setSolverParam("optimizerMaxTime", ...)``.
        mip_gap: Written as ``M.setSolverParam("mioTolRelGap", ...)``.
        data: Names for arrays, ``{name: array}``: an array of the model equal to one of
            these (or to its transpose) is written by that name. Other arrays are named
            after the input field holding them (``expected_returns``) or ``dataN``.
        data_module: Import the arrays named in ``data`` from this module
            (``from <data_module> import ...``) instead of writing them out.

    Returns:
        The script, as Python source.

    Raises:
        TypeError: If an argument is not a risk model, objective or constraint.
        ValueError: If labelled inputs do not match the risk model's assets, a solver
            setting is out of range, or ``data_module`` is given without ``data`` or is
            not the dotted name of a module.
        NotImplementedError: If the model holds a Fusion object the exporter cannot write.

    """
    constraints = _check_arguments(risk_model, objective, constraints)
    options = _SolverOptions(time_limit, mip_gap, False)
    named = _checked_data(data, data_module)
    assets = risk_model.assets
    arrays, origins = _named_arrays(named, [objective, *constraints, risk_model], assets)
    with _LOCK, mf.Model("mofinopt") as model:
        tracer = _Tracer(model, arrays, frozenset(named) if data_module else frozenset())
        with _commenting(tracer, objective, arrays, assets), _tracing(tracer):
            tracer.comment("weights")
            problem = _build(model, risk_model, objective, constraints, initial_weights)
            options.apply(model)
    if tracer.unrendered:
        msg = f"to_fusion cannot write these Fusion objects yet: {sorted(set(tracer.unrendered))}"
        raise NotImplementedError(msg)
    tracer.keep = {tracer.index[id(v)] for v in (problem.weights, problem.scale) if v is not None}
    return _script(tracer, problem, objective, data_module, origins)


def _checked_data(data: Mapping[str, Any] | None, data_module: str | None) -> dict[str, np.ndarray]:
    """The user's ``data`` as float arrays, after checking the names (and that a module has some)."""
    if data_module is not None:
        _check_data_module(data, data_module)
    named = {name: np.asarray(value, dtype=np.float64) for name, value in (data or {}).items()}
    for name in named:
        if not _is_name(name) or name in _RESERVED:
            msg = f"data name {name!r} is not usable as a Python variable"
            raise ValueError(msg)
    return named


def _check_data_module(data: Mapping[str, Any] | None, data_module: str) -> None:
    """Require names to import, and the dotted name of a module to import them from."""
    if not data:
        msg = "data_module needs data: the names to import from it"
        raise ValueError(msg)
    if not all(_is_name(part) for part in data_module.split(".")):
        msg = f"data_module {data_module!r} is not the dotted name of a module"
        raise ValueError(msg)


def _is_name(text: str) -> bool:
    """Whether ``text`` can name a Python variable."""
    return text.isidentifier() and not keyword.iskeyword(text)


def _named_arrays(
    named: dict[str, np.ndarray], items: list[Any], assets: tuple
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """The user's arrays plus the inputs' own (by field name), and where the latter come from."""
    arrays = dict(named)
    origins: dict[str, str] = {}
    for name, (value, origin) in _arrays_of(items, assets).items():
        if not _find(value, arrays.values()):
            unique = _unique(name, set(arrays) | _RESERVED)
            arrays[unique] = value
            origins[unique] = origin
    return arrays, origins


@contextlib.contextmanager
def _commenting(
    tracer: _Tracer, objective: Objective, arrays: Mapping[str, np.ndarray], assets: tuple
) -> Iterator[None]:
    """Comment each constraint's block (``ProblemCore.owned_by``) and the objective's (its ``_apply``)."""
    original_owned_by = ProblemCore.owned_by
    original_apply = type(objective)._apply

    @contextlib.contextmanager
    def owned_by(self: ProblemCore, owner: object) -> Iterator[None]:
        """Comment on the block, then attribute its rows as usual."""
        if not tracer.is_foreign():
            tracer.comment(_describe(owner, arrays, assets))
        with original_owned_by(self, owner):
            yield

    def apply(self: Objective, problem: Problem) -> None:
        """Comment (for the exported objective, not one it wraps), then apply it."""
        if self is objective and not tracer.is_foreign():
            tracer.comment(f"objective: {_describe(self, arrays, assets)}")
        return original_apply(self, problem)

    with _patched(ProblemCore, "owned_by", owned_by), _patched(type(objective), "_apply", apply):
        yield
