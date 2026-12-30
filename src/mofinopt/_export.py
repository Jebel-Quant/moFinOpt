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
"""

from __future__ import annotations

import contextlib
import dataclasses
import inspect
import keyword
import math
import numbers
import re
import threading
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

import mosek.fusion as mf
import numpy as np

from mofinopt._build import _build, _check_arguments
from mofinopt._constraint import Constraint
from mofinopt._problem import Problem, Vector, align
from mofinopt._problem._core import ProblemCore
from mofinopt._solver import _SolverOptions
from mofinopt.objective import Objective
from mofinopt.objective._base import _Ratio
from mofinopt.risk import RiskModel

_STATIC_CLASSES = {"Expr": "expr", "Domain": "domain", "Var": "var", "Matrix": "matrix"}
_MODEL_METHODS = ("variable", "constraint", "objective", "parameter", "setSolverParam")
_PURE_METHODS = ("index", "pick", "slice", "transpose", "reshape", "diag", "antidiag", "tril", "asExpr")
_OBJECT_METHODS = (*_PURE_METHODS, "makeInteger", "make_integer", "makeContinuous", "make_continuous", "setValue")
# Library frames that say nothing about what a variable is for.
_GENERIC_FRAMES = frozenset(
    {
        "build",
        "cached",
        "traced",
        "_apply",
        "apply",
        "constrain",
        "limit",
        "_build",
        "__init__",
        "owned_by",
        "function",
        "<lambda>",
        "<listcomp>",
        "<genexpr>",
        "<dictcomp>",
    }
)
_RESERVED = frozenset(
    {"np", "M", "Model", "Expr", "Domain", "Var", "Matrix", "ObjectiveSense", "weights", "value", "scale_level"}
)
_WIDTH = 100
_LOCK = threading.Lock()


# ---- the statement tree ---------------------------------------------------------------


@dataclass(frozen=True)
class _Ref:
    """A reference to the result of statement ``index``."""

    index: int


@dataclass(frozen=True)
class _Call:
    """``head(args...)``; ``head`` is a dotted name or a ``(receiver, method)`` pair."""

    head: str | tuple[Any, str]
    args: tuple[Any, ...]


@dataclass(frozen=True)
class _Seq:
    """A list or tuple literal of nodes."""

    items: tuple[Any, ...]
    brackets: str = "[]"


@dataclass
class _Stmt:
    """One recorded call, or a comment (``call`` None)."""

    call: _Call | None
    hint: str
    pure: bool
    comment: str | None = None
    refs: list[int] = field(default_factory=list)


def _refs(node: Any) -> Iterator[int]:
    """The statements ``node`` refers to."""
    if isinstance(node, _Ref):
        yield node.index
    elif isinstance(node, _Call):
        if isinstance(node.head, tuple):
            yield from _refs(node.head[0])
        for arg in node.args:
            yield from _refs(arg)
    elif isinstance(node, _Seq):
        for item in node.items:
            yield from _refs(item)


def _float(value: float) -> str:
    """Python source for a float, including infinities."""
    if math.isinf(value):
        return "float('inf')" if value > 0 else "-float('inf')"
    if math.isnan(value):
        return "float('nan')"
    return repr(float(value))


def _scalar(value: Any) -> str | None:
    """Python source for a scalar argument (number, string, ``None``, objective sense), else ``None``."""
    if isinstance(value, bool) or value is None:
        return repr(value)
    if isinstance(value, numbers.Integral):
        return repr(int(value))
    if isinstance(value, numbers.Real):
        return _float(float(value))
    if isinstance(value, str):
        return repr(value)
    if type(value).__name__ == "ObjectiveSense":
        return str(value)
    return None


def _identifier(text: str) -> str:
    """A Python identifier built from ``text``."""
    stem = re.sub(r"\W+", "_", text).strip("_").lower() or "t"
    if stem[0].isdigit() or keyword.iskeyword(stem):
        stem = f"_{stem}"
    return stem


# ---- the tracer -----------------------------------------------------------------------


class _Tracer:
    """Record Fusion calls as statements and render them as a script."""

    def __init__(self, model: mf.Model, arrays: dict[str, np.ndarray], imported: frozenset[str]) -> None:
        """Trace calls on ``model``; name ``arrays`` by their key, ``imported`` ones come from a module."""
        self.model = model
        #: The exporting thread: calls from any other one are not recorded.
        self.thread = threading.get_ident()
        self.arrays = arrays
        self.imported = imported
        self.used_arrays: dict[str, np.ndarray] = {}
        self.statements: list[_Stmt] = []
        self.index: dict[int, int] = {}
        self.alive: list[Any] = []  # keeps traced objects alive, so their ids stay unique
        self.depth = 0
        self.unrendered: list[str] = []
        #: Statements that get a Python name even when nothing refers to them.
        self.keep: set[int] = set()
        #: The Python name of each named statement, filled by :meth:`lines`.
        self.names: dict[int, str] = {}

    # -- recording --------------------------------------------------------------------

    def is_foreign(self) -> bool:
        """Whether the caller runs in another thread than the export."""
        return threading.get_ident() != self.thread

    def bind(self, obj: Any, statement: int) -> None:
        """Remember that ``obj`` is the result of ``statement``."""
        self.index[id(obj)] = statement
        self.alive.append(obj)

    def comment(self, text: str) -> None:
        """Add a comment line (whitespace runs, newlines included, become one space)."""
        self.statements.append(_Stmt(None, "", pure=False, comment=" ".join(text.split())))

    def array(self, value: np.ndarray) -> str:
        """The name of a float array: a known one (or its transpose), else a new one."""
        value = np.asarray(value, dtype=np.float64)
        for name, known in self.arrays.items():
            if known.shape == value.shape and np.array_equal(known, value):
                self.used_arrays[name] = known
                return name
            if known.ndim == 2 and known.T.shape == value.shape and np.array_equal(known.T, value):
                self.used_arrays[name] = known
                return f"{name}.T"
        name = _unique(_identifier(f"data{len(self.arrays)}"), set(self.arrays) | _RESERVED)
        self.arrays[name] = value
        self.used_arrays[name] = value
        return name

    def node(self, value: Any) -> Any:
        """The tree node for an argument of a Fusion call."""
        if value is self.model:
            return "M"
        if id(value) in self.index:
            return _Ref(self.index[id(value)])
        scalar = _scalar(value)
        if scalar is not None:
            return scalar
        if isinstance(value, np.ndarray):
            return repr(value.tolist()) if value.dtype.kind in "iub" else self.array(value)
        if isinstance(value, (list, tuple)):
            return self.sequence(value)
        self.unrendered.append(type(value).__name__)
        return f"<{type(value).__name__}>"

    def sequence(self, value: list | tuple) -> Any:
        """A list or tuple argument: integers as a literal, floats as an array, else item by item."""
        if value and all(isinstance(v, numbers.Real) and not isinstance(v, bool) for v in value):
            if all(isinstance(v, numbers.Integral) for v in value):
                return repr([int(v) for v in value])
            return self.array(np.asarray(value, dtype=np.float64))
        items = tuple(self.node(v) for v in value)
        return _Seq(items, "[]" if isinstance(value, list) else "()")

    def record(
        self, head: str | tuple[Any, str], args: tuple, kwargs: dict, result: Any, *, pure: bool, hint: str
    ) -> None:
        """Add the statement ``result = head(*args, **kwargs)``."""
        nodes = tuple(self.node(a) for a in args) + tuple(_Call(f"{k}=", (self.node(v),)) for k, v in kwargs.items())
        head_node = (self.node(head[0]), head[1]) if isinstance(head, tuple) else head
        call = _Call(head_node, nodes)
        self.statements.append(_Stmt(call, hint, pure, refs=list(_refs(call))))
        if result is not None and not isinstance(result, (numbers.Number, str)):
            self.bind(result, len(self.statements) - 1)

    # -- rendering --------------------------------------------------------------------

    def lines(self) -> list[str]:
        """The model-building lines, indented for the ``with Model(...)`` block."""
        live = [s.call is None or not s.pure for s in self.statements]
        uses: Counter[int] = Counter()
        for i in reversed(range(len(self.statements))):
            statement = self.statements[i]
            if statement.call is not None and statement.pure and uses[i]:
                live[i] = True
            if live[i]:
                uses.update(statement.refs)
        inline = {i for i, s in enumerate(self.statements) if live[i] and s.pure and uses[i] == 1} - self.keep
        taken = set(self.arrays) | _RESERVED
        names = self.names
        out: list[str] = []
        for i, statement in enumerate(self.statements):
            if statement.comment is not None:
                out += ["", f"    # {statement.comment}"]
                continue
            if not live[i] or i in inline:
                continue
            target = ""
            if uses[i] or i in self.keep:
                names[i] = _unique(_identifier(statement.hint), taken)
                taken.add(names[i])
                target = f"{names[i]} = "
            out += self.format(statement.call, names, inline, prefix=f"    {target}")
        return out

    def text(self, node: Any, names: dict[int, str], inline: set[int]) -> str:
        """``node`` on one line."""
        if isinstance(node, _Ref):
            if node.index in inline:
                return self.text(self.statements[node.index].call, names, inline)
            return names[node.index]
        if isinstance(node, _Seq):
            inner = ", ".join(self.text(n, names, inline) for n in node.items)
            if node.brackets == "()" and len(node.items) == 1:
                inner += ","
            return f"{node.brackets[0]}{inner}{node.brackets[1]}"
        if isinstance(node, _Call):
            if isinstance(node.head, str) and node.head.endswith("="):  # keyword argument
                return node.head + self.text(node.args[0], names, inline)
            head = self.head(node, names, inline)
            return f"{head}({', '.join(self.text(a, names, inline) for a in node.args)})"
        return str(node)

    def head(self, node: _Call, names: dict[int, str], inline: set[int]) -> str:
        """The function part of a call: a dotted name, or ``receiver.method``."""
        if isinstance(node.head, str):
            return node.head
        return f"{self.text(node.head[0], names, inline)}.{node.head[1]}"

    def format(self, node: Any, names: dict[int, str], inline: set[int], prefix: str, suffix: str = "") -> list[str]:
        """``node`` as lines no wider than ``_WIDTH`` where it can be broken."""
        flat = prefix + self.text(node, names, inline) + suffix
        if len(flat) <= _WIDTH:
            return [flat]
        if isinstance(node, _Ref) and node.index in inline:
            call = self.statements[node.index].call
            return self.format(call, names, inline, prefix, suffix)
        indent = " " * (len(prefix) - len(prefix.lstrip()) + 4)
        if isinstance(node, _Call) and not (isinstance(node.head, str) and node.head.endswith("=")):
            head = self.head(node, names, inline)
            lines = [f"{prefix}{head}("]
            for arg in node.args:
                lines += self.format(arg, names, inline, indent, ",")
            return [*lines, f"{indent[:-4]}){suffix}"]
        if isinstance(node, _Seq) and node.items:
            lines = [f"{prefix}{node.brackets[0]}"]
            for item in node.items:
                lines += self.format(item, names, inline, indent, ",")
            return [*lines, f"{indent[:-4]}{node.brackets[1]}{suffix}"]
        return [flat]


def _unique(stem: str, taken: set[str]) -> str:
    """``stem``, or ``stem2``, ``stem3``... if taken."""
    if stem not in taken:
        return stem
    n = 2
    while f"{stem}{n}" in taken:
        n += 1
    return f"{stem}{n}"


def _purpose(*, by_key: bool = True) -> str | None:
    """What the library code on the stack is building, for naming its results.

    A variable is named best by the nearest cache key (``trade_size``, ``cvar``), an
    expression by the innermost library function that is not plumbing (``trades``);
    ``by_key`` picks the first, falling back to the second.
    """
    frame = inspect.currentframe()
    function: str | None = None
    try:
        while frame is not None:
            module = frame.f_globals.get("__name__", "")
            code = frame.f_code.co_name
            if module.startswith("mofinopt") and module != __name__:
                key = frame.f_locals.get("key") if code == "cached" else None
                if isinstance(key, str) and (by_key or function is None):
                    return key.split(":")[0]
                if function is None and code not in _GENERIC_FRAMES:
                    function = code.lstrip("_")
            frame = frame.f_back
        return function
    finally:
        del frame


@contextlib.contextmanager
def _patched(owner: type, attr: str, value: Any) -> Iterator[None]:
    """Set ``owner.attr`` to ``value`` for the block, restoring (or removing) it after."""
    had = attr in owner.__dict__
    original = owner.__dict__.get(attr)
    setattr(owner, attr, value)
    try:
        yield
    finally:
        if had:
            setattr(owner, attr, original)
        else:
            delattr(owner, attr)


def _wrap(
    stack: contextlib.ExitStack, tracer: _Tracer, owner: type, attr: str, *, head: Any, pure: bool, hint: Any
) -> None:
    """Replace ``owner.attr`` (until ``stack`` closes) by a version that records its top-level calls."""
    original = owner.__dict__[attr]
    static = isinstance(original, staticmethod)
    function = original.__func__ if static else original

    def traced(*args: Any, **kwargs: Any) -> Any:
        """Call the original; record the call unless Fusion or another thread made it."""
        if tracer.is_foreign() or tracer.depth:
            return function(*args, **kwargs)
        tracer.depth += 1
        try:
            result = function(*args, **kwargs)
        finally:
            tracer.depth -= 1
        call_args = args if static else args[1:]
        tracer.record(head(args), call_args, kwargs, result, pure=pure, hint=hint(args))
        return result

    stack.enter_context(_patched(owner, attr, staticmethod(traced) if static else traced))


def _variable_hint(args: tuple) -> str:
    """A variable's Fusion name if it has one, else what built it."""
    if len(args) > 1 and isinstance(args[1], str):
        return args[1]
    return _purpose() or "v"


def _expression_hint(default: str) -> Any:
    """A hint function naming an expression after the library function that built it."""
    return lambda _args: _purpose(by_key=False) or default


def _method_head(attr: str) -> Any:
    """A head function for ``receiver.attr(...)``."""
    return lambda args: (args[0], attr)


def _wrap_static(stack: contextlib.ExitStack, tracer: _Tracer) -> None:
    """Trace the public static functions of ``Expr``, ``Domain``, ``Var`` and ``Matrix``."""
    for name, default in _STATIC_CLASSES.items():
        cls = getattr(mf, name)
        for attr, value in list(cls.__dict__.items()):
            if not attr.startswith("_") and isinstance(value, staticmethod):
                head = f"{name}.{attr}"
                _wrap(stack, tracer, cls, attr, head=lambda _a, h=head: h, pure=True, hint=_expression_hint(default))


def _wrap_model(stack: contextlib.ExitStack, tracer: _Tracer) -> None:
    """Trace the methods that add to a ``Model``."""
    for attr in _MODEL_METHODS:
        hint = _variable_hint if attr in ("variable", "parameter") else (lambda _a, a=attr: _purpose() or a)
        _wrap(stack, tracer, mf.Model, attr, head=_method_head(attr), pure=False, hint=hint)


def _wrap_objects(stack: contextlib.ExitStack, tracer: _Tracer) -> None:
    """Trace the slicing and typing methods of Fusion's variables, expressions and parameters."""
    classes = {cls for cls in vars(mf).values() if isinstance(cls, type)}
    for cls in classes:
        for attr in _OBJECT_METHODS:
            value = cls.__dict__.get(attr)
            if callable(value) and not isinstance(value, (staticmethod, classmethod)):
                pure = attr in _PURE_METHODS
                _wrap(stack, tracer, cls, attr, head=_method_head(attr), pure=pure, hint=_expression_hint("expr"))


@contextlib.contextmanager
def _tracing(tracer: _Tracer) -> Iterator[None]:
    """Patch the Fusion API so that ``tracer`` records every call made by the library."""
    with contextlib.ExitStack() as stack:
        _wrap_static(stack, tracer)
        _wrap_model(stack, tracer)
        _wrap_objects(stack, tracer)
        yield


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
        names = [name for name, known in arrays.items() if known.shape == array.shape and np.array_equal(known, array)]
        return names[0] if names else f"<array {array.shape}>"
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _describe(value, arrays, assets)
    if isinstance(value, (list, tuple)) and not all(isinstance(v, numbers.Real) for v in value):
        inner = ", ".join(_show(v, arrays, assets) for v in value)
        return f"[{inner}]" if isinstance(value, list) else f"({inner}{',' if len(value) == 1 else ''})"
    if callable(value):
        return getattr(value, "__name__", "<function>")
    return repr(value)


def _same(value: Any, default: Any) -> bool:
    """``value == default`` without numpy's elementwise comparison."""
    if isinstance(value, np.ndarray) or isinstance(default, np.ndarray):
        return False
    try:
        return bool(value == default)
    except (TypeError, ValueError):
        return False


def _literal(value: np.ndarray) -> str:
    """``np.array([...])`` source that reproduces ``value`` exactly."""
    if value.size and np.all(value == value.flat[0]):
        shape = value.shape[0] if value.ndim == 1 else value.shape
        return f"np.full({shape}, {_float(value.flat[0])})"
    if value.ndim == 1:
        return _wrapped("np.array([", [_float(v) for v in value], "])")
    rows = [_wrapped("[", [_float(v) for v in row], "]", indent=8) for row in value.reshape(value.shape[0], -1)]
    reshape = "" if value.ndim == 2 else f".reshape{value.shape}"
    return "np.array(\n    [\n" + "".join(f"        {row},\n" for row in rows) + f"    ]\n){reshape}"


def _wrapped(opening: str, items: list[str], closing: str, indent: int = 0) -> str:
    """``opening items closing`` on one line, or filled lines of items if too wide."""
    flat = f"{opening}{', '.join(items)}{closing}"
    if indent + len(flat) <= _WIDTH:
        return flat
    pad = " " * (indent + 4)
    lines, line = [], pad
    for item in items:
        if len(line) + len(item) + 2 > _WIDTH and line.strip():
            lines.append(line.rstrip())
            line = pad
        line += f"{item}, "
    lines.append(line.rstrip())
    return opening + "\n" + "\n".join(lines) + "\n" + " " * indent + closing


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
    if data_module is not None and not data:
        msg = "data_module needs data: the names to import from it"
        raise ValueError(msg)
    if data_module is not None and not all(
        part.isidentifier() and not keyword.iskeyword(part) for part in data_module.split(".")
    ):
        msg = f"data_module {data_module!r} is not the dotted name of a module"
        raise ValueError(msg)
    named = {name: np.asarray(value, dtype=np.float64) for name, value in (data or {}).items()}
    for name in named:
        if not name.isidentifier() or keyword.iskeyword(name) or name in _RESERVED:
            msg = f"data name {name!r} is not usable as a Python variable"
            raise ValueError(msg)
    return named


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


def _script(
    tracer: _Tracer, problem: Problem, objective: Objective, data_module: str | None, origins: Mapping[str, str]
) -> str:
    """Assemble the script around the traced model-building lines."""
    body = tracer.lines()
    weights = tracer.names[tracer.index[id(problem.weights)]]
    readback = [f"    weights = np.array({weights}.level())"]
    if isinstance(objective, _Ratio) and problem.scale is not None:
        scale = tracer.names[tracer.index[id(problem.scale)]]
        readback = [f"    weights = np.array({weights}.level()) / {scale}.level()[0]"]
    imports = sorted(name for name in tracer.used_arrays if name in tracer.imported)
    used = {n for line in body for n in re.findall(r"\b(\w+)\b", line)}
    fusion = sorted(
        n for n in ("Domain", "Expr", "Matrix", "Model", "ObjectiveSense", "Var") if n in used or n == "Model"
    )
    lines = [
        '"""MOSEK Fusion model exported by mofinopt.to_fusion."""',
        "",
        "import numpy as np",
    ]
    if imports and data_module:
        lines.append(f"from {data_module} import {', '.join(imports)}")
    lines += [f"from mosek.fusion import {', '.join(fusion)}", ""]
    literals = [(n, v) for n, v in tracer.used_arrays.items() if n not in tracer.imported]
    for name, value in literals:
        if name in origins:
            lines.append(f"# {origins[name]}")
        lines.append(f"{name} = {_literal(value)}")
    if literals:
        lines.append("")
    lines += [
        'with Model("mofinopt") as M:',
        *body,
        "",
        "    M.solve()",
        *readback,
        "    value = M.primalObjValue()",
        "",
    ]
    return "\n".join(lines)
