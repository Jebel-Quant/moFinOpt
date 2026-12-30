# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Recording the Fusion calls that build a model, for :mod:`mofinopt._export`.

The tracer patches the public static functions of ``Expr``, ``Domain``, ``Var`` and
``Matrix``, the building methods of ``Model`` and the slicing methods of Fusion objects.
Each call becomes a statement whose arguments are a small tree: other statements,
constants, named arrays.
"""

from __future__ import annotations

import contextlib
import inspect
import keyword
import math
import numbers
import re
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import mosek.fusion as mf
import numpy as np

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

#: The exporter's own modules, whose frames say nothing about what the library is building.
_EXPORTER = "mofinopt._export"

_RESERVED = frozenset(
    {"np", "M", "Model", "Expr", "Domain", "Var", "Matrix", "ObjectiveSense", "weights", "value", "scale_level"}
)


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


def _unique(stem: str, taken: set[str]) -> str:
    """``stem``, or ``stem2``, ``stem3``... if taken."""
    if stem not in taken:
        return stem
    n = 2
    while f"{stem}{n}" in taken:
        n += 1
    return f"{stem}{n}"


class _Tracer:
    """Record Fusion calls as statements, for ``_Renderer`` to write as a script."""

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
            if module.startswith("mofinopt") and not module.startswith(_EXPORTER):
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
