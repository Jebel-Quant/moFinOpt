# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Writing recorded Fusion calls as a Python script, for :mod:`mofinopt._export`.

Pure statements (expressions and domains) used once are written inside their user; the
rest become named Python variables.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

from mofinopt._export_trace import RESERVED, Call, Ref, Seq, Stmt, Tracer, float_source, identifier, unique_name
from mofinopt.objective._base import Ratio

if TYPE_CHECKING:
    from mofinopt._problem import Problem
    from mofinopt.objective import Objective

_WIDTH = 100


class Renderer:
    """Write a tracer's statements as Python lines."""

    def __init__(self, tracer: Tracer) -> None:
        """Decide which statements to write, and which of them inside their only user."""
        self.statements = tracer.statements
        self.keep = tracer.keep
        self.taken = set(tracer.arrays) | RESERVED
        #: The Python name of each named statement, filled by :meth:`lines`.
        self.names: dict[int, str] = {}
        self.live, self.uses = _usage(self.statements)
        self.inline = {
            i for i, s in enumerate(self.statements) if self.live[i] and s.pure and self.uses[i] == 1
        } - self.keep

    def lines(self) -> list[str]:
        """The model-building lines, indented for the ``with Model(...)`` block."""
        out: list[str] = []
        for i, statement in enumerate(self.statements):
            if statement.comment is not None:
                out += ["", f"    # {statement.comment}"]
            elif self.live[i] and i not in self.inline:
                out += self.format(statement.call, prefix=f"    {self.target(i)}")
        return out

    def target(self, index: int) -> str:
        """``name = `` for a statement something refers to (or that is kept), else nothing."""
        if not self.uses[index] and index not in self.keep:
            return ""
        name = unique_name(identifier(self.statements[index].hint), self.taken)
        self.names[index] = name
        self.taken.add(name)
        return f"{name} = "

    def text(self, node: Any) -> str:
        """``node`` on one line."""
        if isinstance(node, Ref):
            return self.text(self.statements[node.index].call) if node.index in self.inline else self.names[node.index]
        if isinstance(node, Seq):
            inner = ", ".join(self.text(n) for n in node.items)
            comma = "," if node.brackets == "()" and len(node.items) == 1 else ""
            return f"{node.brackets[0]}{inner}{comma}{node.brackets[1]}"
        if isinstance(node, Call):
            if _is_keyword(node):
                return f"{node.head}{self.text(node.args[0])}"
            return f"{self.head(node)}({', '.join(self.text(a) for a in node.args)})"
        return str(node)

    def head(self, node: Call) -> str:
        """The function part of a call: a dotted name, or ``receiver.method``."""
        if isinstance(node.head, str):
            return node.head
        return f"{self.text(node.head[0])}.{node.head[1]}"

    def format(self, node: Any, prefix: str, suffix: str = "") -> list[str]:
        """``node`` as lines no wider than ``_WIDTH`` where it can be broken."""
        flat = prefix + self.text(node) + suffix
        if len(flat) <= _WIDTH:
            return [flat]
        if isinstance(node, Ref) and node.index in self.inline:
            return self.format(self.statements[node.index].call, prefix, suffix)
        if isinstance(node, Call) and not _is_keyword(node):
            return self.block(f"{self.head(node)}(", node.args, ")", prefix, suffix)
        if isinstance(node, Seq) and node.items:
            return self.block(node.brackets[0], node.items, node.brackets[1], prefix, suffix)
        return [flat]

    def block(self, opening: str, items: tuple[Any, ...], closing: str, prefix: str, suffix: str) -> list[str]:
        """``opening``, one item per line, ``closing``."""
        margin = " " * (len(prefix) - len(prefix.lstrip()))
        lines = [f"{prefix}{opening}"]
        for item in items:
            lines += self.format(item, f"{margin}    ", ",")
        return [*lines, f"{margin}{closing}{suffix}"]


def _is_keyword(node: Call) -> bool:
    """Whether ``node`` is a keyword argument, recorded as a call of ``name=``."""
    return isinstance(node.head, str) and node.head.endswith("=")


def _usage(statements: list[Stmt]) -> tuple[list[bool], Counter[int]]:
    """Which statements the script needs, and how often each is referred to by those."""
    live = [s.call is None or not s.pure for s in statements]
    uses: Counter[int] = Counter()
    for i in reversed(range(len(statements))):
        statement = statements[i]
        if statement.call is not None and statement.pure and uses[i]:
            live[i] = True
        if live[i]:
            uses.update(statement.refs)
    return live, uses


def _literal(value: np.ndarray) -> str:
    """``np.array([...])`` source that reproduces ``value`` exactly."""
    if value.size and np.all(value == value.flat[0]):
        shape = value.shape[0] if value.ndim == 1 else value.shape
        return f"np.full({shape}, {float_source(value.flat[0])})"
    if value.ndim == 1:
        return _wrapped("np.array([", [float_source(v) for v in value], "])")
    rows = [_wrapped("[", [float_source(v) for v in row], "]", indent=8) for row in value.reshape(value.shape[0], -1)]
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


def script(
    tracer: Tracer, problem: Problem, objective: Objective, data_module: str | None, origins: Mapping[str, str]
) -> str:
    """Assemble the script around the traced model-building lines."""
    renderer = Renderer(tracer)
    body = renderer.lines()
    weights = renderer.names[tracer.index[id(problem.weights)]]
    readback = f"    weights = np.array({weights}.level())"
    if isinstance(objective, Ratio) and problem.scale is not None:
        readback += f" / {renderer.names[tracer.index[id(problem.scale)]]}.level()[0]"
    lines = [
        '"""MOSEK Fusion model exported by mofinopt.to_fusion."""',
        "",
        *_import_lines(tracer, body, data_module),
        "",
        *_array_lines(tracer, origins),
        'with Model("mofinopt") as M:',
        *body,
        "",
        "    M.solve()",
        readback,
        "    value = M.primalObjValue()",
        "",
    ]
    return "\n".join(lines)


def _import_lines(tracer: Tracer, body: list[str], data_module: str | None) -> list[str]:
    """The script's imports: numpy, the user's arrays, and the Fusion classes ``body`` uses."""
    imports = sorted(name for name in tracer.used_arrays if name in tracer.imported)
    used = {n for line in body for n in re.findall(r"\b(\w+)\b", line)} | {"Model"}
    fusion = [n for n in ("Domain", "Expr", "Matrix", "Model", "ObjectiveSense", "Var") if n in used]
    lines = ["import numpy as np"]
    if imports and data_module:
        lines.append(f"from {data_module} import {', '.join(imports)}")
    return [*lines, f"from mosek.fusion import {', '.join(fusion)}"]


def _array_lines(tracer: Tracer, origins: Mapping[str, str]) -> list[str]:
    """The arrays written out, each with the input field it came from, and a blank line if there are any."""
    lines = []
    for name, value in tracer.used_arrays.items():
        if name in tracer.imported:
            continue
        if name in origins:
            lines.append(f"# {origins[name]}")
        lines.append(f"{name} = {_literal(value)}")
    return [*lines, ""] if lines else []
