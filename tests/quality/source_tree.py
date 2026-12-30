# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""What the quality tests know about the package: its modules, syntax trees, public names and imports."""

from __future__ import annotations

import ast
import importlib
import inspect
import pkgutil
from collections.abc import Iterator
from pathlib import Path

import mofinopt

PACKAGE = Path(mofinopt.__file__).parent
ROOT = Path(__file__).parents[2]
MODULES = sorted(PACKAGE.rglob("*.py"))


def module_name(path: Path) -> str:
    """The dotted name of the module at ``path``; a package goes by its folder."""
    parts = path.relative_to(PACKAGE.parent).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


TREES = {module_name(path): ast.parse(path.read_text(encoding="utf-8")) for path in MODULES}


def public_objects() -> Iterator[tuple[str, object]]:
    """Every class and function in the ``__all__`` of a public module, as ``module.name``."""
    for info in pkgutil.iter_modules(mofinopt.__path__):
        if not info.name.startswith("_"):
            module = importlib.import_module(f"mofinopt.{info.name}")
            for name in module.__all__:
                item = getattr(module, name)
                if inspect.isclass(item) or inspect.isfunction(item):
                    yield f"{info.name}.{name}", item


def is_method(member: object) -> bool:
    """Whether an attribute in a class body is a method or a property."""
    return inspect.isfunction(member) or isinstance(member, (staticmethod, classmethod, property))


def public_methods(cls: type) -> dict[str, type]:
    """The public methods and properties of ``cls`` that this package defines, with the class defining each."""
    found: dict[str, type] = {}
    for owner in cls.__mro__:
        if owner.__module__.startswith("mofinopt"):
            for name, member in vars(owner).items():
                if is_method(member) and not name.startswith("_"):
                    found.setdefault(name, owner)
    return found


def has_example(item: object) -> bool:
    """Whether the item's docstring has a ``>>>`` example; for a class, one on a method of its own counts too."""
    # Methods only: any other attribute has the docstring of its type, and that of int has a >>>.
    methods = [member for member in vars(item).values() if is_method(member)] if inspect.isclass(item) else []
    return any(">>>" in (part.__doc__ or "") for part in (item, *methods))


def without_docstring(node: ast.AST) -> list[ast.stmt]:
    """The statements of a module, class or function body, leaving out its docstring."""
    body = node.body
    first = body[0] if body else None
    documented = (
        isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str)
    )
    return body[1:] if documented else body


def functions(tree: ast.Module) -> Iterator[ast.FunctionDef]:
    """Every function and method in ``tree``, nested ones included."""
    return (node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef))


def runtime_imports(node: ast.AST) -> Iterator[str]:
    """The modules of this package ``node`` imports when it runs, so not those under ``TYPE_CHECKING``."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.If) and "TYPE_CHECKING" in ast.dump(child.test):
            continue
        if isinstance(child, ast.Import):
            yield from (alias.name for alias in child.names if alias.name in TREES)
        elif isinstance(child, ast.ImportFrom) and child.module in TREES:
            for alias in child.names:
                full = f"{child.module}.{alias.name}"
                yield full if full in TREES else child.module
        yield from runtime_imports(child)
