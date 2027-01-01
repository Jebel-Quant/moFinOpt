# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""What the quality tests know about the package: its modules, syntax trees and public names."""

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
