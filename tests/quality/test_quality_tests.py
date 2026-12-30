# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""The tests really test something: each one checks a result, and none is switched off."""

from __future__ import annotations

import ast
import re
from pathlib import Path

TESTS = Path(__file__).parents[1]
FILES = sorted(TESTS.rglob("*.py"))
#: What stays outside the folders: the files synced from the rhiza template, which come back there.
TOP_LEVEL = {"test_rhiza_imports.py", "test_rhiza_packaging.py"}
#: Files that may skip: the license fixture, and those synced from the rhiza template.
MAY_SKIP = {"conftest.py", *TOP_LEVEL}
#: Tests that pass by not raising.
NOTHING_TO_ASSERT = {"test_license_is_available", "test_the_module_imports"}

FUNCTIONS = [
    (path.name, node)
    for path in FILES
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
    if isinstance(node, ast.FunctionDef)
]


def called(function: ast.FunctionDef) -> set[str]:
    """The names of everything ``function`` calls, without the module or object in front."""
    calls = [node.func for node in ast.walk(function) if isinstance(node, ast.Call)]
    return {func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "") for func in calls}


def checks(function: ast.FunctionDef) -> bool:
    """Whether ``function`` itself asserts something or expects an exception."""
    names = called(function)
    asserts = any(isinstance(node, ast.Assert) for node in ast.walk(function))
    return asserts or bool(names & {"raises", "warns"}) or any(name.startswith("assert_") for name in names)


def test_every_test_checks_something() -> None:
    """Running code covers its lines, but only a check notices when the result is wrong."""
    checking = {function.name for _, function in FUNCTIONS if checks(function)}
    while more := {function.name for _, function in FUNCTIONS if called(function) & checking} - checking:
        checking |= more  # helpers that call a checking helper
    idle = [
        f"{name}::{function.name}"
        for name, function in FUNCTIONS
        if function.name.startswith("test_")
        and function.name not in NOTHING_TO_ASSERT
        and not checks(function)
        and not called(function) & checking
    ]
    assert not idle, "add an assertion to these"


def test_no_test_is_switched_off() -> None:
    """A skipped test looks green; fix it or delete it."""
    pattern = re.compile(r"pytest\.(skip|xfail|importorskip)\(|mark\.(skip|skipif|xfail)\b")
    found = [
        f"{path.name}:{number}"
        for path in FILES
        if path.name not in MAY_SKIP
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1)
        if pattern.search(line)
    ]
    assert not found


def test_every_test_file_is_in_a_folder() -> None:
    """The folders follow the package, so that the tests of a module are easy to find."""
    assert {path.name for path in TESTS.glob("test_*.py")} == TOP_LEVEL


def test_file_names_are_unique() -> None:
    """Pytest imports the files by name alone, so two folders can't hold files of the same name."""
    names = [path.name for path in FILES]
    assert not {name for name in names if names.count(name) > 1}
