# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Limits that keep the code quality from slipping: examples, import cycles, size, complexity, the API pages.

A failure names what broke the limit. Fix that rather than the limit; raising a limit is
allowed, but it is a decision to defend in the pull request.
"""

from __future__ import annotations

import ast
import inspect
import re
from pathlib import Path

import pytest
from radon.complexity import cc_visit
from source_tree import (
    MODULES,
    PACKAGE,
    ROOT,
    TREES,
    functions,
    has_example,
    public_methods,
    public_objects,
    runtime_imports,
    without_docstring,
)

#: The scripts that help to build the API reference, held to the same complexity as the package.
EXTENSIONS = sorted((ROOT / "docs" / "extensions").glob("*.py"))
API_PAGES = sorted((ROOT / "docs" / "api").glob("*.md"))

MAX_COMPLEXITY = 10  # cyclomatic, per function: radon's grades A and B
MAX_FUNCTION_LINES = 70  # without the docstring
MAX_CLASS_METHODS = 35
MAX_MODULE_STATEMENTS = 350  # without docstrings, so documentation is never punished
MAX_SUPPRESSIONS = 4  # in the whole package

#: Public names without an example, each reserved for new contributors by the issue given.
#: Only ever remove names from here.
WITHOUT_EXAMPLE = {
    "estimate.james_stein": "#228",
    "estimate.jorion": "#228",
    "estimate.implied_returns": "#228",
    "constraint.MaxLeverage": "#233",
    "constraint.MaxTopHoldings": "#233",
    "constraint.MaxConcentration": "#233",
    "constraint.MinReturn": "#233",
    "constraint.BetaBounds": "#233",
    "objective.MaximizeReturn": "#234",
    "objective.MeanVariance": "#234",
    "objective.MeanVolatility": "#234",
    "objective.MaximizeSharpe": "#234",
    "estimate.sample": "#235",
    "estimate.ledoit_wolf": "#235",
    "estimate.oas": "#235",
}


def test_every_public_name_has_an_example() -> None:
    """A new public class or function comes with a ``>>>`` example in its docstring."""
    missing = {name for name, item in public_objects() if not has_example(item)}
    assert not missing - set(WITHOUT_EXAMPLE), "add a >>> example to the docstring of these"
    assert not set(WITHOUT_EXAMPLE) - missing, "these have an example now: remove them from WITHOUT_EXAMPLE"


def test_every_public_method_has_an_example() -> None:
    """The methods of the public classes, inherited ones included, each have their own example."""
    missing = {
        f"{owner.__name__}.{name}"
        for _, item in public_objects()
        if inspect.isclass(item)
        for name, owner in public_methods(item).items()
        if not isinstance(vars(owner)[name], property) and not has_example(getattr(owner, name))
    }
    assert not missing, "add a >>> example to the docstring of these"


def test_no_unfinished_work_is_left_in_the_code() -> None:
    """An open point belongs in an issue, where someone sees it."""
    pattern = re.compile(r"#.*\b(TODO|FIXME|XXX|HACK)\b")
    found = [
        f"{path.relative_to(PACKAGE).as_posix()}:{number}"
        for path in MODULES
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1)
        if pattern.search(line)
    ]
    assert not found, "open an issue instead"


def test_no_import_cycles() -> None:
    """No module imports itself, directly or through others, when it runs."""
    graph = {name: set(runtime_imports(tree)) for name, tree in TREES.items()}

    def reachable(start: str) -> set[str]:
        """Every module that importing ``start`` leads to."""
        seen: set[str] = set()
        todo = list(graph[start])
        while todo:
            name = todo.pop()
            if name not in seen:
                seen.add(name)
                todo.extend(graph[name])
        return seen

    assert not [name for name in graph if name in reachable(name)], "these modules import each other in a circle"


@pytest.mark.parametrize("path", [*MODULES, *EXTENSIONS], ids=lambda path: "/".join(path.parts[-2:]))
def test_functions_stay_simple(path: Path) -> None:
    """No function has more than ``MAX_COMPLEXITY`` paths through it."""
    blocks = cc_visit(path.read_text(encoding="utf-8"))
    above = {f"{block.fullname} (line {block.lineno})": block.complexity for block in blocks}
    assert not {name: value for name, value in above.items() if value > MAX_COMPLEXITY}, "split these functions"


@pytest.mark.parametrize("name", TREES)
def test_modules_classes_and_functions_stay_small(name: str) -> None:
    """Code grows into something hard to read unless its size is limited; docstrings don't count."""
    tree = TREES[name]
    lengths = {}
    for node in functions(tree):
        documentation = node.body[0].end_lineno - node.body[0].lineno + 1 if without_docstring(node) != node.body else 0
        lengths[node.name] = node.end_lineno - node.lineno + 1 - documentation
    assert not {key: n for key, n in lengths.items() if n > MAX_FUNCTION_LINES}, "split these functions"

    classes = [node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)]
    methods = {node.name: sum(isinstance(item, ast.FunctionDef) for item in node.body) for node in classes}
    assert not {key: n for key, n in methods.items() if n > MAX_CLASS_METHODS}, "split these classes"

    documented = [node for node in (tree, *classes, *functions(tree)) if without_docstring(node) != node.body]
    statements = sum(isinstance(node, ast.stmt) for node in ast.walk(tree)) - len(documented)
    assert statements <= MAX_MODULE_STATEMENTS, f"split {name}"


def test_suppressed_warnings_stay_rare() -> None:
    """Silencing a checker is a last resort."""
    pattern = re.compile(r"#\s*(noqa|type:\s*ignore|ty:\s*ignore|pragma:\s*no cover|nosec|nosemgrep)")
    found = [
        f"{path.relative_to(PACKAGE).as_posix()}:{number}"
        for path in MODULES
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1)
        if pattern.search(line)
    ]
    assert len(found) <= MAX_SUPPRESSIONS, f"fix the cause instead of silencing the checker: {found}"


def test_the_api_pages_show_every_public_method() -> None:
    """The pages leave out inherited methods, so those of a private base class need ``inherited_members`` (#307)."""
    text = "\n".join(path.read_text(encoding="utf-8") for path in API_PAGES) + "\n"
    blocks = re.findall(r"^::: mofinopt\.(\S+)\n((?:[ ]+.*\n)*)", text, re.MULTILINE)
    assert blocks
    complete = {target for target, options in blocks if re.search(r"inherited_members:\s*true", options)}
    shown = {target for target, _ in blocks}
    classes = {name: item for name, item in public_objects() if inspect.isclass(item)}
    hidden = {
        f"{name}.{method}"
        for name, item in classes.items()
        if {name, name.split(".")[0]} & (shown - complete)
        for method, owner in public_methods(item).items()
        if owner.__name__.startswith("_")
        # a public parent, such as ScenarioRiskModel for PosteriorScenarios, documents it already
        and not any(base in classes.values() and hasattr(base, method) for base in item.__mro__[1:])
    }
    assert not hidden, "set inherited_members: true for them in docs/api"
