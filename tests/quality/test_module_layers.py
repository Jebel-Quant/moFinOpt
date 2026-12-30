# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Which module may import which (#282): the solving code sits below the estimators and the optimiser."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from source_tree import TREES, runtime_imports

import mofinopt

PACKAGE = Path(mofinopt.__file__).parent
MODULES = sorted(PACKAGE.rglob("*.py"))

#: The parts of the package, lowest first. A part may import only from the layers below its own.
LAYERS = (
    {"errors", "_constraint", "_export_trace", "_linalg", "_logging", "_newton", "_stats"},
    {"_problem"},
    {"_bounds", "_solver", "_tree"},
    {"factor", "portfolio", "risk", "uncertainty"},
    {"_worst_case"},
    {"estimate", "objective", "_tree_goals"},
    {"constraint"},
    {"_build", "_export_script", "_results", "_tree_solve"},
    {"_diagnosis"},
    {"_export", "multiperiod", "optimizer"},
)
LAYER = {part: number for number, parts in enumerate(LAYERS) for part in parts}


def imported(path: Path) -> set[str]:
    """Every name ``path`` imports, dotted, wherever in the file the import is."""
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            names.update(f"{node.module}.{alias.name}" for alias in node.names)
    return names


@pytest.mark.parametrize("path", MODULES, ids=lambda path: path.relative_to(PACKAGE).as_posix())
def test_only_public_names_come_from_the_optimizer(path: Path) -> None:
    """``optimizer`` holds the entry points; no module reaches into it for a helper."""
    names = imported(path)
    assert not {name for name in names if name.startswith("mofinopt.optimizer._")}
    if path != PACKAGE / "__init__.py":
        assert "mofinopt.optimizer" not in names  # as in `from mofinopt import optimizer`


@pytest.mark.parametrize("path", sorted((PACKAGE / "estimate").glob("*.py")), ids=lambda path: path.name)
def test_estimators_do_not_import_the_optimizer(path: Path) -> None:
    """Estimators come before the optimiser."""
    assert not {name for name in imported(path) if name.startswith("mofinopt.optimizer")}


def test_the_solver_knows_no_risk_model_objective_or_constraint() -> None:
    """``_solver`` stays below every module that describes a problem."""
    above = ("mofinopt.risk", "mofinopt.objective", "mofinopt.constraint", "mofinopt.estimate", "mofinopt.optimizer")
    assert not {name for name in imported(PACKAGE / "_solver.py") if name.startswith(above)}


def part(name: str) -> str:
    """The module or subpackage directly below ``mofinopt`` that the module ``name`` belongs to."""
    return name.split(".")[1]


def test_every_part_has_one_layer() -> None:
    """A new module is given its place in ``LAYERS``, and a removed one leaves it."""
    assert sum(map(len, LAYERS)) == len(LAYER)
    assert set(LAYER) == {part(name) for name in TREES if name != "mofinopt"}, "update LAYERS"


@pytest.mark.parametrize("name", [name for name in TREES if name != "mofinopt"])
def test_imports_point_to_lower_layers(name: str) -> None:
    """Nothing imports a layer above its own, nor another part of the same one, also not inside a function."""
    others = {target for target in runtime_imports(TREES[name]) if target == "mofinopt" or part(target) != part(name)}
    wrong = {target for target in others if target == "mofinopt" or LAYER[part(target)] >= LAYER[part(name)]}
    assert not wrong, f"{name} is too low in LAYERS to import these: move the shared code down"
