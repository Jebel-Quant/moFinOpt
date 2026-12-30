# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Which module may import which (#282): the solving code sits below the estimators and the optimiser."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import mofinopt

PACKAGE = Path(mofinopt.__file__).parent
MODULES = sorted(PACKAGE.rglob("*.py"))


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
