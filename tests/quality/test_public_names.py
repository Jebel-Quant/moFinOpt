# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Every public module says which of its names are public (#294)."""

from __future__ import annotations

import importlib
import pkgutil

import pytest

import mofinopt

PUBLIC_MODULES = [
    "mofinopt",
    *(f"mofinopt.{info.name}" for info in pkgutil.iter_modules(mofinopt.__path__) if not info.name.startswith("_")),
]


def test_the_public_modules_are_found() -> None:
    """The list below is not empty by accident: it holds modules and packages alike."""
    assert {"mofinopt.constraint", "mofinopt.errors", "mofinopt.factor", "mofinopt.uncertainty"} <= set(PUBLIC_MODULES)


@pytest.mark.parametrize("name", PUBLIC_MODULES)
def test_all_is_declared_and_names_what_exists(name: str) -> None:
    """``__all__`` is there, repeats nothing, and lists only public names the module has."""
    module = importlib.import_module(name)
    assert hasattr(module, "__all__"), f"{name} declares no __all__"
    public = module.__all__
    assert len(set(public)) == len(public)
    assert not [item for item in public if item.startswith("_") or not hasattr(module, item)]
