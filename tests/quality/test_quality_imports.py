# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Which part of the package may import which."""

from __future__ import annotations

import pytest
from importlinter.cli import lint_imports
from source_tree import ROOT


def test_imports_point_down_and_never_in_a_circle(capsys: pytest.CaptureFixture[str]) -> None:
    """The layers are in ``[tool.importlinter]`` in ``pyproject.toml``; a new module gets a place there."""
    status = lint_imports(config_filename=str(ROOT / "pyproject.toml"), no_cache=True)
    assert status == 0, capsys.readouterr().out
