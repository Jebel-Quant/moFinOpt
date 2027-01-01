# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Where the test files are; pytest-rhiza checks that each test asserts something and that none is skipped."""

from __future__ import annotations

from pathlib import Path

TESTS = Path(__file__).parents[1]
#: What stays outside the folders: the files synced from the rhiza template, which come back there.
TOP_LEVEL = {"test_rhiza_imports.py", "test_rhiza_packaging.py"}


def test_every_test_file_is_in_a_folder() -> None:
    """The folders follow the package, so that the tests of a module are easy to find."""
    assert {path.name for path in TESTS.glob("test_*.py")} == TOP_LEVEL


def test_file_names_are_unique() -> None:
    """Pytest imports the files by name alone, so two folders can't hold files of the same name."""
    names = [path.name for path in TESTS.rglob("*.py")]
    assert not {name for name in names if names.count(name) > 1}
