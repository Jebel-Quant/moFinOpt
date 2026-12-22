# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Every Python file this repository owns names its copyright holder and license."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = ("src", "tests", "examples", "docs")
#: Synced from the rhiza template, which owns their content.
SYNCED = {"tests/test_rhiza_imports.py", "tests/test_rhiza_packaging.py"}

FILES = sorted(
    path.relative_to(ROOT).as_posix()
    for folder in FOLDERS
    for path in (ROOT / folder).rglob("*.py")
    if "__marimo__" not in path.parts
)


@pytest.mark.parametrize("name", [name for name in FILES if name not in SYNCED])
def test_file_starts_with_the_license_header(name):
    """The header sits at the top, below a shebang line if there is one."""
    lines = (ROOT / name).read_text(encoding="utf-8").splitlines()
    if lines[0].startswith("#!"):
        lines = lines[1:]
    assert lines[0].startswith("# Copyright (c) ")
    assert lines[0].endswith(" Jebel-Quant")
    assert lines[1] == "# SPDX-License-Identifier: MIT"
