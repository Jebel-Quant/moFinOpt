# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Every source file this repository owns names its copyright holder and license."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
#: Synced from the rhiza template, which owns their content.
SYNCED = {"tests/test_rhiza_imports.py", "tests/test_rhiza_packaging.py"}
PATTERNS = (
    *(f"{folder}/**/*.py" for folder in ("src", "tests", "examples", "docs")),
    "docs/**/*.tex",
    "docs/**/*.bib",
    "docs/**/ruff.toml",
    "presentation/*.css",
    "presentation/slides/*.html",
    ".github/actions/rhiza-setup/action.yml",
    "local.mk",
    "mkdocs.yml",
    "pyproject.toml",
)
#: The start and end of a comment, where it isn't a line starting with "#".
COMMENTS = {".tex": ("% ", ""), ".bib": ("% ", ""), ".css": ("/* ", " */"), ".html": ("<!-- ", " -->")}

FILES = {
    pattern: sorted(path.relative_to(ROOT).as_posix() for path in ROOT.glob(pattern) if "__marimo__" not in path.parts)
    for pattern in PATTERNS
}


@pytest.mark.parametrize("pattern", PATTERNS)
def test_pattern_finds_files(pattern):
    """A renamed folder must not silently drop its files from the check."""
    assert FILES[pattern]


@pytest.mark.parametrize("name", [name for names in FILES.values() for name in names if name not in SYNCED])
def test_file_starts_with_the_license_header(name):
    """The header sits at the top, below a shebang line or a slide's section tag."""
    path = ROOT / name
    lines = path.read_text(encoding="utf-8").splitlines()
    if lines[0].startswith(("#!", "<section")):
        lines = lines[1:]
    start, end = COMMENTS.get(path.suffix, ("# ", ""))
    assert re.fullmatch(re.escape(start) + r"Copyright \(c\) \d{4} Jebel-Quant" + re.escape(end), lines[0])
    assert lines[1] == f"{start}SPDX-License-Identifier: MIT{end}"
