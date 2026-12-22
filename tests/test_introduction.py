# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""The LaTeX introduction's examples run, and the numbers and figures it quotes are current.

``docs/introduction/introduction.tex`` shows each file of ``docs/introduction/examples``
between its ``# start`` and ``# end`` lines, and never types a result: every number in
the text is a macro from ``numbers.tex`` and every figure reads ``figures/*.dat``. Both
are written by ``docs/introduction/build_numbers.py``, which runs the examples. These
tests run it again and compare its output with the committed files, so the text cannot
drift from the code.

Numbers may differ by one unit in their last printed digit and figure data by 5e-4,
which absorbs differences between solver versions and platforms in the last digits of
an interior-point solution without letting a real change through.
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path
from types import ModuleType

import pytest

INTRODUCTION = Path(__file__).resolve().parents[1] / "docs" / "introduction"
EXAMPLES = INTRODUCTION / "examples"
CHAPTERS = INTRODUCTION / "chapters"

NEWCOMMAND = re.compile(r"\\newcommand\{\\([A-Za-z]+)\}\{([^}]*)\}")
FIGURE_TOLERANCE = 5e-4
# The book never mentions the modelling layer underneath moFinOpt.
FORBIDDEN = re.compile(r"\bcones?\b|\bconic\b|\bfusion\b", re.IGNORECASE)


def _tex_sources() -> list[Path]:
    """The book's main file and its chapters."""
    return [INTRODUCTION / "introduction.tex", *sorted(CHAPTERS.glob("*.tex"))]


def _example_stems() -> set[str]:
    """The example scripts (the shared data module excluded)."""
    return {path.stem for path in EXAMPLES.glob("ch*.py")}


def _builder() -> ModuleType:
    """Import ``build_numbers.py``, which lives outside any package."""
    spec = importlib.util.spec_from_file_location("build_numbers", INTRODUCTION / "build_numbers.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _macros(text: str) -> dict[str, str]:
    r"""``{name: value}`` for every ``\newcommand`` in a ``numbers.tex``."""
    return dict(NEWCOMMAND.findall(text))


def test_every_example_is_shown() -> None:
    r"""Each ``\example{...}`` names an example file, and every example file is shown."""
    text = "\n".join(path.read_text() for path in sorted(CHAPTERS.glob("*.tex")))
    shown = set(re.findall(r"\\example\{([^}]+)\}", text))
    assert shown
    assert shown == _example_stems()


def test_every_example_has_markers() -> None:
    """The listings show the lines between ``# start`` and ``# end``: both must be there, once."""
    for path in EXAMPLES.glob("ch*.py"):
        lines = path.read_text().splitlines()
        assert lines.count("# start") == 1, path.name
        assert lines.count("# end") == 1, path.name
        assert lines.index("# start") < lines.index("# end"), path.name


def test_every_number_is_quoted() -> None:
    """Every generated number appears in the text, and the text uses no undefined one."""
    defined = set(_macros((INTRODUCTION / "numbers.tex").read_text()))
    text = "\n".join(path.read_text() for path in sorted(CHAPTERS.glob("*.tex")))
    used = {name for name in defined if re.search(rf"\\{name}(?![A-Za-z])", text)}
    assert defined - used == set()


def test_every_figure_file_is_drawn() -> None:
    """Every generated data file is read by a figure, and every figure's file exists."""
    text = "\n".join(path.read_text() for path in _tex_sources())
    drawn = set(re.findall(r"figures/([A-Za-z_]+\.dat)", text))
    # The stacked frontier weights loop over the assets: figures/weights_\a.dat.
    assert "figures/weights_\\a.dat" in text
    drawn |= {f"weights_S{i}.dat" for i in range(1, 9)}
    on_disk = {path.name for path in (INTRODUCTION / "figures").glob("*.dat")}
    assert drawn == on_disk


def test_the_book_does_not_discuss_cones_or_fusion() -> None:
    """The introduction explains optimisation without the modelling layer underneath."""
    for path in [*_tex_sources(), *EXAMPLES.glob("*.py")]:
        match = FORBIDDEN.search(path.read_text())
        assert match is None, f"{path.name}: {match.group(0)!r}"


def test_format_number() -> None:
    """Rounding shows ``-0`` as ``0`` and keeps the requested decimals."""
    builder = _builder()
    assert builder.format_number(-0.0001, 2) == "0.00"
    assert builder.format_number(12.345, 1) == "12.3"
    assert builder.format_number(7, 0) == "7"


@pytest.mark.usefixtures("mosek_license")
def test_numbers_and_figures_are_current(monkeypatch: pytest.MonkeyPatch) -> None:
    """Re-running every example reproduces ``numbers.tex`` and the figure data."""
    monkeypatch.syspath_prepend(str(EXAMPLES))
    builder = _builder()
    numbers, figures = builder.collect()

    fresh = _macros(builder.numbers_tex(numbers))
    committed = _macros((INTRODUCTION / "numbers.tex").read_text())
    assert fresh.keys() == committed.keys()
    for name, value in fresh.items():
        decimals = len(value.partition(".")[2])
        step = 10.0**-decimals
        assert float(value) == pytest.approx(float(committed[name]), abs=1.01 * step), name

    on_disk = {path.name for path in (INTRODUCTION / "figures").glob("*.dat")}
    assert set(figures) == on_disk
    for file, content in figures.items():
        committed_rows = (INTRODUCTION / "figures" / file).read_text().splitlines()
        fresh_rows = content.splitlines()
        assert fresh_rows[0] == committed_rows[0], file
        assert len(fresh_rows) == len(committed_rows), file
        for fresh_row, committed_row in zip(fresh_rows[1:], committed_rows[1:], strict=True):
            fresh_cells = [float(cell) for cell in fresh_row.split()]
            committed_cells = [float(cell) for cell in committed_row.split()]
            assert fresh_cells == pytest.approx(committed_cells, abs=FIGURE_TOLERANCE), file
