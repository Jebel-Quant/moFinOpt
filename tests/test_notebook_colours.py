# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""The notebooks' chart colours (#286): one palette, and enough contrast for WCAG 2.2 AA (1.4.11)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

NOTEBOOKS = sorted((Path(__file__).parent.parent / "docs" / "notebooks").glob("*.py"))
CHARTS = [path for path in NOTEBOOKS if "plotly.graph_objects" in path.read_text(encoding="utf-8")]
#: The page, and the plot area of Plotly's default template.
BACKGROUNDS = ("#ffffff", "#e5ecf6")
#: What WCAG asks of graphics.
MIN_CONTRAST = 3.0


def luminance(colour: str) -> float:
    """The relative luminance of ``#rrggbb`` or ``#rgb``, as WCAG defines it."""
    digits = colour.lstrip("#")
    if len(digits) == 3:
        digits = "".join(2 * digit for digit in digits)
    channels = [int(digits[i : i + 2], 16) / 255 for i in (0, 2, 4)]
    red, green, blue = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels)
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def contrast(first: str, second: str) -> float:
    """The WCAG contrast ratio of two colours, from 1 to 21."""
    low, high = sorted((luminance(first), luminance(second)))
    return (high + 0.05) / (low + 0.05)


def palette(path: Path) -> str:
    """The lines of the notebook that set its ``PALETTE`` and make it Plotly's default."""
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if re.match(r"    (PALETTE|pio\.)", line)]
    return "\n".join(lines)


def test_contrast_matches_known_values() -> None:
    """Black on white is 21:1; the grey of #286 was 1.92:1."""
    assert contrast("#000", "#ffffff") == pytest.approx(21.0)
    assert contrast("#bbbbbb", "#ffffff") == pytest.approx(1.92, abs=0.005)


@pytest.mark.parametrize("path", CHARTS, ids=lambda path: path.stem)
def test_notebooks_share_one_palette(path: Path) -> None:
    """Every notebook with charts uses the same colours, as Plotly's default."""
    assert palette(path) == palette(CHARTS[0])
    assert 'pio.templates.default = "plotly+mofinopt"' in palette(path)


@pytest.mark.parametrize("path", CHARTS, ids=lambda path: path.stem)
def test_chart_colours_have_enough_contrast(path: Path) -> None:
    """Every colour written in a notebook stands out from the page and the plot area."""
    colours = set(re.findall(r'"(#[0-9a-fA-F]{3}(?:[0-9a-fA-F]{3})?)"', path.read_text(encoding="utf-8")))
    faint = {c: round(contrast(c, b), 2) for c in colours for b in BACKGROUNDS if contrast(c, b) < MIN_CONTRAST}
    assert not faint
