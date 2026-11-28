"""Run the README's ``pycon`` examples as doctests (they solve, so they need a license)."""

from __future__ import annotations

import doctest
import re
from pathlib import Path

import pytest

README = Path(__file__).resolve().parents[1] / "README.md"
BLOCKS = re.findall(r"```pycon\n(.*?)```", README.read_text(encoding="utf-8"), flags=re.DOTALL)


def test_readme_has_examples() -> None:
    """Guard against the regex silently matching nothing."""
    assert BLOCKS


@pytest.mark.usefixtures("mosek_license")
@pytest.mark.parametrize("index", range(len(BLOCKS)))
def test_readme_example(index: int) -> None:
    """Each pycon block runs and prints what the README shows."""
    test = doctest.DocTestParser().get_doctest(BLOCKS[index], {}, f"README[{index}]", str(README), 0)
    runner = doctest.DocTestRunner(optionflags=doctest.NORMALIZE_WHITESPACE)
    runner.run(test)
    assert runner.failures == 0, f"README example {index} failed; see the doctest output above"
