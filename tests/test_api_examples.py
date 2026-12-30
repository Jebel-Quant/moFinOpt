# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""The API page shows the ``>>>`` examples as code, through ``docs/extensions/doctest_fences.py``."""

from __future__ import annotations

import re

import griffe
import pytest
from source_tree import PACKAGE, ROOT

EXTENSION = "docs/extensions/doctest_fences.py"


@pytest.fixture(scope="module")
def docstrings() -> dict[str, str]:
    """The docstrings of the package as the site gets them, by the dotted name of their owner."""
    extensions = griffe.load_extensions(str(ROOT / EXTENSION))
    package = griffe.load(PACKAGE.name, search_paths=[PACKAGE.parent], extensions=extensions)
    found: dict[str, str] = {}
    todo: list[griffe.Object] = [package]
    while todo:
        item = todo.pop()
        todo += [member for member in item.members.values() if not member.is_alias]
        if item.docstring:
            found[item.path] = item.docstring.value
    return found


def test_the_site_uses_the_extension() -> None:
    """Without this line in ``mkdocs.yml`` the examples are shown as quotations again."""
    assert re.search(rf"^\s+- {re.escape(EXTENSION)}$", (ROOT / "mkdocs.yml").read_text(encoding="utf-8"), re.MULTILINE)


def test_nothing_is_shown_as_a_quotation(docstrings) -> None:
    """Outside code blocks no line starts with ``>``, neither an example nor a wrapped ``>= 0``."""
    outside = {name: re.sub(r"^( *)```.*?^\1```$", "", text, flags=re.M | re.S) for name, text in docstrings.items()}
    assert any("```pycon" in text for text in docstrings.values())
    assert not [name for name, text in outside.items() if re.search(r"^ *>", text, re.MULTILINE)]


def test_text_and_output_stay_in_their_places(docstrings) -> None:
    """The block holds the statements and their output; the text around it is unchanged."""
    text = docstrings["mofinopt.risk._scenario_tail._TailMeasures.cvar"]
    before, block, after = re.split(r"^```(?:pycon)?$", text, flags=re.MULTILINE)
    assert before.endswith("equally likely scenarios:\n\n")
    assert block.startswith("\n>>> from mofinopt import risk\n")
    assert block.endswith("\n0.01\n")
    assert not after.strip()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("No example.", "No example."),
        (">>> 1\n1\n\nText.", "```pycon\n>>> 1\n1\n```\n\nText."),
        (">>> 1\n1\n\n>>> 2\n2", "```pycon\n>>> 1\n1\n```\n\n```pycon\n>>> 2\n2\n```"),
        ("Note:\n    >>> 1\n    1\n\nEnd.", "Note:\n    ```pycon\n    >>> 1\n    1\n    ```\n\nEnd."),
        ("```pycon\n>>> 1\n1\n```", "```pycon\n>>> 1\n1\n```"),
    ],
    ids=["none", "text after", "two", "indented", "already a block"],
)
def test_fences(text, expected) -> None:
    """Each example gets its own block, indented as it was, and an existing block is left alone."""
    item = griffe.Function("f", docstring=griffe.Docstring(text))
    griffe.load_extensions(str(ROOT / EXTENSION)).call("on_object", obj=item, loader=None)
    assert item.docstring.value == expected
