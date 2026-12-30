# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""The API reference in ``docs/api`` is complete, and its links work."""

from __future__ import annotations

import inspect
import re
import runpy
from operator import attrgetter

import griffe
import pytest
from source_tree import PACKAGE, ROOT, public_methods, public_objects

import mofinopt

API = ROOT / "docs" / "api"
EXTENSION = "docs/extensions/cross_references.py"
TOPICS = runpy.run_path(str(ROOT / "docs" / "extensions" / "topics.py"))


@pytest.fixture(scope="module")
def docstrings() -> dict[str, str]:
    """The docstrings of the package with their references linked, by the dotted name of their owner."""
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


def test_the_topics_page_is_up_to_date() -> None:
    """The page is written by a script, so that its summaries are those of the docstrings."""
    written = (API / "topics.md").read_text(encoding="utf-8")
    assert written == TOPICS["page"](), "run: uv run python docs/extensions/topics.py"


def test_every_public_name_has_a_topic() -> None:
    """A new class, function or method is listed in ``TOPICS``; properties are left to the class's own entry."""
    listed = [name for names in TOPICS["TOPICS"].values() for name in names]
    items = [attrgetter(name)(mofinopt) for name in listed]
    classes = {name: item for name, item in public_objects() if inspect.isclass(item)}

    def has_topic(cls: type, method: str) -> bool:
        """Whether the method is listed for ``cls`` or a class it inherits from."""
        return any(f"{name}.{method}" in listed for name, item in classes.items() if issubclass(cls, item))

    missing = [name for name, item in public_objects() if item not in items]
    missing += [
        f"{name}.{method}"
        for name, item in classes.items()
        for method in public_methods(item)
        if not isinstance(inspect.getattr_static(item, method), property) and not has_topic(item, method)
    ]
    assert not missing, "add these to TOPICS in docs/extensions/topics.py"
    assert len(listed) == len(set(listed))


def test_every_public_name_is_on_a_page() -> None:
    """A page shows a whole module, the ``members`` it lists, or a single name."""
    shown = []
    for path in API.glob("*.md"):
        text = path.read_text(encoding="utf-8") + "\n"
        for target, options in re.findall(r"^::: mofinopt\.(\S+)\n((?:[ ]+.*\n)*)", text, re.MULTILINE):
            item = attrgetter(target)(mofinopt)
            members = re.findall(r"^ +- (\w+)$", options, re.MULTILINE) or getattr(item, "__all__", [])
            shown += [getattr(item, name) for name in members] if inspect.ismodule(item) else [item]
    assert not [name for name, item in public_objects() if item not in shown], "add these to a page in docs/api"


def test_every_page_is_in_the_menu() -> None:
    """A page missing from ``mkdocs.yml`` can't be found, and without the extension nothing is linked."""
    config = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    assert not [path.name for path in API.glob("*.md") if f": api/{path.name}\n" not in config]
    assert f"- {EXTENSION}\n" in config


def test_no_reference_is_left_as_markup(docstrings) -> None:
    """Every ``:meth:`` and the like has become a link or plain code."""
    assert not [name for name, text in docstrings.items() if re.search(r":[a-z]+:`", text)]


def test_links_lead_to_public_names(docstrings) -> None:
    """A link's target can be imported, and a topic is a heading of the topics page."""
    text = "\n".join(docstrings.values())
    targets = set(re.findall(r"`\]\[mofinopt\.([\w.]+)\]", text))
    assert "risk.ScenarioRiskModel.cvar" in targets
    for target in targets:
        attrgetter(target)(mofinopt)
    anchors = {topic.lower().replace(" ", "-") for topic in TOPICS["TOPICS"]}
    assert set(re.findall(r"\(topics\.md#([^)]+)\)", text)) == anchors


@pytest.mark.parametrize(
    ("name", "link"),
    [
        # next to the method, although other classes have a method of the same name
        ("risk._scenario_tail._TailMeasures.max_cvar", "[`cvar`][mofinopt.risk.ScenarioRiskModel.cvar]"),
        ("optimizer.optimize", "[`constraint.MaxTurnover`][mofinopt.constraint.MaxTurnover]"),
        ("optimizer.optimize", "**Topics:** [Finding a portfolio](topics.md#finding-a-portfolio)"),
    ],
    ids=["same class", "dotted name", "topic"],
)
def test_links(docstrings, name, link) -> None:
    """The three kinds of link the extension writes."""
    assert link in docstrings[f"mofinopt.{name}"]
