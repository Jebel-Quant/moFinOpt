# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""The documentation keeps up with the code: new names are described, and links lead somewhere."""

from __future__ import annotations

import re
import tomllib

import pytest
from source_tree import ROOT, TREES, public_objects

PAGES = sorted([*ROOT.glob("*.md"), *(ROOT / "docs").rglob("*.md")])
#: Pages that don't explain anything to users: the generated reference, the history and Claude's notes.
NOT_GUIDES = {*(ROOT / "docs" / "api").glob("*.md"), ROOT / "CHANGELOG.md", ROOT / "CLAUDE.md"}

#: Public names the guides needn't mention: base classes, and types a user gets back rather than creates.
ONLY_IN_THE_REFERENCE = {
    "constraint.FusionContext",
    "estimate.CombinedCovariance",
    "estimate.ConditionedCovariance",
    "estimate.PosteriorScenarios",
    "estimate.View",
    "factor.build_model",
    "multiperiod.NodeResult",
    "multiperiod.Plan",
    "multiperiod.TreeLimit",
    "multiperiod.TreeObjective",
    "multiperiod.TreePlan",
    "objective.Objective",
    "objective.Penalized",
    "objective.Penalty",
    "risk.RiskModel",
    "uncertainty.UncertaintySet",
}


def mentioned(name: str, text: str) -> bool:
    """Whether ``text`` contains ``name`` as a whole word."""
    return re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text) is not None


def test_the_guides_mention_every_public_name() -> None:
    """A feature nobody can read about might as well not exist."""
    guides = "\n".join(path.read_text(encoding="utf-8") for path in PAGES if path not in NOT_GUIDES)
    missing = {name for name, _ in public_objects() if not mentioned(name.split(".")[1], guides)}
    assert not missing - ONLY_IN_THE_REFERENCE, "describe these in docs/user-guide.md"
    assert not ONLY_IN_THE_REFERENCE - missing, "the guides mention these now: remove them from the list"


def test_claude_md_names_every_module() -> None:
    """``CLAUDE.md`` describes the architecture, so a new module gets a place in it."""
    text = (ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    assert not [name for name in TREES if not mentioned(name.split(".")[-1], text)], "add these to CLAUDE.md"


def source(target: str) -> str:
    """The file a built page or book comes from: the site turns notebooks into HTML and LaTeX into PDF."""
    if target.startswith("notebooks/"):
        return target.replace(".html", ".py")
    return target.replace(".pdf", ".tex")


@pytest.mark.parametrize("path", PAGES, ids=lambda path: path.relative_to(ROOT).as_posix())
def test_relative_links_lead_to_a_file(path) -> None:
    """A renamed or deleted file takes its links along."""
    text = re.sub(r"```.*?```", "", path.read_text(encoding="utf-8"), flags=re.DOTALL)
    links = [link for link in re.findall(r"\]\(([^)\s]+)", text) if not re.match(r"[a-z]+:|#", link)]
    assert not [link for link in links if not (path.parent / source(link.split("#")[0])).exists()]


def test_the_navigation_leads_to_files() -> None:
    """Every page in the site's menu exists."""
    pages = re.findall(r":\s+(\S+\.(?:md|pdf))$", (ROOT / "mkdocs.yml").read_text(encoding="utf-8"), re.MULTILINE)
    assert pages
    assert not [page for page in pages if not (ROOT / "docs" / source(page)).exists()]


def test_every_dependency_has_a_lower_bound() -> None:
    """Without one, an installer may pick a version nobody has tested."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    groups = [project["project"]["dependencies"], *project["dependency-groups"].values()]
    assert not [item for group in groups for item in group if isinstance(item, str) and ">=" not in item]
