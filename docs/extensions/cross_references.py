# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Link the names in docstrings on the API pages, and each entry to its topic.

Docstrings refer to other parts of the package as ``:meth:`cvar```. This Griffe extension turns
such a reference into a link where the name is public, and into plain code where it is not. It
also ends the docstring of every name listed in ``docs/api/topics.md`` with a link to its topics.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

import griffe

TOPICS = Path(__file__).parents[1] / "api" / "topics.md"
#: ``:meth:`cvar``` and the like, or a dotted name in double backquotes, such as ````risk.RiskModel````.
REFERENCE = re.compile(r":(?:mod|meth|class|func|data|attr|exc):`(~?)([^`]+)`|``([a-z_]+(?:\.\w+)+)``")


def topics_by_name(text: str) -> dict[str, list[str]]:
    """The topics (the headings of ``topics.md``) under which each full name is listed."""
    found = defaultdict(list)
    topic = ""
    for line in text.split("\n"):
        if line.startswith("## "):
            topic = line[3:]
        elif entry := re.match(r"- \[`[^`]+`\]\[([\w.]+)\]", line):
            found[entry[1]].append(topic)
    return dict(found)


def resolved(item: griffe.Object | griffe.Alias) -> griffe.Object:
    """The object itself where ``item`` is an import of it."""
    return item.final_target if item.is_alias else item


def public_members(item: griffe.Object) -> dict[str, griffe.Object]:
    """The public members of a class by name, inherited ones included; none for a function."""
    members = {**item.inherited_members, **item.members} if item.is_class else {}
    return {name: resolved(member) for name, member in members.items() if not name.startswith("_")}


def public_names(package: griffe.Module) -> dict[str, griffe.Object]:
    """The public modules, their exported names and the public members of those, by full public name."""
    modules = [package, *(item for item in package.modules.values() if not item.name.startswith("_"))]
    found: dict[str, griffe.Object] = {module.path: module for module in modules}
    for module in modules:
        exported = {name: resolved(module[name]) for name in map(str, module.exports or ())}
        for name, item in exported.items():
            if not item.is_module:
                path = f"{module.path}.{name}"
                found[path] = item
                found |= {f"{path}.{member}": value for member, value in public_members(item).items()}
    return found


def find(name: str, scopes: list[str], public: dict[str, griffe.Object]) -> str | None:
    """The full public name ``name`` stands for: next to the object, else anywhere if only one thing has it."""
    for path in (name, *(f"{scope}.{name}" for scope in scopes)):
        if path in public:
            return path
    anywhere = [path for path in public if path.endswith(f".{name}")]
    return anywhere[0] if len({public[path].path for path in anywhere}) == 1 else None


def objects(package: griffe.Module) -> Iterator[griffe.Object]:
    """Every object in ``package`` that has a docstring."""
    todo: list[griffe.Object] = [package]
    while todo:
        item = todo.pop()
        todo += [member for member in item.members.values() if not member.is_alias]
        if item.docstring:
            yield item


class CrossReferences(griffe.Extension):
    """Rewrite the references in all docstrings once the package is loaded."""

    def on_package(self, *, pkg: griffe.Module, **_: object) -> None:
        """Link the references of ``pkg``, then add the topics."""
        public = public_names(pkg)
        owners = defaultdict(list)  # the public names of each object: a method has one per class that inherits it
        # the most basic class first, since its page describes the method
        public = dict(sorted(public.items(), key=lambda entry: self._depth(public.get(entry[0].rpartition(".")[0]))))
        for path, item in public.items():
            owners[item.path].append(path)
        topics = topics_by_name(TOPICS.read_text(encoding="utf-8"))
        for item in objects(pkg):
            here = owners[item.path]
            scopes = [path.rpartition(".")[0] for path in here] + here
            text = REFERENCE.sub(lambda match, scopes=scopes: self._link(match, scopes, public), item.docstring.value)
            item.docstring.value = re.sub(r"::$", ":", text, flags=re.MULTILINE)  # reST's sign for "code follows"
            groups = dict.fromkeys(topic for path in here for topic in topics.get(path, ()))
            if groups:
                links = ", ".join(f"[{topic}](topics.md#{topic.lower().replace(' ', '-')})" for topic in groups)
                item.docstring.value += f"\n\n**Topics:** {links}"

    @staticmethod
    def _depth(item: griffe.Object | None) -> int:
        """How many classes ``item`` inherits from."""
        return len(item.mro()) if isinstance(item, griffe.Class) else 0

    @staticmethod
    def _link(match: re.Match[str], scopes: list[str], public: dict[str, griffe.Object]) -> str:
        """The link for one reference, or plain code where the name is not public."""
        short, name, dotted = match.groups()
        if dotted:
            target = f"mofinopt.{dotted}"
            return f"[`{dotted}`][{target}]" if target in public else match[0]
        shown = name.rpartition(".")[2] if short else name
        target = find(name, scopes, public)
        return f"[`{shown}`][{target}]" if target else f"`{shown}`"
