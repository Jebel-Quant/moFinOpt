# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Show the ``>>>`` examples in docstrings as code on the API page.

Markdown reads ``>>>`` as three nested quotations and joins the lines below it. This Griffe
extension puts each example into a ``pycon`` code block when the site is built, so the
docstrings stay as they are. ``mkdocs.yml`` switches it on.
"""

from __future__ import annotations

import griffe


def fence_examples(text: str) -> str:
    """Put a code fence around each example: from its first ``>>>`` to the next empty line."""
    lines: list[str] = []
    fence = ""  # closes the example being read
    in_code = False  # inside a code block the docstring has itself
    for line in text.split("\n"):
        stripped = line.lstrip()
        if fence and not stripped:
            lines.append(fence)
            fence = ""
        elif not fence and stripped.startswith("```"):
            in_code = not in_code
        elif not fence and not in_code and stripped.startswith(">>>"):
            fence = line[: len(line) - len(stripped)] + "```"
            lines.append(fence + "pycon")
        lines.append(line)
    return "\n".join([*lines, fence] if fence else lines)


class DoctestFences(griffe.Extension):
    """Apply :func:`fence_examples` to every docstring that has an example."""

    def on_object(self, *, obj: griffe.Object, **_: object) -> None:
        """Rewrite the docstring of a module, class, function or attribute, before it is parsed."""
        if obj.docstring:
            obj.docstring.value = fence_examples(obj.docstring.value)
