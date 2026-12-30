# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""The public API is recorded in ``public_api.txt``, so that no pull request changes it by accident.

After a change you intend, rewrite the record with ``uv run python tests/quality/test_public_api.py``.
A removed or renamed line breaks users' code: say so in the pull request.
"""

from __future__ import annotations

import inspect
from pathlib import Path

from source_tree import public_methods, public_objects

RECORD = Path(__file__).with_name("public_api.txt")


def call(item: object) -> str:
    """The parameters of ``item`` with their defaults, but without types: those don't break a call."""
    signature = inspect.signature(item)
    bare = [parameter.replace(annotation=inspect.Parameter.empty) for parameter in signature.parameters.values()]
    return str(signature.replace(parameters=bare, return_annotation=inspect.Signature.empty))


def public_api() -> list[str]:
    """One line for each public class, function, method and property."""
    lines = []
    for name, item in public_objects():
        lines.append(name + call(item))
        if inspect.isclass(item):
            for method, owner in public_methods(item).items():
                is_property = isinstance(vars(owner)[method], property)
                lines.append(f"{name}.{method}" + ("" if is_property else call(getattr(item, method))))
    return sorted(lines)


def test_the_public_api_is_as_recorded() -> None:
    """Every name, parameter and default is as recorded."""
    recorded, current = set(RECORD.read_text(encoding="utf-8").splitlines()), set(public_api())
    advice = "if intended, run: uv run python tests/quality/test_public_api.py"
    assert not recorded - current, f"removed or changed, which can break users' code; {advice}"
    assert not current - recorded, f"new; {advice}"


if __name__ == "__main__":
    RECORD.write_text("\n".join(public_api()) + "\n", encoding="utf-8")
