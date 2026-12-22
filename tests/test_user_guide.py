# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""The user guide's examples run and print what the page says.

rhiza-test runs the README's ``pycon`` blocks, but no CI job checks the ones in
``docs/``, so ``docs/user-guide.md`` gets its own doctest here. doctest reads the whole
page as one session: the setup block near the top defines what the later examples use.
"""

from __future__ import annotations

import doctest
from pathlib import Path

import pytest

GUIDE = Path(__file__).resolve().parents[1] / "docs" / "user-guide.md"


@pytest.mark.usefixtures("mosek_license")
def test_user_guide_examples_hold() -> None:
    """Every ``>>>`` example in the user guide gives the output shown."""
    result = doctest.testfile(str(GUIDE), module_relative=False, optionflags=doctest.ELLIPSIS)
    assert result.attempted > 0
    assert result.failed == 0
