# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Shared fixtures: MOSEK license detection.

MOSEK refuses to optimise without a license. Locally a missing license *skips* the
solver tests, so contributors without one can still run the suite. On CI (``CI`` is
set, as GitHub Actions always does) a missing license is a hard *failure*: the
license is provisioned by ``.github/actions/rhiza-setup``, and a silently skipped
solver suite would hide exactly the breakage these tests exist to catch.
"""

from __future__ import annotations

import os

import mosek
import pytest


def _license_error() -> str | None:
    """Return why a MOSEK license cannot be checked out, or ``None`` if it can."""
    try:
        with mosek.Env() as env:
            env.checkoutlicense(mosek.feature.pts)
    except mosek.Error as error:
        return str(error)
    return None


@pytest.fixture(scope="session")
def mosek_license() -> None:
    """Require a working MOSEK license: skip locally, fail on CI."""
    error = _license_error()
    if error is None:
        return
    message = f"No usable MOSEK license ({error}). Set MOSEKLM_LICENSE_FILE or place the license at ~/mosek/mosek.lic."
    if os.environ.get("CI"):
        pytest.fail(message, pytrace=False)
    pytest.skip(message)
