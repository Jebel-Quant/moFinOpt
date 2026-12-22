# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""The LaTeX companion's code runs, and each Fusion model and its moFinOpt version agree.

``docs/companion/companion.tex`` shows every Portfolio Cookbook model twice: hand-written
MOSEK Fusion (red) and moFinOpt (blue). The listings are pulled in from the files in
``docs/companion/snippets``, so the code in the PDF is exactly the code tested here.

Each snippet leaves ``weights`` (the solution in asset order) and ``value`` (the
objective, in the same units on both sides) behind. The weights agree to 1e-4: a
mean-variance optimum is flat, so two formulations of it agree to roughly the square
root of the solver's gap. The objective values agree to 1e-7, the interior-point
gap; the mixed-integer pair to 1e-6, since MOSEK stops branching at a relative gap.
"""

from __future__ import annotations

import re
import runpy
from pathlib import Path

import numpy as np
import pytest

COMPANION = Path(__file__).resolve().parents[1] / "docs" / "companion"
SNIPPETS = COMPANION / "snippets"

WEIGHTS_TOLERANCE = 1e-4
VALUE_TOLERANCE = 1e-7

# name -> (weights tolerance or None, value tolerance)
PAIRS: dict[str, tuple[float | None, float]] = {
    "ch02_max_return": (WEIGHTS_TOLERANCE, VALUE_TOLERANCE),
    "ch02_mean_variance": (WEIGHTS_TOLERANCE, VALUE_TOLERANCE),
    "ch03_long_short": (WEIGHTS_TOLERANCE, VALUE_TOLERANCE),
    "ch04_ridge": (WEIGHTS_TOLERANCE, VALUE_TOLERANCE),
    "ch05_factor_caps": (WEIGHTS_TOLERANCE, VALUE_TOLERANCE),
    "ch06_costs": (WEIGHTS_TOLERANCE, VALUE_TOLERANCE),
    "ch06_cardinality": (WEIGHTS_TOLERANCE, 1e-6),
    "ch07_tracking_error": (WEIGHTS_TOLERANCE, VALUE_TOLERANCE),
    # A CVaR LP can have several optimal portfolios, so only the CVaR itself is compared.
    "ch08_cvar": (None, VALUE_TOLERANCE),
    "ch09_risk_parity": (WEIGHTS_TOLERANCE, VALUE_TOLERANCE),
    "ch10_robust_returns": (WEIGHTS_TOLERANCE, VALUE_TOLERANCE),
    "ch10_robust_factor": (WEIGHTS_TOLERANCE, VALUE_TOLERANCE),
    "ch11_multiperiod": (WEIGHTS_TOLERANCE, VALUE_TOLERANCE),
    "ch12_index_tracking": (WEIGHTS_TOLERANCE, VALUE_TOLERANCE),
}
# moFinOpt snippets with no Fusion counterpart (estimation is numpy, not a conic model).
SINGLES = ["ch04_shrinkage"]


def _run(path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    """Execute a snippet as a script, with the shared data module importable."""
    monkeypatch.syspath_prepend(str(SNIPPETS))
    return runpy.run_path(str(path), run_name="__main__")


def test_every_snippet_is_tested() -> None:
    """No snippet in the folder escapes this module, and every listed one exists."""
    on_disk = {path.stem for path in SNIPPETS.glob("ch*.py")}
    expected = {f"{name}_{side}" for name in PAIRS for side in ("fusion", "mofinopt")}
    expected |= {f"{name}_mofinopt" for name in SINGLES}
    assert on_disk == expected


def test_every_listing_in_the_document_exists() -> None:
    r"""Each ``\\lstinputlisting`` in the document names a snippet, and each snippet is shown."""
    tex = (COMPANION / "companion.tex").read_text()
    shown = set(re.findall(r"\\(?:fusion|mofinopt)listing\{([^}]+)\}", tex))
    assert shown
    assert all((SNIPPETS / f"{name}.py").is_file() for name in shown)
    assert shown == {path.stem for path in SNIPPETS.glob("ch*.py")}


def test_every_snippet_has_markers() -> None:
    """The listings show the lines between ``# start`` and ``# end``, so both must be there, once."""
    for path in SNIPPETS.glob("ch*.py"):
        lines = path.read_text().splitlines()
        assert lines.count("# start") == 1, path.name
        assert lines.count("# end") == 1, path.name
        assert lines.index("# start") < lines.index("# end"), path.name


@pytest.mark.usefixtures("mosek_license")
@pytest.mark.parametrize("name", list(PAIRS))
def test_fusion_and_mofinopt_agree(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The hand-written Fusion model and the moFinOpt call find the same portfolio."""
    weights_tolerance, value_tolerance = PAIRS[name]
    fusion = _run(SNIPPETS / f"{name}_fusion.py", monkeypatch)
    mofinopt = _run(SNIPPETS / f"{name}_mofinopt.py", monkeypatch)
    if weights_tolerance is not None:
        np.testing.assert_allclose(mofinopt["weights"], fusion["weights"], atol=weights_tolerance)
    assert mofinopt["value"] == pytest.approx(fusion["value"], abs=value_tolerance)


@pytest.mark.usefixtures("mosek_license")
def test_max_return_matches_the_cookbook(monkeypatch: pytest.MonkeyPatch) -> None:
    """Section 2.4.1 prints an optimal expected return of 0.2767."""
    result = _run(SNIPPETS / "ch02_max_return_mofinopt.py", monkeypatch)
    assert result["value"] == pytest.approx(0.2767, abs=1e-3)


@pytest.mark.usefixtures("mosek_license")
@pytest.mark.parametrize("name", SINGLES)
def test_single_snippets_run(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """A moFinOpt-only snippet runs and returns a fully invested long-only portfolio."""
    result = _run(SNIPPETS / f"{name}_mofinopt.py", monkeypatch)
    weights = np.asarray(result["weights"])
    assert weights.sum() == pytest.approx(1.0, abs=1e-8)
    assert np.all(weights >= -1e-8)
