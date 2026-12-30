# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Tests for mofinopt.optimize: inputs, labels, results and failures."""

from __future__ import annotations

import os
import subprocess  # runs this interpreter on a fixed script, no shell
import sys
from pathlib import Path

import mosek
import mosek.fusion as mf
import numpy as np
import pytest
from api_data import factor_model, sample_model, values

from mofinopt import LicenseError, OptimizationError, constraint, objective, optimize, risk


class TestArguments:
    """Type checks; no license needed (they fail before solving)."""

    def test_risk_model_type(self) -> None:
        """A raw matrix is not a risk model."""
        with pytest.raises(TypeError, match="risk_model"):
            optimize(np.eye(2), objective.MinimizeRisk())  # type: ignore[arg-type]

    def test_objective_type(self) -> None:
        """A raw vector is not an objective."""
        model, mean = sample_model()
        with pytest.raises(TypeError, match="objective"):
            optimize(model, mean)  # type: ignore[arg-type]

    def test_constraint_type(self) -> None:
        """Only constraint objects are accepted."""
        model, _ = sample_model()
        with pytest.raises(TypeError, match="constraints"):
            optimize(model, objective.MinimizeRisk(), ["long only"])  # type: ignore[list-item]

    def test_expected_returns_must_match_assets(self) -> None:
        """Missing and unexpected tickers are both named."""
        model, mean = sample_model()
        first = next(iter(mean))
        wrong = {("ZZZ" if asset == first else asset): value for asset, value in mean.items()}
        with pytest.raises(ValueError, match=r"missing .*unexpected"):
            optimize(model, objective.MaximizeReturn(wrong), [model.max_volatility(0.1)])

    def test_expected_returns_array_length(self) -> None:
        """Arrays need one entry per asset."""
        model, _ = sample_model()
        with pytest.raises(ValueError, match="one entry per asset"):
            optimize(model, objective.MaximizeReturn([0.1, 0.2]), [model.max_volatility(0.1)])


@pytest.mark.usefixtures("mosek_license")
class TestSolve:
    """End-to-end behaviour; needs a MOSEK license."""

    def test_result_statistics(self) -> None:
        """The result's statistics agree with the weights."""
        model, mean = factor_model()
        result = optimize(model, objective.MaximizeReturn(mean), [constraint.CashNeutral(), model.max_volatility(0.10)])
        w = result.weights

        assert type(w) is dict
        assert tuple(w) == model.assets
        assert all(type(value) is float for value in w.values())
        assert result.expected_return == pytest.approx(sum(mean[asset] * w[asset] for asset in w))
        assert result.volatility == pytest.approx(model.volatility(w))
        assert result.gross_leverage == pytest.approx(float(np.abs(values(w)).sum()))
        assert result.net_exposure == pytest.approx(float(values(w).sum()))
        assert result.factor_exposures == pytest.approx(model.factor_exposures(w))

    def test_sample_model_has_no_factor_exposures(self) -> None:
        """factor_exposures is None for a sample covariance."""
        model, _ = sample_model()
        assert optimize(model, objective.MinimizeRisk(), [constraint.FullyInvested()]).factor_exposures is None

    def test_labels_matched_regardless_of_order(self) -> None:
        """Shuffled expected returns give the same portfolio."""
        model, mean = sample_model()
        constraints = [constraint.LongOnly(), constraint.FullyInvested()]
        a = optimize(model, objective.MeanVariance(mean, 5.0), constraints)
        b = optimize(model, objective.MeanVariance(dict(reversed(mean.items())), 5.0), constraints)

        assert list(a.weights) == list(b.weights)
        np.testing.assert_allclose(values(a.weights), values(b.weights), atol=1e-8)

    def test_numpy_inputs(self) -> None:
        """Plain arrays work and give 0..n-1 labels."""
        model = risk.SampleCovariance(np.diag([0.04, 0.09, 0.16]))
        result = optimize(model, objective.MinimizeRisk(), [constraint.FullyInvested()])

        assert list(result.weights) == [0, 1, 2]
        inverse = 1 / np.array([0.04, 0.09, 0.16])
        np.testing.assert_allclose(values(result.weights), inverse / inverse.sum(), atol=1e-6)

    def test_infeasible(self) -> None:
        """Contradictory constraints raise a readable OptimizationError."""
        model, mean = sample_model()
        with pytest.raises(OptimizationError, match="infeasible"):
            optimize(
                model,
                objective.MaximizeReturn(mean),
                [constraint.LongOnly(), constraint.Budget(-1.0)],
            )

    def test_unbounded(self) -> None:
        """Maximising return without a limit explains what is missing."""
        model, mean = sample_model()
        with pytest.raises(OptimizationError, match="unbounded"):
            optimize(model, objective.MaximizeReturn(mean), [constraint.CashNeutral()])


def _raise_from_mosek(code: mosek.rescode, text: str) -> None:
    """Raise Fusion's ``OptimizeError`` on top of a ``mosek.Error``, as ``Model.solve`` does."""
    error = mf.OptimizeError(f"{code}: {text}")
    error.__context__ = mosek.Error(code, text)
    raise error


class TestLicense:
    """A license failure becomes a LicenseError; other solver errors are left alone."""

    def test_license_failure_is_translated(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """An expired license raises LicenseError, still an OptimizationError, saying where to look."""

        def solve(_model: mf.Model) -> None:
            """Fail like an expired license."""
            _raise_from_mosek(mosek.rescode.err_license_expired, "License expired.")

        monkeypatch.setattr(mf.Model, "solve", solve)
        model, _ = sample_model()
        with pytest.raises(LicenseError, match=r"License expired.*MOSEKLM_LICENSE_FILE.*mosek\.lic") as caught:
            optimize(model, objective.MinimizeRisk(), [constraint.FullyInvested()])
        assert isinstance(caught.value, OptimizationError)
        assert isinstance(caught.value.__cause__, mf.OptimizeError)

    def test_other_solver_errors_pass_through(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A non-license OptimizeError is re-raised unchanged."""

        def solve(_model: mf.Model) -> None:
            """Fail for a reason unrelated to licensing."""
            _raise_from_mosek(mosek.rescode.err_space, "Out of space.")

        monkeypatch.setattr(mf.Model, "solve", solve)
        model, _ = sample_model()
        with pytest.raises(mf.OptimizeError, match="Out of space"):
            optimize(model, objective.MinimizeRisk(), [constraint.FullyInvested()])

    def test_missing_license_file(self, tmp_path: Path) -> None:
        """End to end, in a fresh process (MOSEK caches licenses per process) with no license."""
        script = (
            "import numpy as np\n"
            "from mofinopt import LicenseError, constraint, objective, optimize, risk\n"
            "try:\n"
            "    optimize(risk.SampleCovariance(np.eye(2)), objective.MinimizeRisk(), [constraint.FullyInvested()])\n"
            "except LicenseError as error:\n"
            "    print(error)\n"
            "    raise SystemExit(3)\n"
        )
        env = {**os.environ, "HOME": str(tmp_path), "MOSEKLM_LICENSE_FILE": str(tmp_path / "missing.lic")}
        done = subprocess.run(  # sys.executable on a literal script
            [sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False, timeout=60
        )
        assert done.returncode == 3, done.stderr
        assert "MOSEKLM_LICENSE_FILE" in done.stdout
        assert "missing.lic" in done.stdout
