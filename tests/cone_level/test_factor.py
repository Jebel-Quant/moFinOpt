# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Tests for the cash-neutral factor-model portfolio.

Tolerances: the objective is linear and the optimum sits on the boundary of the
volatility cone, so an interior-point solution pins the expected return down to
~1e-8 relative but the weights only to roughly the square root of that. Returns and
binding constraints are therefore asserted tightly, individual weights at 1e-3.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import mosek.fusion as mf
import numpy as np
import pytest

from mofinopt.factor import FORMULATIONS, build_model, cash_neutral_factor_portfolio

Solve = Callable[..., np.ndarray]


def _random_model(seed: int, n: int = 10, k: int = 3) -> dict[str, np.ndarray]:
    """Return a random but well-conditioned factor model."""
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(k, k))
    return {
        "mean": rng.normal(0.0, 0.01, n),
        "exposures": rng.normal(size=(n, k)),
        "factor_covariance": (a @ a.T + np.eye(k)) * 1e-3,
        "specific_variance": rng.uniform(0.005, 0.02, n),
    }


def _dense_covariance(model: dict[str, np.ndarray]) -> np.ndarray:
    """Form Sigma = B F B' + diag(d) explicitly, for checking only."""
    b = model["exposures"]
    return b @ model["factor_covariance"] @ b.T + np.diag(model["specific_variance"])


def _volatility(model: dict[str, np.ndarray], weights: np.ndarray) -> float:
    """Portfolio standard deviation under the dense covariance."""
    return float(np.sqrt(weights @ _dense_covariance(model) @ weights))


@pytest.mark.usefixtures("mosek_license")
class TestSolve:
    """Solver-backed tests, run under both formulations; they need a MOSEK license."""

    @pytest.fixture(params=FORMULATIONS)
    def solve(self, request: pytest.FixtureRequest) -> Solve:
        """``cash_neutral_factor_portfolio`` bound to one formulation."""
        return partial(cash_neutral_factor_portfolio, formulation=request.param)

    def test_constraints_hold(self, solve: Solve) -> None:
        """Cash-neutral, volatility <= 10% under the dense Sigma, gross leverage <= 5."""
        model = _random_model(1)
        weights = solve(**model)

        assert weights.sum() == pytest.approx(0.0, abs=1e-7)
        assert _volatility(model, weights) <= 0.10 + 1e-6
        assert np.abs(weights).sum() <= 5.0 + 1e-6

    def test_matches_dense_closed_form(self, solve: Solve) -> None:
        """With leverage slack, w is proportional to inv(Sigma)(mu - lambda 1), scaled to 10% vol.

        This is the optimum computed from the dense covariance, so it also checks that
        the factor formulation of the risk is exact.
        """
        model = _random_model(4)
        sigma = _dense_covariance(model)
        inv = np.linalg.inv(sigma)
        one = np.ones(sigma.shape[0])
        mu = model["mean"]
        direction = inv @ (mu - (one @ inv @ mu) / (one @ inv @ one))
        expected = direction * 0.10 / np.sqrt(direction @ sigma @ direction)
        assert np.abs(expected).sum() < 5.0  # precondition: leverage cap is slack

        weights = solve(**model)

        assert mu @ weights == pytest.approx(mu @ expected, rel=1e-6)
        np.testing.assert_allclose(weights, expected, atol=1e-3)
        assert _volatility(model, weights) == pytest.approx(0.10, abs=1e-6)

    def test_closed_form_without_factor_risk(self, solve: Solve) -> None:
        """Zero exposures: w is proportional to (mu_i - lambda) / d_i, scaled to the vol cap."""
        mu = np.array([0.01, 0.02, 0.03, 0.04])
        d = np.full(4, 0.04)
        weights = solve(mu, np.zeros((4, 1)), [[0.01]], d)

        direction = (mu - (mu / d).sum() / (1 / d).sum()) / d
        expected = direction * 0.10 / np.sqrt((d * direction**2).sum())
        assert mu @ weights == pytest.approx(mu @ expected, rel=1e-6)
        np.testing.assert_allclose(weights, expected, atol=1e-3)

    def test_custom_volatility_cap_binds(self, solve: Solve) -> None:
        """A tighter risk budget is used in full."""
        model = _random_model(2)
        weights = solve(**model, max_volatility=0.05)

        assert _volatility(model, weights) == pytest.approx(0.05, abs=1e-6)

    def test_leverage_binds_when_risk_budget_is_loose(self, solve: Solve) -> None:
        """With a loose volatility cap the gross leverage cap of 5 is what binds."""
        model = _random_model(3)
        weights = solve(**model, max_volatility=1.0)

        assert np.abs(weights).sum() == pytest.approx(5.0, abs=1e-5)
        assert _volatility(model, weights) < 1.0

    def test_leverage_only_corner_solution(self, solve: Solve) -> None:
        """Negligible risk: long the best asset, short the worst, 2.5 each."""
        weights = solve(
            [0.02, 0.05, -0.01, 0.01],
            np.zeros((4, 1)),
            [[0.01]],
            np.full(4, 1e-6),
        )

        np.testing.assert_allclose(weights, [0.0, 2.5, -2.5, 0.0], atol=1e-4)

    def test_expensive_factor_is_hedged_out(self, solve: Solve) -> None:
        """A factor with variance 1e4 can carry at most 0.10 / 100 net exposure."""
        model = _random_model(5, n=12, k=2)
        model["factor_covariance"] = np.diag([1e4, 1e-3])
        weights = solve(**model)

        assert abs(model["exposures"][:, 0] @ weights) <= 1e-3 + 1e-8


@pytest.mark.usefixtures("mosek_license")
@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("max_volatility", [0.05, 0.10, 1.0])
def test_formulations_agree(seed: int, max_volatility: float) -> None:
    """Both formulations reach the same expected return, risk and leverage."""
    model = _random_model(seed, n=30, k=5)
    exposure = cash_neutral_factor_portfolio(**model, max_volatility=max_volatility, formulation="exposure")
    direct = cash_neutral_factor_portfolio(**model, max_volatility=max_volatility, formulation="direct")

    mu = model["mean"]
    assert mu @ exposure == pytest.approx(mu @ direct, rel=1e-6)
    assert _volatility(model, exposure) == pytest.approx(_volatility(model, direct), abs=1e-6)
    np.testing.assert_allclose(exposure, direct, atol=1e-3)


def test_model_sizes() -> None:
    """Building needs no license; "exposure" trades k extra rows/columns for a smaller cone."""
    n, k = 50, 4
    sizes = {}
    for formulation in FORMULATIONS:
        model, _ = build_model(**_random_model(0, n=n, k=k), formulation=formulation)
        with model:
            task = model.getTask()
            sizes[formulation] = (task.getnumvar(), task.getnumcon(), task.getafefnumnz())

    (var_e, con_e, cone_nz_e), (var_d, con_d, cone_nz_d) = sizes["exposure"], sizes["direct"]
    assert var_e == var_d + k  # the y variables
    assert con_e == con_d + k  # y = B'w
    assert cone_nz_e < cone_nz_d  # L'y (k x k) instead of L'B'w (k x n) in the cone


def test_build_failure_disposes_the_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """If building fails after the model exists, the model is disposed and the error propagates."""
    disposed: list[mf.Model] = []
    dispose = mf.Model.dispose

    def spy(self: mf.Model) -> None:
        """Record the disposal, then dispose for real."""
        disposed.append(self)
        dispose(self)

    def fail(*_args: object) -> None:
        """Stand in for a Fusion call that fails mid-build."""
        msg = "boom"
        raise RuntimeError(msg)

    monkeypatch.setattr(mf.Model, "dispose", spy)
    monkeypatch.setattr(mf.Expr, "vstack", staticmethod(fail))

    with pytest.raises(RuntimeError, match="boom"):
        build_model(**_random_model(0))
    assert len(disposed) == 1


class TestValidation:
    """Input checks; these run before MOSEK is touched and need no license."""

    @staticmethod
    def _args(**overrides: object) -> dict[str, object]:
        """Return valid arguments for three assets and one factor, with overrides."""
        args: dict[str, object] = {
            "mean": [0.01, 0.02, 0.03],
            "exposures": np.ones((3, 1)),
            "factor_covariance": [[0.01]],
            "specific_variance": [0.01, 0.01, 0.01],
        }
        args.update(overrides)
        return args

    @pytest.mark.parametrize("mean", [[0.01], [[0.01, 0.02]]])
    def test_mean_needs_two_assets_in_one_dimension(self, mean: object) -> None:
        """A single asset or a 2-D mean is rejected."""
        with pytest.raises(ValueError, match="at least two assets"):
            cash_neutral_factor_portfolio(**self._args(mean=mean))

    @pytest.mark.parametrize("exposures", [np.ones(3), np.ones((2, 1)), np.ones((3, 0))])
    def test_exposures_shape(self, exposures: np.ndarray) -> None:
        """Exposures must be n x k with k >= 1."""
        with pytest.raises(ValueError, match="exposures"):
            cash_neutral_factor_portfolio(**self._args(exposures=exposures))

    def test_factor_covariance_shape(self) -> None:
        """The factor covariance must be k x k."""
        with pytest.raises(ValueError, match="factor_covariance must have shape"):
            cash_neutral_factor_portfolio(**self._args(factor_covariance=np.eye(2)))

    def test_factor_covariance_symmetric(self) -> None:
        """An asymmetric factor covariance is rejected."""
        with pytest.raises(ValueError, match="symmetric"):
            cash_neutral_factor_portfolio(
                **self._args(exposures=np.ones((3, 2)), factor_covariance=[[1.0, 0.5], [0.0, 1.0]])
            )

    def test_factor_covariance_psd(self) -> None:
        """An indefinite factor covariance is rejected."""
        with pytest.raises(ValueError, match="positive semi-definite"):
            cash_neutral_factor_portfolio(
                **self._args(exposures=np.ones((3, 2)), factor_covariance=[[1.0, 2.0], [2.0, 1.0]])
            )

    def test_specific_variance_shape(self) -> None:
        """Specific variances need one entry per asset."""
        with pytest.raises(ValueError, match="specific_variance must have shape"):
            cash_neutral_factor_portfolio(**self._args(specific_variance=[0.01, 0.01]))

    def test_specific_variance_non_negative(self) -> None:
        """Negative specific variance is rejected."""
        with pytest.raises(ValueError, match="non-negative"):
            cash_neutral_factor_portfolio(**self._args(specific_variance=[0.01, -0.01, 0.01]))

    @pytest.mark.parametrize("vol", [0.0, -0.1, float("nan")])
    def test_max_volatility_positive(self, vol: float) -> None:
        """Zero, negative and NaN volatility caps are rejected."""
        with pytest.raises(ValueError, match="max_volatility"):
            cash_neutral_factor_portfolio(**self._args(), max_volatility=vol)

    @pytest.mark.parametrize("leverage", [0.0, -1.0, float("nan")])
    def test_max_leverage_positive(self, leverage: float) -> None:
        """Zero, negative and NaN leverage caps are rejected."""
        with pytest.raises(ValueError, match="max_leverage"):
            cash_neutral_factor_portfolio(**self._args(), max_leverage=leverage)

    def test_formulation_known(self) -> None:
        """An unknown formulation is rejected."""
        with pytest.raises(ValueError, match="formulation"):
            cash_neutral_factor_portfolio(**self._args(), formulation="dense")  # ty: ignore[invalid-argument-type]
