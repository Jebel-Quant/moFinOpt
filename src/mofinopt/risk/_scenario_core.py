# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""The scenarios behind a ``ScenarioRiskModel``: their probabilities, means and covariance."""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from typing import TYPE_CHECKING

import mosek.fusion as mf
import numpy as np
from numpy.typing import ArrayLike, NDArray

from mofinopt._problem import Vector, labelled, labels
from mofinopt.risk._base import RiskModel

if TYPE_CHECKING:
    from mofinopt._problem import Problem


class _ScenarioCore(RiskModel):
    """Return scenarios with probabilities, and the volatility they imply; see ``ScenarioRiskModel``."""

    def __init__(
        self,
        scenarios: ArrayLike,
        probabilities: ArrayLike | None = None,
        assets: Iterable[Hashable] | None = None,
    ) -> None:
        """Validate the scenarios and probabilities."""
        r = np.asarray(scenarios, dtype=np.float64)
        if r.ndim != 2 or 0 in r.shape:
            msg = f"ScenarioRiskModel: scenarios must be a non-empty T x n matrix, got shape {r.shape}"
            raise ValueError(msg)
        if not np.isfinite(r).all():
            msg = "ScenarioRiskModel: scenarios must be finite"
            raise ValueError(msg)
        t = r.shape[0]
        if probabilities is None:
            p = np.full(t, 1.0 / t)
        else:
            p = np.asarray(probabilities, dtype=np.float64)
            if p.shape != (t,):
                msg = f"ScenarioRiskModel: probabilities must have one entry per scenario ({t}), got shape {p.shape}"
                raise ValueError(msg)
            if not (np.isfinite(p).all() and (p >= 0).all() and abs(p.sum() - 1.0) <= 1e-9):
                msg = "ScenarioRiskModel: probabilities must be non-negative and add up to one"
                raise ValueError(msg)
        super().__init__(labels(assets, r.shape[1], "asset"))
        self._scenarios = r
        self._probabilities = p
        self._centred = np.sqrt(p)[:, None] * (r - p @ r)

    @property
    def scenarios(self) -> NDArray[np.float64]:
        """The ``T x n`` scenario returns (a copy), columns in :attr:`assets` order."""
        return self._scenarios.copy()

    @property
    def probabilities(self) -> NDArray[np.float64]:
        """The scenario probabilities (a copy)."""
        return self._probabilities.copy()

    def expected_returns(self) -> dict[Hashable, float]:
        """The probability-weighted mean return of each asset, ``p' R``.

        >>> from mofinopt import risk
        >>> scenarios = [[0.02, 0.01], [-0.03, 0.00], [0.01, -0.02], [0.04, 0.01]]
        >>> model = risk.ScenarioRiskModel(scenarios, assets=["a", "b"])
        >>> {asset: round(mean, 4) for asset, mean in model.expected_returns().items()}
        {'a': 0.01, 'b': 0.0}
        """
        return labelled(self._probabilities @ self._scenarios, self._assets)

    def covariance(self) -> NDArray[np.float64]:
        """The probability-weighted scenario covariance, ``sum_s p_s (r_s - m)(r_s - m)'``.

        >>> from mofinopt import risk
        >>> scenarios = [[0.02, 0.01], [-0.03, 0.00], [0.01, -0.02], [0.04, 0.01]]
        >>> model = risk.ScenarioRiskModel(scenarios, assets=["a", "b"])
        >>> (1e4 * model.covariance()).round(1).tolist()
        [[6.5, 1.0], [1.0, 1.5]]
        """
        return self._centred.T @ self._centred

    def _portfolio_returns(self, weights: Vector) -> NDArray[np.float64]:
        """The portfolio return ``r_s' w`` in every scenario."""
        return self._scenarios @ self._weights(weights)

    def _risk_vector(self, problem: Problem) -> mf.Expression:
        """``diag(sqrt(p)) (R - m) w``, whose norm is the scenario volatility."""
        return mf.Expr.mul(mf.Matrix.dense(self._centred), problem.weights)

    def _active_risk_vector(self, problem: Problem, benchmark: NDArray[np.float64]) -> mf.Expression:
        """``diag(sqrt(p)) (R - m) (w - w_bm)``."""
        return mf.Expr.mul(mf.Matrix.dense(self._centred), mf.Expr.sub(problem.weights, benchmark))
