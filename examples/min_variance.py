# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Minimum-variance portfolio that works with any risk model.

``min_variance`` takes a ``risk.RiskModel`` and nothing model-specific, so the same
call works for a sample covariance, a factor model, or a risk model you write
yourself. Minimising volatility gives the same weights as minimising variance,
because variance is volatility squared.

The three models below describe the same covariance matrix in different ways, so
they must agree on the optimal weights.

uv run python examples/min_variance.py
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from typing import TYPE_CHECKING

import mosek.fusion as mf
import numpy as np
from numpy.typing import ArrayLike, NDArray

from mofinopt import constraint, objective, optimize, risk
from mofinopt.constraint import Constraint
from mofinopt.optimizer import PortfolioResult

if TYPE_CHECKING:
    from mofinopt._problem import Problem


def min_variance(model: risk.RiskModel, *extra: Constraint) -> PortfolioResult:
    """Long-only, fully invested minimum-variance portfolio under ``model``.

    Pass further constraints (e.g. ``model.max_volatility(0.1)`` or
    ``constraint.PositionBounds(...)``) as extra arguments.
    """
    return optimize(
        model,
        objective.MinimizeRisk(),
        [constraint.FullyInvested(), constraint.LongOnly(), *extra],
    )


class CholeskyCovariance(risk.RiskModel):
    """A user-defined risk model: a positive definite covariance, factored by Cholesky.

    A new risk model only needs ``covariance()`` and ``_risk_vector(problem)``; every
    objective and ``max_volatility`` then work with it unchanged.
    """

    def __init__(self, covariance: ArrayLike, assets: Iterable[Hashable]) -> None:
        """Store ``Sigma`` and its lower Cholesky factor ``L`` (``Sigma = L L'``)."""
        self._sigma = np.asarray(covariance, dtype=np.float64)
        self._chol = np.linalg.cholesky(self._sigma)
        super().__init__(tuple(assets))

    def covariance(self) -> NDArray[np.float64]:
        """The covariance matrix (a copy)."""
        return self._sigma.copy()

    def _risk_vector(self, problem: Problem) -> mf.Expression:
        """``L' w``, whose Euclidean norm is the portfolio volatility."""
        return mf.Expr.mul(mf.Matrix.dense(self._chol.T), problem.weights)


def main() -> None:
    """Solve the same minimum-variance problem under three risk models and compare."""
    rng = np.random.default_rng(7)
    assets = [f"S{i:02d}" for i in range(12)]
    factors = ["market", "value", "momentum"]
    exposures = rng.normal(size=(len(assets), len(factors)))
    exposures[:, 0] += 1.0  # market
    factor_covariance = np.diag([0.03, 0.01, 0.015])
    specific_variance = rng.uniform(0.01, 0.04, len(assets))

    factor_model = risk.FactorRiskModel(exposures, factor_covariance, specific_variance, assets=assets, factors=factors)
    sigma = factor_model.covariance()
    models: dict[str, risk.RiskModel] = {
        "FactorRiskModel": factor_model,
        "SampleCovariance": risk.SampleCovariance(sigma, assets=assets),
        "CholeskyCovariance": CholeskyCovariance(sigma, assets=assets),
    }

    results = {name: min_variance(model) for name, model in models.items()}

    print(f"{'asset':<6}" + "".join(f"{name:>20}" for name in results))
    for asset in assets:
        print(f"{asset:<6}" + "".join(f"{result.weights[asset]:>20.4f}" for result in results.values()))
    print(f"{'vol':<6}" + "".join(f"{result.volatility:>20.4f}" for result in results.values()))

    reference = np.array(list(results["FactorRiskModel"].weights.values()))
    gap = max(np.abs(np.array(list(r.weights.values())) - reference).max() for r in results.values())
    print(f"\nmax weight difference across models {gap:.2e}")


if __name__ == "__main__":
    main()
