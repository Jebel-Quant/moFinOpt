# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Ratio objectives: the maximum Sharpe ratio and the maximum diversification ratio."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from mofinopt.objective._base import _Ratio

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from mofinopt._problem import Problem, Vector
    from mofinopt.risk import RiskModel


@dataclass(frozen=True, eq=False)
class MaximizeSharpe(_Ratio):
    """Maximise the Sharpe ratio ``(mu - risk_free)' w / volatility``: the tangency portfolio.

    With ``constraint.FullyInvested()`` the excess return ``(mu - risk_free)' w`` is
    ``mu' w - risk_free``. The ratio is not concave in the weights, but substituting
    ``y = z w`` with ``z >= 0`` turns it into a conic problem (MOSEK Modeling Cookbook,
    section 3.3.4): minimise the volatility of ``y`` subject to ``(mu - risk_free)' y =
    1``, with every constraint's constants multiplied by ``z``. The result reports ``w =
    y / z`` and its ``sharpe_ratio``.

    Rules that follow from the substitution:

    - It needs a budget with a positive total, ``constraint.FullyInvested()`` or
      ``constraint.Budget(total)``: the ratio doesn't change when the portfolio is
      scaled, so the budget fixes the scale. ``Budget(100)`` gives 100 times the
      ``FullyInvested`` portfolio.
    - Only constraints that scale with the portfolio can be used: ``LongOnly``,
      ``FullyInvested``, ``Budget``, ``PositionBounds``, ``GroupLimits``,
      ``MaxLeverage``, ``MaxShort``, ``Collateral``, ``MaxTopHoldings``, ``MinReturn``,
      ``BetaBounds``, and the risk model's ``max_volatility``,
      ``max_factor_volatility``, ``max_specific_volatility`` and ``exposure_bounds``.
      ``optimize`` refuses the others by name (integer constraints, trades against
      ``initial_weights``, squared or scenario measures, ``Cash``, ``Custom``).
    - No penalties, no ``frontier`` (there is a single optimum) and no multi-period plans.
    - The risk model's volatility must scale with the weights, as it does for every
      built-in model; a user-defined ``_risk_vector`` has to be positively homogeneous too.

    ``optimize`` raises :class:`~mofinopt.errors.OptimizationError` when no allowed
    portfolio earns more than ``risk_free``, and when the ratio only approaches its
    supremum as positions grow without bound (add a leverage or position limit).
    """

    expected_returns: Vector
    risk_free: float = 0.0

    def __post_init__(self) -> None:
        """Require a finite risk-free rate."""
        if not math.isfinite(self.risk_free):
            msg = "MaximizeSharpe: risk_free must be finite"
            raise ValueError(msg)

    _cash_reason = (
        "risk_free is the cash rate, and mixing the tangency portfolio with cash leaves its Sharpe ratio unchanged"
    )

    def _numerator(self, problem: Problem) -> NDArray[np.float64]:
        """The excess returns ``mu - risk_free``."""
        return problem.align(self.expected_returns, "expected_returns", finite=True) - self.risk_free

    def _infeasible_reason(self) -> str:
        """No allowed portfolio beats the risk-free rate."""
        return (
            f"no portfolio that satisfies the constraints earns more than risk_free={self.risk_free:g}, "
            "or the constraints are infeasible"
        )


@dataclass(frozen=True, eq=False)
class MaximizeDiversification(_Ratio):
    """Maximise the diversification ratio ``w' sigma / volatility(w)``, ``sigma = sqrt(diag Sigma)``.

    The most-diversified portfolio (Choueifaty and Coignard 2008): the weighted average
    of the asset volatilities over the portfolio's volatility, at least 1 for a long-only
    portfolio and 1 for a single asset. It is :class:`MaximizeSharpe` with the asset
    volatilities as expected returns and no risk-free rate, solved by the same
    substitution ``y = z w`` (MOSEK Modeling Cookbook, section 3.3.4), with the same
    rules: a budget with a positive total, only constraints that scale with the
    portfolio, no ``constraint.Cash``, no penalties, no ``frontier`` and no multi-period
    plans. The result reports its ``diversification_ratio``.

    ``sigma`` is taken from the risk model's ``covariance()``.

    Two uncorrelated assets are held in inverse proportion to their volatilities, 10% and 30%:

    >>> from mofinopt import constraint, objective, optimize, risk
    >>> model = risk.SampleCovariance([[0.01, 0.0], [0.0, 0.09]], assets=["a", "b"])
    >>> result = optimize(model, objective.MaximizeDiversification(), [constraint.FullyInvested()])
    >>> {asset: round(weight, 3) for asset, weight in result.weights.items()}
    {'a': 0.75, 'b': 0.25}
    >>> round(result.diversification_ratio, 3)
    1.414
    """

    _cash_reason = "cash has no volatility, so it adds nothing to the ratio's numerator or denominator"

    def _numerator(self, problem: Problem) -> NDArray[np.float64]:
        """The asset volatilities ``sqrt(diag Sigma)``."""
        return _asset_volatilities(problem.risk_model)

    def _infeasible_reason(self) -> str:
        """No allowed portfolio has a positive weighted volatility."""
        return "no portfolio that satisfies the constraints has a positive w' sigma, or the constraints are infeasible"


def _asset_volatilities(risk_model: RiskModel) -> NDArray[np.float64]:
    """``sqrt(diag Sigma)`` of ``risk_model``'s covariance (negative rounding clipped to 0)."""
    return np.sqrt(np.clip(np.diag(risk_model.covariance()), 0.0, None))
