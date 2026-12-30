# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""``FactorRiskModel``: covariance ``B F B' + diag(d)``, with factor exposure and volatility limits."""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping
from typing import TYPE_CHECKING, ClassVar, cast

import mosek.fusion as mf
import numpy as np
from numpy.typing import ArrayLike, NDArray

from mofinopt._bounds import (
    Bound,
    bounded,
    check_bound,
    check_exposures,
    check_factor_covariance,
    check_specific_variance,
)
from mofinopt._constraint import Constraint
from mofinopt._linalg import psd_factor
from mofinopt._problem import Labels, Vector, align, labelled, labels
from mofinopt.risk._base import RiskModel, _MaxVolatility

if TYPE_CHECKING:
    from mofinopt._problem import Problem


class FactorRiskModel(RiskModel):
    """Risk from a factor model ``Sigma = B F B' + diag(d)``.

    >>> from mofinopt import risk
    >>> model = risk.FactorRiskModel(
    ...     exposures=[[1.0], [0.5]],
    ...     factor_covariance=[[0.04]],
    ...     specific_variance={"a": 0.01, "b": 0.02},
    ...     assets=["a", "b"],
    ...     factors=["market"],
    ... )
    >>> model.covariance().round(4).tolist()
    [[0.05, 0.02], [0.02, 0.03]]

    Args:
        exposures: Factor exposures ``B``, an ``n x k`` array (assets x factors).
        factor_covariance: Factor covariance ``F`` (``k x k``, in ``factors`` order),
            symmetric PSD.
        specific_variance: Idiosyncratic variances ``d`` (one per asset, >= 0): a
            mapping from asset to variance, or an array in asset order.
        assets: Labels for the rows of ``B``, e.g. tickers; ``0 .. n-1`` if omitted.
        factors: Labels for the columns of ``B``, e.g. ``["market", "value"]``;
            ``0 .. k-1`` if omitted.

    The covariance is never formed when optimising: factor exposures ``y = B' w`` get
    their own variables, so ``B`` stays sparse and only the small ``k x k`` factor
    block enters the risk term.

    """

    def __init__(
        self,
        exposures: ArrayLike,
        factor_covariance: ArrayLike,
        specific_variance: Vector,
        assets: Iterable[Hashable] | None = None,
        factors: Iterable[Hashable] | None = None,
    ) -> None:
        """Validate and align the inputs."""
        b = np.asarray(exposures, dtype=np.float64)
        check_exposures(b)
        n, k = b.shape
        super().__init__(labels(assets, n, "asset"))
        self._factors = labels(factors, k, "factor")

        f = np.asarray(factor_covariance, dtype=np.float64)
        check_factor_covariance(f, k)

        d = align(specific_variance, self.assets, "specific_variance")
        check_specific_variance(d, n)

        self._b, self._f, self._d = b, f, d
        self._chol_t = psd_factor(f, "factor_covariance").T  # L', with F = L L'

    @property
    def factors(self) -> Labels:
        """The factor labels, in the model's order."""
        return self._factors

    def covariance(self) -> NDArray[np.float64]:
        """The implied dense covariance ``B F B' + diag(d)``, in :attr:`assets` order.

        >>> from mofinopt import risk
        >>> model = risk.FactorRiskModel(
        ...     [[1.0], [0.5]], [[0.04]], {"a": 0.01, "b": 0.02}, assets=["a", "b"], factors=["market"]
        ... )
        >>> model.covariance().round(4).tolist()
        [[0.05, 0.02], [0.02, 0.03]]
        """
        return self._b @ self._f @ self._b.T + np.diag(self._d)

    def variance(self, weights: Vector) -> float:
        """Portfolio variance ``y' F y + w' diag(d) w`` with ``y = B' w``.

        >>> from mofinopt import risk
        >>> model = risk.FactorRiskModel(
        ...     [[1.0], [0.5]], [[0.04]], {"a": 0.01, "b": 0.02}, assets=["a", "b"], factors=["market"]
        ... )
        >>> round(model.variance({"a": 0.5, "b": 0.5}), 4)
        0.03
        """
        w = self._weights(weights)
        y = self._b.T @ w
        return float(y @ self._f @ y + self._d @ w**2)

    def factor_exposures(self, weights: Vector) -> dict[Hashable, float]:
        """Net factor exposures ``B' w`` of a portfolio, as ``{factor: exposure}``.

        >>> from mofinopt import risk
        >>> model = risk.FactorRiskModel(
        ...     [[1.0], [0.5]], [[0.04]], {"a": 0.01, "b": 0.02}, assets=["a", "b"], factors=["market"]
        ... )
        >>> model.factor_exposures({"a": 0.5, "b": 0.5})
        {'market': 0.75}
        """
        return labelled(self._b.T @ self._weights(weights), self._factors)

    def factor_volatility(self, weights: Vector) -> float:
        """The volatility from factor risk alone, ``sqrt(y' F y)`` with ``y = B' w``.

        >>> from mofinopt import risk
        >>> model = risk.FactorRiskModel(
        ...     [[1.0], [0.5]], [[0.04]], {"a": 0.01, "b": 0.02}, assets=["a", "b"], factors=["market"]
        ... )
        >>> round(model.factor_volatility({"a": 0.5, "b": 0.5}), 4)
        0.15
        """
        y = self._b.T @ self._weights(weights)
        return float(np.sqrt(max(float(y @ self._f @ y), 0.0)))

    def specific_volatility(self, weights: Vector) -> float:
        """The volatility from specific (idiosyncratic) risk alone, ``sqrt(sum(d * w^2))``.

        >>> from mofinopt import risk
        >>> model = risk.FactorRiskModel(
        ...     [[1.0], [0.5]], [[0.04]], {"a": 0.01, "b": 0.02}, assets=["a", "b"], factors=["market"]
        ... )
        >>> round(model.specific_volatility({"a": 0.5, "b": 0.5}), 4)
        0.0866
        """
        w = self._weights(weights)
        return float(np.sqrt(self._d @ w**2))

    def max_factor_volatility(self, limit: float) -> Constraint:
        """Constraint: the factor part of the volatility, ``sqrt(y' F y)``, is at most ``limit``.

        Total variance is factor variance plus specific variance, so this caps the
        risk the portfolio takes through its factor exposures while leaving the
        stock-specific bets free (MOSEK Portfolio Cookbook, section 5.3.2).

        >>> from mofinopt import risk
        >>> model = risk.FactorRiskModel(
        ...     [[1.0], [0.5]], [[0.04]], {"a": 0.01, "b": 0.02}, assets=["a", "b"], factors=["market"]
        ... )
        >>> model.max_factor_volatility(0.10)
        FactorRiskModel.max_factor_volatility(0.1)
        >>> model.max_factor_volatility(-0.10)
        Traceback (most recent call last):
            ...
        ValueError: max_factor_volatility: limit must be positive
        """
        return _MaxFactorVolatility(self, limit)

    def max_specific_volatility(self, limit: float) -> Constraint:
        """Constraint: the specific part of the volatility, ``sqrt(sum(d * w^2))``, is at most ``limit``.

        Caps the stock-specific (idiosyncratic) risk, which factor exposures cannot
        hedge, while leaving the factor bets free (MOSEK Portfolio Cookbook, section 5.3.2).

        >>> from mofinopt import risk
        >>> model = risk.FactorRiskModel(
        ...     [[1.0], [0.5]], [[0.04]], {"a": 0.01, "b": 0.02}, assets=["a", "b"], factors=["market"]
        ... )
        >>> model.max_specific_volatility(0.05)
        FactorRiskModel.max_specific_volatility(0.05)
        >>> model.max_specific_volatility(-0.05)
        Traceback (most recent call last):
            ...
        ValueError: max_specific_volatility: limit must be positive
        """
        return _MaxSpecificVolatility(self, limit)

    def exposure_bounds(self, bounds: Mapping[object, Bound]) -> Constraint:
        """Constraint: limits on factor exposures, e.g. ``{"market": (0, 0), "value": (None, 0.1)}``.

        Each value is ``(lower, upper)``; either side may be ``None`` (open).

        >>> from mofinopt import risk
        >>> model = risk.FactorRiskModel(
        ...     [[1.0], [0.5]], [[0.04]], {"a": 0.01, "b": 0.02}, assets=["a", "b"], factors=["market"]
        ... )
        >>> model.exposure_bounds({"market": (0.0, 0.5)})
        FactorRiskModel.exposure_bounds({'market': (0.0, 0.5)})
        >>> model.exposure_bounds({"value": (0.0, 0.5)})
        Traceback (most recent call last):
            ...
        ValueError: exposure_bounds: unknown factors ['value']; the model has ['market']
        """
        return _ExposureBounds(self, dict(bounds))

    def _factor_exposure(self, problem: Problem) -> mf.Variable:
        """The shared ``y = B' w`` variables of ``problem``."""

        def build() -> mf.Variable:
            """Create ``y`` and the linear constraint ``y = B' w``."""
            y = problem.model.variable(problem.name("factor_exposure"), len(self._factors), mf.Domain.unbounded())
            problem.model.constraint(
                mf.Expr.sub(y, mf.Expr.mul(mf.Matrix.dense(self._b.T), problem.weights)),
                mf.Domain.equalsTo(0.0),
            )
            return y

        return problem.cached("factor_exposure", build)

    def _factor_risk_vector(self, problem: Problem) -> mf.Expression:
        """``L' y`` with ``y = B' w`` and ``F = L L'``: its norm is the factor volatility."""
        return mf.Expr.mul(mf.Matrix.dense(self._chol_t), self._factor_exposure(problem))

    def _specific_risk_vector(self, problem: Problem) -> mf.Expression:
        """``sqrt(d) * w``: its norm is the specific volatility."""
        return mf.Expr.mulElm(np.sqrt(self._d), problem.weights)

    def _risk_vector(self, problem: Problem) -> mf.Expression:
        """``(L' y, sqrt(d) * w)``: the factor and specific parts stacked."""
        return mf.Expr.vstack(self._factor_risk_vector(problem), self._specific_risk_vector(problem))

    def _active_risk_vector(self, problem: Problem, benchmark: NDArray[np.float64]) -> mf.Expression:
        """``(L' (y - B' w_bm), sqrt(d) * (w - w_bm))``: the active factor and specific parts (Cookbook, eq. 7.6)."""
        active_exposure = mf.Expr.sub(self._factor_exposure(problem), self._b.T @ benchmark)
        return mf.Expr.vstack(
            mf.Expr.mul(mf.Matrix.dense(self._chol_t), active_exposure),
            mf.Expr.mulElm(np.sqrt(self._d), mf.Expr.sub(problem.weights, benchmark)),
        )


class _MaxFactorVolatility(_MaxVolatility):
    """``factor volatility <= limit``, bound to the factor model that created it."""

    _name = "max_factor_volatility"

    _homogeneous: ClassVar[bool] = True

    def _apply(self, problem: Problem) -> None:
        """Cap ``||L' y||``; refuse a limit made by a different model."""
        self._check_model(problem)
        model = cast("FactorRiskModel", self.model)
        problem.cap_norm(model._factor_risk_vector(problem), self.limit)


class _MaxSpecificVolatility(_MaxVolatility):
    """``specific volatility <= limit``, bound to the factor model that created it."""

    _name = "max_specific_volatility"

    _homogeneous: ClassVar[bool] = True

    def _apply(self, problem: Problem) -> None:
        """Cap ``||sqrt(d) * w||``; refuse a limit made by a different model."""
        self._check_model(problem)
        model = cast("FactorRiskModel", self.model)
        problem.cap_norm(model._specific_risk_vector(problem), self.limit)


class _ExposureBounds(Constraint):
    """Factor exposure limits, bound to the factor model that created them."""

    def __init__(self, model: FactorRiskModel, bounds: dict[object, Bound]) -> None:
        """Validate factor names and bounds immediately."""
        if not bounds:
            msg = "exposure_bounds: name at least one factor"
            raise ValueError(msg)
        unknown = [factor for factor in bounds if factor not in model.factors]
        if unknown:
            msg = f"exposure_bounds: unknown factors {unknown}; the model has {list(model.factors)}"
            raise ValueError(msg)
        for factor, bound in bounds.items():
            check_bound(f"exposure_bounds[{factor!r}]", bound)
        self.model = model
        self.bounds = bounds

    def __repr__(self) -> str:
        """Read like the call that made it."""
        return f"FactorRiskModel.exposure_bounds({self.bounds!r})"

    _homogeneous: ClassVar[bool] = True

    def _apply(self, problem: Problem) -> None:
        """Bound each named factor's exposure; refuse bounds made by a different model."""
        if problem.risk_model is not self.model:
            msg = "exposure_bounds was created by a different risk model than the one being optimised"
            raise ValueError(msg)
        y = self.model._factor_exposure(problem)
        for factor, bound in self.bounds.items():
            j = self.model.factors.index(factor)
            # y_j = B[:, j]' w: linear in the weights.
            bounded(problem, y.index(j), bound, label=factor, gradient=self.model._b[:, j])
