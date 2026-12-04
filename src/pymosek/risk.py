"""Risk models, used as ``risk.SampleCovariance(cov)`` or ``risk.FactorRiskModel(B, F, d)``.

A risk model knows how risky a portfolio is. It also owns the risk-related limits,
which it hands out as constraints for :func:`pymosek.optimize`:

- ``model.max_volatility(0.10)``: expected standard deviation at most 10%;
- ``factor_model.exposure_bounds({"market": (0, 0)})``: factor exposure limits.

Matrices are plain arrays; name their rows with ``assets=`` (and ``factors=``), or
leave them out to get ``0 .. n-1``. Per-asset vectors are a mapping from asset to
value, or an array in asset order.

>>> import numpy as np
>>> from pymosek import risk
>>> model = risk.SampleCovariance(np.diag([0.04, 0.09]))
>>> round(model.volatility([0.5, 0.5]), 4)
0.1803
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Hashable, Iterable, Mapping
from typing import TYPE_CHECKING, cast

import mosek.fusion as mf
import numpy as np
from numpy.typing import ArrayLike, NDArray

from pymosek._bounds import (
    Bound,
    bounded,
    check_bound,
    check_exposures,
    check_factor_covariance,
    check_specific_variance,
)
from pymosek._linalg import psd_factor
from pymosek._problem import Labels, Vector, align, labelled, labels
from pymosek.constraint import Constraint

if TYPE_CHECKING:
    from pymosek._problem import Problem


class RiskModel(ABC):
    """Base class for risk models.

    A subclass provides :meth:`covariance` and the private ``_risk_vector`` hook: an
    affine expression in the weights whose Euclidean norm is the portfolio volatility.
    """

    def __init__(self, assets: Labels) -> None:
        """Remember the asset labels (already validated by :func:`labels`)."""
        self._assets = assets

    @property
    def assets(self) -> Labels:
        """The asset labels, in the model's order."""
        return self._assets

    @property
    def n_assets(self) -> int:
        """Number of assets."""
        return len(self._assets)

    def _weights(self, weights: Vector) -> NDArray[np.float64]:
        """Align portfolio weights onto the model's assets."""
        return align(weights, self._assets, "weights")

    @abstractmethod
    def covariance(self) -> NDArray[np.float64]:
        """The full asset covariance matrix, rows and columns in :attr:`assets` order."""

    def variance(self, weights: Vector) -> float:
        """Portfolio variance ``w' Sigma w``."""
        w = self._weights(weights)
        return float(w @ self.covariance() @ w)

    def volatility(self, weights: Vector) -> float:
        """Portfolio volatility (expected standard deviation) ``sqrt(w' Sigma w)``."""
        return float(np.sqrt(max(self.variance(weights), 0.0)))

    def max_volatility(self, limit: float) -> Constraint:
        """Constraint: the portfolio's volatility under this model is at most ``limit``."""
        return _MaxVolatility(self, limit)

    @abstractmethod
    def _risk_vector(self, problem: Problem) -> mf.Expression:
        """Affine expression in ``problem.weights`` whose norm is the volatility."""


class _MaxVolatility(Constraint):
    """``volatility <= limit``, bound to the risk model that created it."""

    #: The method name that made it, for messages and the repr.
    _name = "max_volatility"

    def __init__(self, model: RiskModel, limit: float) -> None:
        """Require a positive limit."""
        if not limit > 0:
            msg = f"{self._name}: limit must be positive"
            raise ValueError(msg)
        self.model = model
        self.limit = limit

    def __repr__(self) -> str:
        """Read like the call that made it."""
        return f"{type(self.model).__name__}.{self._name}({self.limit!r})"

    def _check_model(self, problem: Problem) -> None:
        """Refuse a limit made by a different model."""
        if problem.risk_model is not self.model:
            msg = f"{self._name} was created by a different risk model than the one being optimised"
            raise ValueError(msg)

    def _apply(self, problem: Problem) -> None:
        """Cap the volatility; refuse a limit made by a different model."""
        self._check_model(problem)
        problem.cap_volatility(self.limit)


class SampleCovariance(RiskModel):
    """Risk from a full covariance matrix.

    Args:
        covariance: The ``n x n`` covariance matrix, symmetric PSD.
        assets: Labels for its rows (and columns), e.g. tickers; ``0 .. n-1`` if omitted.

    """

    def __init__(self, covariance: ArrayLike, assets: Iterable[Hashable] | None = None) -> None:
        """Validate the matrix (square, symmetric, PSD) and factor it."""
        sigma = np.asarray(covariance, dtype=np.float64)
        if sigma.ndim != 2 or sigma.shape[0] != sigma.shape[1] or sigma.shape[0] == 0:
            msg = f"covariance must be a non-empty square matrix, got shape {sigma.shape}"
            raise ValueError(msg)
        super().__init__(labels(assets, sigma.shape[0], "asset"))
        self._sigma = sigma
        self._g = psd_factor(sigma)

    def covariance(self) -> NDArray[np.float64]:
        """The covariance matrix (a copy), rows and columns in :attr:`assets` order."""
        return self._sigma.copy()

    def _risk_vector(self, problem: Problem) -> mf.Expression:
        """``G' w`` with ``Sigma = G G'``."""
        return mf.Expr.mul(mf.Matrix.dense(self._g.T), problem.weights)


class FactorRiskModel(RiskModel):
    """Risk from a factor model ``Sigma = B F B' + diag(d)``.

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
        """The implied dense covariance ``B F B' + diag(d)``, in :attr:`assets` order."""
        return self._b @ self._f @ self._b.T + np.diag(self._d)

    def variance(self, weights: Vector) -> float:
        """Portfolio variance ``y' F y + w' diag(d) w`` with ``y = B' w``."""
        w = self._weights(weights)
        y = self._b.T @ w
        return float(y @ self._f @ y + self._d @ w**2)

    def factor_exposures(self, weights: Vector) -> dict[Hashable, float]:
        """Net factor exposures ``B' w`` of a portfolio, as ``{factor: exposure}``."""
        return labelled(self._b.T @ self._weights(weights), self._factors)

    def factor_volatility(self, weights: Vector) -> float:
        """The volatility from factor risk alone, ``sqrt(y' F y)`` with ``y = B' w``."""
        y = self._b.T @ self._weights(weights)
        return float(np.sqrt(max(float(y @ self._f @ y), 0.0)))

    def specific_volatility(self, weights: Vector) -> float:
        """The volatility from specific (idiosyncratic) risk alone, ``sqrt(sum(d * w^2))``."""
        w = self._weights(weights)
        return float(np.sqrt(self._d @ w**2))

    def max_factor_volatility(self, limit: float) -> Constraint:
        """Constraint: the factor part of the volatility, ``sqrt(y' F y)``, is at most ``limit``.

        Total variance is factor variance plus specific variance, so this caps the
        risk the portfolio takes through its factor exposures while leaving the
        stock-specific bets free (MOSEK Portfolio Cookbook, section 5.3.2).
        """
        return _MaxFactorVolatility(self, limit)

    def max_specific_volatility(self, limit: float) -> Constraint:
        """Constraint: the specific part of the volatility, ``sqrt(sum(d * w^2))``, is at most ``limit``.

        Caps the stock-specific (idiosyncratic) risk, which factor exposures cannot
        hedge, while leaving the factor bets free (MOSEK Portfolio Cookbook, section 5.3.2).
        """
        return _MaxSpecificVolatility(self, limit)

    def exposure_bounds(self, bounds: Mapping[object, Bound]) -> Constraint:
        """Constraint: limits on factor exposures, e.g. ``{"market": (0, 0), "value": (None, 0.1)}``.

        Each value is ``(lower, upper)``; either side may be ``None`` (open).
        """
        return _ExposureBounds(self, dict(bounds))

    def _factor_exposure(self, problem: Problem) -> mf.Variable:
        """The shared ``y = B' w`` variables of ``problem``."""

        def build() -> mf.Variable:
            """Create ``y`` and the linear constraint ``y = B' w``."""
            y = problem.model.variable("factor_exposure", len(self._factors), mf.Domain.unbounded())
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


class _MaxFactorVolatility(_MaxVolatility):
    """``factor volatility <= limit``, bound to the factor model that created it."""

    _name = "max_factor_volatility"

    def _apply(self, problem: Problem) -> None:
        """Cap ``||L' y||``; refuse a limit made by a different model."""
        self._check_model(problem)
        model = cast("FactorRiskModel", self.model)
        problem.cap_norm(model._factor_risk_vector(problem), self.limit)


class _MaxSpecificVolatility(_MaxVolatility):
    """``specific volatility <= limit``, bound to the factor model that created it."""

    _name = "max_specific_volatility"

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

    def _apply(self, problem: Problem) -> None:
        """Bound each named factor's exposure; refuse bounds made by a different model."""
        if problem.risk_model is not self.model:
            msg = "exposure_bounds was created by a different risk model than the one being optimised"
            raise ValueError(msg)
        y = self.model._factor_exposure(problem)
        for factor, bound in self.bounds.items():
            bounded(problem, y.index(self.model.factors.index(factor)), bound)
