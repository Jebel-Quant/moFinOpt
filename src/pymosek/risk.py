"""Risk models, used as ``risk.SampleCovariance(cov)`` or ``risk.FactorRiskModel(B, F, d)``.

A risk model knows how risky a portfolio is. It also owns the risk-related limits,
which it hands out as constraints for :func:`pymosek.optimize`:

- ``model.max_volatility(0.10)``: expected standard deviation at most 10%;
- ``factor_model.exposure_bounds({"market": (0, 0)})``: factor exposure limits.

Inputs may be pandas objects labelled by ticker (and by factor name) or plain arrays,
in which case assets (and factors) are labelled ``0 .. n-1``.

>>> import numpy as np
>>> from pymosek import risk
>>> model = risk.SampleCovariance(np.diag([0.04, 0.09]))
>>> round(model.volatility([0.5, 0.5]), 4)
0.1803
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import TYPE_CHECKING

import mosek.fusion as mf
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from pymosek._linalg import psd_factor
from pymosek._problem import align
from pymosek.constraint import Bound, Constraint, _bounded, _check_bound

if TYPE_CHECKING:
    from pymosek._problem import Problem


def _labels(values: object, size: int) -> pd.Index:
    """Index of ``values`` if it is a pandas object, else ``0 .. size-1``."""
    if isinstance(values, pd.Series | pd.DataFrame):
        return values.index
    return pd.RangeIndex(size)


class RiskModel(ABC):
    """Base class for risk models.

    A subclass provides :meth:`covariance` and the private ``_risk_vector`` hook: an
    affine expression in the weights whose Euclidean norm is the portfolio volatility.
    """

    def __init__(self, assets: pd.Index) -> None:
        """Remember the asset labels; they must be unique."""
        if not assets.is_unique:
            msg = "asset labels must be unique"
            raise ValueError(msg)
        self._assets = assets

    @property
    def assets(self) -> pd.Index:
        """The asset labels, in the model's order."""
        return self._assets

    @property
    def n_assets(self) -> int:
        """Number of assets."""
        return len(self._assets)

    def _weights(self, weights: ArrayLike | pd.Series) -> NDArray[np.float64]:
        """Align portfolio weights onto the model's assets."""
        return align(weights, self._assets, "weights")

    @abstractmethod
    def covariance(self) -> pd.DataFrame:
        """The full asset covariance matrix (dense; for reporting and checks)."""

    def variance(self, weights: ArrayLike | pd.Series) -> float:
        """Portfolio variance ``w' Sigma w``."""
        w = self._weights(weights)
        return float(w @ self.covariance().to_numpy() @ w)

    def volatility(self, weights: ArrayLike | pd.Series) -> float:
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

    def __init__(self, model: RiskModel, limit: float) -> None:
        """Require a positive limit."""
        if not limit > 0:
            msg = "max_volatility: limit must be positive"
            raise ValueError(msg)
        self.model = model
        self.limit = limit

    def __repr__(self) -> str:
        """Read like the call that made it."""
        return f"{type(self.model).__name__}.max_volatility({self.limit!r})"

    def _apply(self, problem: Problem) -> None:
        """Cap the volatility; refuse a limit made by a different model."""
        if problem.risk_model is not self.model:
            msg = "max_volatility was created by a different risk model than the one being optimised"
            raise ValueError(msg)
        problem.cap_volatility(self.limit)


class SampleCovariance(RiskModel):
    """Risk from a full covariance matrix (``pd.DataFrame`` indexed by ticker, or array)."""

    def __init__(self, covariance: pd.DataFrame | ArrayLike) -> None:
        """Validate the matrix (square, symmetric, PSD) and factor it."""
        if isinstance(covariance, pd.DataFrame):
            if not covariance.index.equals(covariance.columns):
                msg = "covariance must have the same labels on rows and columns"
                raise ValueError(msg)
            assets = covariance.index
        sigma = np.asarray(covariance, dtype=np.float64)
        if sigma.ndim != 2 or sigma.shape[0] != sigma.shape[1] or sigma.shape[0] == 0:
            msg = f"covariance must be a non-empty square matrix, got shape {sigma.shape}"
            raise ValueError(msg)
        if not isinstance(covariance, pd.DataFrame):
            assets = pd.RangeIndex(sigma.shape[0])
        super().__init__(assets)
        self._sigma = sigma
        self._g = psd_factor(sigma)

    def covariance(self) -> pd.DataFrame:
        """The covariance matrix, labelled by asset."""
        return pd.DataFrame(self._sigma, index=self.assets, columns=self.assets)

    def _risk_vector(self, problem: Problem) -> mf.Expression:
        """``G' w`` with ``Sigma = G G'``."""
        return mf.Expr.mul(mf.Matrix.dense(self._g.T), problem.weights)


class FactorRiskModel(RiskModel):
    """Risk from a factor model ``Sigma = B F B' + diag(d)``.

    Args:
        exposures: Factor exposures ``B``: a ``pd.DataFrame`` (tickers x factor names)
            or an ``n x k`` array.
        factor_covariance: Factor covariance ``F`` (``k x k``), symmetric PSD; a
            ``pd.DataFrame`` labelled by factor is matched to ``exposures``' columns.
        specific_variance: Idiosyncratic variances ``d`` (one per asset, >= 0); a
            ``pd.Series`` is matched by ticker.

    The covariance is never formed when optimising: factor exposures ``y = B' w`` get
    their own variables, so ``B`` stays sparse and only the small ``k x k`` factor
    block enters the risk term.

    """

    def __init__(
        self,
        exposures: pd.DataFrame | ArrayLike,
        factor_covariance: pd.DataFrame | ArrayLike,
        specific_variance: pd.Series | ArrayLike,
    ) -> None:
        """Validate and align the three inputs."""
        b = np.asarray(exposures, dtype=np.float64)
        if b.ndim != 2 or 0 in b.shape:
            msg = f"exposures must be a non-empty (assets x factors) matrix, got shape {b.shape}"
            raise ValueError(msg)
        n, k = b.shape
        super().__init__(_labels(exposures, n))
        self._factors = exposures.columns if isinstance(exposures, pd.DataFrame) else pd.RangeIndex(k)
        if not self._factors.is_unique:
            msg = "factor labels must be unique"
            raise ValueError(msg)

        if isinstance(factor_covariance, pd.DataFrame):
            try:
                factor_covariance = factor_covariance.loc[self._factors, self._factors]
            except KeyError as error:
                msg = f"factor_covariance labels do not match the exposures' factors: {error}"
                raise ValueError(msg) from None
        f = np.asarray(factor_covariance, dtype=np.float64)
        if f.shape != (k, k):
            msg = f"factor_covariance must have shape ({k}, {k}), got {f.shape}"
            raise ValueError(msg)

        d = align(specific_variance, self.assets, "specific_variance")
        if not np.all(d >= 0):
            msg = "specific_variance must be non-negative"
            raise ValueError(msg)

        self._b, self._f, self._d = b, f, d
        self._chol_t = psd_factor(f, "factor_covariance").T  # L', with F = L L'

    @property
    def factors(self) -> pd.Index:
        """The factor labels."""
        return self._factors

    def covariance(self) -> pd.DataFrame:
        """The implied dense covariance ``B F B' + diag(d)``."""
        sigma = self._b @ self._f @ self._b.T + np.diag(self._d)
        return pd.DataFrame(sigma, index=self.assets, columns=self.assets)

    def variance(self, weights: ArrayLike | pd.Series) -> float:
        """Portfolio variance ``y' F y + w' diag(d) w`` with ``y = B' w``."""
        w = self._weights(weights)
        y = self._b.T @ w
        return float(y @ self._f @ y + self._d @ w**2)

    def factor_exposures(self, weights: ArrayLike | pd.Series) -> pd.Series:
        """Net factor exposures ``B' w`` of a portfolio, labelled by factor."""
        return pd.Series(self._b.T @ self._weights(weights), index=self._factors, name="exposure")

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

    def _risk_vector(self, problem: Problem) -> mf.Expression:
        """``(L' y, sqrt(d) * w)`` with ``y = B' w`` and ``F = L L'``."""
        return mf.Expr.vstack(
            mf.Expr.mul(mf.Matrix.dense(self._chol_t), self._factor_exposure(problem)),
            mf.Expr.mulElm(np.sqrt(self._d), problem.weights),
        )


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
            _check_bound(f"exposure_bounds[{factor!r}]", bound)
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
            _bounded(problem, y.index(self.model.factors.get_loc(factor)), bound)
