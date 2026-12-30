# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""The ``RiskModel`` base class and the volatility limits every model hands out."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Hashable
from typing import TYPE_CHECKING, ClassVar

import mosek.fusion as mf
import numpy as np
from numpy.typing import NDArray

from mofinopt._constraint import Constraint
from mofinopt._linalg import psd_factor
from mofinopt._problem import Labels, Vector, align, labelled

if TYPE_CHECKING:
    from mofinopt._problem import Problem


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
        """The full asset covariance matrix, rows and columns in :attr:`assets` order.

        >>> from mofinopt import risk
        >>> model = risk.SampleCovariance([[0.04, 0.01], [0.01, 0.09]], assets=["a", "b"])
        >>> model.covariance().tolist()
        [[0.04, 0.01], [0.01, 0.09]]
        """

    def variance(self, weights: Vector) -> float:
        """Portfolio variance ``w' Sigma w``.

        >>> from mofinopt import risk
        >>> model = risk.SampleCovariance([[0.04, 0.01], [0.01, 0.09]], assets=["a", "b"])
        >>> round(model.variance({"a": 0.5, "b": 0.5}), 4)
        0.0375
        """
        w = self._weights(weights)
        return float(w @ self.covariance() @ w)

    def volatility(self, weights: Vector) -> float:
        """Portfolio volatility (expected standard deviation) ``sqrt(w' Sigma w)``.

        >>> from mofinopt import risk
        >>> model = risk.SampleCovariance([[0.04, 0.01], [0.01, 0.09]], assets=["a", "b"])
        >>> round(model.volatility({"a": 0.5, "b": 0.5}), 3)
        0.194
        """
        return float(np.sqrt(max(self.variance(weights), 0.0)))

    def risk_contributions(self, weights: Vector) -> dict[Hashable, float]:
        """Each asset's share of the volatility, ``w_i (Sigma w)_i / volatility``.

        The contributions add up to the volatility (Euler's decomposition). A zero
        portfolio contributes nothing.

        >>> import numpy as np
        >>> from mofinopt import risk
        >>> model = risk.SampleCovariance(np.diag([0.04, 0.09]), assets=["a", "b"])
        >>> {k: round(v, 3) for k, v in model.risk_contributions([0.6, 0.4]).items()}
        {'a': 0.085, 'b': 0.085}
        """
        w = self._weights(weights)
        marginal = self.covariance() @ w
        volatility = self.volatility(w)
        if volatility == 0.0:
            return labelled(np.zeros_like(w), self._assets)
        return labelled(w * marginal / volatility, self._assets)

    def max_volatility(self, limit: float) -> Constraint:
        """Constraint: the portfolio's volatility under this model is at most ``limit``.

        >>> from mofinopt import risk
        >>> model = risk.SampleCovariance([[0.04, 0.01], [0.01, 0.09]], assets=["a", "b"])
        >>> model.max_volatility(0.15)
        SampleCovariance.max_volatility(0.15)
        >>> model.max_volatility(-0.15)
        Traceback (most recent call last):
            ...
        ValueError: max_volatility: limit must be positive
        """
        return MaxVolatility(self, limit)

    def _benchmark(self, benchmark_weights: Vector) -> NDArray[np.float64]:
        """Align benchmark weights onto the model's assets; they must be finite."""
        benchmark = align(benchmark_weights, self._assets, "benchmark_weights")
        if not np.all(np.isfinite(benchmark)):
            msg = "benchmark_weights must be finite"
            raise ValueError(msg)
        return benchmark

    def tracking_error(self, weights: Vector, benchmark_weights: Vector) -> float:
        """Ex-ante tracking error ``sqrt((w - w_bm)' Sigma (w - w_bm))`` (Cookbook, section 7.2).

        The volatility of the active weights ``w - w_bm``: how far the portfolio's
        return is expected to stray from the benchmark's.

        >>> import numpy as np
        >>> from mofinopt import risk
        >>> model = risk.SampleCovariance(np.diag([0.04, 0.09]))
        >>> round(model.tracking_error([0.6, 0.4], [0.5, 0.5]), 4)
        0.0361
        """
        return self.volatility(self._weights(weights) - self._benchmark(benchmark_weights))

    def max_tracking_error(self, benchmark_weights: Vector, limit: float) -> Constraint:
        """Constraint: the tracking error (see :meth:`tracking_error`) is at most ``limit`` (Cookbook, eq. 7.5).

        >>> from mofinopt import risk
        >>> model = risk.SampleCovariance([[0.04, 0.01], [0.01, 0.09]], assets=["a", "b"])
        >>> limit = model.max_tracking_error({"a": 0.5, "b": 0.5}, 0.05)
        >>> model.max_tracking_error({"a": 0.5, "b": 0.5}, -0.05)
        Traceback (most recent call last):
            ...
        ValueError: max_tracking_error: limit must be positive
        """
        return MaxTrackingError(self, benchmark_weights, limit)

    @abstractmethod
    def _risk_vector(self, problem: Problem) -> mf.Expression:
        """Expression in ``problem.weights`` whose norm is the volatility.

        Usually affine. It may also contain variables that bound part of the risk from
        above (as :class:`RobustFactorRiskModel`'s worst case does): the volatility is
        only ever minimised or capped, so they settle at the bound.
        """

    def _active_risk_vector(self, problem: Problem, benchmark: NDArray[np.float64]) -> mf.Expression:
        """Affine expression whose norm is the volatility of ``w - benchmark``.

        This default factors :meth:`covariance` (a dense ``n x n`` factor), so a new
        risk model needs nothing more than ``covariance`` and ``_risk_vector``; the
        built-in models override it to reuse their own structure.
        """
        g = psd_factor(self.covariance())
        return mf.Expr.mul(mf.Matrix.dense(g.T), mf.Expr.sub(problem.weights, benchmark))


class MaxVolatility(Constraint):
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

    _homogeneous: ClassVar[bool] = True

    def _apply(self, problem: Problem) -> None:
        """Cap the volatility; refuse a limit made by a different model."""
        self._check_model(problem)
        problem.cap_volatility(self.limit)


class MaxTrackingError(MaxVolatility):
    """``tracking error <= limit``, bound to the risk model that created it."""

    _name = "max_tracking_error"

    def __init__(self, model: RiskModel, benchmark_weights: Vector, limit: float) -> None:
        """Require a positive limit and benchmark weights that match the model's assets."""
        super().__init__(model, limit)
        self.benchmark = model._benchmark(benchmark_weights)

    def __repr__(self) -> str:
        """Read like the call that made it, the benchmark shortened to ``...``."""
        return f"{type(self.model).__name__}.{self._name}(..., {self.limit!r})"

    def _apply(self, problem: Problem) -> None:
        """Cap the tracking error; refuse a limit made by a different model."""
        self._check_model(problem)
        problem.cap_tracking_error(self.benchmark, self.limit)


def check_risk_aversion(name: str, risk_aversion: float) -> float:
    """Require a positive, finite risk aversion."""
    if not (0 < risk_aversion < float("inf")):
        msg = f"{name}: risk_aversion must be positive and finite, got {risk_aversion!r}"
        raise ValueError(msg)
    return float(risk_aversion)
