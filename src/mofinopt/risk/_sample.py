# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""``SampleCovariance``: a risk model given by its covariance matrix."""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from typing import TYPE_CHECKING

import mosek.fusion as mf
import numpy as np
from numpy.typing import ArrayLike, NDArray

from mofinopt._linalg import psd_factor
from mofinopt._problem import labels
from mofinopt.risk._base import RiskModel

if TYPE_CHECKING:
    from mofinopt._problem import Problem


class SampleCovariance(RiskModel):
    """Risk from a full covariance matrix.

    >>> from mofinopt import risk
    >>> model = risk.SampleCovariance([[0.04, 0.01], [0.01, 0.09]], assets=["a", "b"])
    >>> model.assets
    ('a', 'b')
    >>> model.covariance().tolist()
    [[0.04, 0.01], [0.01, 0.09]]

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
        """The covariance matrix (a copy), rows and columns in :attr:`assets` order.

        >>> from mofinopt import risk
        >>> model = risk.SampleCovariance([[0.04, 0.01], [0.01, 0.09]], assets=["a", "b"])
        >>> model.covariance().tolist()
        [[0.04, 0.01], [0.01, 0.09]]
        """
        return self._sigma.copy()

    def _risk_vector(self, problem: Problem) -> mf.Expression:
        """``G' w`` with ``Sigma = G G'``."""
        return mf.Expr.mul(mf.Matrix.dense(self._g.T), problem.weights)

    def _active_risk_vector(self, problem: Problem, benchmark: NDArray[np.float64]) -> mf.Expression:
        """``G' (w - w_bm)``."""
        return mf.Expr.mul(mf.Matrix.dense(self._g.T), mf.Expr.sub(problem.weights, benchmark))
