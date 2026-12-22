# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Risk models estimated from returns, used as ``estimate.ledoit_wolf(returns)`` etc.

Every estimator takes a ``T x n`` array of returns (one row per period, one column
per asset) and returns a risk model that goes straight into ``optimize`` or
``frontier``. ``assets`` labels the columns; without it, a returns table with a
``columns`` attribute (a ``pd.DataFrame``) lends its column names, and anything
else gets ``0 .. n-1``. The estimates are per period: scale them yourself (for
example by 52 for weekly returns) to annualise.

>>> import numpy as np
>>> from mofinopt import estimate
>>> returns = np.random.default_rng(0).normal(0.0, 0.02, size=(60, 4))
>>> model = estimate.ledoit_wolf(returns, assets=["A", "B", "C", "D"])
>>> model.assets
('A', 'B', 'C', 'D')
>>> 0.0 <= model.shrinkage <= 1.0
True

MOSEK Portfolio Cookbook, sections 4.2.1 (covariance shrinkage) and 5.2.2 (implicit
factor models).

``ewma(returns, halflife)`` and ``iewma(returns, volatility_halflife, correlation_halflife)``
weight recent periods more, so the estimate follows changing volatility;
``cm_iewma(returns, halflife_pairs)`` mixes several IEWMAs with weights fitted by
maximum likelihood.

``nearest_psd(matrix)`` repairs a covariance or correlation matrix that is not positive
semi-definite, for example one assembled from pairwise estimates; ``min_eigenvalue=``
also keeps it well conditioned. ``condition_regularized(returns, max_condition)`` is the
maximum-likelihood covariance with a bounded condition number.
``nonlinear_shrinkage`` and ``denoise`` clean each eigenvalue rather than shrinking towards
one target (section 4.2.2).

Expected returns (section 4.1): ``james_stein(returns)`` and ``jorion(returns)`` shrink the
sample mean, and ``black_litterman`` updates a prior, usually ``implied_returns``, by
uncertain views. Each returns a :class:`MeanEstimate`, an ``{asset: mu}`` mapping that goes
straight into an objective as ``expected_returns``.

``entropy_pooling(scenarios, views=...)`` (Meucci 2008) moves scenario probabilities instead,
as little as the views allow in relative entropy, and returns a ``ScenarioRiskModel``; views
are ``mean_view``, ``variance_view``, ``probability_view`` or ``(coefficients, relation, value)``
rows. It is the one estimator that calls the solver.
"""

from __future__ import annotations

from mofinopt.estimate._covariance import TARGETS, ShrunkCovariance, ledoit_wolf, oas, pca_factor_model, sample
from mofinopt.estimate._ewma import CombinedCovariance, cm_iewma, ewma, ewma_mean, iewma
from mofinopt.estimate._mean import MeanEstimate, black_litterman, implied_returns, james_stein, jorion
from mofinopt.estimate._spectral import (
    ConditionedCovariance,
    condition_regularized,
    denoise,
    detone,
    gerber,
    nearest_psd,
    nonlinear_shrinkage,
)
from mofinopt.estimate._views import (
    PosteriorScenarios,
    View,
    entropy_pooling,
    mean_view,
    probability_view,
    variance_view,
)

__all__ = [
    "TARGETS",
    "CombinedCovariance",
    "ConditionedCovariance",
    "MeanEstimate",
    "PosteriorScenarios",
    "ShrunkCovariance",
    "View",
    "black_litterman",
    "cm_iewma",
    "condition_regularized",
    "denoise",
    "detone",
    "entropy_pooling",
    "ewma",
    "ewma_mean",
    "gerber",
    "iewma",
    "implied_returns",
    "james_stein",
    "jorion",
    "ledoit_wolf",
    "mean_view",
    "nearest_psd",
    "nonlinear_shrinkage",
    "oas",
    "pca_factor_model",
    "probability_view",
    "sample",
    "variance_view",
]
