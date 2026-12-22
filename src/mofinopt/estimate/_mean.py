# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Expected-return estimates (ch. 4.1): James-Stein, Jorion, implied returns and Black-Litterman."""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, cast

import numpy as np

from mofinopt._problem import align, as_dict, is_mapping, labels
from mofinopt.risk import RiskModel

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

    from mofinopt._problem import Vector

#: The shrinkage targets ``ledoit_wolf`` accepts.
from mofinopt.estimate._covariance import _returns, _sample


class MeanEstimate(Mapping[Hashable, float]):
    """An expected-return vector, ``{asset: mu}`` in asset order, and how it was made.

    Made by :func:`james_stein`, :func:`jorion`, :func:`black_litterman` and
    :func:`implied_returns`. It is a read-only mapping, so it goes straight into any
    objective as ``expected_returns`` (matched by label), and ``dict(estimate)`` or
    :attr:`vector` gives a plain copy.
    """

    def __init__(
        self,
        mu: NDArray[np.float64],
        assets: tuple[Hashable, ...],
        *,
        target: NDArray[np.float64] | None = None,
        shrinkage: float | None = None,
        effective_dimension: float | None = None,
    ) -> None:
        """Store the estimate and its diagnostics."""
        self._mu = np.array(mu, dtype=np.float64)
        self._mu.setflags(write=False)
        self._assets = assets
        self._index = {asset: i for i, asset in enumerate(assets)}
        self._target = None if target is None else dict(zip(assets, map(float, target), strict=True))
        self._shrinkage = shrinkage
        self._effective_dimension = effective_dimension

    def __getitem__(self, asset: Hashable) -> float:
        """The expected return of ``asset``."""
        return float(self._mu[self._index[asset]])

    def __iter__(self) -> Iterator[Hashable]:
        """Iterate over the asset labels, in order."""
        return iter(self._assets)

    def __len__(self) -> int:
        """The number of assets."""
        return len(self._assets)

    def __repr__(self) -> str:
        """Show the estimate and its shrinkage, if any."""
        extra = "" if self._shrinkage is None else f", shrinkage={self._shrinkage:.4g}"
        return f"MeanEstimate({dict(self)!r}{extra})"

    @property
    def assets(self) -> tuple[Hashable, ...]:
        """The asset labels, in order."""
        return self._assets

    @property
    def vector(self) -> NDArray[np.float64]:
        """The expected returns as an array in asset order (a copy)."""
        return self._mu.copy()

    @property
    def target(self) -> dict[Hashable, float] | None:
        """The vector shrunk towards (James-Stein, Jorion) or the prior ``pi`` (Black-Litterman).

        ``None`` for :func:`implied_returns`.
        """
        return None if self._target is None else dict(self._target)

    @property
    def shrinkage(self) -> float | None:
        """The weight ``alpha`` in ``[0, 1]`` on the target: 0 is the sample mean, 1 the target.

        ``None`` for :func:`black_litterman` and :func:`implied_returns`.
        """
        return self._shrinkage

    @property
    def effective_dimension(self) -> float | None:
        """``tr(Sigma) / lambda_max(Sigma)`` of the covariance used (:func:`james_stein` only)."""
        return self._effective_dimension


def _covariance_for(
    covariance: ArrayLike | RiskModel | None,
    names: tuple[Hashable, ...],
    who: str,
) -> NDArray[np.float64] | None:
    """Return a given covariance as an ``n x n`` array matching ``names``, or ``None`` if none was given.

    Raises:
        ValueError: If a risk model's assets differ from ``names``, or an array has the wrong shape.

    """
    if covariance is None:
        return None
    if isinstance(covariance, RiskModel):
        if tuple(covariance.assets) != names:
            msg = f"{who}: the covariance's assets {list(covariance.assets)} must be {list(names)}, in that order"
            raise ValueError(msg)
        return np.asarray(covariance.covariance(), dtype=np.float64)
    matrix = np.asarray(covariance, dtype=np.float64)
    n = len(names)
    if matrix.shape != (n, n) or not np.isfinite(matrix).all():
        msg = f"{who}: covariance must be a finite {n} x {n} matrix, got shape {matrix.shape}"
        raise ValueError(msg)
    return matrix


def _inverse_times(covariance: NDArray[np.float64], vectors: NDArray[np.float64], who: str) -> NDArray[np.float64]:
    """``Sigma^-1 vectors``, through a Cholesky factor.

    Raises:
        ValueError: If ``Sigma`` is not symmetric positive definite.

    """
    if not np.allclose(covariance, covariance.T, rtol=0.0, atol=1e-12 * max(1.0, float(np.abs(covariance).max()))):
        msg = f"{who}: the covariance must be symmetric"
        raise ValueError(msg)
    try:
        factor = np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError:
        msg = (
            f"{who}: the covariance must be positive definite; with n >= T periods, "
            "pass a shrunk one, e.g. covariance=estimate.ledoit_wolf(returns)"
        )
        raise ValueError(msg) from None
    inner = np.linalg.solve(factor, vectors)
    return np.asarray(np.linalg.solve(factor.T, inner), dtype=np.float64)


def _shrunk_mean(
    mean: NDArray[np.float64],
    target: NDArray[np.float64],
    alpha: float,
    names: tuple[Hashable, ...],
    effective_dimension: float | None = None,
) -> MeanEstimate:
    """``target + (1 - alpha) (mean - target)`` as a :class:`MeanEstimate`."""
    return MeanEstimate(
        target + (1.0 - alpha) * (mean - target),
        names,
        target=target,
        shrinkage=alpha,
        effective_dimension=effective_dimension,
    )


def james_stein(
    returns: ArrayLike,
    target: float | Vector | None = None,
    *,
    covariance: ArrayLike | RiskModel | None = None,
    assets: Iterable[Hashable] | None = None,
) -> MeanEstimate:
    """The James-Stein estimate of the mean: the sample mean shrunk towards ``target``.

    ``mu_JS = b + (1 - alpha) (mu_sam - b)`` with
    ``alpha = (N_eff - 2) / (T (mu_sam - b)' Sigma^-1 (mu_sam - b))`` and the effective
    dimension ``N_eff = tr(Sigma) / lambda_max(Sigma)`` (MOSEK Portfolio Cookbook,
    section 4.1.2).

    - ``target=None`` (the default) shrinks towards the mean of the sample means. That
      target is estimated from the same data, so ``N_eff`` is reduced by one, as the
      cookbook's section 4.5 does.
    - A number shrinks towards that constant; a mapping or array towards that vector.

    ``Sigma`` is the sample covariance unless ``covariance`` gives one: an ``n x n`` array
    or a risk model with the same assets (e.g. ``estimate.ledoit_wolf(returns)``, which
    the cookbook uses and which ``n >= T`` requires).

    ``alpha`` is clipped to ``[0, 1]``. Above 1 is the cookbook's positive-part rule (the
    estimate is the target). Below 0, which happens when ``N_eff <= 2`` after the
    adjustment, there is nothing to gain over the sample mean (the covariance's
    eigenvalues are too spread out), so the estimate is the sample mean and
    ``shrinkage`` is 0. ``effective_dimension`` reports the unadjusted ``N_eff``.

    Five assets with the same true mean of 1%: the estimates move towards each other.

    >>> import numpy as np
    >>> from mofinopt import estimate
    >>> returns = np.random.default_rng(0).normal(0.01, 0.05, size=(60, 5))
    >>> returns.mean(axis=0).round(3).tolist()
    [0.009, 0.005, 0.016, -0.006, 0.017]
    >>> mu = estimate.james_stein(returns, assets=["a", "b", "c", "d", "e"])
    >>> {asset: round(value, 3) for asset, value in mu.items()}
    {'a': 0.009, 'b': 0.005, 'c': 0.016, 'd': -0.006, 'e': 0.017}
    >>> round(mu.shrinkage, 2)
    0.04

    Raises:
        ValueError: As :func:`sample`, if ``target`` does not match the assets, or if
            ``Sigma`` is not positive definite.

    """
    x, names = _returns(returns, assets)
    t, n = x.shape
    mean = x.mean(axis=0)
    sigma = _covariance_for(covariance, names, "james_stein")
    if sigma is None:
        sigma = _sample(x, ddof=1)
    if target is None:
        b = np.full(n, mean.mean())
        estimated = 1
    elif isinstance(target, (int, float, np.integer, np.floating)):
        b = np.full(n, float(target))
        estimated = 0
    else:
        b = align(target, names, "james_stein: target")
        estimated = 0
    gap = mean - b
    quadratic = float(gap @ _inverse_times(sigma, gap, "james_stein"))
    n_eff = float(np.trace(sigma) / np.linalg.eigvalsh(sigma)[-1])
    numerator = n_eff - estimated - 2.0
    if numerator <= 0.0:
        alpha = 0.0
    elif quadratic <= 0.0:
        alpha = 1.0
    else:
        alpha = min(numerator / (t * quadratic), 1.0)
    return _shrunk_mean(mean, b, alpha, names, n_eff)


def jorion(
    returns: ArrayLike,
    *,
    covariance: ArrayLike | RiskModel | None = None,
    assets: Iterable[Hashable] | None = None,
) -> MeanEstimate:
    """Jorion's Bayes-Stein estimate of the mean (MOSEK Portfolio Cookbook, section 4.1.2).

    Shrinks the sample mean towards ``b 1``, where ``b = 1' Sigma^-1 mu_sam / 1' Sigma^-1 1``
    is the minimum-variance-weighted mean of the means, with weight
    ``alpha = (n + 2) / (n + 2 + T (mu_sam - b 1)' Sigma^-1 (mu_sam - b 1))``
    (Jorion, 1986).

    ``Sigma`` is ``(T - 1) / (T - n - 2)`` times the sample covariance, which needs
    ``T > n + 2``, unless ``covariance`` gives one (an ``n x n`` array or a risk model
    with the same assets), which is then used as it is.

    >>> import numpy as np
    >>> from mofinopt import estimate
    >>> rng = np.random.default_rng(0)
    >>> returns = rng.normal([0.01, 0.02, 0.03, 0.04, 0.05], 0.05, size=(60, 5))
    >>> returns.mean(axis=0).round(3).tolist()
    [0.009, 0.015, 0.036, 0.024, 0.057]
    >>> mu = estimate.jorion(returns, assets=["a", "b", "c", "d", "e"])
    >>> {asset: round(value, 3) for asset, value in mu.items()}
    {'a': 0.012, 'b': 0.017, 'c': 0.034, 'd': 0.024, 'e': 0.051}
    >>> round(mu.shrinkage, 2)
    0.19

    Raises:
        ValueError: As :func:`sample`, if ``T <= n + 2`` without a ``covariance``, or if
            ``Sigma`` is not positive definite.

    """
    x, names = _returns(returns, assets)
    t, n = x.shape
    mean = x.mean(axis=0)
    sigma = _covariance_for(covariance, names, "jorion")
    if sigma is None:
        if t <= n + 2:
            msg = f"jorion: needs T > n + 2 periods to estimate the covariance, got T = {t} for n = {n}"
            raise ValueError(msg)
        sigma = (t - 1) / (t - n - 2) * _sample(x, ddof=1)
    ones = np.ones(n)
    solved = _inverse_times(sigma, np.column_stack([ones, mean]), "jorion")
    b = float(ones @ solved[:, 1] / (ones @ solved[:, 0]))
    gap = mean - b
    quadratic = float(gap @ _inverse_times(sigma, gap, "jorion"))
    alpha = (n + 2) / (n + 2 + t * quadratic)
    return _shrunk_mean(mean, np.full(n, b), alpha, names)


def _vector_and_names(
    values: Vector, assets: Iterable[Hashable] | None, who: str, name: str
) -> tuple[NDArray[np.float64], tuple[Hashable, ...]]:
    """A labelled vector: a mapping lends its keys as the labels unless ``assets`` is given.

    Raises:
        ValueError: If the vector is not finite and one-dimensional, or does not match ``assets``.

    """
    if is_mapping(values) and assets is None:
        mapping = as_dict(values)
        names = labels(list(mapping), len(mapping), "assets")
        vector = np.asarray(list(mapping.values()), dtype=np.float64)
    else:
        size = len(as_dict(values)) if is_mapping(values) else int(np.size(np.asarray(values)))
        names = labels(assets, size, "assets")
        vector = align(values, names, f"{who}: {name}")
    if vector.ndim != 1 or not np.isfinite(vector).all():
        msg = f"{who}: {name} must be a finite vector"
        raise ValueError(msg)
    return vector, names


def implied_returns(
    covariance: ArrayLike | RiskModel,
    market_weights: Vector,
    risk_aversion: float,
    assets: Iterable[Hashable] | None = None,
) -> MeanEstimate:
    """The equilibrium returns ``pi = delta Sigma x_mkt`` implied by the market portfolio.

    Reverse optimisation: ``x_mkt`` (market-capitalisation weights) is the mean-variance
    optimum ``x = Sigma^-1 mu / delta`` exactly when ``mu = delta Sigma x_mkt``. This is
    the usual prior for :func:`black_litterman` (MOSEK Portfolio Cookbook, section 4.1.1).

    ``covariance`` is a risk model (whose assets label the result) or an ``n x n`` array
    labelled by ``assets`` (default ``0 .. n-1``); ``market_weights`` is a mapping matched
    by label or an array in asset order.

    >>> from mofinopt import estimate
    >>> covariance = [[0.04, 0.01], [0.01, 0.09]]
    >>> pi = estimate.implied_returns(covariance, {"a": 0.6, "b": 0.4}, 2.5, assets=["a", "b"])
    >>> {asset: round(value, 4) for asset, value in pi.items()}
    {'a': 0.07, 'b': 0.105}

    Raises:
        ValueError: If ``risk_aversion`` is not positive, or the shapes or labels disagree.

    """
    if not np.isfinite(risk_aversion) or risk_aversion <= 0.0:
        msg = f"implied_returns: risk_aversion must be positive, got {risk_aversion}"
        raise ValueError(msg)
    if isinstance(covariance, RiskModel):
        names = tuple(covariance.assets)
        sigma = np.asarray(covariance.covariance(), dtype=np.float64)
    else:
        sigma = np.asarray(covariance, dtype=np.float64)
        if sigma.ndim != 2 or sigma.shape[0] != sigma.shape[1] or not np.isfinite(sigma).all():
            msg = f"implied_returns: covariance must be a finite square matrix, got shape {sigma.shape}"
            raise ValueError(msg)
        names = labels(assets, sigma.shape[0], "assets")
    weights = align(market_weights, names, "implied_returns: market_weights")
    return MeanEstimate(risk_aversion * sigma @ weights, names)


def _views_matrix(views: Sequence[Vector] | ArrayLike, names: tuple[Hashable, ...]) -> NDArray[np.float64]:
    """The ``k x n`` view matrix ``B``: rows given as arrays, or as mappings with missing assets at 0.

    Raises:
        ValueError: If a row names an unknown asset or has the wrong length.

    """
    if isinstance(views, Sequence) and views and all(is_mapping(row) for row in views):
        return _mapped_views(cast("Sequence[Mapping[Hashable, float]]", views), names)
    matrix = np.asarray(views, dtype=np.float64)
    if matrix.ndim == 1:
        matrix = matrix[np.newaxis, :]
    if matrix.ndim != 2 or matrix.shape[1] != len(names) or not np.isfinite(matrix).all():
        msg = f"black_litterman: views must be a finite k x {len(names)} matrix, got shape {matrix.shape}"
        raise ValueError(msg)
    return matrix


def black_litterman(
    prior: Vector,
    prior_covariance: ArrayLike,
    views: Sequence[Vector] | ArrayLike | None = None,
    view_returns: ArrayLike | None = None,
    view_covariance: ArrayLike | None = None,
    assets: Iterable[Hashable] | None = None,
) -> MeanEstimate:
    """The Black-Litterman posterior mean: the prior ``pi`` updated by uncertain views.

    The expected returns are ``mu ~ N(pi, Q)``, and the views are ``B mu = q + eps`` with
    ``eps ~ N(0, V)``. The posterior mean is eq. 4.1 of the MOSEK Portfolio Cookbook,
    section 4.1.1:
    ``mu_BL = M q + (I - M B) pi = pi + M (q - B pi)``, ``M = Q B' (B Q B' + V)^-1``.

    - ``prior``: ``pi``, a mapping (whose keys label the assets unless ``assets`` is
      given) or an array; usually :func:`implied_returns`.
    - ``prior_covariance``: ``Q``, the uncertainty of the prior, an ``n x n`` array. The
      common choice is ``tau * Sigma`` with a small ``tau`` such as 0.025 or 0.05; it is
      passed in full, as in the cookbook, so any ``Q`` works.
    - ``views``: ``B``, a ``k x n`` array, or a list of ``k`` mappings such as
      ``[{"A": 1.0}, {"B": 1.0, "C": -1.0}]`` (an absolute and a relative view; assets
      left out count 0).
    - ``view_returns``: ``q``, ``k`` numbers.
    - ``view_covariance``: ``V``, a ``k x k`` array or ``k`` variances (a diagonal). Zero
      means a view held with certainty, which the posterior then satisfies exactly.

    Without views the posterior is the prior.

    A view that ``b`` returns 8% pulls its prior of 10.5% down, and ``a`` a little with it:

    >>> from mofinopt import estimate
    >>> mu = estimate.black_litterman(
    ...     prior={"a": 0.07, "b": 0.105},
    ...     prior_covariance=[[0.002, 0.0005], [0.0005, 0.0045]],
    ...     views=[{"b": 1.0}],
    ...     view_returns=[0.08],
    ...     view_covariance=[0.0045],
    ... )
    >>> {asset: round(value, 4) for asset, value in mu.items()}
    {'a': 0.0686, 'b': 0.0925}

    Raises:
        ValueError: If shapes or labels disagree, a covariance is not symmetric, a
            variance is negative, or ``B Q B' + V`` is singular.

    """
    pi, names = _vector_and_names(prior, assets, "black_litterman", "prior")
    n = len(names)
    q_matrix = _prior_covariance(prior_covariance, n)
    if views is None:
        if view_returns is not None or view_covariance is not None:
            msg = "black_litterman: view_returns and view_covariance need views"
            raise ValueError(msg)
        return MeanEstimate(pi, names, target=pi)
    b = _views_matrix(views, names)
    if view_returns is None or view_covariance is None:
        msg = "black_litterman: views need view_returns and view_covariance"
        raise ValueError(msg)
    q, v = _view_moments(view_returns, view_covariance, b.shape[0])
    try:
        m = np.linalg.solve(b @ q_matrix @ b.T + v, b @ q_matrix).T
    except np.linalg.LinAlgError:
        msg = "black_litterman: B Q B' + V is singular (are two views identical and both certain?)"
        raise ValueError(msg) from None
    return MeanEstimate(pi + m @ (q - b @ pi), names, target=pi)


def _mapped_views(views: Sequence[Mapping[Hashable, float]], names: tuple[Hashable, ...]) -> NDArray[np.float64]:
    """The view matrix from rows given as ``{asset: coefficient}``, missing assets at 0."""
    index = {asset: i for i, asset in enumerate(names)}
    matrix = np.zeros((len(views), len(names)))
    for k, row in enumerate(views):
        for asset, value in as_dict(row).items():
            if asset not in index:
                msg = f"black_litterman: view {k} names {asset!r}, which is not one of the assets {list(names)}"
                raise ValueError(msg)
            matrix[k, index[asset]] = float(value)
    return matrix


def _prior_covariance(prior_covariance: ArrayLike, n: int) -> NDArray[np.float64]:
    """``Q``, checked to be a finite symmetric ``n x n`` matrix."""
    q_matrix = np.asarray(prior_covariance, dtype=np.float64)
    if q_matrix.shape != (n, n) or not np.isfinite(q_matrix).all() or not np.allclose(q_matrix, q_matrix.T):
        msg = f"black_litterman: prior_covariance must be a finite symmetric {n} x {n} matrix"
        raise ValueError(msg)
    return q_matrix


def _view_moments(
    view_returns: ArrayLike, view_covariance: ArrayLike, k: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """``q`` and ``V`` for ``k`` views; ``V`` given as ``k`` variances becomes a diagonal."""
    q = np.asarray(view_returns, dtype=np.float64).reshape(-1)
    if q.shape != (k,) or not np.isfinite(q).all():
        msg = f"black_litterman: view_returns must be {k} finite numbers, one per view"
        raise ValueError(msg)
    v = np.asarray(view_covariance, dtype=np.float64)
    if v.ndim <= 1:
        v = np.diag(np.broadcast_to(v, (k,)))
    if v.shape != (k, k) or not np.isfinite(v).all() or not np.allclose(v, v.T) or np.any(np.diag(v) < 0.0):
        msg = f"black_litterman: view_covariance must be {k} variances or a symmetric {k} x {k} matrix, all >= 0"
        raise ValueError(msg)
    return q, v
