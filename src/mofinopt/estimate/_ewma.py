# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Exponentially weighted covariances: ``ewma``, ``iewma`` and the combined ``cm_iewma`` (Johansson et al. 2023)."""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from typing import TYPE_CHECKING

import numpy as np

from mofinopt.risk import SampleCovariance

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray


#: The shrinkage targets ``ledoit_wolf`` accepts.
from mofinopt.estimate._covariance import returns_table
from mofinopt.estimate._mean import MeanEstimate


def _decay(halflife: float, who: str, name: str = "halflife") -> float:
    """The per-period decay ``beta = 2^(-1/halflife)``; an infinite half-life gives ``beta = 1``.

    Raises:
        ValueError: If the half-life is not positive (it may be infinite).

    """
    if isinstance(halflife, bool) or not (halflife > 0):
        msg = f"{who}: {name} must be positive (or infinite for equal weights), got {halflife!r}"
        raise ValueError(msg)
    return float(0.5 ** (1.0 / halflife))


def _ewma_weights(periods: int, beta: float) -> NDArray[np.float64]:
    """Weights ``beta^(T-1-t)`` for ``t = 0 .. T-1``, scaled to add up to one."""
    weights = beta ** np.arange(periods - 1, -1, -1, dtype=np.float64)
    return weights / weights.sum()


def _ewma_second_moment(x: NDArray[np.float64], beta: float) -> NDArray[np.float64]:
    """``sum_t w_t x_t x_t'`` with the normalised exponential weights of :func:`_ewma_weights`."""
    weights = _ewma_weights(x.shape[0], beta)
    return (x * weights[:, None]).T @ x


def _ewma_variance_path(x: NDArray[np.float64], beta: float) -> NDArray[np.float64]:
    """Row ``t``: the EWMA of ``x_0^2 .. x_t^2``, per column, with normalised weights.

    The recursion ``a_t = beta a_(t-1) + 1``, ``v_t = (beta a_(t-1) v_(t-1) + x_t^2) / a_t``
    keeps the weights adding up to one at every ``t`` (Johansson et al. 2023, eq. 2.1).
    """
    path = np.empty_like(x)
    total, value = 0.0, np.zeros(x.shape[1])
    for t, row in enumerate(x):
        previous = beta * total
        total = previous + 1.0
        value = (previous * value + row**2) / total
        path[t] = value
    return path


def ewma(returns: ArrayLike, halflife: float, assets: Iterable[Hashable] | None = None) -> SampleCovariance:
    """Exponentially weighted covariance at the last period (RiskMetrics 1996).

    ``Sigma = sum_t w_t r_t r_t'`` with ``w_t`` proportional to ``beta^(T-1-t)`` and
    ``beta = 2^(-1/halflife)``: an observation ``halflife`` periods old counts half as
    much as the latest. The weights are scaled to add up to one over the ``T`` periods
    given, so a short history is not biased towards zero.

    The returns are **not** demeaned, as in RiskMetrics and in Johansson et al. (2023):
    over the short horizons these estimators target, the mean is small next to the
    volatility and estimating it adds noise. Demean the returns first if you want a
    covariance in the strict sense. With ``halflife=math.inf`` every period counts the
    same and the result is the second-moment matrix ``R'R / T``.

    With a half-life of one period, the last return counts twice as much as the one before:

    >>> from mofinopt import estimate
    >>> model = estimate.ewma([[0.01, 0.02], [0.03, 0.00]], halflife=1, assets=["a", "b"])
    >>> (1e4 * model.covariance()).round(2)
    array([[6.33, 0.67],
           [0.67, 1.33]])

    Args:
        returns: ``T x n`` returns, oldest first.
        halflife: The half-life in periods, positive (``math.inf`` for equal weights).
        assets: Labels for the columns; see the module docstring.

    Returns:
        The estimate as a ``risk.SampleCovariance``.

    Raises:
        ValueError: If the returns or the half-life are invalid.

    """
    x, names = returns_table(returns, assets)
    beta = _decay(halflife, "ewma")
    return SampleCovariance(_ewma_second_moment(x, beta), assets=names)


def iewma(
    returns: ArrayLike,
    volatility_halflife: float,
    correlation_halflife: float,
    assets: Iterable[Hashable] | None = None,
    *,
    clip: float | None = 4.2,
) -> SampleCovariance:
    """Iterated EWMA: volatilities and correlations with separate half-lives (Johansson et al. 2023).

    K. Johansson, M. G. Ogut, M. Pelger, T. Schmelzer, S. Boyd, *A simple method for
    predicting covariance matrices of financial returns*, Foundations and Trends in
    Econometrics 12(4), 2023, section 2.5, after Engle (2002). Volatilities move faster
    than correlations, so they usually get the shorter half-life:

    1. Each asset's variance is an EWMA of its squared returns
       (``volatility_halflife``), as in :func:`ewma`.
    2. Each return ``r_t`` is divided by the volatilities predicted from the periods
       before it (eq. 2.2). The first period has no prediction and only feeds the
       volatilities. The standardised returns are winsorised at ``+-clip``, by
       default 4.2, the paper's rule of thumb. That matters on short histories: the
       earliest volatilities rest on a few periods and can be tiny, and one huge
       standardised return would then dominate the correlations.
    3. An EWMA of ``r~_t r~_t'`` (``correlation_halflife``), scaled to a unit
       diagonal, is the correlation matrix ``C``.
    4. The estimate is ``D C D``, with ``D`` the volatilities after the last period.

    The returns are not demeaned (see :func:`ewma`). An infinite half-life weights
    every period the same.

    >>> from mofinopt import estimate
    >>> returns = [[0.01, 0.03], [-0.02, 0.01], [0.02, -0.06], [0.00, 0.04]]
    >>> model = estimate.iewma(returns, volatility_halflife=2, correlation_halflife=4, assets=["a", "b"])
    >>> (1e4 * model.covariance()).round(2)
    array([[ 2.02, -3.58],
           [-3.58, 17.63]])

    Args:
        returns: ``T x n`` returns, oldest first, ``T >= 2``.
        volatility_halflife: Half-life of the volatility EWMA, in periods.
        correlation_halflife: Half-life of the correlation EWMA, in periods.
        assets: Labels for the columns; see the module docstring.
        clip: Winsorise the standardised returns at ``+-clip`` (positive, default
            4.2); ``None`` leaves them as they are.

    Returns:
        The estimate as a ``risk.SampleCovariance``.

    Raises:
        ValueError: If the returns, half-lives or ``clip`` are invalid, or an asset has no
            variance to standardise by (its returns are zero up to some period) or
            no standardised returns to correlate (they are all zero).

    """
    x, names = returns_table(returns, assets)
    beta_vol = _decay(volatility_halflife, "iewma", "volatility_halflife")
    beta_cor = _decay(correlation_halflife, "iewma", "correlation_halflife")
    _check_clip(clip, "iewma")
    return SampleCovariance(_iewma(x, beta_vol, beta_cor, clip, "iewma"), assets=names)


def _check_clip(clip: float | None, who: str) -> None:
    """Raise ``ValueError`` unless ``clip`` is ``None`` or positive and finite."""
    if clip is not None and not (0 < clip < np.inf):
        msg = f"{who}: clip must be positive and finite, or None, got {clip!r}"
        raise ValueError(msg)


def _iewma(
    x: NDArray[np.float64], beta_vol: float, beta_cor: float, clip: float | None, who: str
) -> NDArray[np.float64]:
    """The iterated EWMA covariance after the last row of ``x`` (see :func:`iewma`)."""
    variances = _ewma_variance_path(x, beta_vol)
    predicted = variances[:-1]
    if np.any(predicted <= 0.0):
        msg = f"{who}: an asset has zero EWMA volatility before some period; it cannot be standardised"
        raise ValueError(msg)
    standardised = x[1:] / np.sqrt(predicted)
    if clip is not None:
        standardised = np.clip(standardised, -clip, clip)
    second = _ewma_second_moment(standardised, beta_cor)
    scale = np.sqrt(np.diag(second))
    if np.any(scale == 0.0):
        msg = f"{who}: an asset's standardised returns are all zero, so its correlations are undefined"
        raise ValueError(msg)
    correlation = second / np.outer(scale, scale)
    volatility = np.sqrt(variances[-1])
    return correlation * np.outer(volatility, volatility)


class CombinedCovariance(SampleCovariance):
    """A combination of iterated EWMA covariances, made by :func:`cm_iewma`.

    It is a :class:`~mofinopt.risk.SampleCovariance` with the fitted mixture weights and
    the half-life pairs they belong to attached, so it works wherever a risk model does.

    >>> import numpy as np
    >>> from mofinopt import estimate
    >>> returns = np.random.default_rng(0).normal(0.0, 0.01, size=(60, 2))
    >>> model = estimate.cm_iewma(returns, [(5, 10), (20, 40)], assets=["a", "b"])
    >>> model.halflife_pairs
    ((5.0, 10.0), (20.0, 40.0))
    >>> round(sum(model.weights), 6)
    1.0
    """

    def __init__(
        self,
        covariance: ArrayLike,
        weights: Iterable[float],
        halflife_pairs: Iterable[tuple[float, float]],
        assets: Iterable[Hashable] | None = None,
    ) -> None:
        """Store the combined covariance and the weights of its candidates."""
        super().__init__(covariance, assets)
        self._mixture_weights = tuple(float(w) for w in weights)
        self._halflife_pairs = tuple((float(v), float(c)) for v, c in halflife_pairs)

    @property
    def weights(self) -> tuple[float, ...]:
        """The mixture weight of each candidate, in ``halflife_pairs`` order: non-negative, adding up to one."""
        return self._mixture_weights

    @property
    def halflife_pairs(self) -> tuple[tuple[float, float], ...]:
        """The ``(volatility_halflife, correlation_halflife)`` pair of each candidate IEWMA."""
        return self._halflife_pairs


def _halflife_betas(halflife_pairs: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    """Check the candidates of :func:`cm_iewma` and return their ``(beta_vol, beta_cor)`` decays.

    Raises:
        ValueError: If there is no pair, an entry is not a pair, or a half-life is not positive.

    """
    pairs = list(halflife_pairs)
    if not pairs or any(np.ndim(pair) != 1 or len(pair) != 2 for pair in pairs):
        msg = (
            "cm_iewma: halflife_pairs must be a non-empty sequence of "
            f"(volatility_halflife, correlation_halflife) pairs, got {halflife_pairs!r}"
        )
        raise ValueError(msg)
    return [
        (_decay(vol, "cm_iewma", "volatility_halflife"), _decay(cor, "cm_iewma", "correlation_halflife"))
        for vol, cor in pairs
    ]


def _precision_factor(covariance: NDArray[np.float64]) -> NDArray[np.float64]:
    """Lower-triangular ``L`` with ``L L' = inverse(covariance)``.

    Raises:
        ValueError: If ``covariance`` is not positive definite.

    """
    try:
        root_inverse = np.linalg.solve(np.linalg.cholesky(covariance), np.eye(covariance.shape[0]))
        return np.asarray(np.linalg.cholesky(root_inverse.T @ root_inverse), dtype=np.float64)
    except np.linalg.LinAlgError:
        msg = (
            "cm_iewma: a candidate IEWMA covariance is singular (fewer effective periods than assets); "
            "use more periods or longer correlation half-lives"
        )
        raise ValueError(msg) from None


#: Newton steps per barrier level in :func:`_fit_weights`.
_NEWTON_STEPS = 100


#: Newton decrement below which a barrier level counts as solved.
_NEWTON_DECREMENT = 1e-12


#: Duality gap (``K * mu``) at which the barrier method stops.
_BARRIER_GAP = 1e-10


def _fit_weights(diagonals: NDArray[np.float64], gram: NDArray[np.float64]) -> NDArray[np.float64]:
    """Maximise ``sum_m log(a_m' p) - p' G p / 2`` over the simplex ``p >= 0, sum(p) = 1``.

    ``diagonals`` has one row ``a_m`` per (period, asset): the candidates' precision-factor
    diagonals. ``gram`` is ``G``. The objective is concave, so a log-barrier method with
    equality-constrained Newton steps finds the maximiser; it stops when the duality gap
    ``K * mu`` is below :data:`_BARRIER_GAP`, an absolute error in the log-likelihood.
    """
    k = diagonals.shape[1]
    p = np.full(k, 1.0 / k)
    kkt = np.zeros((k + 1, k + 1))
    kkt[:k, k] = kkt[k, :k] = 1.0

    def value(q: NDArray[np.float64], mu: float) -> float:
        """The barrier objective at ``q``."""
        return float(np.sum(np.log(diagonals @ q)) - 0.5 * q @ gram @ q + mu * np.sum(np.log(q)))

    mu = 1.0
    while True:
        for _ in range(_NEWTON_STEPS):
            scaled = diagonals / (diagonals @ p)[:, None]
            gradient = scaled.sum(axis=0) - gram @ p + mu / p
            kkt[:k, :k] = -(scaled.T @ scaled) - gram - np.diag(mu / p**2)
            step = np.linalg.solve(kkt, np.concatenate([-gradient, [0.0]]))[:k]
            if -step @ kkt[:k, :k] @ step < _NEWTON_DECREMENT:
                break
            t = 1.0
            while np.any(p + t * step <= 0.0):
                t *= 0.5
            start = value(p, mu)
            while value(p + t * step, mu) < start + 0.25 * t * (gradient @ step) and t > 1e-16:
                t *= 0.5
            p = p + t * step
        if k * mu < _BARRIER_GAP:
            break
        mu *= 0.1
    p = np.clip(p, 0.0, None)
    return p / p.sum()


def _combination_weights(
    x: NDArray[np.float64], betas: list[tuple[float, float]], window: int, clip: float | None
) -> NDArray[np.float64]:
    """The mixture weights maximising the log-likelihood of the last ``window`` returns."""
    periods = x.shape[0]
    diagonals, gram = [], np.zeros((len(betas), len(betas)))
    for j in range(periods - window, periods):
        factors = [_precision_factor(_iewma(x[:j], vol, cor, clip, "cm_iewma")) for vol, cor in betas]
        diagonals.append(np.column_stack([np.diag(f) for f in factors]))
        projected = np.column_stack([f.T @ x[j] for f in factors])
        gram += projected.T @ projected
    return _fit_weights(np.vstack(diagonals), gram)


def cm_iewma(
    returns: ArrayLike,
    halflife_pairs: Iterable[tuple[float, float]],
    window: int = 10,
    assets: Iterable[Hashable] | None = None,
    *,
    clip: float | None = 4.2,
) -> CombinedCovariance:
    """Combined iterated EWMA (CM-IEWMA): a fitted mix of several IEWMAs (Johansson et al. 2023).

    Section 3.2 of K. Johansson, M. G. Ogut, M. Pelger, T. Schmelzer, S. Boyd, *A simple
    method for predicting covariance matrices of financial returns* (2023). No single
    pair of half-lives suits every market regime, so CM-IEWMA runs one :func:`iewma`
    per ``(volatility_halflife, correlation_halflife)`` pair and mixes them:

    1. Each candidate ``k`` gives a covariance ``Sigma_k`` and the lower-triangular
       Cholesky factor ``L_k`` of its inverse, ``L_k L_k' = Sigma_k^-1``.
    2. The combination mixes these factors, ``L = sum_k p_k L_k``, and predicts
       ``Sigma = (L L')^-1``.
    3. The weights ``p`` (non-negative, adding up to one) maximise the Gaussian
       log-likelihood of the last ``window`` returns, each under the candidates'
       prediction from the periods before it:
       ``sum_j [ sum_i log (L_j)_ii - || L_j' r_j ||^2 / 2 ]``. That is concave in ``p``,
       and it is solved here by a log-barrier Newton method (numpy only) to an absolute
       error below ``1e-10`` in the log-likelihood.

    The returns are not demeaned (see :func:`ewma`). With a single pair the result is
    that pair's :func:`iewma`.

    The fitted mix gives 60% to the pair with the shorter half-lives:

    >>> import numpy as np
    >>> from mofinopt import estimate
    >>> returns = np.random.default_rng(4).normal(0.0, 0.01, size=(60, 2))
    >>> model = estimate.cm_iewma(returns, [(5, 10), (20, 40)], assets=["a", "b"])
    >>> [round(weight, 2) for weight in model.weights]
    [0.6, 0.4]

    Args:
        returns: ``T x n`` returns, oldest first.
        halflife_pairs: The candidates, as ``(volatility_halflife, correlation_halflife)``
            pairs in periods, for example ``[(21, 63), (63, 125), (125, 250)]``.
        window: How many of the latest returns the weights are fitted on, between 1 and
            ``T - 2`` (each needs a prediction from at least two earlier periods).
        assets: Labels for the columns; see the module docstring.
        clip: Winsorisation of the standardised returns, as in :func:`iewma`.

    Returns:
        The estimate as a :class:`CombinedCovariance`, whose ``weights`` are the fitted
        mixture weights.

    Raises:
        ValueError: If the returns, pairs, ``window`` or ``clip`` are invalid, or a
            candidate covariance is singular (it must be inverted).

    """
    x, names = returns_table(returns, assets)
    pairs = list(halflife_pairs)
    betas = _halflife_betas(pairs)
    _check_clip(clip, "cm_iewma")
    periods = x.shape[0]
    if isinstance(window, bool) or not isinstance(window, int | np.integer) or not (1 <= window <= periods - 2):
        msg = f"cm_iewma: window must be an integer from 1 to T - 2 = {periods - 2}, got {window!r}"
        raise ValueError(msg)
    final = [_precision_factor(_iewma(x, vol, cor, clip, "cm_iewma")) for vol, cor in betas]
    weights = np.ones(1) if len(final) == 1 else _combination_weights(x, betas, window, clip)
    factor = sum(w * f for w, f in zip(weights, final, strict=True))
    inverse = np.linalg.solve(factor, np.eye(factor.shape[0]))
    sigma = inverse.T @ inverse
    return CombinedCovariance((sigma + sigma.T) / 2, weights, pairs, assets=names)


def ewma_mean(returns: ArrayLike, halflife: float, assets: Iterable[Hashable] | None = None) -> MeanEstimate:
    """Exponentially weighted mean return: ``sum_t w_t r_t`` with the weights of :func:`ewma`.

    The weights ``beta^(T-1-t)``, ``beta = 2^(-1/halflife)``, add up to one, so recent
    periods count more and the most recent counts most; an infinite half-life gives
    the sample mean.

    >>> from mofinopt import estimate
    >>> mu = estimate.ewma_mean([[0.01, 0.02], [0.03, 0.00]], halflife=1, assets=["a", "b"])
    >>> {k: round(v, 4) for k, v in mu.items()}
    {'a': 0.0233, 'b': 0.0067}

    Args:
        returns: ``T x n`` returns, oldest first.
        halflife: Periods after which a return's weight has halved; positive, may be infinite.
        assets: Labels for the columns; see the module docstring.

    Returns:
        The estimate as a :class:`MeanEstimate`.

    Raises:
        ValueError: If the returns are invalid or the half-life is not positive.

    """
    x, names = returns_table(returns, assets)
    weights = _ewma_weights(x.shape[0], _decay(halflife, "ewma_mean"))
    return MeanEstimate(weights @ x, names)
