"""Risk models estimated from returns, used as ``estimate.ledoit_wolf(returns)`` etc.

Every estimator takes a ``T x n`` array of returns (one row per period, one column
per asset) and returns a risk model that goes straight into ``optimize`` or
``frontier``. ``assets`` labels the columns; without it, a returns table with a
``columns`` attribute (a ``pd.DataFrame``) lends its column names, and anything
else gets ``0 .. n-1``. The estimates are per period: scale them yourself (for
example by 52 for weekly returns) to annualise.

>>> import numpy as np
>>> from pymosek import estimate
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
"""

from __future__ import annotations

import itertools
from collections.abc import Hashable, Iterable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, cast

import numpy as np

from pymosek._problem import align, as_dict, is_mapping, labels
from pymosek.risk import FactorRiskModel, RiskModel, SampleCovariance

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

    from pymosek._problem import Vector

#: The shrinkage targets ``ledoit_wolf`` accepts.
TARGETS = ("identity", "constant_correlation", "single_factor")


class ShrunkCovariance(SampleCovariance):
    """A covariance shrunk towards a structured target: ``s * target + (1 - s) * sample``.

    Made by :func:`ledoit_wolf` and :func:`oas`. It is a
    :class:`~pymosek.risk.SampleCovariance` with the shrinkage intensity and the
    target's name attached, so it works wherever a risk model does.
    """

    def __init__(
        self,
        covariance: ArrayLike,
        shrinkage: float,
        target: str,
        assets: Iterable[Hashable] | None = None,
    ) -> None:
        """Store the shrunk covariance and how it was made."""
        super().__init__(covariance, assets)
        self._shrinkage = float(shrinkage)
        self._target = target

    @property
    def shrinkage(self) -> float:
        """The shrinkage intensity ``s`` in ``[0, 1]``: 0 is the sample covariance, 1 the target."""
        return self._shrinkage

    @property
    def target(self) -> str:
        """The name of the shrinkage target, e.g. ``"identity"``."""
        return self._target


def _returns(returns: ArrayLike, assets: Iterable[Hashable] | None) -> tuple[NDArray[np.float64], tuple[Hashable, ...]]:
    """Check a ``T x n`` returns table and label its columns.

    Raises:
        ValueError: If it is not a finite matrix with at least two rows and one column.

    """
    if assets is None and hasattr(returns, "columns"):
        assets = list(cast("Iterable[Hashable]", returns.columns))  # type: ignore[union-attr]
    x = np.asarray(returns, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 1:
        msg = f"returns must be a T x n matrix with T >= 2 periods and n >= 1 assets, got shape {x.shape}"
        raise ValueError(msg)
    if not np.isfinite(x).all():
        msg = "returns must be finite (no NaN or infinity)"
        raise ValueError(msg)
    return x, labels(assets, x.shape[1], "asset")


def _sample(x: NDArray[np.float64], ddof: int) -> NDArray[np.float64]:
    """The sample covariance of the columns of ``x``, dividing by ``T - ddof``."""
    centred = x - x.mean(axis=0)
    return centred.T @ centred / (x.shape[0] - ddof)


def sample(returns: ArrayLike, assets: Iterable[Hashable] | None = None) -> SampleCovariance:
    """The sample covariance ``X'X / (T - 1)`` of the demeaned returns ``X``.

    The baseline. It is noisy when ``n / T`` is not small and singular when
    ``n >= T``, which is when the optimiser puts its largest weights where the
    estimation error is largest. Prefer :func:`ledoit_wolf` or :func:`pca_factor_model`
    there.
    """
    x, names = _returns(returns, assets)
    return SampleCovariance(_sample(x, ddof=1), assets=names)


def _intensity(numerator: float, denominator: float, periods: int) -> float:
    """``numerator / (T * denominator)`` clipped to ``[0, 1]``; 1 if the sample already equals the target."""
    if denominator <= 0.0:
        return 1.0
    return float(min(1.0, max(0.0, numerator / denominator / periods)))


def _identity(x: NDArray[np.float64], s: NDArray[np.float64]) -> tuple[NDArray[np.float64], float]:
    """Target ``mean(diag(S)) * I`` and its intensity (Ledoit & Wolf 2004a)."""
    n = s.shape[0]
    prior = np.eye(n) * np.trace(s) / n
    y = x**2
    phi = float((y.T @ y / x.shape[0] - s**2).sum())
    gamma = float(((s - prior) ** 2).sum())
    return prior, _intensity(phi, gamma, x.shape[0])


def _constant_correlation(x: NDArray[np.float64], s: NDArray[np.float64]) -> tuple[NDArray[np.float64], float]:
    """Target with the sample variances and the average correlation (Ledoit & Wolf 2004b)."""
    t, n = x.shape
    variances = np.diag(s)
    if n < 2 or not np.all(variances > 0):
        msg = "ledoit_wolf: the constant_correlation target needs n >= 2 assets with positive variance"
        raise ValueError(msg)
    vol = np.sqrt(variances)
    r_bar = float((s / np.outer(vol, vol)).sum() - n) / (n * (n - 1))
    prior = r_bar * np.outer(vol, vol)
    np.fill_diagonal(prior, variances)

    y = x**2
    phi_mat = y.T @ y / t - s**2
    phi = float(phi_mat.sum())
    theta = (x**3).T @ x / t - variances[:, None] * s
    np.fill_diagonal(theta, 0.0)
    rho = float(np.trace(phi_mat)) + r_bar * float((np.outer(1.0 / vol, vol) * theta).sum())
    gamma = float(((s - prior) ** 2).sum())
    return prior, _intensity(phi - rho, gamma, t)


def _single_factor(x: NDArray[np.float64], s: NDArray[np.float64]) -> tuple[NDArray[np.float64], float]:
    """Target from one market factor, the equal-weighted average return (Ledoit & Wolf 2003)."""
    t, _n = x.shape
    market = x.mean(axis=1)
    cov_market = x.T @ market / t
    var_market = float(market @ market / t)
    if var_market <= 0.0:
        msg = "ledoit_wolf: the single_factor target needs a market (average) return with positive variance"
        raise ValueError(msg)
    prior = np.outer(cov_market, cov_market) / var_market
    np.fill_diagonal(prior, np.diag(s))

    y = x**2
    phi = float((y.T @ y / t - s**2).sum())
    r_diag = float((y**2).sum() / t - (np.diag(s) ** 2).sum())
    z = x * market[:, None]
    v1 = y.T @ z / t - cov_market[:, None] * s
    r_off1 = float((v1 * cov_market[None, :]).sum() - (np.diag(v1) * cov_market).sum()) / var_market
    v3 = z.T @ z / t - var_market * s
    r_off3 = float((v3 * np.outer(cov_market, cov_market)).sum() - (np.diag(v3) * cov_market**2).sum()) / var_market**2
    rho = r_diag + 2.0 * r_off1 - r_off3
    gamma = float(((s - prior) ** 2).sum())
    return prior, _intensity(phi - rho, gamma, t)


def ledoit_wolf(
    returns: ArrayLike,
    target: str = "identity",
    assets: Iterable[Hashable] | None = None,
) -> ShrunkCovariance:
    """Ledoit-Wolf linear shrinkage: ``s * target + (1 - s) * S`` with the optimal intensity ``s``.

    ``S = X'X / T`` is the sample covariance of the demeaned returns, as in the papers,
    and ``s`` minimises the expected squared (Frobenius) error. The target is one of:

    - ``"identity"``: the average variance times the identity (Ledoit & Wolf 2004,
      *J. Multivariate Analysis*). Well-conditioned even for ``n > T``.
    - ``"constant_correlation"``: the sample variances with every correlation set to
      the average one (Ledoit & Wolf 2004, *J. Portfolio Management*).
    - ``"single_factor"``: a one-factor model on the equal-weighted average return
      (Ledoit & Wolf 2003, *J. Empirical Finance*).

    MOSEK Portfolio Cookbook, section 4.2.1. The intensity is on the result:
    ``estimate.ledoit_wolf(returns).shrinkage``.

    Raises:
        ValueError: For an unknown target, or bad ``returns`` (see the module docs).

    """
    if target not in TARGETS:
        msg = f"ledoit_wolf: target must be one of {', '.join(TARGETS)}; got {target!r}"
        raise ValueError(msg)
    x, names = _returns(returns, assets)
    x = x - x.mean(axis=0)
    s = _sample(x, ddof=0)
    build = {"identity": _identity, "constant_correlation": _constant_correlation, "single_factor": _single_factor}
    prior, shrinkage = build[target](x, s)
    return ShrunkCovariance(shrinkage * prior + (1.0 - shrinkage) * s, shrinkage, target, assets=names)


def oas(returns: ArrayLike, assets: Iterable[Hashable] | None = None) -> ShrunkCovariance:
    """Oracle approximating shrinkage towards ``mean(diag(S)) * I`` (Chen, Wiesel, Eldar & Hero 2010).

    For Gaussian returns it beats the Ledoit-Wolf intensity in small samples. ``S`` is
    ``X'X / T``, and the intensity is eq. (23) of the paper::

        s = min(1, ((1 - 2/n) tr(S^2) + tr(S)^2) / ((T + 1 - 2/n) (tr(S^2) - tr(S)^2 / n)))
    """
    x, names = _returns(returns, assets)
    t, n = x.shape
    s = _sample(x, ddof=0)
    trace, trace_sq = float(np.trace(s)), float((s**2).sum())
    denominator = (t + 1.0 - 2.0 / n) * (trace_sq - trace**2 / n)
    shrinkage = 1.0 if denominator <= 0.0 else min(1.0, ((1.0 - 2.0 / n) * trace_sq + trace**2) / denominator)
    prior = np.eye(n) * trace / n
    return ShrunkCovariance(shrinkage * prior + (1.0 - shrinkage) * s, shrinkage, "identity", assets=names)


def pca_factor_model(returns: ArrayLike, factors: int, assets: Iterable[Hashable] | None = None) -> FactorRiskModel:
    """A statistical factor model from the ``factors`` leading principal components.

    With ``S = V diag(lambda) V'`` the sample covariance (as in :func:`sample`), the
    exposures are the top ``k`` eigenvectors ``B = V_k``, the factor covariance is
    ``F = diag(lambda_k)`` and the specific variances are what the factors leave on
    the diagonal, ``d = diag(S - B F B')``. With ``k = n`` it is the sample covariance;
    with ``k`` small it is well-conditioned even for ``n > T``. Factors are labelled
    ``"PC1"``, ``"PC2"``, ... (MOSEK Portfolio Cookbook, section 5.2.2).

    Raises:
        ValueError: If ``factors`` is not an integer in ``1 .. n``, or bad ``returns``.

    """
    x, names = _returns(returns, assets)
    n = x.shape[1]
    if isinstance(factors, bool) or not isinstance(factors, int | np.integer) or not 1 <= factors <= n:
        msg = f"pca_factor_model: factors must be an integer from 1 to the number of assets ({n}), got {factors!r}"
        raise ValueError(msg)
    k = int(factors)
    s = _sample(x, ddof=1)
    eigenvalues, eigenvectors = np.linalg.eigh(s)  # ascending
    top = np.argsort(eigenvalues)[::-1][:k]
    exposures = eigenvectors[:, top]
    variances = np.clip(eigenvalues[top], 0.0, None)
    specific = np.clip(np.diag(s) - (exposures**2) @ variances, 0.0, None)
    return FactorRiskModel(
        exposures,
        np.diag(variances),
        specific,
        assets=names,
        factors=[f"PC{i + 1}" for i in range(k)],
    )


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

    Args:
        returns: ``T x n`` returns, oldest first.
        halflife: The half-life in periods, positive (``math.inf`` for equal weights).
        assets: Labels for the columns; see the module docstring.

    Returns:
        The estimate as a ``risk.SampleCovariance``.

    Raises:
        ValueError: If the returns or the half-life are invalid.

    """
    x, names = _returns(returns, assets)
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
    x, names = _returns(returns, assets)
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

    It is a :class:`~pymosek.risk.SampleCovariance` with the fitted mixture weights and
    the half-life pairs they belong to attached, so it works wherever a risk model does.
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
        np.linalg.cholesky(covariance)
        return np.asarray(np.linalg.cholesky(np.linalg.inv(covariance)), dtype=np.float64)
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
    x, names = _returns(returns, assets)
    pairs = list(halflife_pairs)
    betas = _halflife_betas(pairs)
    _check_clip(clip, "cm_iewma")
    periods = x.shape[0]
    if isinstance(window, bool) or not isinstance(window, int | np.integer) or not (1 <= window <= periods - 2):
        msg = f"cm_iewma: window must be an integer from 1 to T - 2 = {periods - 2}, got {window!r}"
        raise ValueError(msg)
    final = [_precision_factor(_iewma(x, vol, cor, clip, "cm_iewma")) for vol, cor in betas]
    if len(final) == 1:
        weights = np.ones(1)
    else:
        diagonals, gram = [], np.zeros((len(final), len(final)))
        for j in range(periods - window, periods):
            factors = [_precision_factor(_iewma(x[:j], vol, cor, clip, "cm_iewma")) for vol, cor in betas]
            diagonals.append(np.column_stack([np.diag(f) for f in factors]))
            projected = np.column_stack([f.T @ x[j] for f in factors])
            gram += projected.T @ projected
        weights = _fit_weights(np.vstack(diagonals), gram)
    inverse = np.linalg.inv(sum(w * f for w, f in zip(weights, final, strict=True)))
    sigma = inverse.T @ inverse
    return CombinedCovariance((sigma + sigma.T) / 2, weights, pairs, assets=names)


#: Iteration cap of the alternating projections in :func:`nearest_psd` (correlation mode).
_MAX_ITERATIONS = 10_000
#: Relative change below which the alternating projections stop.
_TOLERANCE = 1e-14


def _psd_part(matrix: NDArray[np.float64], floor: float = 0.0) -> NDArray[np.float64]:
    """Nearest matrix to a symmetric ``matrix`` with eigenvalues at least ``floor``: clip them there."""
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    return (eigenvectors * np.clip(eigenvalues, floor, None)) @ eigenvectors.T


def _check_min_eigenvalue(min_eigenvalue: float, correlation: bool) -> float:
    """Check the eigenvalue floor of :func:`nearest_psd`.

    Raises:
        ValueError: If it is negative or not finite, or at least 1 for a correlation
            matrix, whose eigenvalues average 1 (a floor of 1 forces the identity).

    """
    floor = float(min_eigenvalue)
    if not np.isfinite(floor) or floor < 0.0:
        msg = f"nearest_psd: min_eigenvalue must be finite and non-negative, got {min_eigenvalue!r}"
        raise ValueError(msg)
    if correlation and floor >= 1.0:
        msg = (
            f"nearest_psd: min_eigenvalue must be below 1 for a correlation matrix, got {min_eigenvalue!r} "
            "(its eigenvalues average 1, so a floor of 1 leaves only the identity)"
        )
        raise ValueError(msg)
    return floor


def nearest_psd(matrix: ArrayLike, *, correlation: bool = False, min_eigenvalue: float = 0.0) -> NDArray[np.float64]:
    """The nearest positive semi-definite matrix, in the Frobenius norm.

    A covariance assembled from pairwise or missing-data estimates is often not
    positive semi-definite, and ``risk.SampleCovariance`` rejects it. This repairs it.

    - ``correlation=False``: the nearest symmetric PSD matrix. It keeps the eigenvectors
      of the symmetric part ``(A + A') / 2`` and clips its negative eigenvalues to zero
      (Higham 1988).
    - ``correlation=True``: the nearest correlation matrix (PSD with a unit diagonal),
      by Higham's alternating projections with Dykstra's correction (N. J. Higham,
      *Computing the nearest correlation matrix*, IMA J. Numer. Anal. 22(3), 2002).
      To repair a covariance this way, convert it to correlations first and scale back.

    ``min_eigenvalue`` asks for more than PSD: every eigenvalue at least that floor, so
    the result is well conditioned and can be inverted safely (MOSEK Modeling Cookbook,
    section 6.3.1, with ``X >= gamma I``). Without a unit diagonal, the eigenvalues are
    clipped at the floor instead of at zero; with one, the alternating projections
    project onto that set. A correlation matrix's eigenvalues average 1, so the floor
    must be below 1 there.

    A matrix that already qualifies comes back unchanged (as a symmetric copy).

    >>> import numpy as np
    >>> from pymosek import estimate
    >>> repaired = estimate.nearest_psd([[1, 1, 0], [1, 1, 1], [0, 1, 1]], correlation=True)
    >>> np.round(repaired, 2)
    array([[1.  , 0.76, 0.16],
           [0.76, 1.  , 0.76],
           [0.16, 0.76, 1.  ]])

    Args:
        matrix: A square matrix of finite values.
        correlation: Also require a unit diagonal.
        min_eigenvalue: The smallest eigenvalue allowed; the default 0 asks for PSD only.

    Returns:
        The repaired matrix, symmetric, with every eigenvalue at least ``min_eigenvalue``.

    Raises:
        ValueError: If ``matrix`` is not a finite square matrix, ``min_eigenvalue`` is
            negative (or at least 1 with ``correlation=True``), or the alternating
            projections do not converge.

    """
    a = np.asarray(matrix, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or a.shape[0] == 0:
        msg = f"nearest_psd: matrix must be square and non-empty, got shape {a.shape}"
        raise ValueError(msg)
    if not np.all(np.isfinite(a)):
        msg = "nearest_psd: matrix contains NaN or infinite values"
        raise ValueError(msg)
    floor = _check_min_eigenvalue(min_eigenvalue, correlation)
    a = (a + a.T) / 2
    is_psd = float(np.linalg.eigvalsh(a)[0]) >= floor
    if not correlation:
        return a if is_psd else _psd_part(a, floor)
    if is_psd and np.all(np.diag(a) == 1.0):
        return a
    y, correction = a, np.zeros_like(a)
    for _ in range(_MAX_ITERATIONS):
        r = y - correction
        x = _psd_part(r, floor)
        correction = x - r
        y_next = x.copy()
        np.fill_diagonal(y_next, 1.0)
        size = np.linalg.norm(y_next)
        done = np.linalg.norm(y_next - y) <= _TOLERANCE * size and np.linalg.norm(y_next - x) <= _TOLERANCE * size
        y = y_next
        if done:
            # x is PSD (eigenvalues at least the floor) and its diagonal is within the
            # tolerance of one; rescaling it gives an exact unit diagonal and keeps it PSD,
            # moving its eigenvalues by no more than that tolerance.
            scale = np.sqrt(np.diag(x))
            return x / np.outer(scale, scale)
    msg = f"nearest_psd: the alternating projections did not converge in {_MAX_ITERATIONS} iterations"
    raise ValueError(msg)


#: The fewest degrees of freedom ``T - 1`` that :func:`nonlinear_shrinkage` accepts: its
#: kernel bandwidth ``h = (T - 1)^(-1/3)`` must stay below ``1 / sqrt(5)``.
_MIN_DEGREES_OF_FREEDOM = 12


def _analytical_shrinkage(eigenvalues: NDArray[np.float64], n: int, t: int) -> NDArray[np.float64]:
    """Shrunk eigenvalues by the analytical formula of Ledoit and Wolf (2020), eqs. 4.3-4.9 and C.4-C.8.

    ``eigenvalues`` are the ``n`` sample eigenvalues in ascending order, from ``t``
    degrees of freedom. Where ``n > t`` the ``n - t`` smallest are zero; they all get
    the same shrunk value (eq. C.5).
    """
    m = min(n, t)
    lam = eigenvalues[n - m :]
    h = t ** (-1.0 / 3.0)
    # x[i, j] = (lam_i - lam_j) / (h lam_j): the kernel argument of eqs. 4.7 and 4.8.
    width = h * lam[None, :]
    x = (lam[:, None] - lam[None, :]) / width
    density = (3.0 / 4.0 / np.sqrt(5.0)) * np.mean(np.maximum(1.0 - x**2 / 5.0, 0.0) / width, axis=1)
    with np.errstate(divide="ignore"):
        log_term = np.log(np.abs((np.sqrt(5.0) - x) / (np.sqrt(5.0) + x)))
    hilbert = (-3.0 / 10.0 / np.pi) * x + (3.0 / 4.0 / np.sqrt(5.0) / np.pi) * (1.0 - x**2 / 5.0) * log_term
    edge = np.abs(x) == np.sqrt(5.0)
    hilbert[edge] = (-3.0 / 10.0 / np.pi) * x[edge]
    hilbert_density = np.mean(hilbert / width, axis=1)
    ratio = n / t
    if n <= t:
        return lam / ((np.pi * ratio * lam * density) ** 2 + (1.0 - ratio - np.pi * ratio * lam * hilbert_density) ** 2)
    # Eq. C.8: the Hilbert transform of the kernel density at zero, for the null space.
    log_ratio = np.log((1.0 + np.sqrt(5.0) * h) / (1.0 - np.sqrt(5.0) * h))
    kernel_zero = 3.0 / 10.0 / h**2 + 3.0 / 4.0 / np.sqrt(5.0) / h * (1.0 - 1.0 / 5.0 / h**2) * log_ratio
    hilbert_zero = kernel_zero / np.pi * np.mean(1.0 / lam)
    null = 1.0 / (np.pi * (n - t) / t * hilbert_zero)
    rest = lam / (np.pi**2 * lam**2 * (density**2 + hilbert_density**2))
    return np.concatenate([np.full(n - t, null), rest])


def nonlinear_shrinkage(returns: ArrayLike, assets: Iterable[Hashable] | None = None) -> SampleCovariance:
    """Analytical nonlinear shrinkage of the covariance (Ledoit and Wolf, 2020).

    Linear shrinkage (:func:`ledoit_wolf`) pulls every eigenvalue towards one target.
    This keeps the sample eigenvectors and replaces each eigenvalue by its own
    asymptotically optimal value, computed from a kernel estimate of the spectral
    density and its Hilbert transform: O. Ledoit, M. Wolf, *Analytical nonlinear
    shrinkage of large-dimensional covariance matrices*, Annals of Statistics 48(5),
    2020. It follows the authors' reference code: the returns are demeaned, which
    costs one degree of freedom, and with more assets than degrees of freedom the
    null space gets a single positive eigenvalue, so the estimate is positive definite.

    Raises:
        ValueError: As :func:`sample`, or if there are fewer than 13 periods (the
            kernel needs ``T - 1 >= 12``).

    """
    x, names = _returns(returns, assets)
    t = x.shape[0] - 1
    if t < _MIN_DEGREES_OF_FREEDOM:
        msg = f"nonlinear_shrinkage: needs at least {_MIN_DEGREES_OF_FREEDOM + 1} periods, got {x.shape[0]}"
        raise ValueError(msg)
    s = _sample(x, ddof=1)
    eigenvalues, eigenvectors = np.linalg.eigh(s)  # ascending
    shrunk = _analytical_shrinkage(eigenvalues, x.shape[1], t)
    estimate = (eigenvectors * shrunk) @ eigenvectors.T
    return SampleCovariance((estimate + estimate.T) / 2, assets=names)


def _clip_eigenvalues(correlation: NDArray[np.float64], edge: float) -> NDArray[np.float64]:
    """Replace the eigenvalues of ``correlation`` below ``edge`` by their average.

    The eigenvectors and the trace stay as they are; the replaced eigenvalues rise to
    their mean. Returns ``correlation`` itself when fewer than two eigenvalues are below
    the edge, since replacing one value by its own average changes nothing.
    """
    eigenvalues, eigenvectors = np.linalg.eigh(correlation)
    noise = eigenvalues < edge
    if noise.sum() < 2:
        return correlation
    cleaned = eigenvalues.copy()
    cleaned[noise] = eigenvalues[noise].mean()
    return (eigenvectors * cleaned) @ eigenvectors.T


def denoise(returns: ArrayLike, assets: Iterable[Hashable] | None = None) -> SampleCovariance:
    """Random-matrix de-noising: clip the correlation eigenvalues the noise can explain.

    For ``T`` independent observations of ``n`` uncorrelated assets, the eigenvalues of
    the sample correlation matrix spread up to the Marchenko-Pastur edge
    ``(1 + sqrt(n / T))^2``. Eigenvalues below it are indistinguishable from noise, so
    they are replaced by their average, which keeps the trace (Laloux, Cizeau,
    Bouchaud and Potters, 1999; MOSEK Portfolio Cookbook, section 4.2.2). The cleaned
    matrix is rescaled to a unit diagonal and turned back into a covariance with the
    sample volatilities, so every asset keeps its sample variance. When at most one
    eigenvalue is below the edge, the result is the sample covariance.

    Raises:
        ValueError: As :func:`sample`, or if an asset has zero sample variance.

    """
    x, names = _returns(returns, assets)
    s = _sample(x, ddof=1)
    volatility = np.sqrt(np.diag(s))
    if np.any(volatility == 0.0):
        msg = "denoise: every asset needs a positive sample variance"
        raise ValueError(msg)
    correlation = s / np.outer(volatility, volatility)
    t, n = x.shape
    cleaned = _clip_eigenvalues(correlation, (1.0 + np.sqrt(n / t)) ** 2)
    if cleaned is correlation:
        return SampleCovariance(s, assets=names)
    scale = np.sqrt(np.diag(cleaned))
    cleaned = cleaned / np.outer(scale, scale)
    return SampleCovariance(cleaned * np.outer(volatility, volatility), assets=names)


class ConditionedCovariance(SampleCovariance):
    """A covariance whose condition number is at most ``max_condition``.

    Made by :func:`condition_regularized`. It is a :class:`~pymosek.risk.SampleCovariance`
    with the bound and the eigenvalue interval it was clipped to attached.
    """

    def __init__(
        self,
        covariance: ArrayLike,
        max_condition: float,
        eigenvalue_bounds: tuple[float, float],
        assets: Iterable[Hashable] | None = None,
    ) -> None:
        """Store the covariance and how it was made."""
        super().__init__(covariance, assets)
        self._max_condition = float(max_condition)
        self._eigenvalue_bounds = (float(eigenvalue_bounds[0]), float(eigenvalue_bounds[1]))

    @property
    def max_condition(self) -> float:
        """The bound ``kappa`` on ``lambda_max / lambda_min``."""
        return self._max_condition

    @property
    def eigenvalue_bounds(self) -> tuple[float, float]:
        """The interval ``(u, kappa u)`` the sample eigenvalues were clipped to."""
        return self._eigenvalue_bounds


def _negative_log_likelihood(lower: float, eigenvalues: NDArray[np.float64], kappa: float) -> float:
    """``sum log l_i + d_i / l_i`` with ``l = clip(d, lower, kappa * lower)``, up to constants."""
    clipped = np.clip(eigenvalues, lower, kappa * lower)
    return float(np.sum(np.log(clipped) + eigenvalues / clipped))


def _condition_lower_bound(eigenvalues: NDArray[np.float64], kappa: float) -> float:
    """The lower eigenvalue bound ``u`` that maximises the likelihood under ``cond <= kappa``.

    For a fixed ``u`` the best eigenvalues are the sample ones clipped to
    ``[u, kappa u]``. Between consecutive breakpoints (the sample eigenvalues ``d_i``
    and ``d_i / kappa``), the same eigenvalues are clipped from below (set ``A``) and
    from above (set ``B``), and the objective is
    ``(|A| + |B|) log u + (sum_A d + sum_B d / kappa) / u`` plus a constant, minimised
    at ``u = (sum_A d + sum_B d / kappa) / (|A| + |B|)``. The objective is convex in
    ``1 / u`` on each piece and continuously differentiable across them, so the best
    of the pieces' minimisers is the global one (Won, Lim, Kim and Rajaratnam, 2013).

    The caller has already returned when every eigenvalue fits a common interval, so on
    every piece some eigenvalue is clipped (``|A| + |B| > 0``), and some eigenvalue is
    positive, so every piece's minimiser is positive.
    """
    positive = eigenvalues[eigenvalues > 0.0]
    breakpoints = np.unique(np.concatenate([positive, positive / kappa]))
    edges = np.concatenate([[0.0], breakpoints, [np.inf]])
    best_value, best_lower = np.inf, 0.0
    for low, high in itertools.pairwise(edges):
        inside = high / 2 if low == 0.0 else (2 * low if np.isinf(high) else (low + high) / 2)
        below = eigenvalues < inside
        above = eigenvalues > kappa * inside
        count = int(below.sum() + above.sum())
        lower = (eigenvalues[below].sum() + eigenvalues[above].sum() / kappa) / count
        lower = min(max(lower, low), high)
        value = _negative_log_likelihood(lower, eigenvalues, kappa)
        if value < best_value:
            best_value, best_lower = value, lower
    return best_lower


def condition_regularized(
    returns: ArrayLike, max_condition: float, assets: Iterable[Hashable] | None = None
) -> ConditionedCovariance:
    """The maximum-likelihood covariance whose condition number is at most ``max_condition``.

    Maximises the Gaussian log-likelihood ``-log det S - tr(S^-1 C)`` of the sample
    covariance ``C`` (as :func:`sample`: demeaned, divided by ``T - 1``) subject to
    ``lambda_max(S) <= max_condition * lambda_min(S)`` (Won, Lim, Kim and Rajaratnam,
    *Condition-number-regularized covariance estimation*, JRSS B 75(3), 2013). The
    solution keeps the sample eigenvectors and clips the sample eigenvalues to an
    interval ``[u, max_condition * u]``; ``u`` has a closed form on each piece between
    breakpoints, so the estimate is exact and needs no solver. It is invertible even
    when ``n >= T``, and a sample covariance that already meets the bound comes back
    unchanged. ``max_condition = 1`` gives ``trace(C) / n`` times the identity.

    The MOSEK Modeling Cookbook writes the constraint as a pair of LMIs
    ``mu I <= S^-1 <= max_condition * mu I`` (section 6.2.2) with the log-determinant
    of section 6.2.3; the tests solve that SDP with MOSEK and compare.

    >>> import numpy as np
    >>> from pymosek import estimate
    >>> returns = np.random.default_rng(0).normal(0.0, 0.02, size=(30, 10))
    >>> model = estimate.condition_regularized(returns, max_condition=10.0)
    >>> eigenvalues = np.linalg.eigvalsh(model.covariance())
    >>> bool(eigenvalues[-1] <= 10.0 * eigenvalues[0] * (1 + 1e-12))
    True

    Args:
        returns: A ``T x n`` array of returns.
        max_condition: The bound ``kappa >= 1`` on the condition number.
        assets: Column labels, as for :func:`sample`.

    Returns:
        A :class:`ConditionedCovariance`.

    Raises:
        ValueError: As :func:`sample`, if ``max_condition`` is not a finite number of
            at least 1, or if every sample variance is zero.

    """
    x, names = _returns(returns, assets)
    kappa = float(max_condition)
    if not np.isfinite(kappa) or kappa < 1.0:
        msg = f"condition_regularized: max_condition must be finite and at least 1, got {max_condition!r}"
        raise ValueError(msg)
    s = _sample(x, ddof=1)
    eigenvalues, eigenvectors = np.linalg.eigh(s)  # ascending
    eigenvalues = np.clip(eigenvalues, 0.0, None)  # round-off can make a zero eigenvalue negative
    if eigenvalues[-1] <= 0.0:
        msg = "condition_regularized: the returns have zero variance in every direction"
        raise ValueError(msg)
    if eigenvalues[0] > 0.0 and eigenvalues[-1] <= kappa * eigenvalues[0]:
        return ConditionedCovariance(s, kappa, (eigenvalues[0], kappa * eigenvalues[0]), assets=names)
    lower = _condition_lower_bound(eigenvalues, kappa)
    clipped = np.clip(eigenvalues, lower, kappa * lower)
    estimate = np.asarray((eigenvectors * clipped) @ eigenvectors.T, dtype=np.float64)
    return ConditionedCovariance((estimate + estimate.T) / 2, kappa, (lower, kappa * lower), assets=names)


# Expected returns (MOSEK Portfolio Cookbook, section 4.1)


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
        index = {asset: i for i, asset in enumerate(names)}
        matrix = np.zeros((len(views), len(names)))
        for k, row in enumerate(views):
            for asset, value in as_dict(row).items():
                if asset not in index:
                    msg = f"black_litterman: view {k} names {asset!r}, which is not one of the assets {list(names)}"
                    raise ValueError(msg)
                matrix[k, index[asset]] = float(value)
        return matrix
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

    Raises:
        ValueError: If shapes or labels disagree, a covariance is not symmetric, a
            variance is negative, or ``B Q B' + V`` is singular.

    """
    pi, names = _vector_and_names(prior, assets, "black_litterman", "prior")
    n = len(names)
    q_matrix = np.asarray(prior_covariance, dtype=np.float64)
    if q_matrix.shape != (n, n) or not np.isfinite(q_matrix).all() or not np.allclose(q_matrix, q_matrix.T):
        msg = f"black_litterman: prior_covariance must be a finite symmetric {n} x {n} matrix"
        raise ValueError(msg)
    if views is None:
        if view_returns is not None or view_covariance is not None:
            msg = "black_litterman: view_returns and view_covariance need views"
            raise ValueError(msg)
        return MeanEstimate(pi, names, target=pi)
    b = _views_matrix(views, names)
    k = b.shape[0]
    if view_returns is None or view_covariance is None:
        msg = "black_litterman: views need view_returns and view_covariance"
        raise ValueError(msg)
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
    try:
        m = np.linalg.solve(b @ q_matrix @ b.T + v, b @ q_matrix).T
    except np.linalg.LinAlgError:
        msg = "black_litterman: B Q B' + V is singular (are two views identical and both certain?)"
        raise ValueError(msg) from None
    return MeanEstimate(pi + m @ (q - b @ pi), names, target=pi)
