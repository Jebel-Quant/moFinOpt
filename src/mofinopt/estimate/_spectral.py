# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Eigenvalue methods: ``nearest_psd``, ``nonlinear_shrinkage``, ``denoise`` and ``condition_regularized``."""

from __future__ import annotations

import itertools
from collections.abc import Hashable, Iterable
from typing import TYPE_CHECKING

import numpy as np

from mofinopt.risk import SampleCovariance

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray


#: The shrinkage targets ``ledoit_wolf`` accepts.
from mofinopt.estimate._covariance import returns_table, sample_covariance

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
    >>> from mofinopt import estimate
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
    a = _square(matrix)
    floor = _check_min_eigenvalue(min_eigenvalue, correlation)
    a = (a + a.T) / 2
    is_psd = float(np.linalg.eigvalsh(a)[0]) >= floor
    if not correlation:
        return a if is_psd else _psd_part(a, floor)
    if is_psd and np.all(np.diag(a) == 1.0):
        return a
    return _nearest_correlation(a, floor)


def _square(matrix: ArrayLike) -> NDArray[np.float64]:
    """``matrix`` as a finite, square, non-empty array."""
    a = np.asarray(matrix, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or a.shape[0] == 0:
        msg = f"nearest_psd: matrix must be square and non-empty, got shape {a.shape}"
        raise ValueError(msg)
    if not np.all(np.isfinite(a)):
        msg = "nearest_psd: matrix contains NaN or infinite values"
        raise ValueError(msg)
    return a


def _nearest_correlation(a: NDArray[np.float64], floor: float) -> NDArray[np.float64]:
    """Higham's alternating projections with Dykstra's correction, eigenvalues at least ``floor``."""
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

    The estimate is better conditioned than the sample covariance:

    >>> import numpy as np
    >>> from mofinopt import estimate
    >>> returns = np.random.default_rng(0).normal(0.0, 0.01, size=(30, 5))
    >>> shrunk = estimate.nonlinear_shrinkage(returns).covariance()
    >>> bool(np.linalg.cond(shrunk) < np.linalg.cond(np.cov(returns.T)))
    True
    >>> estimate.nonlinear_shrinkage(returns[:10])
    Traceback (most recent call last):
        ...
    ValueError: nonlinear_shrinkage: needs at least 13 periods, got 10

    Raises:
        ValueError: As :func:`sample`, or if there are fewer than 13 periods (the
            kernel needs ``T - 1 >= 12``).

    """
    x, names = returns_table(returns, assets)
    t = x.shape[0] - 1
    if t < _MIN_DEGREES_OF_FREEDOM:
        msg = f"nonlinear_shrinkage: needs at least {_MIN_DEGREES_OF_FREEDOM + 1} periods, got {x.shape[0]}"
        raise ValueError(msg)
    s = sample_covariance(x, ddof=1)
    eigenvalues, eigenvectors = np.linalg.eigh(s)  # ascending
    shrunk = _analytical_shrinkage(eigenvalues, x.shape[1], t)
    estimate = (eigenvectors * shrunk) @ eigenvectors.T
    return SampleCovariance((estimate + estimate.T) / 2, assets=names)


def clip_eigenvalues(correlation: NDArray[np.float64], edge: float) -> NDArray[np.float64]:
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

    Every asset keeps its sample variance:

    >>> import numpy as np
    >>> from mofinopt import estimate
    >>> returns = np.random.default_rng(0).normal(0.0, 0.01, size=(50, 4))
    >>> model = estimate.denoise(returns)
    >>> bool(np.allclose(np.diag(model.covariance()), returns.var(axis=0, ddof=1)))
    True

    Raises:
        ValueError: As :func:`sample`, or if an asset has zero sample variance.

    """
    x, names = returns_table(returns, assets)
    s = sample_covariance(x, ddof=1)
    volatility = np.sqrt(np.diag(s))
    if np.any(volatility == 0.0):
        msg = "denoise: every asset needs a positive sample variance"
        raise ValueError(msg)
    correlation = s / np.outer(volatility, volatility)
    t, n = x.shape
    cleaned = clip_eigenvalues(correlation, (1.0 + np.sqrt(n / t)) ** 2)
    if cleaned is correlation:
        return SampleCovariance(s, assets=names)
    scale = np.sqrt(np.diag(cleaned))
    cleaned = cleaned / np.outer(scale, scale)
    return SampleCovariance(cleaned * np.outer(volatility, volatility), assets=names)


class ConditionedCovariance(SampleCovariance):
    """A covariance whose condition number is at most ``max_condition``.

    Made by :func:`condition_regularized`. It is a :class:`~mofinopt.risk.SampleCovariance`
    with the bound and the eigenvalue interval it was clipped to attached.

    >>> from mofinopt import estimate
    >>> returns = [[0.01, 0.03], [-0.02, 0.01], [0.02, -0.06], [0.00, 0.04]]
    >>> model = estimate.condition_regularized(returns, max_condition=4.0, assets=["a", "b"])
    >>> model.max_condition
    4.0
    >>> lower, upper = model.eigenvalue_bounds
    >>> round(upper / lower, 6)
    4.0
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
    >>> from mofinopt import estimate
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
    x, names = returns_table(returns, assets)
    kappa = float(max_condition)
    if not np.isfinite(kappa) or kappa < 1.0:
        msg = f"condition_regularized: max_condition must be finite and at least 1, got {max_condition!r}"
        raise ValueError(msg)
    s = sample_covariance(x, ddof=1)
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


def _correlation(x: NDArray[np.float64], who: str) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The sample volatilities (``ddof=1``) and correlation of ``x``; every asset must vary."""
    s = sample_covariance(x, ddof=1)
    volatility = np.sqrt(np.diag(s))
    if np.any(volatility == 0.0):
        msg = f"{who}: every asset needs a positive sample variance"
        raise ValueError(msg)
    return volatility, s / np.outer(volatility, volatility)


def detone(returns: ArrayLike, components: int = 1, assets: Iterable[Hashable] | None = None) -> SampleCovariance:
    """Remove the market mode: the ``components`` largest eigenvalues of the sample correlation.

    The largest eigenvector of a correlation matrix is usually the market, which moves
    every asset together and drowns out the structure below it. Detoning sets the
    ``components`` largest eigenvalues to zero, rescales the result to a unit diagonal
    and turns it back into a covariance with the sample volatilities (Lopez de Prado,
    *Machine Learning for Asset Managers*, 2020, section 2.6). Every asset keeps its
    sample variance.

    The result is singular: it has exactly ``components`` zero eigenvalues, so it suits
    clustering and diagnostics, and a minimum-variance portfolio would load on the
    removed directions for free. To optimise against it, raise its eigenvalues first
    with :func:`nearest_psd` and ``min_eigenvalue``. With ``components=0`` it is the
    sample covariance.

    One of the three eigenvalues is now zero:

    >>> import numpy as np
    >>> from mofinopt import estimate
    >>> returns = np.random.default_rng(0).normal(0.0, 0.01, size=(50, 3))
    >>> model = estimate.detone(returns, components=1)
    >>> int(np.linalg.matrix_rank(model.covariance()))
    2

    Args:
        returns: ``T x n`` returns.
        components: How many of the largest eigenvalues to remove, from 0 to ``n - 1``.
        assets: Labels for the columns; see the module docstring.

    Raises:
        ValueError: As :func:`sample`, if an asset has zero sample variance, or if
            ``components`` is not an integer from 0 to ``n - 1``.

    """
    x, names = returns_table(returns, assets)
    n = x.shape[1]
    if isinstance(components, bool) or not isinstance(components, int | np.integer) or not 0 <= components < n:
        msg = f"detone: components must be an integer from 0 to n - 1 = {n - 1}, got {components!r}"
        raise ValueError(msg)
    volatility, correlation = _correlation(x, "detone")
    if components:
        eigenvalues, eigenvectors = np.linalg.eigh(correlation)  # ascending
        eigenvalues[n - components :] = 0.0
        correlation = (eigenvectors * eigenvalues) @ eigenvectors.T
        scale = np.sqrt(np.diag(correlation))
        correlation = correlation / np.outer(scale, scale)
        correlation = (correlation + correlation.T) / 2
    return SampleCovariance(correlation * np.outer(volatility, volatility), assets=names)


def gerber(returns: ArrayLike, threshold: float = 0.5, assets: Iterable[Hashable] | None = None) -> SampleCovariance:
    """Gerber covariance: correlations from co-movements beyond ``threshold`` standard deviations.

    A return counts as a move when it is at least ``threshold`` times its asset's
    standard deviation away from zero, up or down; smaller returns are noise and
    ignored. For a pair of assets, a period where both move the same way is concordant
    and one where they move opposite ways discordant. The Gerber statistic is

    ``g_ij = (concordant - discordant) / (T - neither)``,

    where ``neither`` counts the periods in which neither asset moves (Gerber, Markowitz,
    Ernst, Miao, Javid and Sargen, *The Gerber statistic: a robust co-movement measure
    for portfolio optimization*, J. Portfolio Management 48(3), 2022). In matrix form it
    is ``M'M`` divided elementwise by the periods in which either asset moves, with
    ``M`` the ``T x n`` matrix of +1 (up), -1 (down) and 0, and it is positive
    semi-definite. An asset that never moves (possible above ``threshold = 1``) gets
    zero correlation with every other. The thresholds use the population standard deviation, as in the
    paper and in skfolio's ``GerberCovariance``; the covariance is the statistic scaled
    by the sample volatilities, so every asset keeps its sample variance, and scaling
    an asset's returns scales only its row and column.

    Both assets move up together once and down together once, and never in opposite directions,
    so their correlation is one:

    >>> import numpy as np
    >>> from mofinopt import estimate
    >>> model = estimate.gerber([[0.03, 0.02], [-0.03, -0.01], [0.00, 0.00]], assets=["a", "b"])
    >>> volatility = np.sqrt(np.diag(model.covariance()))
    >>> (model.covariance() / np.outer(volatility, volatility)).round(3)
    array([[1., 1.],
           [1., 1.]])

    Args:
        returns: ``T x n`` returns.
        threshold: The move threshold in standard deviations; positive and finite.
        assets: Labels for the columns; see the module docstring.

    Raises:
        ValueError: As :func:`sample`, if an asset has zero sample variance, or if
            ``threshold`` is not positive and finite.

    """
    if isinstance(threshold, bool) or not 0 < threshold < np.inf:
        msg = f"gerber: threshold must be positive and finite, got {threshold!r}"
        raise ValueError(msg)
    x, names = returns_table(returns, assets)
    volatility, _ = _correlation(x, "gerber")
    limit = threshold * x.std(axis=0)
    moves = (x >= limit).astype(np.float64) - (x <= -limit).astype(np.float64)  # +1 up, -1 down, 0 neither
    beyond = np.abs(moves)
    either = x.shape[0] - (1.0 - beyond).T @ (1.0 - beyond)  # periods in which at least one moves
    # An asset that never moves (possible above threshold 1) is uncorrelated with the rest.
    statistic = np.divide(moves.T @ moves, either, out=np.zeros_like(either), where=either > 0)
    np.fill_diagonal(statistic, 1.0)
    return SampleCovariance(statistic * np.outer(volatility, volatility), assets=names)
