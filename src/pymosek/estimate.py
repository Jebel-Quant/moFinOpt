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

``nearest_psd(matrix)`` repairs a covariance or correlation matrix that is not positive
semi-definite, for example one assembled from pairwise estimates.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from typing import TYPE_CHECKING, cast

import numpy as np

from pymosek._problem import labels
from pymosek.risk import FactorRiskModel, SampleCovariance

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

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


#: Iteration cap of the alternating projections in :func:`nearest_psd` (correlation mode).
_MAX_ITERATIONS = 10_000
#: Relative change below which the alternating projections stop.
_TOLERANCE = 1e-14


def _psd_part(matrix: NDArray[np.float64]) -> NDArray[np.float64]:
    """Nearest PSD matrix to a symmetric ``matrix``: clip its negative eigenvalues to zero."""
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    return (eigenvectors * np.clip(eigenvalues, 0.0, None)) @ eigenvectors.T


def nearest_psd(matrix: ArrayLike, *, correlation: bool = False) -> NDArray[np.float64]:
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

    Returns:
        The repaired matrix, symmetric and positive semi-definite.

    Raises:
        ValueError: If ``matrix`` is not a finite square matrix, or the alternating
            projections do not converge.

    """
    a = np.asarray(matrix, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or a.shape[0] == 0:
        msg = f"nearest_psd: matrix must be square and non-empty, got shape {a.shape}"
        raise ValueError(msg)
    if not np.all(np.isfinite(a)):
        msg = "nearest_psd: matrix contains NaN or infinite values"
        raise ValueError(msg)
    a = (a + a.T) / 2
    is_psd = float(np.linalg.eigvalsh(a)[0]) >= 0.0
    if not correlation:
        return a if is_psd else _psd_part(a)
    if is_psd and np.all(np.diag(a) == 1.0):
        return a
    y, correction = a, np.zeros_like(a)
    for _ in range(_MAX_ITERATIONS):
        r = y - correction
        x = _psd_part(r)
        correction = x - r
        y_next = x.copy()
        np.fill_diagonal(y_next, 1.0)
        size = np.linalg.norm(y_next)
        done = np.linalg.norm(y_next - y) <= _TOLERANCE * size and np.linalg.norm(y_next - x) <= _TOLERANCE * size
        y = y_next
        if done:
            # x is PSD and its diagonal is within the tolerance of one; rescaling it
            # gives an exact unit diagonal and keeps it PSD.
            scale = np.sqrt(np.diag(x))
            return x / np.outer(scale, scale)
    msg = f"nearest_psd: the alternating projections did not converge in {_MAX_ITERATIONS} iterations"
    raise ValueError(msg)
