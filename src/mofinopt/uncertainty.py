# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Uncertainty sets for expected returns, used as ``uncertainty.Box(0.01)`` etc.

Robust optimisation (MOSEK Portfolio Cookbook, chapter 10) treats the expected
returns as unknown within a set around the estimate ``mu0`` and plans for the worst
case in that set. Pass a set as ``uncertainty=`` to an objective that uses expected
returns (``objective.MaximizeReturn``, ``objective.MeanVariance``,
``objective.MeanVolatility``) or to ``constraint.MinReturn``, and the worst-case
return ``min over mu in U of mu' w`` replaces the nominal ``mu0' w``:

- :class:`Box`: ``|mu_i - mu0_i| <= radius_i``, worst case ``mu0' w - radius' |w|``
  (eq. 10.8);
- :class:`Ellipsoid`: ``(mu - mu0)' Q^-1 (mu - mu0) <= radius^2``, worst case
  ``mu0' w - radius * sqrt(w' Q w)`` (eq. 10.2).

A zero radius gives back the nominal problem. ``Box.estimate(returns, confidence)`` and
``Ellipsoid.estimate(returns, confidence)`` size a set from a returns history, around its
sample mean, so that it holds the true mean with the stated confidence (section 10.4).
A cash position is risk-free: its rate is not uncertain. The result's ``expected_return`` stays the nominal ``mu0' w``.

>>> from mofinopt import uncertainty
>>> uncertainty.Box(0.01)
Box(radius=0.01)
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Hashable, Iterable
from dataclasses import dataclass, field, fields
from typing import TYPE_CHECKING, Any, cast

import mosek.fusion as mf
import numpy as np
from numpy.typing import ArrayLike, NDArray

from mofinopt._bounds import check_non_negative
from mofinopt._linalg import psd_factor
from mofinopt._problem import check_labels, labels
from mofinopt._stats import chi2_quantile

if TYPE_CHECKING:
    from mofinopt._problem import Labels, Problem, Vector

__all__ = ["Box", "Ellipsoid", "UncertaintySet"]


class UncertaintySet(ABC):
    """A set of expected-return vectors around the estimate; build one with the names in this module.

    >>> from mofinopt import uncertainty
    >>> isinstance(uncertainty.Box(0.01), uncertainty.UncertaintySet)
    True
    >>> isinstance(uncertainty.Ellipsoid([[0.04, 0.01], [0.01, 0.09]], radius=0.1), uncertainty.UncertaintySet)
    True
    """

    @abstractmethod
    def _shortfall(self, problem: Problem) -> mf.Expression:
        """Return a scalar bound on ``max over mu in U of (mu0 - mu)' w`` (adding variables as needed)."""


@dataclass(frozen=True, eq=False)
class Box(UncertaintySet):
    """Each expected return is off by at most ``radius_i``: ``|mu_i - mu0_i| <= radius_i``.

    The worst-case return is ``mu0' w - radius' |w|`` (MOSEK Portfolio Cookbook,
    section 10.3.2): every long position earns its lowest return and every short
    position its highest. It is linear, through ``|w|``. ``radius`` is one number for
    every asset or per asset (a mapping matched by label, every asset required, or an
    array in asset order), in the units of the expected returns.
    """

    radius: float | Vector

    def __post_init__(self) -> None:
        """Require finite, non-negative radii."""
        check_non_negative("Box: radius", self.radius)

    @classmethod
    def estimate(
        cls,
        returns: ArrayLike,
        confidence: float = 0.95,
        *,
        assets: Iterable[Hashable] | None = None,
        bootstrap: int | None = None,
        seed: int | None = None,
    ) -> Box:
        """The box around the sample mean of ``returns`` that holds each true mean with ``confidence``.

        Under normality the sample mean of asset ``i`` is off by at most ``z * s_i /
        sqrt(T)`` with probability ``confidence``, ``z`` the normal quantile at ``(1 +
        confidence) / 2`` and ``s_i`` the sample volatility (MOSEK Portfolio Cookbook,
        section 10.4). Each asset is covered at ``confidence`` on its own, not all of
        them together. With ``bootstrap=`` a number of resamples (seeded by ``seed``),
        each radius is the ``confidence`` quantile of ``|resampled mean - mean|``
        instead. Use the sample mean ``returns.mean(axis=0)`` as the expected returns.

        ``returns`` is a ``T x n`` table, one row per period. ``assets`` labels the
        columns (a ``pd.DataFrame`` lends its own); with labels the radii are an
        ``{asset: radius}`` mapping, without them an array in column order.

        >>> import numpy as np
        >>> from mofinopt import uncertainty
        >>> returns = np.random.default_rng(0).normal(0.01, 0.05, size=(100, 2))
        >>> box = uncertainty.Box.estimate(returns, 0.95)
        >>> np.round(box.radius, 4).tolist()
        [0.0096, 0.0093]
        """
        x, names = _returns_table(returns, assets, "Box.estimate")
        level = _level("Box.estimate", confidence)
        periods = x.shape[0]
        if bootstrap is None:
            z = math.sqrt(chi2_quantile(level, 1))
            radius = z * x.std(axis=0, ddof=1) / math.sqrt(periods)
        else:
            gaps = np.abs(_resampled_means(x, bootstrap, seed) - x.mean(axis=0))
            radius = np.quantile(gaps, level, axis=0)
        if names is None:
            return cls(radius)
        return cls(dict(zip(names, radius.tolist(), strict=True)))

    def _shortfall(self, problem: Problem) -> mf.Expression:
        """Return ``radius' z`` with ``z >= |w|``."""
        return mf.Expr.dot(problem.per_asset(self.radius, "Box.radius"), problem.gross())


@dataclass(frozen=True, eq=False)
class Ellipsoid(UncertaintySet):
    """Expected returns within an ellipsoid: ``(mu - mu0)' Q^-1 (mu - mu0) <= radius^2``.

    The worst-case return is ``mu0' w - radius * sqrt(w' Q w)`` (MOSEK Portfolio
    Cookbook, eq. 10.2), a quadratic cone. ``covariance`` is the ``n x n`` shape
    matrix ``Q``, symmetric positive semi-definite; the covariance of the estimate
    ``mu0`` (``Sigma / T`` for a sample mean over ``T`` periods) makes ``radius`` a
    number of standard errors. ``assets`` labels its rows and columns and is matched
    against the risk model's assets (every asset required); without it they are taken
    in the risk model's order.

    With ``Q`` the risk model's own covariance the robustness term is a volatility
    penalty: ``MeanVolatility(mu, delta, uncertainty=Ellipsoid(Sigma, gamma))`` is
    ``MeanVolatility(mu, delta + gamma)``.
    """

    covariance: ArrayLike = field(repr=False)
    radius: float = 1.0
    assets: Iterable[Hashable] | None = None
    _factor: NDArray[np.float64] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Require a square, symmetric PSD matrix, a finite non-negative radius and unique labels."""
        q = np.asarray(self.covariance, dtype=np.float64)
        if q.ndim != 2 or q.shape[0] != q.shape[1] or q.shape[0] == 0:
            msg = f"Ellipsoid: covariance must be a non-empty square matrix, got shape {q.shape}"
            raise ValueError(msg)
        if not np.isfinite(q).all():
            msg = "Ellipsoid: covariance must be finite"
            raise ValueError(msg)
        if not (self.radius >= 0 and math.isfinite(self.radius)):
            msg = "Ellipsoid: radius must be finite and non-negative"
            raise ValueError(msg)
        object.__setattr__(self, "covariance", q)
        object.__setattr__(self, "_factor", psd_factor(q, "Ellipsoid: covariance"))
        if self.assets is not None:
            object.__setattr__(self, "assets", labels(self.assets, q.shape[0], "Ellipsoid: asset"))

    @classmethod
    def estimate(
        cls,
        returns: ArrayLike,
        confidence: float = 0.95,
        *,
        assets: Iterable[Hashable] | None = None,
        bootstrap: int | None = None,
        seed: int | None = None,
    ) -> Ellipsoid:
        """The ellipsoid around the sample mean of ``returns`` that holds the true mean with ``confidence``.

        The shape is the covariance of the sample mean, ``Q = S / T`` (``S`` the sample
        covariance over ``T`` periods), and under normality ``(m - mu)' Q^-1 (m - mu)``
        is chi-square with ``n`` degrees of freedom, so the radius is the square root of
        its ``confidence`` quantile (MOSEK Portfolio Cookbook, section 10.4). ``S`` is
        estimated, so for few periods the exact set (Hotelling's ``T^2``) is a little
        larger. With ``bootstrap=`` a number of resamples (seeded by ``seed``), the
        radius is the ``confidence`` quantile of the resampled means' distances from
        the mean in that metric instead. Use the sample mean ``returns.mean(axis=0)``
        as the expected returns.

        ``returns`` is a ``T x n`` table, one row per period. ``assets`` labels the
        columns (a ``pd.DataFrame`` lends its own) and is matched against the risk
        model's assets; without labels the columns are taken in its order.

        >>> import numpy as np
        >>> from mofinopt import uncertainty
        >>> returns = np.random.default_rng(0).normal(0.01, 0.05, size=(100, 2))
        >>> round(uncertainty.Ellipsoid.estimate(returns, 0.95).radius, 4)
        2.4477
        """
        x, names = _returns_table(returns, assets, "Ellipsoid.estimate")
        level = _level("Ellipsoid.estimate", confidence)
        periods, n = x.shape
        q = np.cov(x, rowvar=False, ddof=1).reshape(n, n) / periods
        if bootstrap is None:
            radius = math.sqrt(chi2_quantile(level, n))
        else:
            gaps = _resampled_means(x, bootstrap, seed) - x.mean(axis=0)
            distances = np.sqrt(np.einsum("bi,ij,bj->b", gaps, np.linalg.pinv(q), gaps))
            radius = float(np.quantile(distances, level))
        return cls(q, radius, assets=names)

    def _ordered_factor(self, problem: Problem) -> NDArray[np.float64]:
        """``G`` with ``Q = G G'``, its rows in the risk model's asset order."""
        g = self._factor
        n = len(problem.assets)
        if self.assets is None:
            if g.shape[0] != n:
                msg = f"Ellipsoid: covariance must have one row per asset ({n}), got {g.shape[0]}"
                raise ValueError(msg)
            return g
        given = cast("Labels", self.assets)
        check_labels(given, problem.assets, "Ellipsoid.assets")
        row = {label: index for index, label in enumerate(given)}
        return g[[row[asset] for asset in problem.assets]]

    def _shortfall(self, problem: Problem) -> mf.Expression:
        """Return ``radius * t`` with ``t >= ||G' w||``."""
        g = self._ordered_factor(problem)
        return mf.Expr.mul(float(self.radius), problem.norm(mf.Expr.mul(mf.Matrix.dense(g.T), problem.weights)))


def _returns_table(
    returns: ArrayLike, assets: Iterable[Hashable] | None, who: str
) -> tuple[NDArray[np.float64], tuple[Hashable, ...] | None]:
    """A finite ``T x n`` returns table (``T >= 2``) and its column labels, ``None`` if it has none."""
    if assets is None and hasattr(returns, "columns"):
        assets = list(cast("Any", returns).columns)
    x = np.asarray(returns, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 1:
        msg = f"{who}: returns must be a T x n matrix with T >= 2 periods and n >= 1 assets, got shape {x.shape}"
        raise ValueError(msg)
    if not np.isfinite(x).all():
        msg = f"{who}: returns must be finite"
        raise ValueError(msg)
    return x, None if assets is None else labels(assets, x.shape[1], f"{who}: asset")


def _level(who: str, confidence: float) -> float:
    """Require a confidence level strictly between 0 and 1."""
    if not 0 < confidence < 1:
        msg = f"{who}: confidence must be between 0 and 1, got {confidence!r}"
        raise ValueError(msg)
    return float(confidence)


def _resampled_means(x: NDArray[np.float64], bootstrap: int, seed: int | None) -> NDArray[np.float64]:
    """The column means of ``bootstrap`` resamples of the rows of ``x``, drawn with replacement."""
    if isinstance(bootstrap, bool) or not isinstance(bootstrap, int) or bootstrap < 1:
        msg = f"bootstrap must be a positive number of resamples, got {bootstrap!r}"
        raise ValueError(msg)
    rows = np.random.default_rng(seed).integers(0, x.shape[0], size=(bootstrap, x.shape[0]))
    return x[rows].mean(axis=1)


def _check_uncertainty(who: str, value: object) -> None:
    """Require ``value`` to be ``None`` or an uncertainty set from this module."""
    if value is not None and not isinstance(value, UncertaintySet):
        msg = f"{who}: uncertainty must be a set from mofinopt.uncertainty (or None), got {type(value).__name__}"
        raise TypeError(msg)


def _worst_case_return(problem: Problem, mu: NDArray[np.float64], uncertainty: UncertaintySet | None) -> mf.Expression:
    """``mu' w`` (plus the cash return), less the worst-case shortfall if there is an uncertainty set."""
    nominal = problem.expected_return(mu)
    return nominal if uncertainty is None else mf.Expr.sub(nominal, uncertainty._shortfall(problem))


def _repr(self: object) -> str:
    """Dataclass-style repr that leaves out ``uncertainty=None``, so nominal objectives print as before."""
    shown = [
        f"{f.name}={getattr(self, f.name)!r}"
        for f in fields(cast("Any", self))
        if f.repr and not (f.name == "uncertainty" and getattr(self, f.name) is None)
    ]
    return f"{type(self).__name__}({', '.join(shown)})"
