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

A zero radius gives back the nominal problem. A cash position is risk-free: its rate
is not uncertain. The result's ``expected_return`` stays the nominal ``mu0' w``.

>>> from pymosek import uncertainty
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

from pymosek._bounds import check_non_negative
from pymosek._linalg import psd_factor
from pymosek._problem import check_labels, labels

if TYPE_CHECKING:
    from pymosek._problem import Labels, Problem, Vector


class UncertaintySet(ABC):
    """A set of expected-return vectors around the estimate; build one with the names in this module."""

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


def _check_uncertainty(who: str, value: object) -> None:
    """Require ``value`` to be ``None`` or an uncertainty set from this module."""
    if value is not None and not isinstance(value, UncertaintySet):
        msg = f"{who}: uncertainty must be a set from pymosek.uncertainty (or None), got {type(value).__name__}"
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
