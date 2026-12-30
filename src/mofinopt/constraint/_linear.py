# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Linear rows on the weights: expected return, beta, groups and general matrices."""

from __future__ import annotations

import math
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, cast

import mosek.fusion as mf
import numpy as np

from mofinopt._bounds import Bound, bounded, check_bound, is_real
from mofinopt._constraint import Constraint
from mofinopt._problem import Labels, as_dict, check_labels, is_mapping, labels
from mofinopt._worst_case import check_uncertainty, nominal_repr, worst_case_return

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

    from mofinopt._problem import Problem, Vector
    from mofinopt.uncertainty import UncertaintySet


@dataclass(frozen=True, eq=False, repr=False)
class MinReturn(Constraint):
    """Expected return ``mu' w`` is at least ``target``.

    ``expected_returns`` is a mapping from asset to expected return (matched by label),
    or an array in asset order. With :class:`~mofinopt.constraint.Cash` the cash earns
    its rate here too. Paired with ``objective.MinimizeRisk()`` it gives the
    minimum-risk portfolio for a target return (MOSEK Portfolio Cookbook, eq. 2.1).

    With ``uncertainty=`` (a set from :mod:`mofinopt.uncertainty`) the worst-case
    return over that set must reach the target (Cookbook, eq. 10.9).
    """

    expected_returns: Vector
    target: float
    uncertainty: UncertaintySet | None = None

    __repr__ = nominal_repr

    def __post_init__(self) -> None:
        """Require a finite target and an uncertainty set or ``None``."""
        if not math.isfinite(self.target):
            msg = "MinReturn: target must be finite"
            raise ValueError(msg)
        check_uncertainty("MinReturn", self.uncertainty)

    _homogeneous: ClassVar[bool] = True

    def _apply(self, problem: Problem) -> None:
        """Add ``mu' w (+ rate * cash) - shortfall >= target``."""
        mu = problem.align(self.expected_returns, "MinReturn.expected_returns", finite=True)
        wc_return = worst_case_return(problem, mu, self.uncertainty)
        # Without uncertainty the return is linear in the weights, with gradient mu.
        rows = mu[None, :]
        gradient = None if self.uncertainty is not None else (lambda _: rows)
        problem.constrain(wc_return, ">=", float(self.target), gradient=gradient)


@dataclass(frozen=True, eq=False)
class BetaBounds(Constraint):
    """Bounds on the portfolio beta ``beta' w``, either side ``None`` for open.

    ``beta`` holds each asset's beta to the benchmark: a mapping from asset to beta
    (every asset required) or an array in asset order. The cookbook's active beta
    bounds ``l <= beta' w - 1 <= u`` (section 7.3, eq. 7.7) are
    ``BetaBounds(beta, lower=1 + l, upper=1 + u)``. With a cash position the cash has
    beta zero.
    """

    beta: Vector
    lower: float | None = None
    upper: float | None = None

    def __post_init__(self) -> None:
        """Require finite betas and a valid ``(lower, upper)`` pair."""
        check_bound("BetaBounds", (self.lower, self.upper))
        raw = list(as_dict(self.beta).values()) if is_mapping(self.beta) else self.beta
        array = np.asarray(raw, dtype=np.float64)
        if array.ndim != 1 or array.size == 0 or not np.isfinite(array).all():
            msg = "BetaBounds: beta must be a non-empty, finite vector"
            raise ValueError(msg)

    _homogeneous: ClassVar[bool] = True

    def _apply(self, problem: Problem) -> None:
        """Add ``lower <= beta' w <= upper``."""
        beta = problem.align(self.beta, "BetaBounds.beta")
        bounded(problem, mf.Expr.dot(beta, problem.weights), (self.lower, self.upper), gradient=beta)


def _is_missing(group: object) -> bool:
    """True for "no group": ``None`` or a float NaN."""
    return group is None or (isinstance(group, float) and math.isnan(group))


@dataclass(frozen=True, eq=False)
class GroupLimits(Constraint):
    """Limits on the summed weight of asset groups (sectors, countries, ...).

    ``groups`` maps each asset to its group: a mapping ``{asset: group}``, or a
    sequence in asset order. Assets may be left out of the mapping, or given ``None``
    in the sequence. ``bounds`` maps a group to ``(lower, upper)``, either side
    ``None`` for open, e.g.
    ``GroupLimits({"AAPL": "Tech", "XOM": "Energy"}, {"Tech": (None, 0.30), "Energy": (0, 0)})``.

    >>> from mofinopt import constraint
    >>> sectors = {"AAPL": "Tech", "MSFT": "Tech", "XOM": "Energy"}
    >>> limits = constraint.GroupLimits(sectors, {"Tech": (None, 0.30), "Energy": (0.05, 0.20)})
    >>> constraint.GroupLimits(sectors, {"Utilities": (None, 0.10)})
    Traceback (most recent call last):
        ...
    ValueError: GroupLimits: group 'Utilities' has no assets
    """

    groups: Mapping[Hashable, Hashable] | Sequence[Hashable]
    bounds: Mapping[Hashable, Bound] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate every bound and that each bounded group exists."""
        if not self.bounds:
            msg = "GroupLimits: bounds must name at least one group"
            raise ValueError(msg)
        values = as_dict(self.groups).values() if is_mapping(self.groups) else self.groups
        known = {group for group in values if not _is_missing(group)}
        for group, bound in self.bounds.items():
            if group not in known:
                msg = f"GroupLimits: group {group!r} has no assets"
                raise ValueError(msg)
            check_bound(f"GroupLimits[{group!r}]", bound)

    def _membership(self, problem: Problem) -> list[Hashable]:
        """Return each asset's group, ordered like the problem's assets (``None`` if none)."""
        if is_mapping(self.groups):
            mapping = as_dict(self.groups)
            known = set(problem.assets)
            extra = [asset for asset in mapping if asset not in known]
            if extra:
                msg = f"GroupLimits: groups name unknown assets {extra}"
                raise ValueError(msg)
            return [mapping.get(asset) for asset in problem.assets]
        membership = list(self.groups)
        if len(membership) != len(problem.assets):
            msg = f"GroupLimits: groups must have one entry per asset ({len(problem.assets)})"
            raise ValueError(msg)
        return membership

    _homogeneous: ClassVar[bool] = True

    def _apply(self, problem: Problem) -> None:
        """Add ``lower <= sum(w[group]) <= upper`` for every bounded group."""
        membership = self._membership(problem)
        for group, bound in self.bounds.items():
            members = [i for i, member in enumerate(membership) if not _is_missing(member) and member == group]
            indicator = np.zeros(len(problem.assets))
            indicator[members] = 1.0
            bounded(problem, mf.Expr.sum(problem.weights.pick(members)), bound, label=group, gradient=indicator)


def _row_matrix(rows: ArrayLike) -> NDArray[np.float64]:
    """``rows`` as a finite, non-empty ``k x n`` matrix; a 1-D array is a single row."""
    matrix = np.asarray(rows, dtype=np.float64)
    if matrix.ndim == 1:
        matrix = matrix[None, :]
    if matrix.ndim != 2 or 0 in matrix.shape:
        msg = f"LinearConstraints: A must be a non-empty k x n matrix, got shape {matrix.shape}"
        raise ValueError(msg)
    if not np.isfinite(matrix).all():
        msg = "LinearConstraints: A must be finite"
        raise ValueError(msg)
    return matrix


def _row_bound(value: object, rows: int, name: str) -> float | tuple[float, ...] | None:
    """A ``LinearConstraints`` bound as ``None``, a float, or one float per row; NaN is refused."""
    if value is None:
        return None
    if is_real(value):
        bound = float(value)
        if math.isnan(bound):
            msg = f"LinearConstraints: {name} must not be NaN"
            raise ValueError(msg)
        return bound
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (rows,):
        msg = f"LinearConstraints: {name} must be a number or have one entry per row ({rows}), got shape {array.shape}"
        raise ValueError(msg)
    if np.isnan(array).any():
        msg = f"LinearConstraints: {name} must not be NaN"
        raise ValueError(msg)
    return tuple(float(entry) for entry in array)


def _check_row_bounds(
    lower: float | tuple[float, ...] | None, upper: float | tuple[float, ...] | None, rows: int
) -> None:
    """Refuse bounds no portfolio can meet: an infinite one on the wrong side, or ``lower > upper`` in a row."""
    low = np.full(rows, -np.inf if lower is None else lower)
    high = np.full(rows, np.inf if upper is None else upper)
    if np.any(low == np.inf) or np.any(high == -np.inf):
        msg = "LinearConstraints: a lower bound of +inf or an upper bound of -inf can never hold"
        raise ValueError(msg)
    if np.any(low > high):
        row = int(np.argmax(low > high))
        msg = f"LinearConstraints: row {row}: lower bound {low[row]} exceeds upper bound {high[row]}"
        raise ValueError(msg)


def _frame_labels(
    rows: ArrayLike, names: Iterable[Hashable] | None, assets: Iterable[Hashable] | None
) -> tuple[Iterable[Hashable] | None, Iterable[Hashable] | None]:
    """The row names and assets; a DataFrame lends its index and columns for those not given."""
    if not hasattr(rows, "columns"):
        return names, assets
    frame = cast(Any, rows)
    return list(frame.index) if names is None else names, list(frame.columns) if assets is None else assets


@dataclass(frozen=True, eq=False)
class LinearConstraints(Constraint):
    """General linear rows on the weights: ``lower <= A w <= upper``.

    ``A`` is a ``k x n`` matrix, one row per constraint (a 1-D array is a single row),
    with its columns labelled by ``assets`` and matched against the risk model's assets
    (every asset required); without labels the columns are taken in the risk model's
    order. A ``pd.DataFrame`` lends its columns as ``assets`` and its index as ``names``.
    ``lower`` and ``upper`` are a number for every row or one entry per row; ``None``
    or an infinite entry leaves that side open, and ``lower == upper`` makes the row an
    equality. ``names`` label the rows (default ``0 .. k-1``): shadow prices are a
    ``{name: price}`` dict. With a cash position the cash is not in ``A w``.

    Regulatory ratios, a carbon budget ``q' w <= Q``, or dense overlapping groups:
    ``LinearConstraints([[1, 1, 0], [0, 1, 1]], upper=0.6, names=["ab", "bc"])``.
    :class:`GroupLimits` and :class:`BetaBounds` are special cases.

    >>> from mofinopt import constraint
    >>> carbon = [[120.0, 40.0, 300.0]]
    >>> constraint.LinearConstraints(carbon, upper=150.0, names=["carbon"])
    LinearConstraints(lower=None, upper=150.0, names=('carbon',))
    >>> constraint.LinearConstraints(carbon, lower=200.0, upper=150.0)
    Traceback (most recent call last):
        ...
    ValueError: LinearConstraints: row 0: lower bound 200.0 exceeds upper bound 150.0
    """

    A: ArrayLike = field(repr=False)
    lower: float | ArrayLike | None = None
    upper: float | ArrayLike | None = None
    names: Iterable[Hashable] | None = None
    assets: Iterable[Hashable] | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        """Require a finite, non-empty ``A``, bounds per row with ``lower <= upper``, and unique labels."""
        matrix = _row_matrix(self.A)
        if self.lower is None and self.upper is None:
            msg = "LinearConstraints: give lower, upper, or both"
            raise ValueError(msg)
        rows, columns = matrix.shape
        lower = _row_bound(self.lower, rows, "lower")
        upper = _row_bound(self.upper, rows, "upper")
        _check_row_bounds(lower, upper, rows)
        names, assets = _frame_labels(self.A, self.names, self.assets)
        object.__setattr__(self, "A", matrix)
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)
        object.__setattr__(self, "names", labels(names, rows, "LinearConstraints: row"))
        if assets is not None:
            object.__setattr__(self, "assets", labels(assets, columns, "LinearConstraints: asset"))

    def _matrix(self, problem: Problem) -> NDArray[np.float64]:
        """``A`` with its columns in the risk model's asset order."""
        matrix = cast("NDArray[np.float64]", self.A)
        n = len(problem.assets)
        if self.assets is None:
            if matrix.shape[1] != n:
                msg = f"LinearConstraints: A must have one column per asset ({n}), got {matrix.shape[1]}"
                raise ValueError(msg)
            return matrix
        given = cast(Labels, self.assets)
        check_labels(given, problem.assets, "LinearConstraints.assets")
        column = {label: index for index, label in enumerate(given)}
        return matrix[:, [column[asset] for asset in problem.assets]]

    _homogeneous: ClassVar[bool] = True

    def _apply(self, problem: Problem) -> None:
        """Add ``A w == lower`` on the equal rows, ``A w >= lower`` and ``A w <= upper`` on the others."""
        matrix = self._matrix(problem)
        rows = matrix.shape[0]
        low = np.full(rows, -np.inf if self.lower is None else self.lower)
        high = np.full(rows, np.inf if self.upper is None else self.upper)
        equal = low == high
        expr = mf.Expr.mul(mf.Matrix.dense(matrix), problem.weights)
        names = cast(Labels, self.names)

        def gradient(_: NDArray[np.float64]) -> NDArray[np.float64]:
            """The rows of ``A``: the rows are linear in the weights."""
            return matrix

        problem.constrain(expr, "==", np.where(equal, low, np.inf), labels=names, gradient=gradient)
        problem.constrain(expr, ">=", np.where(equal, -np.inf, low), labels=names, gradient=gradient)
        problem.constrain(expr, "<=", np.where(equal, np.inf, high), labels=names, gradient=gradient)
