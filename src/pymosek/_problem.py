"""Internal optimisation context shared by risk models, objectives and constraints.

This module and ``RiskModel._risk_vector`` are the only places that know about cones.
Everything a user touches (``risk``, ``objective``, ``constraint``, ``optimize``) is
expressed in portfolio terms.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import mosek.fusion as mf
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

if TYPE_CHECKING:
    from pymosek.risk import RiskModel


def align(values: ArrayLike | pd.Series, assets: pd.Index, name: str) -> NDArray[np.float64]:
    """Return ``values`` as a float array ordered like ``assets``.

    A ``pd.Series`` is matched by label and must cover exactly the same assets; an
    array is taken positionally and must have one entry per asset.

    Raises:
        ValueError: If labels are missing or unexpected, or the length is wrong.

    """
    if isinstance(values, pd.Series):
        missing = assets.difference(values.index)
        extra = values.index.difference(assets)
        if len(missing) or len(extra):
            parts = []
            if len(missing):
                parts.append(f"missing {list(missing)}")
            if len(extra):
                parts.append(f"unexpected {list(extra)}")
            msg = f"{name} does not match the risk model's assets: {', '.join(parts)}"
            raise ValueError(msg)
        return values.reindex(assets).to_numpy(dtype=np.float64)

    array = np.asarray(values, dtype=np.float64)
    if array.shape != (len(assets),):
        msg = f"{name} must have one entry per asset ({len(assets)}), got shape {array.shape}"
        raise ValueError(msg)
    return array


class Problem:
    """A Fusion model under construction, plus lazily created shared building blocks."""

    def __init__(self, model: mf.Model, risk_model: RiskModel) -> None:
        """Create the weight variable for ``risk_model``'s assets inside ``model``."""
        self.model = model
        self.risk_model = risk_model
        self.assets = risk_model.assets
        self.weights = model.variable("w", len(self.assets), mf.Domain.unbounded())
        self._cache: dict[str, Any] = {}

    def cached(self, key: str, build: Callable[[], Any]) -> Any:
        """Return the building block ``key``, creating it with ``build`` on first use."""
        if key not in self._cache:
            self._cache[key] = build()
        return self._cache[key]

    def align(self, values: ArrayLike | pd.Series, name: str) -> NDArray[np.float64]:
        """Align ``values`` onto this problem's assets; see :func:`align`."""
        return align(values, self.assets, name)

    def gross(self) -> mf.Variable:
        """Variable ``z`` with ``z >= |w|`` elementwise (so ``sum(z)`` is gross leverage)."""

        def build() -> mf.Variable:
            """Create ``z`` and its two linear bounds."""
            z = self.model.variable("gross", len(self.assets), mf.Domain.greaterThan(0.0))
            self.model.constraint(mf.Expr.sub(z, self.weights), mf.Domain.greaterThan(0.0))
            self.model.constraint(mf.Expr.add(z, self.weights), mf.Domain.greaterThan(0.0))
            return z

        return self.cached("gross", build)

    def risk_vector(self) -> mf.Expression:
        """Affine expression whose Euclidean norm is the portfolio volatility."""
        return self.cached("risk_vector", lambda: self.risk_model._risk_vector(self))

    def volatility(self) -> mf.Variable:
        """Variable ``t`` with ``t >= volatility``: ``(t, risk_vector) in Q``."""

        def build() -> mf.Variable:
            """Create ``t`` and its quadratic cone."""
            t = self.model.variable("volatility", 1, mf.Domain.greaterThan(0.0))
            self.model.constraint(mf.Expr.vstack(t, self.risk_vector()), mf.Domain.inQCone())
            return t

        return self.cached("volatility", build)

    def variance(self) -> mf.Variable:
        """Variable ``v`` with ``v >= variance``: ``(v, 1/2, risk_vector) in Qr``."""

        def build() -> mf.Variable:
            """Create ``v`` and its rotated quadratic cone."""
            v = self.model.variable("variance", 1, mf.Domain.greaterThan(0.0))
            self.model.constraint(
                mf.Expr.vstack([v, mf.Expr.constTerm(0.5), self.risk_vector()]),
                mf.Domain.inRotatedQCone(),
            )
            return v

        return self.cached("variance", build)

    def cap_volatility(self, limit: float) -> None:
        """Add ``volatility <= limit``: ``(limit, risk_vector) in Q``."""
        self.model.constraint(
            mf.Expr.vstack([mf.Expr.constTerm(limit), self.risk_vector()]),
            mf.Domain.inQCone(),
        )
