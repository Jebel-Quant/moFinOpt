# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Risk building blocks of :class:`Problem`: norms, volatility, tracking error, mixtures."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import mosek.fusion as mf
import numpy as np
from numpy.typing import NDArray

from mofinopt._problem._integer import IntegerMixin

if TYPE_CHECKING:
    from mofinopt._problem import Problem
    from mofinopt._problem._core import Gradient


class RiskMixin(IntegerMixin):
    """Norms, volatility, tracking error and mixture bounds, mixed into :class:`Problem`."""

    def max_affine(
        self, expr: mf.Expression, slopes: NDArray[np.float64], intercepts: NDArray[np.float64]
    ) -> mf.Variable:
        """New variable ``t`` with ``t_i >= slopes_k * expr_i - intercepts_k`` for every piece ``k``, per asset.

        The epigraph of a convex piecewise-linear function, the maximum of its affine
        pieces (MOSEK Modeling Cookbook, section 2.2.1): one variable per asset and one
        inequality per asset and piece. Minimising ``sum(t)`` makes it exact.
        """
        n = len(self.assets)
        t = self.model.variable(n, mf.Domain.unbounded())
        for slope, intercept in zip(slopes, intercepts, strict=True):
            self.model.constraint(
                mf.Expr.sub(t, mf.Expr.mul(float(slope), expr)), mf.Domain.greaterThan(-float(intercept))
            )
        return t

    def power_of_abs(self, expr: mf.Expression, exponent: float) -> mf.Variable:
        """New variable ``s`` with ``s_i >= |expr_i|^exponent`` (``exponent > 1``), per asset.

        Each row ``(s_i, 1, expr_i)`` is in the power cone ``s^(1/p) * 1^(1 - 1/p) >= |x|``.
        """
        n = len(self.assets)
        s = self.model.variable(n, mf.Domain.greaterThan(0.0))
        self.model.constraint(
            mf.Expr.hstack(s, mf.Expr.constTerm(n, 1.0), expr),
            mf.Domain.inPPowerCone(1.0 / exponent),
        )
        return s

    def worst_case_factor_norm(
        self,
        exposure: mf.Expression,
        radius: mf.Expression,
        transform: NDArray[np.float64],
        eigenvalues: NDArray[np.float64],
    ) -> mf.Variable:
        """Variable ``phi >= max ||Q^(1/2) (y + delta)||`` over ``||delta||_G <= radius``, with ``y = exposure``.

        The worst-case factor volatility of a robust factor model (MOSEK Portfolio
        Cookbook, section 10.3, Goldfarb and Iyengar 2003): ``eigenvalues`` are those of
        ``H = G^(-1/2) Q G^(-1/2) = V diag(lambda) V'`` and ``transform`` is
        ``diag(sqrt(lambda)) V' G^(1/2)``, so ``w = transform @ y``. Eq. 10.13 bounds the
        worst-case *variance* ``t1`` with ``s <= 1/lambda_max``, ``(s, tau, radius) in Qr``
        and ``(1 - s lambda_i, u_i, w_i) in Qr``; scaling ``s = sigma/phi``, ``tau =
        phi tau'``, ``u = phi u'`` and ``t1 = phi^2`` makes it homogeneous in ``phi``:

        - ``tau' + sum(u') <= phi`` and ``lambda_max sigma <= phi``;
        - ``sigma tau' >= radius^2`` and ``(phi - lambda_i sigma) u'_i >= w_i^2``.
        """
        k = len(eigenvalues)
        phi = self.model.variable(1, mf.Domain.greaterThan(0.0))
        sigma = self.model.variable(1, mf.Domain.greaterThan(0.0))
        tau = self.model.variable(1, mf.Domain.greaterThan(0.0))
        u = self.model.variable(k, mf.Domain.greaterThan(0.0))
        w = mf.Expr.mul(mf.Matrix.dense(transform), exposure)
        self.model.constraint(mf.Expr.sub(phi, mf.Expr.add(tau, mf.Expr.sum(u))), mf.Domain.greaterThan(0.0))
        self.model.constraint(
            mf.Expr.sub(phi, mf.Expr.mul(float(np.max(eigenvalues)), sigma)), mf.Domain.greaterThan(0.0)
        )
        self.model.constraint(mf.Expr.vstack([mf.Expr.mul(0.5, sigma), tau, radius]), mf.Domain.inRotatedQCone())
        slack = mf.Expr.mul(
            0.5, mf.Expr.sub(mf.Expr.repeat(phi, k, 0), mf.Expr.mulElm(eigenvalues, mf.Expr.repeat(sigma, k, 0)))
        )
        self.model.constraint(mf.Expr.hstack([slack, u, w]), mf.Domain.inRotatedQCone())
        return phi

    def risk_vector(self) -> mf.Expression:
        """Expression whose Euclidean norm is the portfolio volatility (see ``RiskModel._risk_vector``)."""
        return self.cached("risk_vector", lambda: self.risk_model._risk_vector(cast("Problem", self)))

    def volatility(self) -> mf.Variable:
        """Variable ``t`` with ``t >= volatility``: ``(t, risk_vector) in Q``."""

        def build() -> mf.Variable:
            """Create ``t`` and its quadratic cone."""
            t = self.model.variable(self.name("volatility"), 1, mf.Domain.greaterThan(0.0))
            self.model.constraint(mf.Expr.vstack(t, self.risk_vector()), mf.Domain.inQCone())
            return t

        return self.cached("volatility", build)

    def variance(self) -> mf.Variable:
        """Variable ``v`` with ``v >= variance``: ``(v, 1/2, risk_vector) in Qr``."""

        def build() -> mf.Variable:
            """Create ``v`` and its rotated quadratic cone."""
            v = self.model.variable(self.name("variance"), 1, mf.Domain.greaterThan(0.0))
            self.model.constraint(
                mf.Expr.vstack([v, mf.Expr.constTerm(0.5), self.risk_vector()]),
                mf.Domain.inRotatedQCone(),
            )
            return v

        return self.cached("variance", build)

    def log_weights(self) -> mf.Variable:
        """Variable ``t`` with ``t_i <= log(w_i)``: ``(w_i, 1, t_i) in Kexp``, so ``w > 0``."""
        return self._log_of(self.weights, "log_weights")

    def log_abs_weights(self, signs: NDArray[np.float64] | None) -> mf.Variable:
        """Variable ``t`` with ``t_i <= log|w_i|``, for weights of the given or of any signs.

        - ``signs`` an array of ``+1``/``-1``: ``(s_i w_i, 1, t_i) in Kexp``, which keeps
          every weight in that orthant (MOSEK Portfolio Cookbook, eq. 9.8).
        - ``signs`` is ``None``: ``|w_i| = long_i + short_i`` through
          :meth:`position_indicator`, so each asset is long or short and the binaries
          choose which (eq. 9.9). Needs bounds declared by :meth:`declare_bounds`.
        """
        if signs is not None:
            oriented = mf.Expr.mulElm(signs, self.weights)
            return self._log_of(oriented, "log_abs_weights:" + ",".join(f"{s:+.0f}" for s in signs))
        long, short, _, _ = self.position_indicator("risk_budgeting(signs='auto')")
        return self._log_of(mf.Expr.add(long, short), "log_abs_weights:auto")

    def _log_of(self, magnitude: mf.Expression, key: str) -> mf.Variable:
        """Variable ``t`` with ``t_i <= log(magnitude_i)``: one exponential cone per asset, cached by ``key``."""

        def build() -> mf.Variable:
            """Create ``t`` and one exponential cone per asset."""
            n = len(self.assets)
            t = self.model.variable(n, mf.Domain.unbounded())
            ones = mf.Expr.constTerm(n, 1.0)
            self.model.constraint(mf.Expr.hstack(magnitude, ones, t), mf.Domain.inPExpCone())
            return t

        return self.cached(key, build)

    def mixture_cgf(
        self,
        means: NDArray[np.float64],
        factors: list[NDArray[np.float64]],
        probabilities: NDArray[np.float64],
        risk_aversion: float,
    ) -> mf.Variable:
        """Variable ``z`` bounding the cumulant generating function of a Gaussian-mixture return.

        ``z >= log sum_k p_k exp(-d mu_k' w + d^2 w' S_k w / 2)`` with ``S_k = G_k G_k'``
        and ``d = risk_aversion`` (MOSEK Portfolio Cookbook, eq. 8.29): ``sum_k p_k u_k <= 1``,
        ``(u_k, 1, -d mu_k' w + d^2 q_k - z) in Kexp`` and ``(q_k, 1, G_k' w) in Qr``, so
        ``q_k >= w' S_k w / 2``. Built once per risk aversion; the ``q_k`` are shared.
        """

        def build() -> mf.Variable:
            """Create ``z``, the ``u_k`` and one exponential cone per component."""
            z = self.model.variable(1, mf.Domain.unbounded())
            u = self.model.variable(len(probabilities), mf.Domain.greaterThan(0.0))
            self.model.constraint(mf.Expr.dot(probabilities, u), mf.Domain.lessThan(1.0))
            for k, (mu, g) in enumerate(zip(means, factors, strict=True)):
                q = self.cached(f"mixture_quadratic:{k}", lambda g=g: self._half_square(g))
                exponent = mf.Expr.sub(
                    mf.Expr.add(
                        mf.Expr.mul(-risk_aversion, self.expected_return(mu)),
                        mf.Expr.mul(risk_aversion**2, q),
                    ),
                    z,
                )
                self.model.constraint(
                    mf.Expr.vstack([u.index(k), mf.Expr.constTerm(1.0), exponent]), mf.Domain.inPExpCone()
                )
            return z

        return self.cached(f"mixture_cgf:{risk_aversion!r}", build)

    def _half_square(self, g: NDArray[np.float64]) -> mf.Variable:
        """New variable ``q >= ||G' w||^2 / 2``: ``(q, 1, G' w) in Qr``."""
        q = self.model.variable(1, mf.Domain.greaterThan(0.0))
        quad = mf.Expr.mul(mf.Matrix.dense(g.T), self.weights)
        self.model.constraint(mf.Expr.vstack([q, mf.Expr.constTerm(1.0), quad]), mf.Domain.inRotatedQCone())
        return q

    def mixture_evar(
        self,
        means: NDArray[np.float64],
        factors: list[NDArray[np.float64]],
        probabilities: NDArray[np.float64],
        confidence: float,
    ) -> mf.Expression:
        """Scalar expression bounding the EVaR of a Gaussian-mixture return from above.

        ``EVaR = inf_{t > 0} t K(-1/t) - t log(1 - confidence)``, with ``K`` the cumulant
        generating function of the portfolio return (MOSEK Portfolio Cookbook, eq. 8.34):
        ``sum_k p_k u_k <= t``, ``(u_k, t, -mu_k' w + q_k - z) in Kexp`` and
        ``(q_k, t, G_k' w) in Qr``. The last is the perspective ``q_k >= w' S_k w / (2 t)``
        that eq. 8.33 needs (the cookbook prints ``(q_k, 1, G_k' w)``). Minimised over
        ``z``, ``t``, ``u`` and ``q`` it equals the EVaR; as an upper bound it caps it.
        Built once per confidence level.
        """

        def build() -> mf.Expression:
            """Create ``z``, ``t``, the ``u_k`` and ``q_k`` and their cones."""
            z = self.model.variable(1, mf.Domain.unbounded())
            t = self.model.variable(1, mf.Domain.greaterThan(0.0))
            u = self.model.variable(len(probabilities), mf.Domain.greaterThan(0.0))
            self.model.constraint(mf.Expr.sub(mf.Expr.dot(probabilities, u), t), mf.Domain.lessThan(0.0))
            for k, (mu, g) in enumerate(zip(means, factors, strict=True)):
                q = self.model.variable(1, mf.Domain.greaterThan(0.0))
                quad = mf.Expr.mul(mf.Matrix.dense(g.T), self.weights)
                self.model.constraint(mf.Expr.vstack([q, t, quad]), mf.Domain.inRotatedQCone())
                exponent = mf.Expr.sub(mf.Expr.sub(q, self.expected_return(mu)), z)
                self.model.constraint(mf.Expr.vstack([u.index(k), t, exponent]), mf.Domain.inPExpCone())
            return mf.Expr.add(z, mf.Expr.mul(-np.log1p(-confidence), t))

        return self.cached(f"mixture_evar:{confidence!r}", build)

    def cap_volatility(self, limit: float | mf.Parameter) -> None:
        """Add ``volatility <= limit``: ``(limit, risk_vector) in Q``; ``limit`` may be a parameter."""
        risk_model = self.risk_model

        def gradient(w: NDArray[np.float64]) -> NDArray[np.float64]:
            """``Sigma w / sigma(w)``, the volatility's gradient (under the nominal covariance)."""
            return (risk_model.covariance() @ w / risk_model.volatility(w))[None, :]

        self.cap_norm(self.risk_vector(), limit, gradient)

    def active_risk_vector(self, benchmark: NDArray[np.float64]) -> mf.Expression:
        """Affine expression whose norm is the tracking error against ``benchmark`` (aligned weights)."""
        key = f"active_risk_vector:{benchmark.tobytes().hex()}"
        return self.cached(key, lambda: self.risk_model._active_risk_vector(cast("Problem", self), benchmark))

    def tracking_error(self, benchmark: NDArray[np.float64]) -> mf.Variable:
        """Variable ``t`` with ``t >= sigma(w - w_bm)``: ``(t, active_risk_vector) in Q``."""

        def build() -> mf.Variable:
            """Create ``t`` and its quadratic cone."""
            t = self.model.variable(1, mf.Domain.greaterThan(0.0))
            self.model.constraint(mf.Expr.vstack(t, self.active_risk_vector(benchmark)), mf.Domain.inQCone())
            return t

        return self.cached(f"tracking_error:{benchmark.tobytes().hex()}", build)

    def cap_tracking_error(self, benchmark: NDArray[np.float64], limit: float) -> None:
        """Add ``sigma(w - w_bm) <= limit``: ``(limit, active_risk_vector) in Q``."""
        risk_model = self.risk_model

        def gradient(w: NDArray[np.float64]) -> NDArray[np.float64]:
            """``Sigma (w - w_bm) / sigma(w - w_bm)``, the tracking error's gradient."""
            return (risk_model.covariance() @ (w - benchmark) / risk_model.tracking_error(w, benchmark))[None, :]

        self.cap_norm(self.active_risk_vector(benchmark), limit, gradient)

    def cap_norm(self, expr: mf.Expression, limit: float | mf.Parameter, gradient: Gradient | None = None) -> None:
        """Add ``||expr|| <= limit``: ``(limit, expr) in Q``; ``limit`` may be a parameter.

        In a homogenised problem the bound is ``limit * z`` (see :meth:`homogenise`).
        """
        if isinstance(limit, mf.Parameter):
            bound: mf.Expression = limit
        elif self.scale is not None:
            bound = mf.Expr.mul(float(limit), self.scale)
        else:
            bound = mf.Expr.constTerm(limit)
        self.limit(mf.Expr.vstack([bound, expr]), mf.Domain.inQCone(), "cone", gradient=gradient)
