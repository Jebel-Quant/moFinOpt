# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Eq. 10.17 in Fusion: robust mean-variance, expected returns in an ellipsoid."""

# start
import numpy as np
from cookbook_data import MU, SIGMA, N
from mosek.fusion import Domain, Expr, Model, ObjectiveSense

G = np.linalg.cholesky(SIGMA)
GQ = np.linalg.cholesky(SIGMA / 60)  # Q: covariance of a mean over 60 periods
gamma, delta = 2.0, 4.0  # radius in standard errors, risk aversion

with Model("robust") as M:
    x = M.variable("x", N, Domain.greaterThan(0.0))
    s = M.variable("s", 1, Domain.unbounded())
    r = M.variable("r", 1, Domain.unbounded())
    M.constraint("budget", Expr.sum(x), Domain.equalsTo(1.0))
    variance = Expr.vstack(s, 1.0, Expr.mul(G.T, x))
    M.constraint("variance", variance, Domain.inRotatedQCone())
    # r >= ||GQ'x||: the return the ellipsoid can take away
    M.constraint("uncertainty", Expr.vstack(r, Expr.mul(GQ.T, x)), Domain.inQCone())
    worst_case = Expr.sub(Expr.dot(MU, x), Expr.mul(gamma, r))
    utility = Expr.sub(worst_case, Expr.mul(delta, s))
    M.objective("utility", ObjectiveSense.Maximize, utility)
    M.solve()
    weights = np.array(x.level())
    value = M.primalObjValue()
# end
