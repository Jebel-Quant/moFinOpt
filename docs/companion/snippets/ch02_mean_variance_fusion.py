# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Eq. 2.3 in Fusion: the mean-variance trade-off with risk aversion delta."""

# start
import numpy as np
from cookbook_data import MU, SIGMA, N
from mosek.fusion import Domain, Expr, Model, ObjectiveSense

G = np.linalg.cholesky(SIGMA)
delta = 4.0

with Model("mean-variance") as M:
    x = M.variable("x", N, Domain.greaterThan(0.0))
    s = M.variable("s", 1, Domain.unbounded())
    M.constraint("budget", Expr.sum(x), Domain.equalsTo(1.0))
    # (s, 1, G'x) in the rotated cone: 2 s >= x' Sigma x
    variance = Expr.vstack(s, 1.0, Expr.mul(G.T, x))
    M.constraint("variance", variance, Domain.inRotatedQCone())
    utility = Expr.sub(Expr.dot(MU, x), Expr.mul(delta, s))
    M.objective("utility", ObjectiveSense.Maximize, utility)
    M.solve()
    weights = np.array(x.level())
    value = M.primalObjValue()
# end
