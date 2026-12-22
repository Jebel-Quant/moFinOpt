# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Sections 6.4 and 6.5 in Fusion: at most three holdings, each zero or at least 10%."""

# start
import numpy as np
from cookbook_data import MU, SIGMA, N
from mosek.fusion import Domain, Expr, Model, ObjectiveSense

G = np.linalg.cholesky(SIGMA)
delta = 10.0

with Model("cardinality") as M:
    x = M.variable("x", N, Domain.greaterThan(0.0))
    z = M.variable("z", N, Domain.binary())  # z_i = 1 if asset i is held
    s = M.variable("s", 1, Domain.unbounded())
    M.constraint("budget", Expr.sum(x), Domain.equalsTo(1.0))
    M.constraint("on", Expr.sub(x, z), Domain.lessThan(0.0))  # x_i <= 1 z_i: big-M 1
    M.constraint("buy-in", Expr.sub(x, Expr.mul(0.10, z)), Domain.greaterThan(0.0))
    M.constraint("count", Expr.sum(z), Domain.lessThan(3.0))
    variance = Expr.vstack(s, 1.0, Expr.mul(G.T, x))
    M.constraint("variance", variance, Domain.inRotatedQCone())
    utility = Expr.sub(Expr.dot(MU, x), Expr.mul(delta, s))
    M.objective("utility", ObjectiveSense.Maximize, utility)
    M.solve()
    weights = np.array(x.level())
    value = M.primalObjValue()
# end
