# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Section 4.3 in Fusion: mean-variance with a 2-norm (ridge) penalty on the weights."""

# start
import numpy as np
from cookbook_data import MU, SIGMA, N
from mosek.fusion import Domain, Expr, Model, ObjectiveSense

G = np.linalg.cholesky(SIGMA)
delta, lam = 4.0, 0.5

with Model("ridge") as M:
    x = M.variable("x", N, Domain.greaterThan(0.0))
    s = M.variable("s", 1, Domain.unbounded())
    q = M.variable("q", 1, Domain.unbounded())
    M.constraint("budget", Expr.sum(x), Domain.equalsTo(1.0))
    variance = Expr.vstack(s, 1.0, Expr.mul(G.T, x))
    M.constraint("variance", variance, Domain.inRotatedQCone())
    # (q, 1/2, x) in the rotated cone: q >= ||x||^2
    M.constraint("ridge", Expr.vstack(q, 0.5, x), Domain.inRotatedQCone())
    penalty = Expr.add(Expr.mul(delta, s), Expr.mul(lam, q))
    utility = Expr.sub(Expr.dot(MU, x), penalty)
    M.objective("utility", ObjectiveSense.Maximize, utility)
    M.solve()
    weights = np.array(x.level())
    value = M.primalObjValue()
# end
