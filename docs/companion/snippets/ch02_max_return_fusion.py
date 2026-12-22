# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Section 2.4.1, eq. 2.10 in Fusion: maximise return, variance at most 0.05."""

# start
import numpy as np
from cookbook_data import MU, SIGMA, N
from mosek.fusion import Domain, Expr, Model, ObjectiveSense

G = np.linalg.cholesky(SIGMA)  # Sigma = G G'

with Model("max return") as M:
    x = M.variable("x", N, Domain.greaterThan(0.0))  # long only
    M.constraint("budget", Expr.sum(x), Domain.equalsTo(1.0))
    # ||G'x|| <= sqrt(0.05), i.e. x' Sigma x <= 0.05
    risk = Expr.vstack(np.sqrt(0.05), Expr.mul(G.T, x))
    M.constraint("risk", risk, Domain.inQCone())
    M.objective("return", ObjectiveSense.Maximize, Expr.dot(MU, x))
    M.solve()
    weights = np.array(x.level())
    value = M.primalObjValue()
# end
