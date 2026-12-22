# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Chapter 7 in Fusion: maximise alpha with a 5% limit on the ex-ante tracking error."""

# start
import numpy as np
from cookbook_data import EQUAL, MU, SIGMA, N
from mosek.fusion import Domain, Expr, Model, ObjectiveSense

G = np.linalg.cholesky(SIGMA)
benchmark = EQUAL

with Model("tracking error") as M:
    x = M.variable("x", N, Domain.greaterThan(0.0))
    M.constraint("budget", Expr.sum(x), Domain.equalsTo(1.0))
    active = Expr.sub(x, benchmark)
    # ||G'(x - benchmark)|| <= 5%
    M.constraint("te", Expr.vstack(0.05, Expr.mul(G.T, active)), Domain.inQCone())
    M.objective("alpha", ObjectiveSense.Maximize, Expr.dot(MU, x))
    M.solve()
    weights = np.array(x.level())
    value = M.primalObjValue()
# end
