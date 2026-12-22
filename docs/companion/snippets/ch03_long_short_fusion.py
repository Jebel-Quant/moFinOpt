# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Section 3.3.3 in Fusion: a dollar-neutral book with gross leverage at most 2."""

# start
import numpy as np
from cookbook_data import MU, SIGMA, N
from mosek.fusion import Domain, Expr, Model, ObjectiveSense

G = np.linalg.cholesky(SIGMA)

with Model("long-short") as M:
    x = M.variable("x", N, Domain.unbounded())
    z = M.variable("z", N, Domain.greaterThan(0.0))  # z >= |x|
    M.constraint("upper", Expr.sub(z, x), Domain.greaterThan(0.0))
    M.constraint("lower", Expr.add(z, x), Domain.greaterThan(0.0))
    M.constraint("neutral", Expr.sum(x), Domain.equalsTo(0.0))
    M.constraint("leverage", Expr.sum(z), Domain.lessThan(2.0))
    M.constraint("risk", Expr.vstack(0.35, Expr.mul(G.T, x)), Domain.inQCone())
    M.objective("return", ObjectiveSense.Maximize, Expr.dot(MU, x))
    M.solve()
    weights = np.array(x.level())
    value = M.primalObjValue()
# end
