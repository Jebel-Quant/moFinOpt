# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Eq. 5.3 in Fusion: maximise return with caps on factor and specific volatility."""

# start
import numpy as np
from cookbook_data import G_MARKET, G_SPECIFIC, MU, N
from mosek.fusion import Domain, Expr, Model, ObjectiveSense

with Model("factor caps") as M:
    x = M.variable("x", N, Domain.greaterThan(0.0))
    y = M.variable("y", 1, Domain.unbounded())  # the market exposure B'x
    M.constraint("budget", Expr.sum(x), Domain.equalsTo(1.0))
    M.constraint("exposure", Expr.sub(y, Expr.dot(G_MARKET, x)), Domain.equalsTo(0.0))
    M.constraint("factor", Expr.vstack(0.20, y), Domain.inQCone())
    specific = Expr.vstack(0.10, Expr.mulElm(G_SPECIFIC, x))
    M.constraint("specific", specific, Domain.inQCone())
    M.objective("return", ObjectiveSense.Maximize, Expr.dot(MU, x))
    M.solve()
    weights = np.array(x.level())
    value = M.primalObjValue()
# end
