# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Section 10.3 in Fusion, one factor: a long-only book's worst loading is b0 + rho."""

# start
import numpy as np
from cookbook_data import G_MARKET, G_SPECIFIC, N
from mosek.fusion import Domain, Expr, Model, ObjectiveSense

rho = 0.05
worst_loading = G_MARKET + rho  # max of b'x over |b_i - b0_i| <= rho, for x >= 0

with Model("robust factor") as M:
    x = M.variable("x", N, Domain.greaterThan(0.0))
    sigma = M.variable("sigma", 1, Domain.unbounded())
    M.constraint("budget", Expr.sum(x), Domain.equalsTo(1.0))
    factor = Expr.dot(worst_loading, x)
    specific = Expr.mulElm(G_SPECIFIC, x)
    M.constraint("risk", Expr.vstack(sigma, factor, specific), Domain.inQCone())
    M.objective("volatility", ObjectiveSense.Minimize, sigma)
    M.solve()
    weights = np.array(x.level())
    value = M.primalObjValue()
# end
