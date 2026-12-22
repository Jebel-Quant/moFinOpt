# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Eq. 12.18 in Fusion: least-squares index tracking, penalties on the trade."""

# start
import numpy as np
from cookbook_data import EQUAL, N, benchmark_returns, scenarios
from mosek.fusion import Domain, Expr, Model, ObjectiveSense

R = scenarios(count=200)
r = benchmark_returns(R)
R, r = R / np.sqrt(len(R) - 1), r / np.sqrt(len(R) - 1)  # a sample tracking variance
lam1 = lam2 = 1e-4

with Model("index tracking") as M:
    x = M.variable("x", N, Domain.greaterThan(0.0))
    s = M.variable("s", 1, Domain.unbounded())  # s >= ||Rx - r||^2
    c = M.variable("c", N, Domain.unbounded())  # c_i >= |trade_i|
    m = M.variable("m", N, Domain.unbounded())  # m_i >= |trade_i|^(3/2)
    trade = Expr.sub(x, EQUAL)
    M.constraint("budget", Expr.sum(x), Domain.equalsTo(1.0))
    residual = Expr.sub(Expr.mul(R, x), r)
    M.constraint("fit", Expr.vstack(s, 0.5, residual), Domain.inRotatedQCone())
    M.constraint("lasso", Expr.hstack(c, trade), Domain.inQCone())
    impact = Expr.hstack(m, Expr.constTerm(N, 1.0), trade)
    M.constraint("impact", impact, Domain.inPPowerCone(2 / 3))
    penalties = Expr.add(Expr.mul(lam1, Expr.sum(c)), Expr.mul(lam2, Expr.sum(m)))
    M.objective("tracking", ObjectiveSense.Minimize, Expr.add(s, penalties))
    M.solve()
    weights = np.array(x.level())
    value = M.primalObjValue()
# end
