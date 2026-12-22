# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Sections 6.1 and 6.3 in Fusion: mean-variance less linear costs and market impact."""

# start
import numpy as np
from cookbook_data import EQUAL, MU, SIGMA, N
from mosek.fusion import Domain, Expr, Model, ObjectiveSense

G = np.linalg.cholesky(SIGMA)
x0, delta = EQUAL, 4.0  # current holdings, risk aversion
v, a = 0.005, 0.05  # cost per unit traded, impact coefficient

with Model("costs") as M:
    x = M.variable("x", N, Domain.greaterThan(0.0))
    buy = M.variable("buy", N, Domain.greaterThan(0.0))
    sell = M.variable("sell", N, Domain.greaterThan(0.0))
    t = M.variable("t", N, Domain.unbounded())
    s = M.variable("s", 1, Domain.unbounded())
    trade = Expr.sub(x, x0)
    M.constraint("budget", Expr.sum(x), Domain.equalsTo(1.0))
    M.constraint("split", Expr.sub(trade, Expr.sub(buy, sell)), Domain.equalsTo(0.0))
    variance = Expr.vstack(s, 1.0, Expr.mul(G.T, x))
    M.constraint("variance", variance, Domain.inRotatedQCone())
    # t_i^(2/3) 1^(1/3) >= |trade_i|, i.e. t_i >= |trade_i|^(3/2)
    impact = Expr.hstack(t, Expr.constTerm(N, 1.0), trade)
    M.constraint("impact", impact, Domain.inPPowerCone(2 / 3))
    linear = Expr.mul(v, Expr.sum(Expr.add(buy, sell)))
    costs = Expr.add(linear, Expr.mul(a, Expr.sum(t)))
    utility = Expr.sub(Expr.sub(Expr.dot(MU, x), Expr.mul(delta, s)), costs)
    M.objective("utility", ObjectiveSense.Maximize, utility)
    M.solve()
    weights = np.array(x.level())
    value = M.primalObjValue()
# end
