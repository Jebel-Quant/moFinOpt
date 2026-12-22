# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Eq. 8.14 in Fusion: minimise the 95% CVaR of the loss over return scenarios (an LP)."""

# start
import numpy as np
from cookbook_data import N, scenarios
from mosek.fusion import Domain, Expr, Model, ObjectiveSense, Var

R = scenarios()  # T x n returns, equally likely
T, alpha = len(R), 0.95

with Model("cvar") as M:
    x = M.variable("x", N, Domain.greaterThan(0.0))
    t = M.variable("t", 1, Domain.unbounded())  # the value at risk, at the optimum
    u = M.variable("u", T, Domain.greaterThan(0.0))  # losses beyond t
    M.constraint("budget", Expr.sum(x), Domain.equalsTo(1.0))
    loss = Expr.neg(Expr.mul(R, x))
    excess = Expr.sub(Expr.add(u, Var.repeat(t, T)), loss)  # u >= loss - t
    M.constraint("excess", excess, Domain.greaterThan(0.0))
    cvar = Expr.add(t, Expr.mul(1.0 / ((1 - alpha) * T), Expr.sum(u)))
    M.objective("cvar", ObjectiveSense.Minimize, cvar)
    M.solve()
    weights = np.array(x.level())
    value = M.primalObjValue()
# end
