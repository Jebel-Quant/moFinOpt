# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Eq. 11.5 in Fusion: three periods planned at once, linked by trading costs."""

# start
import numpy as np
from cookbook_data import EQUAL, MU, SIGMA, N
from mosek.fusion import Domain, Expr, Model, ObjectiveSense

G = np.linalg.cholesky(SIGMA)
forecasts = [MU, 0.8 * MU, 0.6 * MU]  # the alpha decays over the horizon
delta, v, a = 4.0, 0.005, 0.05

with Model("multi-period") as M:
    previous, utility, path = EQUAL, Expr.constTerm(0.0), []
    for t, mu in enumerate(forecasts):
        x = M.variable(f"x{t}", N, Domain.greaterThan(0.0))
        s = M.variable(f"s{t}", 1, Domain.unbounded())
        c = M.variable(f"c{t}", N, Domain.unbounded())  # c_i >= |trade_i|
        m = M.variable(f"m{t}", N, Domain.unbounded())  # m_i >= |trade_i|^(3/2)
        trade = Expr.sub(x, previous)
        M.constraint(f"budget{t}", Expr.sum(x), Domain.equalsTo(1.0))
        variance = Expr.vstack(s, 1.0, Expr.mul(G.T, x))
        M.constraint(f"variance{t}", variance, Domain.inRotatedQCone())
        M.constraint(f"cost{t}", Expr.hstack(c, trade), Domain.inQCone())
        impact = Expr.hstack(m, Expr.constTerm(N, 1.0), trade)
        M.constraint(f"impact{t}", impact, Domain.inPPowerCone(2 / 3))
        costs = Expr.add(Expr.mul(v, Expr.sum(c)), Expr.mul(a, Expr.sum(m)))
        period = Expr.sub(Expr.sub(Expr.dot(mu, x), Expr.mul(delta, s)), costs)
        utility, previous = Expr.add(utility, period), x
        path.append(x)
    M.objective("utility", ObjectiveSense.Maximize, utility)
    M.solve()
    weights = np.concatenate([x.level() for x in path])
    value = M.primalObjValue()
# end
