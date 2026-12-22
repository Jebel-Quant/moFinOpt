# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Section 9.3.2 in Fusion: risk parity through the exponential cone, then rescaled."""

# start
import numpy as np
from cookbook_data import SIGMA, N
from mosek.fusion import Domain, Expr, Model, ObjectiveSense

G = np.linalg.cholesky(SIGMA)
b = np.full(N, 1.0 / N)  # equal risk budgets

with Model("risk parity") as M:
    x = M.variable("x", N, Domain.greaterThan(0.0))
    s = M.variable("s", 1, Domain.unbounded())
    lg = M.variable("log", N, Domain.unbounded())
    variance = Expr.vstack(s, 1.0, Expr.mul(G.T, x))  # 2 s >= x' Sigma x
    M.constraint("variance", variance, Domain.inRotatedQCone())
    # x_i >= exp(log_i), i.e. log_i <= log(x_i)
    M.constraint("log", Expr.hstack(x, Expr.constTerm(N, 1.0), lg), Domain.inPExpCone())
    # minimise x' Sigma x / 2 - b' log(x)
    M.objective("barrier", ObjectiveSense.Minimize, Expr.sub(s, Expr.dot(b, lg)))
    M.solve()
    x_star = np.array(x.level())
    weights = x_star / x_star.sum()
    value = float(np.sqrt(weights @ SIGMA @ weights))
# end
