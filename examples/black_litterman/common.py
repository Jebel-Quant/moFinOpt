# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Helpers shared by the replication scripts: checks against print, and the solves."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from mofinopt import constraint, estimate, objective, optimize, risk

Array = NDArray[np.float64]
CHECKS: list[tuple[str, str]] = []


def numbers(text: str) -> Array:
    """A vector from whitespace-separated numbers."""
    return np.array([float(x) for x in text.split()])


def symmetric(lower: str) -> Array:
    """A correlation matrix from the rows below its unit diagonal."""
    rows = [numbers(line) for line in lower.strip().splitlines()]
    corr = np.eye(len(rows) + 1)
    for i, row in enumerate(rows, start=1):
        if len(row) != i:
            msg = f"row {i} has {len(row)} entries"
            raise ValueError(msg)
        corr[i, :i] = corr[:i, i] = row
    return corr


def close(name: str, got: ArrayLike, printed: ArrayLike, tolerance: float, *, differs: bool = False) -> None:
    """Record whether ``got`` matches the printed numbers within ``tolerance``.

    ``differs`` marks a known disagreement with the paper, described in the README; the
    check then fails if the numbers do agree.
    """
    gap = float(np.max(np.abs(np.asarray(got, float) - np.asarray(printed, float))))
    matches = gap <= tolerance * 1.001
    status = "FAIL" if matches == differs else "differs" if differs else "ok"
    CHECKS.append((name, status))
    print(f"{status:8s}{name}: largest gap {gap:.3g}, allowed {tolerance:.3g}")


def summarise() -> None:
    """Print the tally of all checks."""
    for status, text in (("ok", "match the paper"), ("differs", "differ as documented"), ("FAIL", "are unexpected")):
        names = [name for name, found in CHECKS if found == status]
        print(f"{len(names)} of {len(CHECKS)} {text}" + "".join(f"\n  {n}" for n in names if status != "ok"))


def posterior(prior: Array, sigma: Array, views: Array, q: ArrayLike, omega: ArrayLike) -> Array:
    """Posterior mean with prior covariance ``sigma`` (so ``omega`` stands for Omega / tau)."""
    views = np.atleast_2d(views)
    q, omega = np.atleast_1d(np.asarray(q, float)), np.asarray(omega, float)
    omega = np.full(len(q), float(omega)) if omega.ndim == 0 else omega
    return estimate.black_litterman(prior, sigma, views, q, omega).vector


def view_variances(sigma: Array, views: Array) -> Array:
    """The variances ``p Sigma p'`` of the view portfolios."""
    views = np.atleast_2d(views)
    return np.einsum("ij,jk,ik->i", views, sigma, views)


def unconstrained(mean: Array, sigma: Array, risk_aversion: float) -> Array:
    """The mean-variance optimum without constraints."""
    model = risk.SampleCovariance(sigma)
    return np.array(list(optimize(model, objective.MeanVariance(mean, risk_aversion), []).weights.values()))


def at_risk(mean: Array, sigma: Array, volatility: float, *limits: constraint.Constraint) -> Array:
    """The highest expected return at a volatility limit, under further ``limits``."""
    model = risk.SampleCovariance(sigma)
    result = optimize(model, objective.MaximizeReturn(mean), [model.max_volatility(volatility), *limits])
    return np.array(list(result.weights.values()))
