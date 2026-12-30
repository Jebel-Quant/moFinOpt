# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Portfolio construction and back-testing shared by the empirical studies.

The 4 % limit on risk contributions of the 2008 paper is not convex, and neither is the
UCITS rule that weights above 5 % sum to at most 40 %. ``bounded`` meets both by solving
again with tighter per-asset caps until they hold: feasible portfolios, though not
provably the best feasible ones.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from mofinopt import constraint, objective, optimize, risk, risk_budgeting

WORKERS = 8


@dataclass
class Task:
    """One rebalancing date: the estimation window and the limits."""

    date: pd.Timestamp
    window: pd.DataFrame
    caps: pd.Series | None = None
    strategies: tuple[str, ...] = ("MKT", "EW", "MV", "MDP")
    max_weight: float = 1.0
    max_risk: float | None = None
    regions: float | None = None
    asynchronous: bool = False
    shrink: float = 0.0
    out: dict = field(default_factory=dict)


def lagged_covariance(x: np.ndarray, regions: np.ndarray) -> np.ndarray:
    """Covariance with one-day lead and lag terms between regions, made positive semidefinite.

    Stands in for the 2013 paper's unpublished "plesiochronous" estimator: markets that
    close at different hours share news across two dates.
    """
    x = x - x.mean(axis=0)
    now = x.T @ x / len(x)
    lead = x[1:].T @ x[:-1] / len(x)
    sigma = now + np.where(regions[:, None] == regions[None, :], 0.0, lead + lead.T)
    vols = np.sqrt(np.diag(now))
    values, vectors = np.linalg.eigh(sigma / np.outer(vols, vols))
    corr = (vectors * np.maximum(values, 1e-8)) @ vectors.T
    d = np.sqrt(np.diag(corr))
    return corr / np.outer(d, d) * np.outer(vols, vols)


def estimate_covariance(task: Task) -> np.ndarray:
    """The covariance matrix of the window."""
    x = task.window.to_numpy()
    sigma = lagged_covariance(x, np.array([c.split("|")[0] for c in task.window])) if task.asynchronous else np.cov(x.T)
    diagonal = np.diag(np.diag(sigma))
    return (1 - task.shrink) * sigma + task.shrink * diagonal


def ratio(sigma: np.ndarray, w: np.ndarray) -> float:
    """Diversification ratio."""
    return float(w @ np.sqrt(np.diag(sigma)) / np.sqrt(w @ sigma @ w))


def bounded(
    model: risk.RiskModel, goal: objective.Objective, limits: list, sigma: np.ndarray, task: Task
) -> np.ndarray:
    """Optimal weights within the position caps and, with ``max_risk``, the 2008 paper's two rules."""
    n = len(sigma)
    caps = np.full(n, task.max_weight)
    for _ in range(60):
        w = np.array(list(optimize(model, goal, [*limits, constraint.PositionBounds(0.0, caps)]).weights.values()))
        if task.max_risk is None:
            return w
        contributions = w * (sigma @ w) / (w @ sigma @ w)
        high = contributions > task.max_risk + 1e-4
        large = np.flatnonzero(w > 0.05 + 1e-6)
        if high.any():
            caps[high] = w[high] * task.max_risk / contributions[high]
        elif w[large].sum() > 0.40 + 1e-6:
            caps[large[np.argmin(w[large])]] = 0.05
        else:
            return w
    msg = f"{task.date:%Y-%m-%d}: no portfolio within the risk and UCITS limits after 60 rounds"
    raise RuntimeError(msg)


def rebalance(task: Task) -> dict[str, tuple[pd.Series, float]]:
    """Weights and ex-ante diversification ratio of every strategy at one date."""
    names = list(task.window.columns)
    n = len(names)
    sigma = estimate_covariance(task)
    model = risk.SampleCovariance(sigma, assets=names)
    limits: list = [constraint.FullyInvested()]
    if task.regions is not None:
        market = task.caps.reindex(names) / task.caps.sum()
        groups = {}
        for name in names:
            groups.setdefault(name.split("|")[0], []).append(name)
        rows = np.array([[float(a in g) for a in names] for g in groups.values()])
        upper = [min(1.0, market[g].sum() + task.regions) for g in groups.values()]
        limits.append(constraint.LinearConstraints(rows, upper=upper))
    out = {}
    for strategy in task.strategies:
        if strategy == "MKT":
            w = (task.caps.reindex(names) / task.caps.reindex(names).sum()).to_numpy()
        elif strategy == "EW":
            w = np.full(n, 1 / n)
        elif strategy == "ERC":
            w = np.array(list(risk_budgeting(model).weights.values()))
        else:
            goal = objective.MinimizeRisk() if strategy == "MV" else objective.MaximizeDiversification()
            w = bounded(model, goal, limits, sigma, task)
        w = np.where(w < 1e-6, 0.0, w)
        w /= w.sum()
        contributions = w * (sigma @ w) / (w @ sigma @ w)
        stats = {"dr": ratio(sigma, w), "max_rc": contributions.max(), "over5": w[w > 0.05 + 1e-6].sum()}
        out[strategy] = (pd.Series(w, index=names), stats)
    return out


@dataclass
class Backtest:
    """Daily returns, ex-ante diversification ratios, turnover and holdings by strategy."""

    returns: pd.DataFrame
    dr: pd.DataFrame
    turnover: pd.Series
    names: pd.Series
    checks: pd.DataFrame
    weights: dict


def run(returns: pd.DataFrame, tasks: list[Task], end: pd.Timestamp, per_year: float) -> Backtest:
    """Rebalance at the close of each date and let the weights drift in between."""
    with ProcessPoolExecutor(WORKERS) as pool:
        solved = list(pool.map(rebalance, tasks, chunksize=4))
    dates = [t.date for t in tasks]
    daily: dict[str, list] = {}
    turnover: dict[str, list] = {}
    drifted: dict[str, pd.Series] = {}
    for i, (date, books) in enumerate(zip(dates, solved, strict=True)):
        stop = dates[i + 1] if i + 1 < len(dates) else end
        held = returns.loc[(returns.index > date) & (returns.index <= stop)]
        for strategy, (w, _) in books.items():
            w = w[w > 0]
            growth = (1 + held[w.index].fillna(0.0)).cumprod()
            value = growth @ w
            daily.setdefault(strategy, []).append(value / value.shift(1, fill_value=1.0) - 1)
            if strategy in drifted:
                gap = w.subtract(drifted[strategy], fill_value=0.0).abs().sum() / 2
                turnover.setdefault(strategy, []).append(gap)
            drifted[strategy] = w * growth.iloc[-1] / value.iloc[-1]
    stats = {(s, k): [b[s][1][k] for b in solved] for s in solved[0] for k in ("dr", "max_rc", "over5")}
    checks = pd.DataFrame(stats, index=dates)
    return Backtest(
        returns=pd.DataFrame({s: pd.concat(parts) for s, parts in daily.items()}),
        dr=checks.xs("dr", axis=1, level=1),
        turnover=pd.Series({s: np.mean(t) * per_year for s, t in turnover.items()}),
        names=pd.Series({s: np.mean([(b[s][0] > 1e-4).sum() for b in solved]) for s in solved[0]}),
        checks=checks,
        weights={d: {s: b[s][0] for s in b} for d, b in zip(dates, solved, strict=True)},
    )


def month_ends(index: pd.DatetimeIndex, start: str, end: str, months: tuple[int, ...] = tuple(range(1, 13))) -> list:
    """The last trading day of each month between two dates."""
    days = pd.Series(index, index=index)
    last = days.groupby([index.year, index.month]).last()
    return [d for d in last if pd.Timestamp(start) <= d <= pd.Timestamp(end) and d.month in months]


def summary(monthly: pd.DataFrame, rf: pd.Series) -> pd.DataFrame:
    """Annualised return, excess return, volatility and Sharpe ratio from monthly returns."""
    rf = rf.reindex(monthly.index)
    years = len(monthly) / 12
    annual = (1 + monthly).prod() ** (1 / years) - 1
    cash = (1 + rf).prod() ** (1 / years) - 1
    vol = monthly.std() * np.sqrt(12)
    return pd.DataFrame({"return": annual, "excess": annual - cash, "vol": vol, "sharpe": (annual - cash) / vol})


def sharpe_gap(a: pd.Series, b: pd.Series, rf: pd.Series, draws: int = 5000, block: int = 6) -> str:
    """Difference of two Sharpe ratios, as in ``summary``, with a 95% circular block bootstrap interval."""
    x = np.column_stack([a, b, rf.reindex(a.index)])
    rng = np.random.default_rng(0)
    starts = rng.integers(len(x), size=(draws, -(-len(x) // block)))
    rows = ((starts[:, :, None] + np.arange(block)) % len(x)).reshape(draws, -1)[:, : len(x)]

    def gap(sample: np.ndarray) -> np.ndarray:
        annual = np.exp(12 * np.log1p(sample).mean(axis=-2)) - 1
        vol = sample[..., :2].std(axis=-2, ddof=1) * np.sqrt(12)
        ratios = (annual[..., :2] - annual[..., 2:]) / vol
        return ratios[..., 0] - ratios[..., 1]

    low, high = np.quantile(gap(x[rows]), [0.025, 0.975])
    return f"{gap(x):+.2f} [{low:+.2f}, {high:+.2f}]"


def regress(y: pd.Series, x: pd.DataFrame) -> pd.DataFrame:
    """Ordinary least squares with an intercept: coefficients, t-statistics and R squared."""
    both = pd.concat([y.rename("y"), x], axis=1).dropna()
    a = np.column_stack([np.ones(len(both)), both[x.columns]])
    coef, *_ = np.linalg.lstsq(a, both["y"], rcond=None)
    residual = both["y"] - a @ coef
    s2 = residual @ residual / (len(a) - a.shape[1])
    se = np.sqrt(np.diag(np.linalg.inv(a.T @ a)) * s2)
    table = pd.DataFrame({"coef": coef, "t": coef / se}, index=["alpha", *x.columns])
    table.attrs["r2"] = 1 - residual @ residual / ((both["y"] - both["y"].mean()) ** 2).sum()
    return table


Eligible = Callable[[pd.Timestamp], list[str]]
