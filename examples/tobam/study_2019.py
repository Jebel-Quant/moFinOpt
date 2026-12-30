# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Froidure, Jalalzai and Choueifaty (2019), figures 1, 5, 7, A.1 and A.2, on public data.

The paper used MSCI USA stocks and 2278 funds from Bloomberg. Here: S&P 500 members with
Yahoo prices, and about 130 US equity funds and ETFs, inverse ones included. TOBAM's own
fund is not on Yahoo, so its place is taken by the capped MDPs computed in sample.

uv run --with pyarrow --with scipy python examples/tobam/study_2019.py
"""

from __future__ import annotations

import engine  # noqa: F401  (limits the BLAS threads before numpy starts)
import numpy as np
import pandas as pd
from data import funds, portfolios, stocks

from mofinopt import constraint, objective, optimize, risk, risk_budgeting
from mofinopt.optimizer import PortfolioResult


def universe(start: str, end: str) -> pd.DataFrame:
    """Members during the window that traded on at least 90% of its days."""
    returns, members = stocks()
    window = returns.loc[start:end]
    listed = sorted({t for row in members[:end].iloc[-1:] for t in row} & set(window.columns))
    window = window[listed]
    return window.loc[:, window.notna().mean() >= 0.9].fillna(0.0)


def values(result: PortfolioResult) -> np.ndarray:
    """Weights as an array."""
    return np.array(list(result.weights.values()))


def spectrum(sigma: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Correlations of a portfolio with every asset."""
    return sigma @ w / np.sqrt((w @ sigma @ w) * np.diag(sigma))


def ratio(sigma: np.ndarray, w: np.ndarray) -> float:
    """Diversification ratio."""
    return float(w @ np.sqrt(np.diag(sigma)) / np.sqrt(w @ sigma @ w))


def mdp(sigma: np.ndarray, r: int | None = None) -> np.ndarray:
    """MDP, with volatility-adjusted weights capped at ``1 / r``."""
    limits: list = [constraint.FullyInvested(), constraint.LongOnly()]
    if r is not None:
        vols = np.sqrt(np.diag(sigma))
        rows = np.diag(vols) - np.outer(np.ones(len(vols)), vols) / r
        limits.append(constraint.LinearConstraints(rows / vols.mean(), upper=0.0))
    return values(optimize(risk.SampleCovariance(sigma), objective.MaximizeDiversification(), limits))


def figure_1() -> None:
    """Sorted correlation spectra, January 2014 to March 2017."""
    x = universe("2014-01-01", "2017-03-31")
    sigma = np.cov(x.to_numpy().T)
    n, vols = len(sigma), np.sqrt(np.diag(sigma))
    model = risk.SampleCovariance(sigma)
    long_only = [constraint.FullyInvested(), constraint.LongOnly()]
    books = {
        "EW": np.full(n, 1 / n),
        "EVW": (1 / vols) / (1 / vols).sum(),
        "ERC": values(risk_budgeting(model)),
        "MV": values(optimize(model, objective.MinimizeRisk(), long_only)),
        "MDP": mdp(sigma),
        "LS MDP": np.linalg.solve(sigma, vols),
    }
    print(f"\nfigure 1: {n} stocks, {len(x)} days")
    rows = {}
    for name, w in books.items():
        s = np.sort(spectrum(sigma, w))[::-1]
        q = {f"rank {k}": s[min(k, n) - 1] for k in (1, 100, 200, 300, 400, n)}
        rows[name] = {**q, "held": int((w > 1e-5).sum()), "DR": ratio(sigma, w), "rho-presentative": bool(s[-1] > 0)}
    market = funds()["^SP500TR"].reindex(x.index).to_numpy()
    s = np.sort([np.corrcoef(market, col)[0, 1] for col in x.to_numpy().T])[::-1]
    rows["MKT"] = {
        **{f"rank {k}": s[min(k, n) - 1] for k in (1, 100, 200, 300, 400, n)},
        "rho-presentative": bool(s[-1] > 0),
    }
    print(pd.DataFrame(rows).T.to_string(float_format=lambda v: f"{v:.3f}"))
    held = books["MDP"] > 1e-5
    s = spectrum(sigma, books["MDP"])
    print(
        f"MDP: held assets' correlation {s[held].min():.4f} to {s[held].max():.4f}, "
        f"others at least {s[~held].min():.4f}"
    )


def figure_5() -> None:
    """Condition number of the correlation matrix against the bound on its long-only analogue."""
    x = universe("2016-03-01", "2017-03-31")
    rng = np.random.default_rng(5)  # capitalisations are not available: a random order instead
    x = x[rng.permutation(x.columns)]
    print(f"\nfigure 5: {x.shape[1]} stocks, {len(x)} days")
    rows = []
    for n in [25, 50, 100, 150, 200, 225, 250, 260, 270, 280, 300, 350, x.shape[1]]:
        c = np.corrcoef(x.iloc[:, :n].to_numpy().T)
        eig = np.linalg.eigvalsh(c)
        # Equation 6.74: the smallest long-only eigenvalue is at least 1 / DR^2.
        dr = ratio(c, mdp(c))
        rows.append({"n": n, "condition": eig[-1] / max(eig[0], 1e-16), "long-only bound": eig[-1] * dr**2, "DR": dr})
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.3g}"))


def fund_study(x: pd.DataFrame, label: str) -> None:
    """Figures 7, A.1 and A.2: judge funds from their returns alone."""
    f = funds().loc[x.index]
    f = f.loc[:, f.notna().mean() >= 0.98].fillna(0.0)
    f = f.rename(columns={"^SP500TR": "S&P 500 TR"})
    a = x.to_numpy() - x.to_numpy().mean(axis=0)
    sigma = a.T @ a / (len(a) - 1)
    vols = np.sqrt(np.diag(sigma))
    free = np.linalg.solve(sigma, vols)
    evw = 1 / vols
    top = ratio(sigma, free)

    def realised(y: np.ndarray, r: int = 32) -> tuple[float, float, float, float]:
        y = y - y.mean()
        size = np.linalg.norm(y)
        corr = lambda z: float(y @ z / size / np.linalg.norm(z))  # noqa: E731
        rho = np.sort(y @ a / size / np.linalg.norm(a, axis=0))
        return top * corr(a @ free), ratio(sigma, evw) / corr(a @ evw), rho[:r].mean(), rho[0]

    cols = ["DR", "bound", "RM32", "RM1"]
    table = pd.DataFrame({c: realised(f[c].to_numpy()) for c in f}, index=cols).T
    capped = {r: mdp(sigma, r) for r in (1, 2, 4, 8, 16, 32, 64, 128, 256) if r < len(vols)}
    exact = pd.DataFrame({f"MDP 1/{r}": realised(a @ w) for r, w in capped.items()}, index=cols).T
    exact.loc["EVW"] = realised(a @ evw)
    print(
        f"\nfigures 7, A.1, A.2 on {label}: {x.shape[1]} assets, {len(x)} days, "
        f"{table.shape[0]} funds; DR of the free MDP {top:.2f}"
    )
    print(exact.round(3).to_string())
    gap = max(abs(ratio(sigma, w) - realised(a @ w)[0]) for w in capped.values())
    print(f"prop. 7.3: DR from returns alone equals DR from weights, largest gap {gap:.1e}")
    print("computed portfolios above the bound:", int((exact["DR"] >= exact["bound"] - 1e-3).sum()), "of", len(exact))
    above = table[(table["DR"] >= table["bound"]) & (table["bound"] > 0)]
    print("funds that could be maximally rho-presentative:", list(above.index) or "none")
    print(table[table["RM1"] > -1].sort_values("RM32", ascending=False).head(6).round(3).to_string())
    print(table.loc[[c for c in ("SPY", "RSP", "USMV", "SPLV") if c in table.index]].round(3).to_string())
    short = table[table["RM32"] < 0]
    print(
        f"DR below one: {int((table['DR'] < 1).sum())} funds; "
        f"negative average exposure (short funds): {sorted(table[table['bound'] < 0].index)}"
    )
    print(f"negative RM32: {len(short)} funds")


if __name__ == "__main__":
    figure_1()
    figure_5()
    fund_study(universe("2013-01-01", "2017-03-31"), "S&P 500 members")
    fund_study(portfolios("49_Industry_Portfolios")[0].loc["2013-01-01":"2017-03-31"], "49 industries")
