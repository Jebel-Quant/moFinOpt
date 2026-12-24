# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""TOBAM's dashboard "Maximum Diversification vs Minimum Volatility" (2022), figures 3 to 9.

TOBAM compared its Anti-Benchmark USA fund with the MSCI USA Minimum Volatility index,
December 1998 to September 2022. Neither is public in full, so both strategies are
rebuilt from the S&P 500 members Yahoo has prices for (survivorship bias) and from the 49
US industries (none), with two years of daily data and monthly rebalancing.

uv run --with pyarrow python examples/tobam/study_2022.py [stocks|industries]
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from data import compound, french, funds, portfolios, riskfree, stocks, yields
from engine import Task, estimate_covariance, month_ends, ratio, regress, run, sharpe_gap

END = pd.Timestamp("2022-09-30")


def main(kind: str) -> None:
    """Build the strategies on one universe and print the figures' numbers."""
    if kind == "stocks":
        returns, members = stocks()
        limits = {"max_weight": 0.10, "max_risk": 0.04}
        eligible = lambda date: members[:date].iloc[-1]  # noqa: E731
    else:
        returns, _ = portfolios("49_Industry_Portfolios")
        limits = {"max_weight": 0.10}
        eligible = lambda _: list(returns.columns)  # noqa: E731
    market = funds()["^SP500TR"]
    tasks = []
    for date in month_ends(returns.index, "1998-12-01", "2022-09-30"):
        window = returns.loc[:date].tail(500)
        names = window.columns[window.notna().sum() >= 490].intersection(eligible(date))
        tasks.append(Task(date, window[names].fillna(0.0), strategies=("EW", "MV", "MDP"), **limits))
    last, tasks = tasks[-1], tasks[:-1]
    test = run(returns, tasks, END, 12)
    monthly = compound(test.returns)
    monthly.insert(0, "MKT", compound(market).reindex(monthly.index))
    print(
        f"=== {kind}: {monthly.index[0]:%Y-%m} to {monthly.index[-1]:%Y-%m}, "
        f"{len(tasks[0].window.columns)} to {len(last.window.columns)} assets"
    )

    from engine import rebalance

    books = {s: b[0] for s, b in rebalance(last).items()}
    sigma = estimate_covariance(last)
    vols = pd.Series(np.sqrt(np.diag(sigma)), index=last.window.columns)
    corr = sigma / np.outer(vols, vols)
    average = pd.Series((corr.sum(axis=1) - 1) / (len(corr) - 1), index=vols.index)
    print("figure 3, weights at the end of September 2022 by quintile (Q1 lowest)")
    for label, key in (("volatility", vols), ("average correlation", average)):
        bucket = pd.qcut(key, 5, labels=[f"Q{i}" for i in range(1, 6)])
        print(
            label,
            "\n",
            pd.DataFrame({s: 100 * w.groupby(bucket, observed=True).sum() for s, w in books.items()})
            .T.round(0)
            .to_string(),
        )

    years = len(monthly) / 12
    annual = (1 + monthly).prod() ** (1 / years) - 1
    vol = monthly.std() * np.sqrt(12)
    daily = test.returns.assign(MKT=market.reindex(test.returns.index))[monthly.columns]
    level = (1 + daily).cumprod()
    drawdown = 1 - level / level.cummax().clip(lower=1)
    table = pd.DataFrame(
        {
            "return %": 100 * annual,
            "vol monthly %": 100 * vol,
            "vol daily %": 100 * daily.std() * np.sqrt(252),
            "return/risk": annual / vol,
            "max drawdown %": 100 * drawdown.max(),
        }
    )
    table["DR^2 Sep 2022"] = pd.Series({s: ratio(sigma, w.to_numpy()) ** 2 for s, w in books.items()})
    print("figures 4 and 5\n", table.T.round(2).to_string())

    for other in ("MV", "EW", "MKT"):
        gap = sharpe_gap(monthly["MDP"], monthly[other], riskfree(daily=False))
        print(f"Sharpe MDP - {other}: {gap}")
    print("figures 6 and 7")
    m = monthly["MKT"]
    for s in ("MDP", "MV"):
        relative = monthly[s] - m
        r2 = relative.corr(m) ** 2
        up, down = m > 0, m < 0
        print(
            f"  {s:4s} R2 of relative on market {r2:.0%}; "
            f"Q1 {(up & (relative > 0)).mean():.1%}, Q3 {(down & (relative < 0)).mean():.1%}; "
            f"participation up {monthly[s][up].mean() / m[up].mean():.0%}, "
            f"down {monthly[s][down].mean() / m[down].mean():.0%}"
        )

    rf, curve = riskfree(daily=False), yields()
    macro = pd.DataFrame(
        {
            "Mkt-Rf": m - rf.reindex(m.index),
            "T-bill": curve["DGS3MO"].diff() / 100,
            "Term spread": (curve["DGS10"] - curve["DGS2"]).diff() / 100,
        }
    ).dropna()
    print("figure 8, without the licensed credit spread")
    for s in ("MDP", "MV"):
        t = regress(monthly[s] - rf.reindex(m.index), macro)
        print(
            f"  {s:4s} unexplained {1200 * t.coef['alpha']:5.2f}% ({t.t['alpha']:5.2f}) "
            + " ".join(f"{k} {t.coef[k]:6.2f} ({t.t[k]:5.2f})" for k in macro)
            + f" R2 {t.attrs['r2']:.1%}"
        )

    five = french("F-F_Research_Data_5_Factors_2x3_CSV") / 100
    momentum = french("F-F_Momentum_Factor_CSV").iloc[:, 0] / 100
    factors = pd.DataFrame(
        {"size": five["SMB"], "value": five["HML"], "momentum": momentum, "quality": five["RMW"]}
    ).reindex(m.index)
    print("figure 9, rolling 36-month correlation of relative returns with factors: min, max, standard deviation")
    for s in ("MDP", "MV"):
        relative = monthly[s] - m
        cells = []
        for k in factors:
            roll = relative.rolling(36).corr(factors[k]).dropna()
            cells.append(f"{k} {roll.min():5.2f} {roll.max():5.2f} {roll.std():4.2f}")
        print(f"  {s:4s} " + " | ".join(cells))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "industries")
