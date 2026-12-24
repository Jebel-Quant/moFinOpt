# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Choueifaty, Froidure and Reynier (2013), figure 1 and tables 6 to 8, on public data.

The paper used the stocks of the MSCI World. The universe here is Ken French's 100
developed-market portfolios (25 size and value portfolios in each of Europe, Japan,
North America and Asia Pacific ex Japan, in US dollars). As in the paper: half of the
universe by capitalisation, rebalancing at the end of May and November, one year of
daily returns, regional weights at most 5 points over the market's, and a correction
for closing times. With portfolios for stocks a 1.5 % cap would leave no freedom, so the
cap is 10 %. The turnover penalty is left out and so is the MSCI minimum volatility
index, which is licensed.

uv run --with pyarrow python examples/tobam/study_2013.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from data import compound, french, riskfree, world
from engine import Task, estimate_covariance, month_ends, ratio, regress, run, sharpe_gap

START, END = pd.Timestamp("1998-12-31"), pd.Timestamp("2010-12-31")


def build(returns: pd.DataFrame, caps: pd.DataFrame, half: bool = True, **options: object) -> list[Task]:
    """Semi-annual tasks; the first portfolio is formed when the sample starts."""
    dates = [START, *month_ends(returns.index, "1999-01-01", "2010-12-30", (5, 11))]
    out = []
    for date in dates:
        date = returns.index[returns.index <= date][-1]
        cap = caps.loc[date + pd.offsets.MonthEnd(0)].dropna()
        names = cap.nlargest(len(cap) // 2).index if half else cap.index
        names = [c for c in returns.columns if c in set(names)]
        out.append(Task(date, returns.loc[:date].tail(261)[names].dropna(axis=1), cap, asynchronous=True, **options))
    return out


def main() -> None:
    """Run the strategies and print tables 6, 7 and 8."""
    returns, caps = world()
    limits = {"max_weight": 0.10, "regions": 0.05}
    everything = run(returns, build(returns, caps, half=False, strategies=("MKT",)), END, 2)
    plain = run(returns, build(returns, caps, strategies=("MKT", "EW", "ERC", "MV", "MDP"), **limits), END, 2)
    robust = run(returns, build(returns, caps, strategies=("ERC", "MV", "MDP"), shrink=0.5, **limits), END, 2)
    daily = pd.concat(
        [everything.returns, plain.returns.rename(columns={"MKT": "MKT/2"}), robust.returns.add_suffix("_PSD")], axis=1
    )
    turnover = pd.concat(
        [everything.turnover, plain.turnover.rename({"MKT": "MKT/2"}), robust.turnover.add_suffix("_PSD")]
    )
    names = pd.concat([everything.names, plain.names.rename({"MKT": "MKT/2"}), robust.names.add_suffix("_PSD")])
    cash_m = riskfree(daily=False)
    monthly = compound(daily)
    years = len(monthly) / 12
    annual = (1 + monthly).prod() ** (1 / years) - 1
    cash = (1 + cash_m.reindex(monthly.index)).prod() ** (1 / years) - 1
    vol_m, vol_d = monthly.std() * np.sqrt(12), daily.std() * np.sqrt(261)
    # Every ratio against the unshrunk covariance, so the columns compare.
    dr = {}
    sigma = {}
    for test, rename, suffix in ((plain, {"MKT": "MKT/2"}, ""), (robust, {}, "_PSD")):
        for s in test.dr:
            values = []
            for task in build(returns, caps, strategies=()):
                if task.date not in sigma:
                    sigma[task.date] = estimate_covariance(task)
                values.append(ratio(sigma[task.date], test.weights[task.date][s].to_numpy()))
            dr[rename.get(s, s) + suffix] = np.mean(values)
    dr["MKT"] = everything.dr["MKT"].mean()
    table = pd.DataFrame(
        {
            "return %": 100 * annual,
            "vol monthly %": 100 * vol_m,
            "vol daily %": 100 * vol_d,
            "turnover %": 100 * turnover,
            "TE daily %": 100 * daily.sub(daily["MKT"], axis=0).std() * np.sqrt(261),
            "DR": pd.Series(dr),
            "names": names,
            "sharpe monthly": (annual - cash) / vol_m,
            "sharpe daily": (annual - cash) / vol_d,
        }
    ).loc[daily.columns]
    print(f"World, {monthly.index[0]:%Y-%m} to {monthly.index[-1]:%Y-%m}; cash {100 * cash:.1f}%")
    print("tables 6 and 7")
    print(table.T.round(2).to_string())
    for other in ("MV", "ERC", "EW", "MKT"):
        print(f"Sharpe MDP - {other}: {sharpe_gap(monthly['MDP'], monthly[other], cash_m)}")
    factors = french("Developed_3_Factors_CSV")[["Mkt-RF", "SMB", "HML"]] / 100
    print("table 8, alpha annualised")
    for s in ("EW", "ERC", "MV", "MDP"):
        t = regress(monthly[s] - cash_m.reindex(monthly.index), factors)
        alpha = 100 * ((1 + t.coef["alpha"]) ** 12 - 1)
        cells = " ".join(f"{k} {t.coef[k]:5.2f} ({t.t[k]:6.2f})" for k in factors)
        print(f"  {s:4s} {cells} alpha {alpha:5.2f}% ({t.t['alpha']:5.2f}) R2 {t.attrs['r2']:.0%}")
    print(
        "end of 2010: DR^2 of the market and of the MDP",
        (everything.dr["MKT"].iloc[-1] ** 2).round(1),
        (plain.dr["MDP"].iloc[-1] ** 2).round(1),
    )


if __name__ == "__main__":
    main()
