# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Choueifaty and Coignard (2008), exhibits 1 to 4, 6 and 7, on public data.

The paper used the stocks of the S&P 500 and the Euro Stoxx Large Cap. Here the
universes are the 49 US industries and the 25 European size and value portfolios of Ken
French's library (no survivorship bias, but portfolios instead of stocks), and the
S&P 500 members Yahoo still has prices for (stocks, but with survivorship bias and only
from 1996). Exhibit 5 needs Lehman's proprietary ERA factor model and is left out.

uv run --with pyarrow python examples/tobam/study_2008.py
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from data import compound, french, funds, portfolios, riskfree, stocks
from engine import Backtest, Task, month_ends, regress, run, sharpe_gap, summary

END = pd.Timestamp("2008-02-29")
PERIODS = {"full": ("1992", "2008"), "to 2000": ("1992", "2000"), "2001 on": ("2001", "2008")}


def tasks(
    returns: pd.DataFrame,
    caps: pd.DataFrame | None,
    start: str,
    eligible: Callable[[pd.Timestamp], list[str]] | None = None,
    **limits: object,
) -> list[Task]:
    """Month-end tasks with 250 days of history."""
    out = []
    for date in month_ends(returns.index, start, "2008-01-31"):
        window = returns.loc[:date].tail(250)
        names = window.columns[window.notna().sum() >= 250]
        if eligible is not None:
            names = names.intersection(eligible(date))
        cap = None if caps is None else caps.loc[: date + pd.offsets.MonthEnd(0)].iloc[-1][names]
        out.append(Task(date, window[names], cap, **limits))
    return out


def report(
    label: str, test: Backtest, factors: pd.DataFrame, rf: pd.Series, market: pd.Series | None = None
) -> pd.DataFrame:
    """Print the exhibits for one universe."""
    monthly = compound(test.returns)
    if market is not None:
        monthly["MKT"] = compound(market).reindex(monthly.index)
    print(f"\n=== {label}: {monthly.index[0]:%Y-%m} to {monthly.index[-1]:%Y-%m}")
    for name, (a, b) in PERIODS.items():
        part = monthly.loc[a:b]
        table = summary(part, rf)
        print(
            f"[{name}]",
            (100 * table[["return", "excess", "vol"]]).round(1).join(table["sharpe"].round(2)).T.to_string(),
            sep="\n",
        )
    for other in ("MV", "EW", "MKT"):
        print(f"Sharpe MDP - {other}: {sharpe_gap(monthly['MDP'], monthly[other], rf)}")
    print("Fama-French, monthly alpha in %")
    for name, (a, b) in PERIODS.items():
        for s in ("MDP", "MV", "EW"):
            t = regress((monthly[s] - rf).loc[a:b].dropna(), factors)
            cells = " ".join(
                f"{k} {t.coef[k] * (100 if k == 'alpha' else 1):5.2f} ({t.t[k]:6.2f})"
                for k in ("Mkt-RF", "HML", "SMB", "alpha")
            )
            print(f"  {name:8s} {s:4s} {cells}")
    print("names held", test.names.round(0).to_dict(), "| turnover p.a.", test.turnover.round(2).to_dict())
    print("largest risk contribution", test.checks.xs("max_rc", axis=1, level=1).max().round(3).to_dict())
    print("largest sum of weights over 5%", test.checks.xs("over5", axis=1, level=1).max().round(3).to_dict())
    print("average DR", test.dr.mean().round(2).to_dict())
    if "MKT" in test.dr:
        r = test.dr["MDP"] / test.dr["MKT"]
        print(f"exhibit 7: DR(MDP)/DR(MKT) mean {r.mean():.2f}, min {r.min():.2f}, max {r.max():.2f}")
    return monthly


def subsets(
    label: str,
    returns: pd.DataFrame,
    build: Callable[[pd.DataFrame], list[Task]],
    rf: pd.Series,
    full: pd.DataFrame,
) -> None:
    """Exhibit 6: drop a random third of the universe, three times."""
    rng = np.random.default_rng(2008)
    cols = np.array(returns.columns)
    rows = {"full": summary(full[["MDP"]], rf).iloc[0]}
    corr = {}
    for k in range(3):
        keep = rng.choice(cols, size=round(len(cols) * 2 / 3), replace=False)
        test = run(returns, build(returns[sorted(keep)]), END, 12)
        monthly = compound(test.returns)
        rows[f"subset {k + 1}"] = summary(monthly, rf).loc["MDP"]
        corr[f"subset {k + 1}"] = round(monthly["MDP"].corr(full["MDP"]), 3)
    print(f"exhibit 6, {label}")
    print(pd.DataFrame(rows).T.round(3).to_string())
    print("correlation with the full MDP", corr)


def industries() -> None:
    """Exhibits 2, 4, 6 and 7 on the 49 US industries."""
    returns, caps = portfolios("49_Industry_Portfolios")
    rf, factors = riskfree(daily=False), french("F-F_Research_Data_Factors_CSV")[["Mkt-RF", "HML", "SMB"]] / 100
    limits = {"max_weight": 0.10}
    test = run(returns, tasks(returns, caps, "1991-12-01", **limits), END, 12)
    full = report("US, 49 industries (10% cap)", test, factors, rf)
    subsets("49 industries", returns, lambda r: tasks(r, None, "1991-12-01", strategies=("MDP",), **limits), rf, full)


def europe() -> None:
    """Exhibits 1, 3, 6 and 7 on 25 European portfolios, in US dollars."""
    returns, caps = portfolios("Europe_25_Portfolios_ME_BE-ME")
    rf, factors = riskfree(daily=False), french("Europe_3_Factors_CSV")[["Mkt-RF", "HML", "SMB"]] / 100
    limits = {"max_weight": 0.10}
    test = run(returns, tasks(returns, caps, "1991-12-01", **limits), END, 12)
    full = report("Europe, 25 size/value portfolios (10% cap)", test, factors, rf)
    subsets("Europe", returns, lambda r: tasks(r, None, "1991-12-01", strategies=("MDP",), **limits), rf, full)


def sp500() -> None:
    """Exhibits 2, 4 and 6 on the S&P 500 members with surviving prices."""
    returns, members = stocks()
    rf, factors = riskfree(daily=False), french("F-F_Research_Data_Factors_CSV")[["Mkt-RF", "HML", "SMB"]] / 100
    current = lambda date: members[:date].iloc[-1]  # noqa: E731
    limits = {"max_weight": 0.10, "max_risk": 0.04}
    build = tasks(returns, None, "1996-01-01", current, strategies=("EW", "MV", "MDP"), **limits)
    counts = [len(t.window.columns) for t in build]
    print(f"\nS&P 500 members with prices: {counts[0]} at the start, {counts[-1]} at the end, of about 500")
    test = run(returns, build, END, 12)
    market = funds()["^SP500TR"].loc[test.returns.index]
    full = report("US, S&P 500 members (10% cap, 4% risk)", test, factors, rf, market)
    subsets(
        "S&P 500", returns, lambda r: tasks(r, None, "1996-01-01", current, strategies=("MDP",), **limits), rf, full
    )


if __name__ == "__main__":
    import sys

    for part in sys.argv[1:] or ["industries", "europe", "sp500"]:
        globals()[part]()
