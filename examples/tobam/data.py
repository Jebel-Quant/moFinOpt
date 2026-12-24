# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Read the files ``fetch.py`` downloaded, as decimal returns on a date index."""

from __future__ import annotations

import io
import zipfile

import numpy as np
import pandas as pd
from fetch import CACHE, REGIONS, members


def french(name: str, section: str = "") -> pd.DataFrame:
    """One table of a data-library file: the first one after a line containing ``section``."""
    archive = zipfile.ZipFile(CACHE / f"{name}.zip")
    lines = archive.read(archive.namelist()[0]).decode("latin1").splitlines()
    start = next(i for i, line in enumerate(lines) if section in line)
    start = next(i for i in range(start, len(lines)) if lines[i].lstrip().startswith(","))
    stop = start + 1
    while stop < len(lines) and lines[stop].strip()[:6].isdigit():
        stop += 1
    table = pd.read_csv(io.StringIO("\n".join(lines[start:stop])), index_col=0, skipinitialspace=True)
    table.columns = table.columns.str.strip()
    dates = table.index.astype(str).str.strip()
    daily = len(dates[0]) == 8
    table.index = pd.to_datetime(dates, format="%Y%m%d" if daily else "%Y%m")
    if not daily:
        table.index = table.index + pd.offsets.MonthEnd(0)
    return table.astype(float).where(table > -99)


def portfolios(name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily value-weighted returns and month-end market capitalisations.

    The library's average firm size is as of the month's start, so the caps at the end
    of month ``t`` are the entry for ``t + 1``.
    """
    returns = french(f"{name}_daily_CSV", "Average Value Weighted Returns") / 100
    caps = french(f"{name}_CSV", "Number of Firms") * french(f"{name}_CSV", "Average Firm Size")
    caps.columns = returns.columns
    return returns, caps.shift(-1)


def world() -> tuple[pd.DataFrame, pd.DataFrame]:
    """The four developed regions' 25 size and value portfolios, in US dollars."""
    parts = {r: portfolios(f"{r}_25_Portfolios_ME_BE-ME") for r in REGIONS}
    returns = pd.concat({r: p[0] for r, p in parts.items()}, axis=1)
    caps = pd.concat({r: p[1] for r, p in parts.items()}, axis=1)
    for table in (returns, caps):
        table.columns = [f"{r}|{c}" for r, c in table.columns]
    return returns, caps


def stocks() -> tuple[pd.DataFrame, pd.Series]:
    """Daily returns of past and present S&P 500 members, and the membership lists.

    Yahoo has no prices for many delisted companies, so this universe has survivorship
    bias. Daily moves beyond -80 % / +300 % are treated as data errors.
    """
    prices = pd.read_parquet(CACHE / "stocks.parquet").sort_index()
    prices.index = prices.index.tz_localize(None)
    returns = prices.pct_change(fill_method=None)
    return returns.where((returns > -0.8) & (returns < 3.0)), members()


def funds() -> pd.DataFrame:
    """Daily returns of the funds and of the S&P 500 total return index."""
    prices = pd.read_parquet(CACHE / "funds.parquet").sort_index()
    prices.index = prices.index.tz_localize(None)
    return prices.pct_change(fill_method=None)


def riskfree(daily: bool) -> pd.Series:
    """The one-month Treasury bill return."""
    return french(f"F-F_Research_Data_Factors_{'daily_' if daily else ''}CSV")["RF"] / 100


def yields() -> pd.DataFrame:
    """Month-end Treasury yields in percent."""
    return pd.read_csv(CACHE / "yields.csv", index_col=0, parse_dates=True).astype(float).resample("ME").last()


def compound(returns: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """Monthly returns from daily ones."""
    return np.expm1(np.log1p(returns).resample("ME").sum())
