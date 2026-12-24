# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Download the public data behind the empirical studies into ``build/tobam`` (git-ignored).

Nothing is redistributed here: Ken French's data library, Yahoo Finance prices, the
S&P 500 membership history of github.com/fja05680/sp500 and FRED yields.

uv run --with yfinance --with pyarrow python examples/tobam/fetch.py
"""

from __future__ import annotations

import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

CACHE = Path(__file__).resolve().parents[2] / "build" / "tobam"
FRENCH = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
MEMBERS = "https://raw.githubusercontent.com/fja05680/sp500/master/S%26P%20500%20Historical%20Components.csv"
YIELDS = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS10,DGS2,DGS3MO"
REGIONS = ("Europe", "Japan", "North_America", "Asia_Pacific_ex_Japan")
FILES = [
    *(f"{r}_25_Portfolios_ME_BE-ME{d}_CSV" for r in REGIONS for d in ("", "_daily")),
    "49_Industry_Portfolios_CSV",
    "49_Industry_Portfolios_daily_CSV",
    "F-F_Research_Data_Factors_CSV",
    "F-F_Research_Data_Factors_daily_CSV",
    "F-F_Research_Data_5_Factors_2x3_CSV",
    "F-F_Research_Data_5_Factors_2x3_daily_CSV",
    "F-F_Momentum_Factor_CSV",
    "F-F_Momentum_Factor_daily_CSV",
    "Europe_3_Factors_CSV",
    "Developed_3_Factors_CSV",
]
# US equity mutual funds and ETFs alive in January 2013, with inverse funds as in appendix A.2.
# fmt: off
FUNDS = [
    "SPY", "IVV", "VFINX", "VTI", "VTSMX", "RSP", "DIA", "QQQ", "IWM", "IWB", "IWV", "IWD",
    "IWF", "IWN", "IWO", "IJH", "IJR", "MDY", "OEF", "USMV", "SPLV", "SPHB", "SDY", "DVY",
    "VIG", "VYM", "HDV", "NOBL", "PRF", "MTUM", "QUAL", "XLB", "XLE", "XLF", "XLI", "XLK",
    "XLP", "XLU", "XLV", "XLY", "VNQ", "IYR", "FCNTX", "AGTHX", "AIVSX", "AWSHX", "ANCFX", "AMCPX",
    "DODGX", "VWNFX", "VWUSX", "VPMCX", "VPCCX", "VEIPX", "VTRIX", "VDIGX", "VIGRX", "VIVAX", "VEXMX", "VISVX",
    "NAESX", "VIMSX", "FMAGX", "FBGRX", "FDGRX", "FLPSX", "FAIRX", "FDVLX", "FEQIX", "FGRIX", "FUSEX", "PRFDX",
    "TRBCX", "PRGFX", "RPMGX", "TRVLX", "PRSVX", "OTCFX", "OAKMX", "OAKLX", "OAKBX", "LMVTX", "SEQUX", "CGMFX",
    "JENSX", "MUHLX", "PARNX", "TWCGX", "BEQGX", "TWEIX", "TWVLX", "ACGIX", "MSIGX", "OPPAX", "PIODX", "PINDX",
    "EVIBX", "DREVX", "SNXFX", "SWPPX", "SWTSX", "SWANX", "JAVTX", "JAMRX", "MFEGX", "MEIAX", "MITTX", "CSTGX",
    "ACSTX", "GTVLX", "FKGRX", "FRDPX", "TEGIX", "NYVTX", "SLASX", "HACAX", "HFCGX", "BRSIX", "BRLIX", "WAAEX",
    "RYTRX", "PENNX", "YACKX", "TWEBX", "CAAPX", "ARGFX", "SH", "SDS", "SPXU", "PSQ", "QID", "SQQQ",
    "DOG", "DXD", "SDOW", "RWM", "TWM", "SRTY", "SPXS", "TZA", "FAZ", "HDGE", "GRZZX",
]
# fmt: on


def french(name: str) -> None:
    """One zipped CSV of the data library."""
    target = CACHE / f"{name}.zip"
    if not target.exists():
        with urllib.request.urlopen(FRENCH + name + ".zip", timeout=60) as reply:  # noqa: S310  # nosec B310 - constant https URL
            target.write_bytes(reply.read())


def text(url: str, name: str) -> None:
    """One plain file."""
    target = CACHE / name
    if not target.exists():
        with urllib.request.urlopen(url, timeout=60) as reply:  # noqa: S310  # nosec B310 - constant https URL
            target.write_bytes(reply.read())


def yahoo(tickers: list[str], name: str, start: str, end: str) -> None:
    """Adjusted closes, in chunks; a finished chunk is kept, so a rerun resumes."""
    import yfinance as yf

    parts = []
    for i in range(0, len(tickers), 150):
        part = CACHE / f"{name}-{i // 150}.parquet"
        if not part.exists():
            got = yf.download(tickers[i : i + 150], start=start, end=end, auto_adjust=True, progress=False, threads=8)
            got["Close"].dropna(axis=1, how="all").to_parquet(part)
            time.sleep(1)
        parts.append(pd.read_parquet(part))
        print(name, i, parts[-1].shape, flush=True)
    pd.concat(parts, axis=1).to_parquet(CACHE / f"{name}.parquet")


def members() -> pd.Series:
    """The S&P 500 tickers at each change date."""
    table = pd.read_csv(CACHE / "members.csv", index_col=0, parse_dates=True)
    return table["tickers"].str.replace(".", "-").str.split(",")


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(french, FILES))
    text(MEMBERS, "members.csv")
    text(YIELDS, "yields.csv")
    if "--no-stocks" not in sys.argv:
        everyone = sorted({t for row in members()[:"2022-09-30"] for t in row})
        yahoo([*FUNDS, "^SP500TR"], "funds", "1990-01-01", "2022-10-01")
        yahoo(everyone, "stocks", "1993-12-01", "2022-10-01")
