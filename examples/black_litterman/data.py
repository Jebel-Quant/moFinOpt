# Copyright (c) 2026 Jebel-Quant
# SPDX-License-Identifier: MIT
"""Ken French's industry portfolios and factors, cached in ``build/black_litterman``.

uv run python examples/black_litterman/data.py   # downloads the four files
"""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

CACHE = Path(__file__).resolve().parents[2] / "build" / "black_litterman"
SOURCE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FILES = (
    "49_Industry_Portfolios_CSV",
    "49_Industry_Portfolios_daily_CSV",
    "F-F_Research_Data_Factors_CSV",
    "F-F_Research_Data_5_Factors_2x3_daily_CSV",
)
# An approximation of the GICS sectors, in the order of Bertsimas et al., table 1.
SECTORS = {
    "Energy": ("Coal", "Oil"),
    "Materials": ("Chems", "Rubbr", "Steel", "Gold", "Mines", "Paper", "Boxes"),
    "Industrials": (
        *("BldMt", "Cnstr", "FabPr", "Mach", "ElcEq", "Aero", "Ships", "Guns", "BusSv", "Trans", "Whlsl", "Other"),
    ),
    "Consumer discretionary": ("Toys", "Fun", "Books", "Clths", "Txtls", "Autos", "PerSv", "Rtail", "Meals"),
    "Consumer staples": ("Agric", "Food", "Soda", "Beer", "Smoke", "Hshld"),
    "Health care": ("Hlth", "MedEq", "Drugs"),
    "Financials": ("Banks", "Insur", "Fin"),
    "Information technology": ("Hardw", "Softw", "Chips", "LabEq"),
    "Telecommunications": ("Telcm",),
    "Utilities": ("Util",),
    "Real estate": ("RlEst",),
}


def download() -> None:
    """Fetch the files that are not cached yet."""
    CACHE.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        target = CACHE / f"{name}.zip"
        if not target.exists():
            with urllib.request.urlopen(f"{SOURCE}{name}.zip", timeout=60) as reply:  # noqa: S310  # nosec B310 - constant https URL
                target.write_bytes(reply.read())
            print("downloaded", name)


def french(name: str, section: str = "") -> pd.DataFrame:
    """The first table of a file after a line containing ``section``; missing values are NaN."""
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
    monthly = len(dates[0]) == 6
    table.index = pd.to_datetime(dates, format="%Y%m" if monthly else "%Y%m%d")
    if monthly:
        table.index = table.index + pd.offsets.MonthEnd(0)
    return table.astype(float).where(table > -99)


def caps() -> pd.DataFrame:
    """Industry capitalisations at the start of each month, as the library reports them."""
    name = "49_Industry_Portfolios_CSV"
    return french(name, "Number of Firms") * french(name, "Average Firm Size")


def riskfree() -> pd.Series:
    """The monthly Treasury bill return."""
    return french("F-F_Research_Data_Factors_CSV")["RF"] / 100


def sectors() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Monthly value-weighted returns and start-of-month market shares of the eleven sectors."""
    returns = french("49_Industry_Portfolios_CSV", "Average Value Weighted Returns") / 100
    size = caps().where(returns.notna())
    value = pd.DataFrame({s: size[list(m)].sum(axis=1) for s, m in SECTORS.items()})
    gain = pd.DataFrame({s: (size * returns)[list(m)].sum(axis=1) for s, m in SECTORS.items()})
    return (gain / value).replace([np.inf, -np.inf], np.nan), value.div(value.sum(axis=1), axis=0)


def daily() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Daily industry returns, the five factors with ``RF``, and start-of-month market shares."""
    returns = french("49_Industry_Portfolios_daily_CSV", "Average Value Weighted Returns") / 100
    factors = french("F-F_Research_Data_5_Factors_2x3_daily_CSV") / 100
    size = caps()
    size.columns = returns.columns
    return returns, factors, size.div(size.sum(axis=1), axis=0)


if __name__ == "__main__":
    download()
