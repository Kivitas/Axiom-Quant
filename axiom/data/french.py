"""Kenneth French data library: daily Fama-French factors (public CSV zip)."""

from __future__ import annotations

import io
import zipfile

import pandas as pd

from .store import fetch

BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/{name}_CSV.zip"


def daily_factors(name: str = "F-F_Research_Data_Factors_daily", refresh: bool = False) -> pd.DataFrame:
    """Daily factor returns in percent (as published). Columns include Mkt-RF, SMB, HML, RF."""
    p = fetch(f"french_{name}.zip", BASE.format(name=name), "Kenneth French data library, public", refresh)
    with zipfile.ZipFile(io.BytesIO(p.read_bytes())) as z:
        txt = z.read(z.namelist()[0]).decode("latin-1")
    lines = txt.splitlines()
    start = next(i for i, l in enumerate(lines) if l.strip().startswith("Mkt-RF") or ",Mkt-RF" in l)
    rows = []
    for l in lines[start + 1 :]:
        parts = [x.strip() for x in l.split(",")]
        if len(parts) < 2 or not parts[0].isdigit() or len(parts[0]) != 8:
            if rows:
                break
            continue
        rows.append(parts)
    cols = [c.strip() for c in lines[start].split(",")]
    cols[0] = "date"
    df = pd.DataFrame(rows, columns=cols[: len(rows[0])])
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
    return df.set_index("date").astype(float)


def daily_table(name: str, table: int = 0, refresh: bool = False) -> pd.DataFrame:
    """Any daily CSV from the French library (e.g. ``48_Industry_Portfolios_daily``, ``25_Portfolios_5x5_Daily``).

    The files contain several tables one after another (value-weighted, equal-weighted, ...); ``table`` picks one
    (0 = first, normally value-weighted returns in percent). Missing values coded -99.99 / -999 become NaN.
    """
    p = fetch(f"french_{name}.zip", BASE.format(name=name), "Kenneth French data library, public", refresh)
    with zipfile.ZipFile(io.BytesIO(p.read_bytes())) as z:
        txt = z.read(z.namelist()[0]).decode("latin-1")
    lines = txt.splitlines()
    tables, cur, header = [], [], None
    for i, l in enumerate(lines):
        parts = [x.strip() for x in l.split(",")]
        is_data = len(parts) > 1 and parts[0].isdigit() and len(parts[0]) == 8
        if is_data:
            if header is None:
                # header is the closest preceding non-empty line that has commas
                j = i - 1
                while j >= 0 and "," not in lines[j]:
                    j -= 1
                header = [x.strip() for x in lines[j].split(",")]
            cur.append(parts)
        elif cur:
            tables.append((header, cur))
            cur, header = [], None
    if cur:
        tables.append((header, cur))
    hdr, rows = tables[table]
    cols = ["date"] + [c for c in hdr[1:]]
    df = pd.DataFrame(rows, columns=cols[: len(rows[0])])
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
    df = df.set_index("date").astype(float)
    return df.where(~df.isin([-99.99, -999.0]))
