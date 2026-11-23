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
