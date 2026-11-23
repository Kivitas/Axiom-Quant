"""FRED / ALFRED series via the public fredgraph CSV endpoints (no API key).

``series(id)`` returns the latest-vintage series. ``vintage(id, date)`` returns the series as it was published on
``date`` (ALFRED real-time data), which avoids look-ahead from later revisions.
Missing observations (".") become NaN, never filled.
"""

from __future__ import annotations

import io

import pandas as pd

from .store import fetch

FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={id}"
ALFRED = "https://alfred.stlouisfed.org/graph/alfredgraph.csv?id={id}&vintage_date={vd}"


def _parse(path) -> pd.Series:
    df = pd.read_csv(io.BytesIO(path.read_bytes()), na_values=["."])
    date_col, val_col = df.columns[0], df.columns[1]
    s = pd.Series(df[val_col].astype(float).to_numpy(), index=pd.to_datetime(df[date_col]), name=val_col)
    return s


def dataset_id(series_id: str, vintage_date: str | None = None) -> str:
    return f"fred_{series_id}" + (f"_vintage_{vintage_date}" if vintage_date else "") + ".csv"


def series(series_id: str, refresh: bool = False) -> pd.Series:
    p = fetch(
        dataset_id(series_id), FRED.format(id=series_id), "FRED public CSV; check series-specific copyright", refresh
    )
    return _parse(p)


def vintage(series_id: str, vintage_date: str, refresh: bool = False) -> pd.Series:
    p = fetch(
        dataset_id(series_id, vintage_date),
        ALFRED.format(id=series_id, vd=vintage_date),
        "ALFRED public CSV (real-time vintage)",
        refresh,
    )
    return _parse(p)
