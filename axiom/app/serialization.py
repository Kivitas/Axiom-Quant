"""Table -> JSON helpers shared by the server, saves and derived datasets."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

PREVIEW_ROWS = 20
PREVIEW_CELL_CHARS = 1000


def cell(v: Any) -> Any:
    if v is None or v is pd.NaT:
        return None
    if isinstance(v, pd.Timestamp):
        return v.isoformat()
    if isinstance(v, (float, np.floating)):
        f = float(v)
        return f if np.isfinite(f) else None
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (np.integer, int)):
        i = int(v)
        return i if -(2**63) <= i < 2**64 else str(i)
    if isinstance(v, (str, bytes)):
        return v.decode(errors="replace") if isinstance(v, bytes) else v
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    return str(v)


def to_series(df: pd.DataFrame, offset: int = 0, limit: int | None = None) -> dict[str, Any]:
    """``{"dates": [...], "columns": {name: [value|null]}}``; missing stays null. Without a date column dates are row numbers."""
    offset = min(offset, len(df))
    sub = df.iloc[offset: None if limit is None else offset + limit]
    dcol = next((c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])), None)
    if "date" in df.columns and pd.api.types.is_datetime64_any_dtype(df["date"]):
        dcol = "date"
    if dcol is not None:
        dates = [None if pd.isna(t) else pd.Timestamp(t).isoformat()[:10] if pd.Timestamp(t).time().isoformat() == "00:00:00"
                 else pd.Timestamp(t).isoformat() for t in sub[dcol]]
    else:
        dates = [str(i) for i in range(offset, offset + len(sub))]
    cols = {str(c): [cell(v) for v in sub[c].tolist()] for c in df.columns if c != dcol}
    return {"dates": dates, "columns": cols}


def preview_rows(df: pd.DataFrame) -> list[dict[str, Any]]:
    sub = df.head(PREVIEW_ROWS)
    return [{str(c): _preview_cell(v) for c, v in row.items()} for row in sub.to_dict(orient="records")]


def _preview_cell(v: Any) -> Any:
    """A preview only: very long text is cut and marked as such (the stored dataset is unchanged)."""
    v = cell(v)
    if isinstance(v, str) and len(v) > PREVIEW_CELL_CHARS:
        return f"{v[:PREVIEW_CELL_CHARS]}... [truncated for preview: {len(v)} characters]"
    return v
