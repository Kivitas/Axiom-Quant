"""User file uploads (CSV / Parquet / Excel), parsed locally (docs/APP_DATA_POLICY.md rule 4).

Missing values stay missing (NaN/NaT; never filled). Every transformation applied is listed in the provenance and must be
shown to the user. The SHA-256 is over the exact uploaded bytes. Files over ``MAX_BYTES`` or ambiguous (several Excel sheets
without an explicit ``sheet``, duplicate/blank column names, no rows) are rejected rather than guessed.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import io
import os
from dataclasses import dataclass, field

import pandas as pd

MAX_BYTES = 50 * 1024 * 1024
SUPPORTED = (".csv", ".parquet", ".xlsx", ".xls")


class UploadError(ValueError):
    """Raised with a clear, user-facing message when a file is rejected."""


@dataclass(frozen=True)
class UploadProvenance:
    filename: str
    sha256: str
    uploaded_at: str  # UTC ISO-8601
    rows: int
    cols: int
    transformations: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class UploadedDataset:
    data: pd.DataFrame  # the table as parsed (raw values; only the listed transformations applied)
    provenance: UploadProvenance


def _check_columns(df: pd.DataFrame) -> None:
    if df.shape[0] == 0 or df.shape[1] == 0:
        raise UploadError("file contains no data rows or no columns")
    names = [str(c) for c in df.columns]
    if any(n.strip() == "" or n.startswith("Unnamed:") for n in names):
        raise UploadError("file has blank column names; add a header row with a name for every column")
    if len(set(names)) != len(names):
        raise UploadError(
            "file has duplicate column names: " + ", ".join(sorted({n for n in names if names.count(n) > 1}))
        )


def _is_tradingview_csv(columns: list[str]) -> bool:
    low = {str(c).strip().lower() for c in columns}
    return "date" not in low and "time" in low and {"open", "high", "low", "close"}.issubset(low)


def parse_upload(
    filename: str,
    content: bytes,
    *,
    date_column: str | None = None,
    sheet: str | int | None = None,
    sort_by_date: bool = False,
    max_bytes: int = MAX_BYTES,
    detect_tradingview: bool = True,
) -> UploadedDataset:
    """Parse ``content`` (the uploaded bytes) named ``filename``.

    ``date_column`` (optional): parsed with ``pd.to_datetime`` strictly (unparseable -> UploadError, NaT stays NaT); if
    ``sort_by_date`` the rows are sorted ascending by it. Automatically detects TradingView CSV exports (``time`` +
    ``open,high,low,close``) when ``date_column`` is omitted. Every step is reported in ``transformations``.
    """
    if len(content) > max_bytes:
        raise UploadError(f"file is {len(content)} bytes; the limit is {max_bytes}")
    if not content:
        raise UploadError("file is empty")
    ext = os.path.splitext(filename)[1].lower()
    if ext not in SUPPORTED:
        raise UploadError(f"unsupported file type {ext!r}; supported: {', '.join(SUPPORTED)}")
    sha = hashlib.sha256(content).hexdigest()
    steps: list[str] = []
    try:
        if ext == ".csv":
            with io.TextIOWrapper(io.BytesIO(content), encoding="utf-8-sig", errors="replace", newline="") as tf:
                header = next(csv.reader(tf), [])
            dups = sorted({h for h in header if header.count(h) > 1})
            if dups:
                raise UploadError("file has duplicate column names: " + ", ".join(dups))
            df = pd.read_csv(io.BytesIO(content))  # default NA tokens only; nothing is filled
            steps.append("parsed CSV with pandas defaults (empty / 'NA' / 'NaN' / 'null' cells become missing)")
        elif ext == ".parquet":
            df = pd.read_parquet(io.BytesIO(content))
            steps.append("parsed Parquet")
        else:
            xl = pd.ExcelFile(io.BytesIO(content))
            if sheet is None:
                if len(xl.sheet_names) != 1:
                    raise UploadError(f"workbook has several sheets {xl.sheet_names}; choose one with 'sheet'")
                sheet = xl.sheet_names[0]
            df = pd.read_excel(xl, sheet_name=sheet)
            steps.append(f"parsed Excel sheet {sheet!r}")
    except UploadError:
        raise
    except Exception as exc:
        raise UploadError(f"could not parse {ext} file: {type(exc).__name__}: {str(exc)[:200]}") from None
    _check_columns(df)
    tv_mode = detect_tradingview and ext == ".csv" and date_column is None and _is_tradingview_csv(list(map(str, df.columns)))
    if tv_mode:
        col_map: dict[str, object] = {}
        for c in df.columns:
            norm_k = str(c).strip().lower()
            if norm_k in ("time", "open", "high", "low", "close", "volume") and norm_k in col_map:
                raise UploadError(f"TradingView CSV has colliding columns for {norm_k!r}: {col_map[norm_k]!r} and {c!r}")
            col_map[norm_k] = c
        time_col = col_map["time"]
        raw_t = df[time_col]
        steps.append("detected TradingView CSV export ('time' + OHLC)")
        try:
            if pd.api.types.is_numeric_dtype(raw_t):
                med = float(raw_t.dropna().abs().median()) if raw_t.notna().any() else 0.0
                unit = "ms" if med > 1e11 else "s"
                parsed_t = pd.to_datetime(raw_t, unit=unit, utc=True).dt.tz_localize(None)
                steps.append(f"parsed {time_col!r} as UTC unix {unit} -> 'date'")
            else:
                parsed_t = pd.to_datetime(raw_t, utc=True).dt.tz_localize(None)
                steps.append(f"parsed {time_col!r} as UTC timestamps -> 'date'")
        except (ValueError, TypeError, OverflowError):
            raise UploadError(f"TradingView time column {time_col!r} could not be parsed as dates") from None
        rename: dict[object, str] = {time_col: "date"}
        for std_name in ("open", "high", "low", "close"):
            orig = col_map[std_name]
            if orig != std_name:
                rename[orig] = std_name
        if "volume" in col_map and col_map["volume"] != "volume":
            rename[col_map["volume"]] = "volume"
            steps.append(f"renamed {col_map['volume']!r} -> 'volume'")
        df[time_col] = parsed_t
        df = df.rename(columns=rename)
        if not df["date"].is_monotonic_increasing:
            df = df.sort_values("date", kind="stable").reset_index(drop=True)
            steps.append("sorted rows ascending by 'date'")
        if df["date"].duplicated().any():
            steps.append("WARNING: column 'date' contains duplicate dates (left as is)")
    elif date_column is not None:
        if date_column not in df.columns:
            raise UploadError(f"date column {date_column!r} not found; columns are {list(map(str, df.columns))}")
        try:
            df[date_column] = pd.to_datetime(df[date_column])
        except (ValueError, TypeError):
            raise UploadError(f"column {date_column!r} could not be parsed as dates") from None
        steps.append(f"parsed column {date_column!r} as dates")
        if sort_by_date:
            df = df.sort_values(date_column, kind="stable").reset_index(drop=True)
            steps.append(f"sorted rows ascending by {date_column!r}")
        if df[date_column].duplicated().any():
            steps.append(f"WARNING: column {date_column!r} contains duplicate dates (left as is)")
    n_missing = int(df.isna().sum().sum())
    steps.append(f"missing cells left missing: {n_missing}")
    prov = UploadProvenance(
        filename=os.path.basename(filename),
        sha256=sha,
        uploaded_at=dt.datetime.now(dt.timezone.utc).isoformat(),
        rows=int(df.shape[0]),
        cols=int(df.shape[1]),
        transformations=tuple(steps),
    )
    return UploadedDataset(df, prov)
