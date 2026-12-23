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
import zipfile
from dataclasses import dataclass, field

import pandas as pd

MAX_BYTES = 50 * 1024 * 1024
SUPPORTED = (".csv", ".parquet", ".xlsx", ".xls")
MAX_ROWS = 2_000_000
MAX_COLUMNS = 1_000
MAX_CELLS = 10_000_000
MAX_EXPANDED_BYTES = 500 * 1024 * 1024  # decompressed size of a Parquet table or an Excel archive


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


def _check_shape(rows: int, cols: int) -> None:
    if cols > MAX_COLUMNS:
        raise UploadError(f"file has {cols} columns; the limit is {MAX_COLUMNS}")
    if rows > MAX_ROWS:
        raise UploadError(f"file has more than {MAX_ROWS} rows (the limit); nothing was loaded")
    if rows * cols > MAX_CELLS:
        raise UploadError(f"file has more than {MAX_CELLS} cells ({cols} columns); nothing was loaded")


def _too_expanded() -> UploadError:
    return UploadError(f"file expands to more than {MAX_EXPANDED_BYTES // 1_000_000} MB; nothing was loaded")


def _read_parquet(content: bytes) -> pd.DataFrame:
    """Check the footer first, then decode in small batches with strings kept dictionary-encoded while their size is counted."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(io.BytesIO(content))
    md = pf.metadata
    _check_shape(md.num_rows, md.num_columns)
    if sum(md.row_group(i).total_byte_size for i in range(md.num_row_groups)) > MAX_EXPANDED_BYTES:
        raise _too_expanded()
    strings = [f.name for f in pf.schema_arrow if pa.types.is_string(f.type) or pa.types.is_binary(f.type)
               or pa.types.is_large_string(f.type) or pa.types.is_large_binary(f.type)]
    total = 0
    for batch in pq.ParquetFile(io.BytesIO(content), read_dictionary=strings).iter_batches(batch_size=4096):
        for col in batch.columns:
            if pa.types.is_dictionary(col.type):
                lengths = pc.binary_length(col.dictionary)
                total += pc.sum(pc.take(lengths, col.indices)).as_py() or 0
            else:
                total += col.nbytes
        if total > MAX_EXPANDED_BYTES:
            raise _too_expanded()
    return pd.read_parquet(io.BytesIO(content))


def _check_xlsx(content: bytes, sheet: str | int | None) -> None:
    """Bound the unzipped size, then count rows and columns actually present (the declared dimension is not trusted)."""
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as z:
            if sum(i.file_size for i in z.infolist()) > MAX_EXPANDED_BYTES:
                raise _too_expanded()
    except zipfile.BadZipFile:
        return  # the parser below reports it
    import openpyxl

    wb = openpyxl.load_workbook(io.BytesIO(content), read_only=True, data_only=True)
    try:
        if sheet is None and len(wb.sheetnames) != 1:
            return  # refused below as ambiguous
        name = sheet if isinstance(sheet, str) else wb.sheetnames[sheet or 0]
        ws = wb[name]
        ws.reset_dimensions()
        width = 1
        for n, row in enumerate(ws.iter_rows(values_only=True)):
            width = max(width, len(row))
            _check_shape(n, width)
    finally:
        wb.close()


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
            _check_shape(0, len(header))
            nrows = min(MAX_ROWS, MAX_CELLS // max(len(header), 1)) + 1  # read one extra row to detect excess
            df = pd.read_csv(io.BytesIO(content), nrows=nrows)  # default NA tokens only; nothing is filled
            steps.append("parsed CSV with pandas defaults (empty / 'NA' / 'NaN' / 'null' cells become missing)")
        elif ext == ".parquet":
            df = _read_parquet(content)
            steps.append("parsed Parquet")
        else:
            if ext == ".xlsx":
                _check_xlsx(content, sheet)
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
    _check_shape(*df.shape)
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
