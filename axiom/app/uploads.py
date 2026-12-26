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
import itertools
import os
import re
import zipfile
from dataclasses import dataclass, field
from typing import Iterator

import numpy as np
import pandas as pd

MAX_BYTES = 50 * 1024 * 1024
SUPPORTED = (".csv", ".parquet", ".xlsx")
MAX_ROWS = 2_000_000
MAX_COLUMNS = 1_000
MAX_CELLS = 10_000_000
MAX_EXPANDED_BYTES = 500 * 1024 * 1024  # decompressed size of a Parquet table or an Excel archive
MAX_TEXT_BYTES = 50 * 1024 * 1024  # text after every shared / dictionary-encoded string is expanded into its cell
DATE_ORDERS = ("dmy", "mdy")
DELIMITERS = {"comma": ",", "semicolon": ";", "tab": "\t", "pipe": "|"}
DECIMALS = ("point", "comma")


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
    warnings: tuple[str, ...] = ()  # also listed in provenance.transformations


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


def _too_much_text() -> UploadError:
    return UploadError(f"file expands to more than {_text_limit() // 1_000_000} MB of text once repeated strings are written out; "
                       "nothing was loaded")


def _text_limit() -> int:
    return min(MAX_TEXT_BYTES, MAX_EXPANDED_BYTES)


def _check_parquet_schema(pf, md) -> None:
    """Footer-only refusals of column shapes whose decoded size the footer does not bound."""
    import pyarrow as pa

    for f in pf.schema_arrow:
        t = f.type
        while isinstance(t, pa.BaseExtensionType) or pa.types.is_dictionary(t):
            t = t.value_type if pa.types.is_dictionary(t) else t.storage_type
        if pa.types.is_nested(t):
            raise UploadError(f"column {f.name!r} holds nested values ({f.type}); only flat columns can be analysed")
        if pa.types.is_fixed_size_binary(t) and t.byte_width * md.num_rows > _text_limit():
            raise UploadError(f"fixed-width binary column {f.name!r} would expand to more than {_text_limit() // 1_000_000} MB; "
                              "nothing was loaded")
    for i in range(md.num_row_groups):
        for j in range(md.num_columns):
            c = md.row_group(i).column(j)
            if "DELTA_BYTE_ARRAY" in c.encodings:  # prefix sharing: the footer size says nothing about the decoded size
                raise UploadError(f"column {c.path_in_schema!r} uses DELTA_BYTE_ARRAY encoding, whose decoded size cannot be "
                                  "bounded in advance; re-save the file with plain or dictionary encoding")


def _csv_rows(content: bytes, sep: str) -> Iterator[list[str]]:
    with io.TextIOWrapper(io.BytesIO(content), encoding="utf-8-sig", errors="replace", newline="") as tf:
        yield from csv.reader(tf, delimiter=sep)


def _check_surplus_fields(content: bytes, width: int, sep: str = ",") -> None:
    """Only empty fields may follow the last named column; anything else would shift values between columns."""
    for n, row in enumerate(_csv_rows(content, sep)):
        if any(v.strip() for v in row[width:]):
            raise UploadError(f"row {n} has more fields than the header; nothing was loaded")


# ---- CSV dialect: which character separates columns, and how numbers are written ----
_COMMA_NUMBER = re.compile(r"[+-]?(?:[1-9]\d{0,2}(?:\.\d{3})+|\d+)(?:,\d+)?(?:[eE][+-]?\d+)?|[+-]?,\d+(?:[eE][+-]?\d+)?")
# written like a number, but not one with a decimal comma: 1.5, 0.123, 1.23,4, 1,234.56, 1,234,567 (31.12.2024 is not meant)
_NOT_COMMA_NUMBER = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|(?=[\d.,]*,)[.,]*\d[\d.,]*)(?:[eE][+-]?\d+)?")
_POINT_GROUPS = re.compile(r"[+-]?[1-9]\d{0,2}(?:\.\d{3})+")
_INFINITY = re.compile(r"[+-]?inf(?:inity)?", re.IGNORECASE)  # pandas reads these as numbers, whatever the decimal sign


def _matches(values: pd.Series, pattern: re.Pattern[str]) -> pd.Series:
    """Whole-value matches with Python's ``re`` (string dtypes differ in the patterns they accept)."""
    return pd.Series([pattern.fullmatch(v) is not None for v in values], index=values.index, dtype=bool)


def _first_rows(content: bytes, sep: str) -> list[list[str]]:
    try:
        return list(itertools.islice(_csv_rows(content, sep), 2))
    except csv.Error:  # an unbalanced quote or a very long field under this reading
        return []


def _unquoted_head(content: bytes, sep: str) -> str:
    """The text of the header and first row as split at ``sep``, without the fields that are in quotes."""
    taken: list[str] = []
    with io.TextIOWrapper(io.BytesIO(content), encoding="utf-8-sig", errors="replace", newline="") as tf:
        def lines() -> Iterator[str]:
            for line in tf:
                taken.append(line)
                yield line

        try:
            list(itertools.islice(csv.reader(lines(), delimiter=sep), 2))
        except csv.Error:
            return ""
    return re.sub(rf'(?<![^{re.escape(sep)}\r\n])"[^"]*(?:""[^"]*)*"', "", "".join(taken))


def _check_delimiter(content: bytes, delimiter: str | None, decimal: str | None) -> None:
    """Refuse a file that another delimiter would split into columns: more of them than the one in use, or header and first
    row into the same two or more while the one in use leaves that character, unquoted, inside its fields."""
    current = delimiter or "comma"
    mine = _first_rows(content, DELIMITERS[current])
    used = len(mine[0]) if mine else 0
    even = used >= 2 and len(mine) == 2 and len(mine[1]) == used
    unquoted = _unquoted_head(content, DELIMITERS[current])
    # the comma last: it is also a decimal sign and part of names, so another character that fits is the better advice
    for name, ch in sorted(DELIMITERS.items(), key=lambda kv: kv[0] == "comma"):
        rows = _first_rows(content, ch)
        if name == current or not rows or len(rows[0]) < 2:
            continue
        if name == "comma" and decimal == "comma":
            continue  # one column whose name and values contain commas
        same = len(rows) == 2 and len(rows[0]) == len(rows[1])
        wider = len(rows[0]) > max(used, 1) and ((name == "semicolon" and delimiter is None) or (used == 1 and same))
        # a chosen delimiter other than ',' that splits evenly stands: what its commas mean is asked about with the numbers
        split_at_it = same and ch in unquoted and not (name == "comma" and current != "comma" and even)
        if wider or split_at_it:
            how = ", and decimal to 'comma' if its numbers look like 1.234,56" if decimal is None and name != "comma" else ""
            raise UploadError(f"the file looks {name}-separated: upload it again with delimiter set to {name!r}{how} (if that "
                              "character is only part of a name or a text, put those fields in quotes)")


def _check_quoted_commas(content: bytes) -> None:
    """decimal=comma in a comma-separated file: every decimal comma must be inside quotes, and at least one must be there."""
    rows = _csv_rows(content, ",")
    width, found = len(next(rows, [])), False
    for n, row in enumerate(rows, start=1):
        if row and len(row) != width:
            raise UploadError(f"row {n} has {len(row)} fields but the header has {width}: a decimal comma cannot be told from a column "
                              "separator here. Put such numbers in quotes, or save the file with ';' between columns and set "
                              "delimiter to 'semicolon'")
        found = found or any("," in v and _COMMA_NUMBER.fullmatch(v.strip()) for v in row)
    if not found:
        raise UploadError("decimal is set to 'comma' but no quoted number with a decimal comma was found in this comma-separated "
                          "file; set delimiter to 'semicolon' if columns are separated by ';', or decimal to 'point'")


def _read_decimal_commas(content: bytes, df: pd.DataFrame, sep: str, nrows: int, steps: list[str]) -> list[str]:
    """Replace, in ``df``, the columns written with decimal commas. ``df`` holds pandas' reading with decimal points, which is
    right for whole numbers, true/false and text. A column that mixes in another notation is refused, never guessed."""
    warnings: list[str] = []
    todo = [i for i, c in enumerate(df.columns) if not (pd.api.types.is_integer_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c]))]
    if not todo:
        return warnings
    text = pd.read_csv(io.BytesIO(content), sep=sep, nrows=nrows, index_col=False, dtype=str, usecols=todo)
    for c in text.columns:
        present = text[c].dropna().str.strip()
        good = _matches(present, _COMMA_NUMBER) | _matches(present, _INFINITY)
        bad = ~good & _matches(present, _NOT_COMMA_NUMBER)
        if not len(present) or (good | bad).mean() < 0.5:
            continue
        if bad.any():
            row = int(bad.to_numpy().argmax())
            raise UploadError(f"column {str(c)!r}: {present.iloc[row][:40]!r} (row {present.index[row] + 1}) is not a number written with a "
                              "decimal comma and valid thousands points (1.234,56). Set decimal to 'point', or use one notation "
                              "in the file")
        if not good.all():
            continue  # text among the numbers: stays text, with the usual warning
        points = present.str.contains(".", regex=False)
        commas = present.str.contains(",", regex=False)
        plain = present.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
        df[c] = pd.Series([float(v) for v in plain], index=plain.index, dtype=float).reindex(df.index)
        if points.any():
            steps.append(f"column {str(c)!r}: removed thousands points and read it as numbers")
            if not commas.any():
                v = present[points].iloc[0]
                warnings.append(f"column {str(c)!r}: {v!r} was read as {v.replace('.', '')} because decimal is 'comma'; if the point is "
                                "a decimal point, upload again with decimal set to 'point'")
    return warnings


def _refuse_unclear_decimals(content: bytes, df: pd.DataFrame, sep: str, nrows: int) -> None:
    """A delimiter other than ',' was chosen but no decimal sign: such files often write 1.234,56. If a column has numbers with
    commas, or only points that could group thousands (1.234), ask instead of reading it 1000 times too small."""
    todo = [i for i, c in enumerate(df.columns) if _column_type(df[c]) == "text" or pd.api.types.is_float_dtype(df[c])]
    if not todo:
        return
    text = pd.read_csv(io.BytesIO(content), sep=sep, nrows=nrows, index_col=False, dtype=str, usecols=todo)
    for c in text.columns:
        present = text[c].dropna().str.strip()
        present = present[~_matches(present, _INFINITY)]
        if not len(present):
            continue
        comma = present.str.contains(",", regex=False)
        written = _matches(present, _COMMA_NUMBER) | _matches(present, _NOT_COMMA_NUMBER)
        points = present[present.str.contains(".", regex=False) & written]
        unclear = present[comma & written]
        if not len(unclear) and len(points) and _matches(points, _POINT_GROUPS).all():
            unclear = points
        if written.mean() >= 0.5 and len(unclear):
            raise UploadError(f"column {str(c)!r} has numbers such as {unclear.iloc[0][:40]!r}, which can be read in two ways: upload "
                              "again with decimal set to 'comma' (1.234,56) or 'point' (1,234.56)")


def _read_csv(content: bytes, delimiter: str | None, decimal: str | None, steps: list[str]) -> tuple[pd.DataFrame, list[str]]:
    sep = DELIMITERS[delimiter or "comma"]
    header = next(_csv_rows(content, sep), [])
    dups = sorted({h for h in header if header.count(h) > 1})
    if dups:
        raise UploadError("file has duplicate column names: " + ", ".join(dups))
    _check_shape(0, len(header))
    _check_delimiter(content, delimiter, decimal)
    comma_twice = sep == "," and decimal == "comma"
    if comma_twice:
        _check_quoted_commas(content)
    nrows = min(MAX_ROWS, MAX_CELLS // max(len(header), 1)) + 1  # read one extra row to detect excess
    df = pd.read_csv(io.BytesIO(content), sep=sep, nrows=nrows)  # default NA tokens only; nothing is filled
    if not isinstance(df.index, pd.RangeIndex):  # pandas took surplus leading fields as row labels
        _check_surplus_fields(content, len(header), sep)
        df = pd.read_csv(io.BytesIO(content), sep=sep, nrows=nrows, index_col=False)
        steps.append("ignored empty trailing fields after the last column")
    steps.append("parsed CSV with pandas defaults (empty / 'NA' / 'NaN' / 'null' cells become missing)")
    if delimiter or decimal:
        steps.append(f"CSV options chosen by the user: delimiter={delimiter or 'comma (default)'}, decimal={decimal or 'point (default)'}")
    if decimal == "comma":
        _check_shape(*df.shape)
        return df, _read_decimal_commas(content, df, sep, nrows, steps)
    if delimiter not in (None, "comma") and decimal is None:
        _refuse_unclear_decimals(content, df, sep, nrows)
    return df, []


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
    _check_parquet_schema(pf, md)
    strings = [f.name for f in pf.schema_arrow if pa.types.is_string(f.type) or pa.types.is_binary(f.type)
               or pa.types.is_large_string(f.type) or pa.types.is_large_binary(f.type)]
    total = text = 0
    for batch in pq.ParquetFile(io.BytesIO(content), read_dictionary=strings).iter_batches(batch_size=4096):
        for col in batch.columns:
            if pa.types.is_dictionary(col.type):
                lengths = pc.binary_length(col.dictionary)
                n = pc.sum(pc.take(lengths, col.indices)).as_py() or 0
                total += n
                text += n
            elif str(col.type) in ("string_view", "binary_view"):
                n = pc.sum(pc.binary_length(col.cast(pa.large_string() if str(col.type) == "string_view"
                                                     else pa.large_binary()))).as_py() or 0
                total += n
                text += n
            else:
                total += col.nbytes
            if text > _text_limit():
                raise _too_much_text()
        if text > _text_limit():
            raise _too_much_text()
        if total > MAX_EXPANDED_BYTES:
            raise _too_expanded()
    return pd.read_parquet(io.BytesIO(content))


def _check_xlsx(content: bytes, sheet: str | int | None) -> None:
    """Bound the unzipped size, then count rows and columns actually present (the declared dimension is not trusted)."""
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as z:
            if sum(i.file_size for i in z.infolist()) > MAX_EXPANDED_BYTES:
                raise _too_expanded()
            if any(i.filename.lower().endswith("sharedstrings.xml") and i.file_size > 2 * _text_limit() for i in z.infolist()):
                raise _too_much_text()  # the parser holds this whole table in memory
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
        width, text = 1, 0
        for n, row in enumerate(ws.iter_rows(values_only=True)):
            width = max(width, len(row))
            _check_shape(n, width)
            text += sum(len(v) for v in row if isinstance(v, str))  # counted per cell: a shared string repeats
            if text > _text_limit():
                raise _too_much_text()
    finally:
        wb.close()


_DMY = re.compile(r"^\s*(\d{1,2})([/.\-])(\d{1,2})\2(\d{4}|\d{2})((?:(?:, ?| - |[ T\-]).*)?)$")
# A day/month/year group anywhere in a value (ISO year-first dates do not match).
_ANY_DMY = re.compile(r"(?<![\d/.\-])\d{1,2}\s*([/.\-])\s*\d{1,2}\s*\1\s*(\d{4}|\d{2})(?!\d)")
_CLOCK = re.compile(r"^\s*\d{1,2}:\d{2}(:\d{2}(\.\d+)?)?\s*([AaPp][Mm])?\s*$")
_THOUSANDS = re.compile(r"^\s*[+-]?\d{1,3}(,\d{3})+(\.\d+)?\s*$")
_VALID_THOUSANDS = re.compile(r"\s*[+-]?[1-9]\d{0,2}(,\d{3})+(\.\d+)?\s*")


def _parse_dates(s: pd.Series, column: str, date_order: str | None) -> tuple[pd.Series, str]:
    """Values are handled by position, so repeated row labels cannot overwrite one another."""
    out, note = _parse_by_position(s.reset_index(drop=True), column, date_order)
    out.index = s.index
    return out, note


def _parse_by_position(s: pd.Series, column: str, date_order: str | None) -> tuple[pd.Series, str]:
    """``s`` as datetimes, plus a note on how it was read. Day/month order is never guessed: if every value can be read both
    ways and the readings differ, the file is refused unless ``date_order`` says which is meant."""
    bad = UploadError(f"column {column!r} could not be parsed as dates")
    note = f"parsed column {column!r} as dates"
    present = s.dropna()
    if pd.api.types.is_numeric_dtype(s) and len(present) and ((present % 1 == 0) & present.between(19000101, 22001231)).all():
        try:
            return pd.to_datetime(s.astype("Int64").astype("string"), format="%Y%m%d"), note + " (read as YYYYMMDD numbers)"
        except (ValueError, TypeError):
            raise bad from None
    hits = {i: m for i, v in present.items() if isinstance(v, str) and (m := _DMY.match(v))} if s.dtype.kind not in "iufM" else {}
    if s.dtype.kind not in "iufM":
        unread = next((v for i, v in present.items() if isinstance(v, str) and i not in hits and _ANY_DMY.search(v)), None)
        if unread is not None:
            raise UploadError(f"column {column!r} has dates whose day/month order cannot be checked, such as {unread.strip()!r}; "
                              "use YYYY-MM-DD or DD/MM/YYYY")
    if not hits:
        if pd.api.types.is_numeric_dtype(s) and len(present):
            # Never let pandas read plain numbers as nanoseconds since 1970.
            ranges = {"s": (1e8, 5e9), "ms": (1e11, 5e12), "us": (1e14, 5e15), "ns": (1e17, 5e18)}
            unit = next((u for u, (lo, hi) in ranges.items() if present.between(lo, hi).all()), None)
            if unit is None:
                raise UploadError(f"column {column!r} could not be parsed as dates: its numbers are not YYYYMMDD or unix time")
            return pd.to_datetime(s, unit=unit), note + f" (read as unix {unit}, UTC)"
        try:
            return pd.to_datetime(s), note
        except (ValueError, TypeError, OverflowError):
            raise bad from None
    if any(isinstance(v, str) and i not in hits for i, v in present.items()):
        raise UploadError(f"column {column!r} mixes day/month/year dates with other text; use one date format")
    pairs = [(int(m[1]), int(m[3])) for m in hits.values()]
    day_first = next((m[0].strip() for m, (a, b) in zip(hits.values(), pairs, strict=True) if a > 12), None)
    month_first = next((m[0].strip() for m, (a, b) in zip(hits.values(), pairs, strict=True) if b > 12), None)
    if day_first and month_first:
        raise UploadError(f"column {column!r} is inconsistent: {day_first!r} can only be day/month and {month_first!r} only "
                          "month/day")
    forced = "dmy" if day_first else "mdy" if month_first else None
    if forced and date_order and date_order != forced:
        raise UploadError(f"date_order={date_order} contradicts column {column!r}: {(day_first or month_first)!r} can only be "
                          f"{forced}")
    order = forced or date_order
    if order is None:
        if any(a != b for a, b in pairs):
            sample = next(iter(hits.values()))[0].strip()
            raise UploadError(f"column {column!r} is ambiguous: dates such as {sample!r} can be read as day/month/year or "
                              "month/day/year. Upload again with date_order set to 'dmy' or 'mdy'")
        order = "mdy"  # day equals month on every row: both readings are the same date
    iso = s.astype(object).copy()
    for i, m in hits.items():
        a, b, year = int(m[1]), int(m[3]), int(m[4])
        if len(m[4]) == 2:
            year += 2000 if year < 69 else 1900
        day, month = (a, b) if order == "dmy" else (b, a)
        rest = m[5].lstrip(" ,-") if m[5][:1] != "T" else m[5]
        iso[i] = f"{year:04d}-{month:02d}-{day:02d}" + (rest if rest[:1] == "T" else f" {rest}" if rest else "")
    try:
        out = pd.to_datetime(iso)
    except (ValueError, TypeError, OverflowError):
        raise bad from None
    how = "day-first (DD/MM/YYYY)" if order == "dmy" else "month-first (MM/DD/YYYY)"
    why = "as chosen with date_order" if date_order else "the only possible reading"
    return out, f"{note}, read {how}: {why}"


def _column_type(s: pd.Series) -> str:
    if s.isna().all():
        return "empty"
    if pd.api.types.is_bool_dtype(s):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "date"
    return "numeric" if pd.api.types.is_numeric_dtype(s) else "text"


def column_types(df: pd.DataFrame) -> dict[str, str]:
    return {str(c): _column_type(df[c]) for c in df.columns}


def _check_text_columns(df: pd.DataFrame, steps: list[str], decimal: str | None = None) -> list[str]:
    """Convert unambiguous thousands-separated numbers (stated in ``steps``); return warnings about what stays unusable.
    ``decimal`` as chosen by the user: with 'comma' the numbers were read already and a comma never groups thousands; with
    'point' a comma can only group thousands, so correctly grouped numbers are unambiguous."""
    decimal_comma = decimal == "comma"
    warnings: list[str] = []
    for c in df.columns:
        if _column_type(df[c]) != "text":
            continue
        present = df[c].dropna()
        text = present.astype(str)
        grouped = text.str.match(_THOUSANDS) & (not decimal_comma)
        if decimal_comma:
            numeric = _matches(text.str.strip(), _COMMA_NUMBER)
        else:
            numeric = pd.to_numeric(text.where(~grouped, text.str.replace(",", "", regex=False)), errors="coerce").notna()
        if numeric.mean() < 0.5:
            continue
        sure = bool((grouped & (text.str.count(",").ge(2) | text.str.contains(".", regex=False))).any())
        if decimal == "point":
            sure = bool(grouped.any())
        sure = sure and bool(_matches(text[grouped], _VALID_THOUSANDS).all())  # 0,123 is no grouped number
        if numeric.all() and sure:
            values = pd.to_numeric(text.str.replace(",", "", regex=False))
            mask = df[c].notna().to_numpy()
            if not mask.all():  # by position: row labels may repeat
                filled = np.full(len(df), np.nan)
                filled[mask] = values.to_numpy(dtype=float)
                df[c] = filled
            else:
                df[c] = values.to_numpy()
            why = " (decimal is 'point')" if decimal == "point" else ""
            steps.append(f"column {str(c)!r}: removed thousands separators (commas) and read it as numbers{why}")
        elif numeric.all():
            warnings.append(f"column {str(c)!r} was left as text: a comma as in {text[grouped].iloc[0]!r} could be a thousands "
                            "or a decimal separator")
        else:
            rows = text[~numeric]
            positions = df[c].notna().to_numpy().nonzero()[0][(~numeric).to_numpy()]
            shown = ", ".join(f"row {p + 1} {v[:40]!r}" for p, v in zip(positions[:5], rows.head(5), strict=True))
            warnings.append(f"column {str(c)!r} is text, not numbers: {len(rows)} value(s) are not numbers ({shown})")
    kinds = column_types(df).values()
    if "numeric" not in kinds:
        warnings.append("no numeric column was found: there is nothing to chart or analyse")
    if "date" not in kinds:
        warnings.append("no date/time column was recognised (name it 'date'): rows are used in file order")
    return warnings


def _is_tradingview_csv(columns: list[str]) -> bool:
    low = {str(c).strip().lower() for c in columns}
    return "date" not in low and "time" in low and {"open", "high", "low", "close"}.issubset(low)


def _secondary_date_column(df: pd.DataFrame, date_order: str | None) -> object | None:
    """A 'datetime' or 'timestamp' column, if its values really are dates (otherwise it is left as it is)."""
    for name in ("datetime", "timestamp"):
        for c in df.columns:
            if str(c).strip().lower() != name or pd.api.types.is_datetime64_any_dtype(df[c]):
                continue
            if all(_CLOCK.match(str(v)) for v in df[c].dropna()):
                continue
            try:
                _parse_dates(df[c], str(c), date_order)
            except UploadError as exc:
                if "could not be parsed" not in str(exc):
                    raise
                continue
            return c
    return None


def _order_by_date(df: pd.DataFrame, column: object, steps: list[str]) -> pd.DataFrame:
    """Turn a newest-first table round (and say so); warn about any other disorder without reordering."""
    dates = df[column].dropna()
    if dates.is_monotonic_increasing:
        return df
    if not dates.is_monotonic_decreasing:
        steps.append(f"WARNING: column {column!r} is not in date order: sort the file or analyses will refuse it")
        return df
    steps.append(f"rows were newest first: sorted ascending by {column!r}")
    # reverse first, so that rows sharing a date come out in reverse file order as well
    return df.iloc[::-1].sort_values(column, kind="stable").reset_index(drop=True)


def parse_upload(
    filename: str,
    content: bytes,
    *,
    date_column: str | None = None,
    sheet: str | int | None = None,
    sort_by_date: bool = False,
    max_bytes: int = MAX_BYTES,
    detect_tradingview: bool = True,
    date_order: str | None = None,
    auto_date: bool = False,
    delimiter: str | None = None,
    decimal: str | None = None,
) -> UploadedDataset:
    """Parse ``content`` (the uploaded bytes) named ``filename``.

    ``date_column`` (optional): parsed with ``pd.to_datetime`` strictly (unparseable -> UploadError, NaT stays NaT); if
    ``sort_by_date`` the rows are sorted ascending by it. Automatically detects TradingView CSV exports (``time`` +
    ``open,high,low,close``) when ``date_column`` is omitted. Every step is reported in ``transformations``.
    ``delimiter`` (``DELIMITERS``) and ``decimal`` (``DECIMALS``) describe a CSV file; omitted means ``,`` and ``.``. Numbers
    written another way are refused with a message that names the option, never read as something else.
    """
    if delimiter is not None and delimiter not in DELIMITERS:
        raise UploadError(f"delimiter must be one of {', '.join(DELIMITERS)}")
    if decimal is not None and decimal not in DECIMALS:
        raise UploadError(f"decimal must be one of {', '.join(DECIMALS)}")
    if date_order is not None and date_order not in DATE_ORDERS:
        raise UploadError("date_order must be 'dmy' or 'mdy'")
    if len(content) > max_bytes:
        raise UploadError(f"file is {len(content)} bytes; the limit is {max_bytes}")
    if not content:
        raise UploadError("file is empty")
    ext = os.path.splitext(filename)[1].lower()
    if ext not in SUPPORTED:
        raise UploadError(f"unsupported file type {ext!r}; supported: {', '.join(SUPPORTED)}")
    if ext != ".csv" and (delimiter or decimal):
        raise UploadError("delimiter and decimal apply to CSV files only; leave them unset for this file")
    sha = hashlib.sha256(content).hexdigest()
    steps: list[str] = []
    dialect_warnings: list[str] = []
    try:
        if ext == ".csv":
            df, dialect_warnings = _read_csv(content, delimiter, decimal, steps)
        elif ext == ".parquet":
            df = _read_parquet(content)
            steps.append("parsed Parquet")
        else:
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
                if any(_ANY_DMY.search(str(v)) for v in raw_t):
                    raw_t, note = _parse_dates(raw_t, str(time_col), date_order)
                    steps.append(note)
                parsed_t = pd.to_datetime(raw_t, utc=True).dt.tz_localize(None)
                steps.append(f"parsed {time_col!r} as UTC timestamps -> 'date'")
        except UploadError:
            raise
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
    else:
        if date_column is None and auto_date:
            named = sorted((c for c in df.columns if str(c).lower() == "date"), key=lambda c: c != "date")
            if named and not pd.api.types.is_datetime64_any_dtype(df[named[0]]):
                date_column = named[0]
            elif not named:
                date_column = _secondary_date_column(df, date_order)
    if not tv_mode and date_column is not None:
        if date_column not in df.columns:
            raise UploadError(f"date column {date_column!r} not found; columns are {list(map(str, df.columns))}")
        df[date_column], note = _parse_dates(df[date_column], str(date_column), date_order)
        steps.append(note)
        df = _order_by_date(df, date_column, steps)
        if sort_by_date:
            df = df.sort_values(date_column, kind="stable").reset_index(drop=True)
            steps.append(f"sorted rows ascending by {date_column!r}")
        if df[date_column].duplicated().any():
            steps.append(f"WARNING: column {date_column!r} contains duplicate dates (left as is)")
    elif not tv_mode and auto_date:  # typed input (Parquet, Excel): the columns are dates already
        typed = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
        if typed:
            df = _order_by_date(df, "date" if "date" in typed else typed[0], steps)
    warnings = dialect_warnings + _check_text_columns(df, steps, decimal)
    steps += [f"WARNING: {w}" for w in warnings]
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
    return UploadedDataset(df, prov, tuple(warnings))
