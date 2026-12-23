"""Regressions for the second-cycle review (docs/overhaul/FINAL_CRITIQUE/SECOND_REVIEW_SERVER.md)."""

import io

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from axiom.app import saves, uploads
from axiom.app.state import InvalidInputError
from axiom.app.uploads import UploadError, parse_upload


def csv(text: str):
    return parse_upload("a.csv", text.encode(), auto_date=True)


def days(ds) -> list[str]:
    return [d.strftime("%Y-%m-%d") for d in ds.data["date"]]


def test_repeated_row_labels_do_not_overwrite_day_first_dates():
    df = pd.DataFrame({"date": [f"{d}/01/2024" for d in (13, 14, 15, 16)], "close": [1, 2, 3, 4]},
                      index=["AAA", "BBB", "AAA", "BBB"])
    buf = io.BytesIO()
    df.to_parquet(buf)
    ds = parse_upload("a.parquet", buf.getvalue(), auto_date=True)
    assert days(ds) == ["2024-01-13", "2024-01-14", "2024-01-15", "2024-01-16"]


def test_repeated_row_labels_with_a_bad_value_warn_instead_of_crashing():
    df = pd.DataFrame({"close": ["5", "abc", "7"]}, index=["A", "A", "A"])
    buf = io.BytesIO()
    df.to_parquet(buf)
    ds = parse_upload("a.parquet", buf.getvalue())
    assert any("row 2" in w for w in ds.warnings)


def test_csv_with_trailing_delimiter_keeps_columns_aligned():
    ds = csv("date,close\n13/01/2024,5,\n14/01/2024,6,\n")
    assert days(ds) == ["2024-01-13", "2024-01-14"]
    assert ds.data["close"].tolist() == [5, 6]


def test_csv_rows_with_more_values_than_the_header_are_refused():
    with pytest.raises(UploadError, match="more fields"):
        csv("date,close\nA,13/01/2024,5\nA,14/01/2024,6\n")


@pytest.mark.parametrize("value", ["01/02/2024, 10:00", "01/02/2024-10:00", "Mon 01/02/2024", "1 / 2 / 2024"])
def test_ambiguous_day_month_order_is_refused_in_every_spelling(value):
    with pytest.raises(UploadError):
        csv(f'date,close\n"{value}",5\n')


def test_comma_separated_time_is_read_when_the_order_is_certain():
    ds = csv('date,close\n"13/01/2024, 10:30",5\n')
    assert ds.data["date"].iloc[0] == pd.Timestamp("2024-01-13 10:30")


@pytest.mark.parametrize("value", ["2024-01-02", "2024-01-02T10:00:00-05:00", "Jan 2, 2024"])
def test_unambiguous_spellings_are_still_accepted(value):
    assert csv(f'date,close\n"{value}",5\n').data["date"].iloc[0].day == 2


def test_string_view_text_counts_against_the_cap(monkeypatch):
    monkeypatch.setattr(uploads, "MAX_TEXT_BYTES", 1_000_000)
    buf = io.BytesIO()
    pq.write_table(pa.table({"t": pa.array(["x" * 2000] * 4096, type=pa.string_view())}), buf)
    with pytest.raises(UploadError, match="text"):
        parse_upload("a.parquet", buf.getvalue())


def test_raw_data_search_has_a_total_scan_budget(monkeypatch):
    monkeypatch.setattr(saves, "MAX_SCAN_BYTES", 10_000_000)
    index = saves._RawIndex([np.zeros(100_000)])
    with pytest.raises(InvalidInputError, match="too many"):
        for _ in range(100):
            index.contains(np.array([0, 0, 0, 0, 0, 1.0]))


def test_thousands_separators_with_repeated_row_labels():
    buf = io.BytesIO()
    pd.DataFrame({"v": ["1,234,000", None, "2,500.5"]}, index=["A", "A", "A"]).to_parquet(buf)
    got = parse_upload("a.parquet", buf.getvalue()).data["v"].tolist()
    assert got[0] == 1234000 and np.isnan(got[1]) and got[2] == 2500.5
