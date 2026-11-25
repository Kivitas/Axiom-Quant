"""Upload parsing: schema validation, missing stays missing, provenance. Tables are built in-test from tiny literals."""

from __future__ import annotations

import hashlib
import io

import pandas as pd
import pytest

from axiom.app.uploads import UploadError, parse_upload

CSV = b"date,x\n2020-01-03,1\n2020-01-01,\n2020-01-02,3\n"


def test_csv_provenance_and_missing():
    ds = parse_upload("my file.csv", CSV, date_column="date", sort_by_date=True)
    p = ds.provenance
    assert p.sha256 == hashlib.sha256(CSV).hexdigest() and p.filename == "my file.csv"
    assert (p.rows, p.cols) == (3, 2) and p.uploaded_at.endswith("+00:00")
    assert ds.data["x"].isna().sum() == 1  # not filled
    assert ds.data["date"].is_monotonic_increasing
    text = " ".join(p.transformations)
    assert "sorted" in text and "parsed column 'date'" in text and "missing cells left missing: 1" in text


def test_no_sort_unless_asked():
    ds = parse_upload("a.csv", CSV, date_column="date")
    assert not ds.data["date"].is_monotonic_increasing
    assert not any("sorted" in t for t in ds.provenance.transformations)


def test_parquet_and_excel_roundtrip(tmp_path):
    df = pd.DataFrame({"a": [1.0, None], "b": ["u", "v"]})
    buf = io.BytesIO()
    df.to_parquet(buf)
    assert parse_upload("t.parquet", buf.getvalue()).data["a"].isna().sum() == 1
    buf = io.BytesIO()
    df.to_excel(buf, index=False)
    ds = parse_upload("t.xlsx", buf.getvalue())
    assert ds.data["a"].isna().sum() == 1 and ds.provenance.cols == 2


def test_excel_multi_sheet_is_ambiguous():
    buf = io.BytesIO()
    with pd.ExcelWriter(buf) as w:
        pd.DataFrame({"a": [1]}).to_excel(w, sheet_name="s1", index=False)
        pd.DataFrame({"a": [2]}).to_excel(w, sheet_name="s2", index=False)
    with pytest.raises(UploadError, match="several sheets"):
        parse_upload("t.xlsx", buf.getvalue())
    assert parse_upload("t.xlsx", buf.getvalue(), sheet="s2").data["a"].iloc[0] == 2


@pytest.mark.parametrize(
    "name,content,msg",
    [
        ("a.txt", b"x", "unsupported"),
        ("a.csv", b"", "empty"),
        ("a.csv", b"a,a\n1,2\n", "duplicate"),
        ("a.csv", b"a,\n1,2\n", "blank column"),
        ("a.csv", b"a,b\n", "no data"),
        ("a.parquet", b"not parquet", "could not parse"),
    ],
)
def test_rejections(name, content, msg):
    with pytest.raises(UploadError, match=msg):
        parse_upload(name, content)


def test_too_large_and_bad_dates():
    with pytest.raises(UploadError, match="limit"):
        parse_upload("a.csv", CSV, max_bytes=5)
    with pytest.raises(UploadError, match="dates"):
        parse_upload("a.csv", b"d,x\nhello,1\n", date_column="d")
    with pytest.raises(UploadError, match="not found"):
        parse_upload("a.csv", CSV, date_column="nope")
