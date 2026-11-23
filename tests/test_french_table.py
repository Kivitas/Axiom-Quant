import io
import zipfile

import numpy as np

from axiom.data import french, store


def test_daily_table_parses_multiple_tables_and_missing_codes(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(store, "MANIFEST", tmp_path / "MANIFEST.json")
    text = (
        "Header line\n\n  Average Value Weighted Returns -- Daily\n"
        ",A,B\n20200101, 1.0, -99.99\n20200102, 2.0, 3.0\n\n"
        "  Average Equal Weighted Returns -- Daily\n"
        ",A,B\n20200101, 5.0, 6.0\n20200102, 7.0, 8.0\n"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("demo.csv", text)
    src = tmp_path / "demo_CSV.zip"
    src.write_bytes(buf.getvalue())
    monkeypatch.setattr(french, "BASE", src.as_uri().replace("demo_CSV.zip", "{name}_CSV.zip"))
    t0 = french.daily_table("demo", 0)
    t1 = french.daily_table("demo", 1)
    assert list(t0.columns) == ["A", "B"] and t0.shape == (2, 2)
    assert np.isnan(t0.iloc[0, 1]) and t0.iloc[1, 1] == 3.0  # -99.99 is a missing-value code, not a return
    assert t1.iloc[0, 0] == 5.0  # second table selected
