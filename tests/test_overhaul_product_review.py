"""Regressions for the second-cycle product and mathematics review (SR-01 to SR-07)."""

import time

import numpy as np
import pandas as pd
import pytest

from axiom.app import analyses_pairs, extras, uploads
from axiom.econometrics.causal import mccrary_density_test, sun_abraham


def test_johansen_large_lagged_case_stays_within_budget_and_says_so():
    Y = np.random.default_rng(0).standard_normal((5000, 5)).cumsum(0)
    start = time.monotonic()
    out = analyses_pairs.johansen(Y, 10, lagged_null=True)
    assert time.monotonic() - start < 60
    assert out["null_method"] == "reinsel_ahn"
    # The reported critical value and statistic must give the same decision as the p-value.
    for stat, crit, pval in zip(out["trace"], out["crit5_trace"], out["p_trace"], strict=True):
        assert (stat > crit) == (pval < 0.05)


def test_johansen_small_lagged_case_still_simulates_the_lagged_null():
    Y = np.random.default_rng(1).standard_normal((200, 2)).cumsum(0)
    assert analyses_pairs.johansen(Y, 2, lagged_null=True)["null_method"] == "simulated_lags"


def test_report_keeps_bundle_sections():
    section = {"id": "s", "title": "Tail risk block", "status": "ok",
               "result": {"tables": [{"title": "VaR table", "columns": ["a"], "rows": [[1.5]]}], "series": [], "text": ["note line"]}}
    save = {"save_id": "x", "kind": "tearsheet", "title": "T", "saved_at": "now", "code_version": "v", "request": {},
            "response": {"result": {"tables": [], "series": [], "text": []}, "sections": [section]},
            "provenance": [], "notices": []}
    report = {"title": "R", "sections": [extras._section(1, save)]}
    for body in (extras.report_md(report).decode(), extras.report_html(report).decode()):
        assert "Tail risk block" in body and "VaR table" in body and "note line" in body


def _csv(rows, header="date,close"):
    return ("\n".join([header, *rows]) + "\n").encode()


def _parse(content):
    return uploads.parse_upload("f.csv", content, auto_date=True)


def test_newest_first_file_is_sorted_and_reported():
    up = _parse(_csv(["2024-01-03,3", "2024-01-02,2", "2024-01-01,1"]))
    assert up.data["close"].tolist() == [1, 2, 3]
    assert any("newest first" in s for s in up.provenance.transformations)


def test_shuffled_file_is_left_alone_with_a_warning():
    up = _parse(_csv(["2024-01-02,2", "2024-01-03,3", "2024-01-01,1"]))
    assert up.data["close"].tolist() == [2, 3, 1]
    assert any("WARNING" in s and "not in date order" in s for s in up.provenance.transformations)


@pytest.mark.parametrize("values", [["1704153600", "1704240000"], ["1704153600000", "1704240000000"]])
def test_epoch_dates_are_read_in_their_unit(values):
    up = _parse(_csv([f"{v},{i}" for i, v in enumerate(values)]))
    assert up.data["date"].tolist() == [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")]


def test_unrecognised_numeric_date_is_refused():
    with pytest.raises(uploads.UploadError, match="date"):
        _parse(_csv(["45000,1", "45001,2"]))


@pytest.mark.parametrize("name", ["Datetime", "timestamp"])
def test_common_date_column_names_are_parsed(name):
    up = _parse(_csv(["2024-01-01,1", "2024-01-02,2"], f"{name},close"))
    assert pd.api.types.is_datetime64_any_dtype(up.data[name])


def test_timestamp_column_that_is_not_dates_stays_usable():
    up = _parse(_csv(["0,1", "1,2"], "timestamp,close"))
    assert up.data["timestamp"].tolist() == [0, 1]


def test_semicolon_file_is_named_as_the_cause():
    with pytest.raises(uploads.UploadError, match="semicolon"):
        _parse(b"date;close\n2024-01-01;1,5\n")


@pytest.mark.parametrize("n", [500, 5000])
def test_mccrary_refuses_a_discrete_running_variable(n):
    x = np.round(np.random.default_rng(0).normal(50, 10, n))
    with pytest.raises(ValueError, match="discrete"):
        mccrary_density_test(x, 50.0)


def test_mccrary_still_runs_on_continuous_data():
    x = np.random.default_rng(0).normal(0, 1, 5000)
    assert 0 <= mccrary_density_test(x, 0.0)["p_value"] <= 1


def test_sun_abraham_names_a_cohort_dated_after_the_panel():
    unit = np.repeat(np.arange(6), 5)
    t = np.tile(np.arange(5), 6)
    cohort = np.repeat([0, 0, 2, 2, 20, 20], 5)
    y = np.random.default_rng(0).standard_normal(30)
    with pytest.raises(ValueError, match="after the last period"):
        sun_abraham(y, unit, t, cohort)


# Targeted third check of the fixes above.

@pytest.mark.parametrize("name", ["date", "timestamp", "when"])
def test_newest_first_parquet_is_sorted(name, tmp_path):
    frame = pd.DataFrame({name: pd.to_datetime(["2024-01-03", "2024-01-02", "2024-01-01"]), "close": [3, 2, 1]})
    frame.to_parquet(tmp_path / "f.parquet")
    up = uploads.parse_upload("f.parquet", (tmp_path / "f.parquet").read_bytes(), auto_date=True)
    assert up.data["close"].tolist() == [1, 2, 3]
    assert any("newest first" in s for s in up.provenance.transformations)


def test_newest_first_rows_sharing_a_date_are_fully_reversed():
    up = _parse(_csv(["2024-01-02,4", "2024-01-02,3", "2024-01-01,2", "2024-01-01,1"]))
    assert up.data["close"].tolist() == [1, 2, 3, 4]


@pytest.mark.parametrize("scale", [10**6, 10**9])
def test_micro_and_nanosecond_epochs_are_read(scale):
    up = _parse(_csv([f"{1704153600 * scale},1", f"{1704240000 * scale},2"]))
    assert up.data["date"].tolist() == [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")]


def test_time_of_day_column_is_not_turned_into_dates():
    up = _parse(_csv(["16:00,1", "09:30,2", "12:00,3"], "timestamp,close"))
    assert up.data["timestamp"].tolist() == ["16:00", "09:30", "12:00"]


def test_inconsistent_day_month_is_refused_under_secondary_names():
    with pytest.raises(uploads.UploadError, match="inconsistent"):
        _parse(_csv(["13/01/2024,1", "01/13/2024,2"], "datetime,close"))


def test_tradingview_ambiguous_dates_name_date_order():
    content = _csv(["01/02/2024,1,1,1,1", "02/02/2024,1,1,1,1"], "time,open,high,low,close")
    with pytest.raises(uploads.UploadError, match="date_order"):
        _parse(content)


@pytest.mark.parametrize("cutoff,mean,sd", [(100.0, 100, 1), (100.005, 100, 1), (0.005, 0, 0.5)])
def test_mccrary_runs_on_cent_rounded_data_with_nominal_size(cutoff, mean, sd):
    rng = np.random.default_rng(3)
    for n in (10_000, 50_000):
        rejected = [mccrary_density_test(np.round(rng.normal(mean, sd, n), 2), cutoff)["p_value"] < 0.05 for _ in range(100)]
        assert np.mean(rejected) <= 0.12, (n, np.mean(rejected))


def test_oversized_report_keeps_tables_and_drops_section_charts(monkeypatch, tmp_path):
    monkeypatch.setenv("AXIOM_HOME", str(tmp_path))
    series = {"title": "Big", "dates": ["2024-01-01"] * 2000, "columns": {"v": [1.5] * 2000}}
    section = {"id": "s", "title": "Block", "status": "ok",
               "result": {"tables": [{"title": "Kept table", "columns": ["a"], "rows": [[1]]}], "series": [series], "text": []}}
    doc = {"save_id": "x", "kind": "tearsheet", "title": "T", "request": {}, "provenance": [], "notices": [],
           "response": {"result": {"tables": [], "series": [], "text": []}, "sections": [section]}}
    monkeypatch.setattr(extras.saves, "load", lambda _sid: doc)
    monkeypatch.setattr(extras.saves, "validate_id", lambda sid: sid)
    monkeypatch.setattr(extras, "MAX_REPORT_BYTES", 40_000)
    out = extras.create_report({"title": "R", "save_ids": ["a", "b"]})
    stored = extras.load_report(out["report_id"])
    body = extras.report_md(stored).decode()
    assert "Kept table" in body and "size limit" in body
