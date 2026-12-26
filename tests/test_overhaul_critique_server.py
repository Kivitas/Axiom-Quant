"""Regression tests for the server-side findings in docs/overhaul/FINAL_CRITIQUE (CS, CR, CA, CU-01, CU-02).

All data is generated test input; nothing leaves the process.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import pathlib
import threading
import time

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from axiom.app import extras, limits, saves, security, state, uploads  # noqa: E402
from axiom.app.kernel import clean  # noqa: E402
from axiom.app.server import create_app  # noqa: E402
from axiom.core import paths, registry  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("AXIOM_HOME", str(tmp_path / "home"))
    for v in ("AXIOM_ALLOWED_HOSTS", "AXIOM_WEBHOOK_HOSTS", "AXIOM_ALLOW_FORWARDED"):
        monkeypatch.delenv(v, raising=False)


def client(app=None):
    return TestClient(app or create_app(), raise_server_exceptions=False)


def post_file(c, content: bytes, name="t.csv", **data):
    return c.post("/api/uploads", files={"file": (name, content, "application/octet-stream")}, data=data)


def upload(c, n=500, name="t.csv") -> str:
    close = 100 * np.exp(np.cumsum(np.random.default_rng(1).standard_normal(n) * 0.01))
    df = pd.DataFrame({"date": pd.date_range("2000-01-03", periods=n, freq="h"), "close": close})
    r = post_file(c, df.to_csv(index=False).encode(), name)
    assert r.status_code == 200, r.text
    return r.json()["dataset_id"]


def etype(r):
    return r.json()["error"]["type"]


def _forbidden(*a, **k):
    raise AssertionError("must be refused before this")


# ---------------------------------------------------------------- CS-01 / CS-02: bound before materialising
def test_cs01_xlsx_shared_string_expansion_is_refused_before_pandas(monkeypatch):
    openpyxl = pytest.importorskip("openpyxl")
    wb = openpyxl.Workbook(write_only=True)
    ws = wb.create_sheet("s")
    ws.append(["a"])
    for _ in range(100):
        ws.append(["x" * 30_000])
    b = io.BytesIO()
    wb.save(b)
    monkeypatch.setattr(uploads, "MAX_TEXT_BYTES", 1_000_000, raising=False)
    monkeypatch.setattr(uploads.pd, "read_excel", _forbidden)
    monkeypatch.setattr(uploads.pd, "ExcelFile", _forbidden)
    with pytest.raises(uploads.UploadError, match="text"):
        uploads.parse_upload("a.xlsx", b.getvalue())


def test_cs01_budget_checked_before_hashing_and_hash_is_streamed(monkeypatch):
    df = pd.DataFrame({"d": pd.date_range("2000-01-01", periods=2500, freq="h"), "x": np.arange(2500) / 7, "s": ["é"] * 2500})
    assert state.table_sha256(df) == hashlib.sha256(df.to_csv(index=False, na_rep="NaN").encode()).hexdigest()
    store = state.DatasetStore()
    store.max_bytes = 10
    monkeypatch.setattr(state, "table_sha256", _forbidden)
    with pytest.raises(state.DatasetLimitError):
        store.add_derived("x", df, {})


def test_cs01_long_cells_in_preview_are_marked_truncated():
    c = client()
    r = post_file(c, b"a,b\n" + b"x" * 5000 + b",1\n")
    cell = r.json()["preview_rows"][0]["a"]
    assert len(cell) < 1200 and "5000 characters" in cell


@pytest.mark.parametrize("kind", ["list", "struct", "wide_binary"])
def test_cs02_parquet_nested_or_wide_columns_refused_before_decoding(monkeypatch, kind):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    arr = {"list": pa.array([[0] * 100_000], pa.list_(pa.int64())),
           "struct": pa.array([{"a": 1}]),
           "wide_binary": pa.array([b"0" * 100_000] * 50, pa.binary(100_000))}[kind]
    b = io.BytesIO()
    pq.write_table(pa.table({"c": arr}), b)
    monkeypatch.setattr(uploads, "MAX_TEXT_BYTES", 1_000_000, raising=False)
    monkeypatch.setattr(pq.ParquetFile, "iter_batches", _forbidden)
    monkeypatch.setattr(uploads.pd, "read_parquet", _forbidden)
    with pytest.raises(uploads.UploadError, match="nested|fixed-width"):
        uploads.parse_upload("a.parquet", b.getvalue())


# ---------------------------------------------------------------- CA-01 / CR-01 / CR-03: caps
def test_ca01_simulator_path_enforces_row_cap(monkeypatch):
    c = client()
    did = upload(c, 500)
    monkeypatch.setattr(limits, "DEFAULT_MAX_ROWS", 200)
    r = c.post("/api/simlab/run", json={"simulator": "paper_trading", "dataset_id": did, "column": "close"})
    assert r.status_code == 422 and etype(r) == "DataTooLarge", r.text


def test_cr01_indicator_replay_compare_bounds(monkeypatch):
    c = client()
    a, b = upload(c, 500), upload(c, 500, "u.csv")
    monkeypatch.setattr(limits, "MAX_INDICATOR_CELLS", 1200, raising=False)
    body = {"dataset_id": a, "indicators": [{"name": "sma"}] * 3}
    r = c.post("/api/indicators", json=body)
    assert r.status_code == 422 and etype(r) == "DataTooLarge", r.text
    assert c.post("/api/indicators", json={**body, "indicators": [{"name": "sma"}]}).status_code == 200
    monkeypatch.setattr(limits, "DEFAULT_MAX_ROWS", 200)
    for path, payload in (("/api/replay/sessions", {"dataset_id": a}),
                          ("/api/compare", {"datasets": [{"dataset_id": a}, {"dataset_id": b}]})):
        r = c.post(path, json=payload)
        assert r.status_code == 422 and etype(r) == "DataTooLarge", (path, r.text)


def test_cr03_garch_var_refits_are_bounded():
    for method in ("garch_n", "fhs"):
        with pytest.raises(limits.TooLargeError, match="step"):
            limits.check_size("var_es", 100_000, 1, {"method": method, "window": 250, "step": 21}, False)
        limits.check_size("var_es", 5_040, 1, {"method": method, "window": 250, "step": 21}, False)
        limits.check_size("var_es", 100_000, 1, {"method": method, "window": 250, "step": 252 * 2}, False)
    limits.check_size("var_es", 100_000, 1, {"method": "hist", "window": 250, "step": 21}, False)


# ---------------------------------------------------------------- CS-03 / CR-02: slots and the thread pool
def test_cs03_dataset_computations_take_a_slot(monkeypatch):
    c = client()
    a = upload(c)
    monkeypatch.setattr(limits, "SLOTS", threading.BoundedSemaphore(1))
    monkeypatch.setattr(limits, "UPLOAD_SLOTS", threading.BoundedSemaphore(1), raising=False)
    monkeypatch.setattr(limits, "SLOT_WAIT_S", 0.01)
    assert limits.SLOTS.acquire(blocking=False) and limits.UPLOAD_SLOTS.acquire(blocking=False)
    reqs = [("/api/indicators", {"dataset_id": a, "indicators": [{"name": "sma"}]}),
            ("/api/resample", {"dataset_id": a, "rule": "1d"}),
            ("/api/compare", {"datasets": [{"dataset_id": a}, {"dataset_id": a}]}),
            ("/api/replay/sessions", {"dataset_id": a}), ("/api/saves", {})]
    for path, payload in reqs:
        assert c.post(path, json=payload).status_code == 503, path
    assert post_file(c, b"a\n1\n").status_code == 503
    limits.SLOTS.release()
    limits.UPLOAD_SLOTS.release()


def test_cr02_queued_jobs_leave_worker_threads_free(monkeypatch):
    import httpx

    monkeypatch.setattr(limits, "SLOTS", threading.BoundedSemaphore(1))
    monkeypatch.setattr(limits, "SLOT_WAIT_S", 60.0)
    app = create_app()

    async def go():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as c:
            assert limits.SLOTS.acquire(blocking=False)
            queued = [asyncio.create_task(c.post("/api/simlab/run", json={"simulator": "gbm"})) for _ in range(60)]
            refused, deadline = 60 - limits.MAX_WAITING, time.monotonic() + 30
            while sum(q.done() for q in queued) < refused and time.monotonic() < deadline:
                await asyncio.sleep(0.02)  # until every request has arrived, however slow the machine
            t = time.monotonic()
            r = await c.get("/api/state")
            took = time.monotonic() - t
            limits.SLOTS.release()
            codes = [x.status_code for x in await asyncio.gather(*queued)]
            return r.status_code, took, codes

    status, took, codes = asyncio.run(go())
    assert status == 200 and took < 1.0, took
    assert codes.count(503) == 60 - limits.MAX_WAITING and codes.count(200) == limits.MAX_WAITING  # the queue is bounded; the excess is refused at once


def test_cr07_deletes_take_the_store_lock(monkeypatch):
    w = extras.create_watchlist({"name": "a"})
    extras.put_annotations("0" * 64, [])
    for fn, arg in ((extras.delete_watchlist, w["id"]), (extras.delete_annotations, "0" * 64)):
        done = threading.Event()
        with extras._STORE_LOCK:
            th = threading.Thread(target=lambda fn=fn, arg=arg, done=done: (fn(arg), done.set()))
            th.start()
            assert not done.wait(0.2), fn.__name__
        th.join()


def test_cr06_saves_and_reports_are_count_bounded(monkeypatch):
    c = client()
    monkeypatch.setattr(saves, "MAX_SAVES", 1, raising=False)
    monkeypatch.setattr(extras, "MAX_REPORTS", 1, raising=False)
    body = {"kind": "analysis", "title": "t", "request": {}, "response": {}}
    sid = c.post("/api/saves", json=body).json()["save_id"]
    r = c.post("/api/saves", json=body)
    assert r.status_code == 422 and "delete" in r.text, r.text
    rb = {"title": "r", "save_ids": [sid]}
    assert c.post("/api/reports", json=rb).status_code == 200
    assert c.post("/api/reports", json=rb).status_code == 422


# ---------------------------------------------------------------- CR-04 / CS-06: raw-data stripping
def test_cs06_slice_found_beyond_first_candidates():
    col = np.concatenate([np.zeros(1100), np.arange(1.0, 61.0)])
    out = saves.strip_raw({"v": col[-63:].tolist(), "nan": [None, 1.0, 2.0, 3.0, 4.0]},
                          [col, np.array([np.nan, 1, 2, 3, 4.0])], [])
    assert out["v"]["length"] == 63 and out["nan"]["length"] == 5


def test_cr04_many_lists_against_wide_dataset_is_fast_and_bounded(monkeypatch):
    rng = np.random.default_rng(0)
    cols = [rng.standard_normal(2000) for _ in range(1000)]
    lists = [rng.standard_normal(5).tolist() for _ in range(2000)] + [cols[999][100:110].tolist()]
    t = time.monotonic()
    omitted: list[str] = []
    saves.strip_raw({"l": lists}, cols, omitted)
    assert time.monotonic() - t < 5 and len(omitted) == 1
    assert not saves._is_slice(np.r_[cols[0][-3:], cols[1][:3]], cols[0])
    monkeypatch.setattr(saves, "MAX_NUMERIC_LISTS", 10, raising=False)
    with pytest.raises(saves.InvalidInputError, match="numeric lists"):
        saves.strip_raw({"l": lists[:11]}, cols[:1], [])


# ---------------------------------------------------------------- CS-04 / CS-05 / CS-09 / CS-10
def test_cs04_forwarded_requests_to_loopback_name_are_refused(monkeypatch):
    c = client()
    h = {"Host": "127.0.0.1:8765", "X-Forwarded-For": "203.0.113.9"}
    r = c.get("/api/state", headers=h)
    assert r.status_code == 403 and etype(r) == "Forwarded"
    assert c.get("/api/state", headers={"Host": "localhost", "Forwarded": "for=1.2.3.4"}).status_code == 403
    monkeypatch.setenv("AXIOM_ALLOW_FORWARDED", "1")
    assert client().get("/api/state", headers=h).status_code == 200
    app = create_app(allowed_hosts=["box.example"])
    assert client(app).get("/api/state", headers={**h, "Host": "box.example"}).status_code == 200


@pytest.mark.parametrize("text", ["Authorization: Bearer sk_live_ABCDEF123456", "Token abcdef1234567890",
                                  "authorization=Basic dXNlcjpwYXNzd29yZA=="])
def test_cs05_scheme_tokens_are_redacted(text):
    out = security.redact(text, lambda s: s)
    assert text.split()[-1] not in out and "***" in out


def test_cs09_stalled_body_times_out(monkeypatch):
    monkeypatch.setattr(security, "BODY_TIMEOUT_S", 0.2, raising=False)
    app = create_app()
    sent = []

    async def receive():
        await asyncio.sleep(30)

    async def send(m):
        sent.append(m)

    scope = {"type": "http", "method": "POST", "path": "/api/watchlists", "raw_path": b"/api/watchlists", "query_string": b"",
             "root_path": "", "scheme": "http", "http_version": "1.1", "server": ("127.0.0.1", 8765), "client": ("127.0.0.1", 1),
             "headers": [(b"host", b"127.0.0.1"), (b"content-type", b"application/json"), (b"content-length", b"10")]}
    asyncio.run(asyncio.wait_for(app(scope, receive, send), 5))
    assert sent[0]["status"] == 408


def test_cs10_duplicate_origin_and_trailing_newline_ids():
    c = client()
    r = c.post("/api/watchlists", json={"name": "a"}, headers=[("Host", "127.0.0.1"), ("Origin", "http://127.0.0.1"),
                                                             ("Origin", "http://evil.example")])
    assert r.status_code == 403
    for bad, fn in (("abc\n", saves.validate_id), ("0" * 64 + "\n", extras._ann_path), ("wl_a\n", extras._wl_path),
                    ("rp_a\n", extras._rp_path)):
        with pytest.raises(saves.InvalidInputError):
            fn(bad)


def test_cs08_declared_parsers():
    text = (ROOT / "pyproject.toml").read_text()
    assert "defusedxml" in text and "openpyxl>=" in text and ".xls" not in uploads.SUPPORTED


# ---------------------------------------------------------------- CA-02..05, CA-07
def test_ca02_no_git_outside_a_checkout(monkeypatch):
    monkeypatch.setattr(paths, "CHECKOUT_ROOT", None)
    monkeypatch.setattr(registry.subprocess, "run", _forbidden)
    assert registry.code_version().startswith("axiom-") and "+" in registry.code_version()


def test_ca03_packaged_pins_are_merged_into_existing_manifest(tmp_path, monkeypatch):
    packaged = tmp_path / "pkg.json"
    packaged.write_text(json.dumps({"a": {"sha256": "new"}, "b": {"sha256": "b"}}))
    monkeypatch.setattr(paths, "CHECKOUT_ROOT", None)
    monkeypatch.setattr(paths, "PACKAGED_MANIFEST", packaged)
    monkeypatch.setenv("AXIOM_DATA_DIR", str(tmp_path / "d"))
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "MANIFEST.json").write_text(json.dumps({"a": {"sha256": "old"}, "mine": {"sha256": "m"}}))
    got = json.loads(paths.manifest_path().read_text())
    assert got == {"a": {"sha256": "new"}, "b": {"sha256": "b"}, "mine": {"sha256": "m"}}


def test_ca04_outputs_use_data_dir_and_checkout_only_features_say_so(monkeypatch):
    from axiom.decide import tasks
    from axiom.lob import replay as lob_replay

    assert tasks.OUT_DIR == paths.data_dir() / "decisions"
    monkeypatch.setattr(paths, "CHECKOUT_ROOT", None)
    with pytest.raises(RuntimeError, match="source checkout"):
        lob_replay.build()


def test_ca05_nat_is_null():
    assert clean(pd.NaT) is None and clean([pd.NaT]) == [None]


def test_ca07_dead_paths_removed():
    from axiom.app import simlab

    assert not hasattr(simlab, "_PATHS")


# ---------------------------------------------------------------- CU-01: date order contract
DMY = b"date,price\n03/04/2021,1\n05/04/2021,2\n06/04/2021,3\n"


def dates_of(r):
    return [row["date"][:10] for row in r.json()["preview_rows"]]


def test_cu01_ambiguous_dates_refused_and_date_order_honoured():
    c = client()
    r = post_file(c, DMY)
    assert r.status_code == 422 and etype(r) == "UploadError" and "date_order" in r.text
    r = post_file(c, DMY, date_order="dmy")
    assert dates_of(r) == ["2021-04-03", "2021-04-05", "2021-04-06"]
    assert "day-first" in json.dumps(r.json()["provenance"])
    assert dates_of(post_file(c, DMY, date_order="mdy")) == ["2021-03-04", "2021-05-04", "2021-06-04"]
    assert post_file(c, DMY, date_order="ymd").status_code == 422
    assert post_file(c, DMY, date_column="date").status_code == 422


def test_cu01_one_way_dates_parse_automatically_and_contradictions_are_refused():
    c = client()
    assert dates_of(post_file(c, b"date,x\n03/04/2021,1\n25/04/2021,2\n")) == ["2021-04-03", "2021-04-25"]
    assert dates_of(post_file(c, b"date,x\n03/04/2021,1\n04/25/2021,2\n")) == ["2021-03-04", "2021-04-25"]
    assert dates_of(post_file(c, b"date,x\n2021-03-04,1\n2021-03-05,2\n")) == ["2021-03-04", "2021-03-05"]
    assert post_file(c, b"date,x\n25/04/2021,1\n04/25/2021,2\n").status_code == 422
    assert post_file(c, b"date,x\n25/04/2021,1\n", date_order="mdy").status_code == 422
    r = post_file(c, b"Date,x\n3.4.21,1\n25.4.21,2\n")
    assert r.json()["preview_rows"][1]["Date"][:10] == "2021-04-25"
    assert dates_of(post_file(c, b"date,x\n20210304,1\n20210305,2\n")) == ["2021-03-04", "2021-03-05"]


# ---------------------------------------------------------------- CU-02: say what was detected
def test_cu02_junk_uploads_are_flagged():
    c = client()
    j = post_file(c, b"foo,bar\nx,y\n").json()
    assert j["column_types"] == {"foo": "text", "bar": "text"}
    assert any("no numeric column" in w for w in j["warnings"]) and any("no date" in w for w in j["warnings"])
    j = post_file(c, b'date,price\n2021-01-01,"1,234.5"\n2021-01-02,abc\n2021-01-03,"1,240"\n').json()
    assert any("abc" in w and "price" in w and "row 2" in w for w in j["warnings"]), j["warnings"]
    assert any("abc" in s for s in j["provenance"][0]["transformations"])


def test_cu02_unambiguous_thousands_separators_are_converted_and_stated():
    c = client()
    j = post_file(c, b'date,price\n2021-01-01,"1,234.5"\n2021-01-02,"1,240"\n').json()
    assert j["column_types"]["price"] == "numeric" and j["preview_rows"][0]["price"] == 1234.5
    assert any("thousands" in s for s in j["provenance"][0]["transformations"])
    j = post_file(c, b'date,price\n2021-01-01,"1,234"\n2021-01-02,"1,240"\n').json()  # could be a decimal comma
    assert j["column_types"]["price"] == "text" and any("decimal" in w for w in j["warnings"])
