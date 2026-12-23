"""Backend hardening tests (docs/overhaul/{BACKEND_INFRASTRUCTURE,SECURITY,ARCHITECTURE,QUALITY_ASSURANCE}_AUDIT.md).

All data here is generated test input; providers are mocked with ``httpx.MockTransport`` and nothing leaves the process.
"""

from __future__ import annotations

import io
import json
import logging
import pathlib
import shutil
import subprocess
import sys
import threading
import zipfile

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from axiom.app import analyses, extras, saves, simlab, uploads  # noqa: E402
from axiom.app.server import create_app  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
TOKEN = "t" * 24
KEY = "SENTINELKEY1234567890"


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("AXIOM_HOME", str(tmp_path / "home"))
    for v in ("AXIOM_ALLOWED_HOSTS", "AXIOM_WEBHOOK_HOSTS"):
        monkeypatch.delenv(v, raising=False)


def client(app=None, **kw):
    return TestClient(app or create_app(), raise_server_exceptions=False, **kw)


def upload(c, df: pd.DataFrame, name="t.csv") -> str:
    r = c.post("/api/uploads", files={"file": (name, df.to_csv(index=False).encode(), "text/csv")}, data={"date_column": "date"})
    assert r.status_code == 200, r.text
    return r.json()["dataset_id"]


def frame(n=500, seed=1, **extra):
    r = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(r.standard_normal(n) * 0.01))
    op = close * (1 + r.standard_normal(n) * 1e-3)
    d = {"date": pd.date_range("2000-01-03", periods=n, freq="h"), "open": op, "high": np.maximum(op, close) * 1.01,
         "low": np.minimum(op, close) * 0.99, "close": close}
    d.update(extra)
    return pd.DataFrame(d)


def mock_app(handler):
    return create_app(provider_factory=lambda name, cls: cls(client=httpx.Client(transport=httpx.MockTransport(handler))))


def etype(r):
    return r.json()["error"]["type"]


# ------------------------------------------------------------------------------------------------ 1. host / origin / headers
def test_foreign_host_rejected_on_every_method():
    c = client()
    h = {"Host": "evil.example:8765"}
    for m, p in (("get", "/"), ("get", "/api/state"), ("post", "/api/watchlists"), ("delete", "/api/watchlists/wl_x")):
        r = c.request(m.upper(), p, headers=h)
        assert r.status_code == 400 and etype(r) == "BadHost", (m, p, r.status_code)
    assert c.get("/api/state", headers={"Host": "testserver.evil.example"}).status_code == 400


@pytest.mark.parametrize("host", ["127.0.0.1:8765", "localhost:8765", "[::1]:8765", "LOCALHOST"])
def test_loopback_hosts_allowed(host):
    assert client().get("/api/health", headers={"Host": host}).status_code == 200


def test_testserver_host_only_for_the_in_process_test_client():
    c = client(create_app(), base_url="http://127.0.0.1")
    assert c.get("/api/health", headers={"Host": "testserver"}).status_code == 400


def test_configured_hosts(monkeypatch):
    monkeypatch.setenv("AXIOM_ALLOWED_HOSTS", "box.lan, other.lan")
    c = client()
    assert c.get("/api/state", headers={"Host": "box.lan:8765"}).status_code == 200
    assert client(create_app(allowed_hosts=["arg.lan"])).get("/api/state", headers={"Host": "arg.lan"}).status_code == 200


@pytest.mark.parametrize("headers", [{"Origin": "http://evil.example"}, {"Origin": "null"}, {"Sec-Fetch-Site": "cross-site"},
                                     {"Sec-Fetch-Site": "same-site"}, {"Origin": "http://127.0.0.1:9999"}])
def test_cross_origin_writes_rejected(headers):
    c = client()
    for p, kw in (("/api/uploads", {"files": {"file": ("a.csv", b"a\n1\n")}}), ("/api/providers/fred/test", {}),
                  ("/api/providers/fred/key", {"json": {"key": "abc"}})):
        r = c.post(p, headers={"Host": "127.0.0.1:8765", **headers}, **kw)
        assert r.status_code == 403 and etype(r) == "CrossOrigin", (p, r.text)
    assert c.get("/api/state").json()["datasets"] == []


def test_same_origin_and_non_browser_writes_work():
    c = client()
    h = {"Host": "127.0.0.1:8765", "Origin": "http://127.0.0.1:8765", "Sec-Fetch-Site": "same-origin"}
    assert c.post("/api/watchlists", json={"name": "a"}, headers=h).status_code == 200
    assert c.post("/api/watchlists", json={"name": "b"}).status_code == 200


def test_webhook_through_tunnel_host_is_scoped_to_the_webhook(monkeypatch):
    monkeypatch.setenv("AXIOM_WEBHOOK_HOSTS", "abc.tunnel.example")
    c = client()
    assert c.post("/api/webhooks/tradingview/token", json={"token": TOKEN}).status_code == 200
    h = {"Host": "abc.tunnel.example", "X-Axiom-Webhook-Token": TOKEN}
    assert c.post("/api/webhooks/tradingview", json={"ticker": "X"}, headers=h).status_code == 200
    for m, p in (("GET", "/api/state"), ("GET", "/api/webhooks/tradingview"), ("POST", "/api/webhooks/tradingview/token"),
                 ("DELETE", "/api/webhooks/tradingview")):
        assert c.request(m, p, headers=h).status_code == 400, (m, p)


def test_security_headers_everywhere():
    c = client()
    for r in (c.get("/"), c.get("/js/api.js"), c.get("/api/state"), c.get("/api/nope"), c.get("/api/state", headers={"Host": "e.x"})):
        csp = r.headers["content-security-policy"]
        assert "default-src 'self'" in csp and "frame-ancestors 'none'" in csp and "script-src" not in csp
        assert "'unsafe-eval'" not in csp
        assert r.headers["x-content-type-options"] == "nosniff"
        assert r.headers["x-frame-options"] == "DENY"
        assert r.headers["referrer-policy"] == "no-referrer"


# ------------------------------------------------------------------------------------------------ 2. dependency floors
def _floor(text, name):
    import re

    m = re.findall(rf'"{name}(?:\[[a-z]+\])?>=([0-9.]+)', text)
    assert m, name
    return min(tuple(int(x) for x in v.split(".")) for v in m)


@pytest.mark.parametrize("name,minimum", [("fastapi", (0, 132)), ("starlette", (1, 3, 1)), ("python-multipart", (0, 0, 31)),
                                          ("pyarrow", (17,)), ("torch", (2, 10)), ("transformers", (4, 53)),
                                          ("pytest", (9, 0, 3))])
def test_dependency_floors(name, minimum):
    assert _floor((ROOT / "pyproject.toml").read_text(), name) >= minimum


# ------------------------------------------------------------------------------------------------ 3. size limits
def test_oversize_json_body_413_declared_and_chunked():
    c = client()
    big = b'{"name":"' + b"a" * (3 * 1024 * 1024) + b'"}'
    r = c.post("/api/watchlists", content=big, headers={"Content-Type": "application/json"})
    assert r.status_code == 413 and etype(r) == "PayloadTooLarge"

    def gen():
        for i in range(0, len(big), 65536):
            yield big[i : i + 65536]

    r = c.post("/api/watchlists", content=gen(), headers={"Content-Type": "application/json"})
    assert r.status_code == 413 and etype(r) == "PayloadTooLarge"


def test_oversize_upload_413():
    r = client().post("/api/uploads", files={"file": ("a.csv", b"a\n" + b"1\n" * (27 * 1024 * 1024))})
    assert r.status_code == 413


def test_saves_accept_bodies_larger_than_the_default_limit():
    body = {"kind": "analysis", "title": "t", "request": {}, "response": {"result": {"text": ["x" * (3 * 1024 * 1024)]}}}
    assert client().post("/api/saves", json=body).status_code == 200


def test_parquet_bomb_rejected(monkeypatch):
    pytest.importorskip("pyarrow")
    monkeypatch.setattr(uploads, "MAX_ROWS", 1000)
    b = io.BytesIO()
    pd.DataFrame({"a": np.zeros(5000)}).to_parquet(b)
    r = client().post("/api/uploads", files={"file": ("a.parquet", b.getvalue())})
    assert r.status_code == 422 and "rows" in r.json()["error"]["message"]
    monkeypatch.setattr(uploads, "MAX_ROWS", 10**7)
    monkeypatch.setattr(uploads, "MAX_EXPANDED_BYTES", 10_000)
    r = client().post("/api/uploads", files={"file": ("a.parquet", b.getvalue())})
    assert r.status_code == 422 and etype(r) == "UploadError"


def test_parquet_dictionary_strings_counted_expanded(monkeypatch):
    pytest.importorskip("pyarrow")
    monkeypatch.setattr(uploads, "MAX_EXPANDED_BYTES", 1_000_000)
    b = io.BytesIO()
    pd.DataFrame({"a": ["x" * 10_000] * 5000}).to_parquet(b, compression="zstd")
    with pytest.raises(uploads.UploadError, match="expands"):
        uploads.parse_upload("a.parquet", b.getvalue())


def test_csv_and_xlsx_row_column_caps(monkeypatch):
    monkeypatch.setattr(uploads, "MAX_ROWS", 100)
    df = pd.DataFrame({"a": range(101)})
    with pytest.raises(uploads.UploadError, match="rows"):
        uploads.parse_upload("a.csv", df.to_csv(index=False).encode())
    pytest.importorskip("openpyxl")
    b = io.BytesIO()
    df.to_excel(b, index=False)
    with pytest.raises(uploads.UploadError, match="rows"):
        uploads.parse_upload("a.xlsx", b.getvalue())
    monkeypatch.setattr(uploads, "MAX_COLUMNS", 3)
    with pytest.raises(uploads.UploadError, match="columns"):
        uploads.parse_upload("a.csv", b"a,b,c,d\n1,2,3,4\n")


def test_xlsx_sparse_far_cell_and_zip_bomb_rejected(monkeypatch):
    openpyxl = pytest.importorskip("openpyxl")
    wb = openpyxl.Workbook()
    wb.active["A1"] = "a"
    wb.active["XFD200000"] = 1
    b = io.BytesIO()
    wb.save(b)
    with pytest.raises(uploads.UploadError):
        uploads.parse_upload("a.xlsx", b.getvalue())
    monkeypatch.setattr(uploads, "MAX_EXPANDED_BYTES", 1_000_000)
    z = io.BytesIO()
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        f.writestr("xl/worksheets/sheet1.xml", "0" * 2_000_000)
    with pytest.raises(uploads.UploadError, match="expands"):
        uploads.parse_upload("a.xlsx", z.getvalue())


def test_dataset_cap_refuses_without_evicting():
    app = create_app()
    app.state.axiom.datasets.max_datasets = 2
    c = client(app)
    a, b = upload(c, frame(20)), upload(c, frame(20, seed=2))
    r = c.post("/api/uploads", files={"file": ("t.csv", b"a\n1\n")})
    assert r.status_code == 409 and etype(r) == "DatasetLimit" and "delete" in r.json()["error"]["message"].lower()
    assert [d["id"] for d in c.get("/api/state").json()["datasets"]] == [a, b]
    app.state.axiom.datasets.max_datasets = 10
    app.state.axiom.datasets.max_bytes = 10
    r = c.post("/api/uploads", files={"file": ("t.csv", b"a\n1\n")})
    assert r.status_code == 409


# ------------------------------------------------------------------------------------------------ 4. compute limits
@pytest.mark.parametrize("aid,n", [("regimes", 11_000), ("dcc_garch", 11_000), ("cdar_portfolio", 12_000),
                                   ("ou_fit", 25_000)])
def test_oversized_analysis_refused_quickly(aid, n):
    c = client()
    did = upload(c, frame(n))
    body = {"dataset_id": did}
    body.update({"columns": ["open", "close"]} if analyses.ANALYSES[aid].kind == "panel" else {"column": "close"})
    r = c.post(f"/api/analyses/{aid}/run", json=body)
    assert r.status_code == 422 and etype(r) == "DataTooLarge", r.text
    assert str(n) in r.json()["error"]["message"]


def test_regimes_budget_counts_restarts():
    c = client()
    did = upload(c, frame(3000))
    r = c.post("/api/analyses/regimes/run", json={"dataset_id": did, "column": "close", "params": {"n_starts": 12}})
    assert r.status_code == 422 and etype(r) == "DataTooLarge"


def test_heavy_job_slots_give_503(monkeypatch):
    from axiom.app import limits

    monkeypatch.setattr(limits, "SLOTS", threading.BoundedSemaphore(1))
    monkeypatch.setattr(limits, "SLOT_WAIT_S", 0.01)
    c = client()
    did = upload(c, frame(100))
    assert limits.SLOTS.acquire(blocking=False)
    r = c.post("/api/analyses/describe/run", json={"dataset_id": did, "column": "close"})
    assert r.status_code == 503 and etype(r) == "Busy"
    limits.SLOTS.release()
    assert c.post("/api/analyses/describe/run", json={"dataset_id": did, "column": "close"}).status_code == 200


# ------------------------------------------------------------------------------------------------ 6. BE-02
def test_volume_is_not_an_asset_by_default():
    c = client()
    did = upload(c, frame(300, volume=np.full(300, 1000.0), other=frame(300, seed=5)["close"]))
    r = c.post("/api/analyses/pf_hrp/run", json={"dataset_id": did})
    assert r.status_code == 200, r.text
    assert r.json()["provenance"][-1]["columns"] == ["open", "high", "low", "close", "other"] or \
        "volume" not in r.json()["provenance"][-1]["columns"]
    assert any("volume" in t for t in r.json()["result"]["text"]) or any("volume" in str(p) for p in r.json()["provenance"])
    did = upload(c, frame(300, volume=np.arange(300.0))[["date", "close", "volume"]])
    r = c.post("/api/analyses/pf_frontier/run", json={"dataset_id": did})
    assert r.status_code == 422


def test_ohlcv_only_dataset_needs_explicit_columns():
    c = client()
    did = upload(c, frame(300, volume=np.arange(1.0, 301)))
    r = c.post("/api/analyses/pf_frontier/run", json={"dataset_id": did})
    assert r.status_code == 422 and "columns" in r.json()["error"]["message"]
    r = c.post("/api/analyses/pf_frontier/run", json={"dataset_id": did, "columns": ["open", "close"]})
    assert r.status_code == 200, r.text


# ------------------------------------------------------------------------------------------------ 5. bad input never 500
def _degenerate():
    n = 600
    d = pd.date_range("2000-01-03", periods=n, freq="D")
    r = np.random.default_rng(3).standard_normal(n)
    base = 100 + np.cumsum(r)
    yield "constant", pd.DataFrame({"date": d, "a": 5.0, "b": 5.0})
    yield "collinear", pd.DataFrame({"date": d, "a": base + 100, "b": 2 * (base + 100)})
    yield "huge", pd.DataFrame({"date": d, "a": np.where(r > 0, 1e308, 1e307), "b": 1e308 - np.arange(n)})
    yield "inf", pd.DataFrame({"date": d, "a": np.where(np.arange(n) == 300, np.inf, base + 100), "b": base + 100 + r})
    yield "nans", pd.DataFrame({"date": d, "a": np.nan, "b": np.nan})
    yield "tiny", pd.DataFrame({"date": d[:3], "a": [1.0, 2.0, 3.0], "b": [3.0, 2.0, 2.0]})
    yield "negative", pd.DataFrame({"date": d, "a": -np.abs(base), "b": r})


@pytest.mark.parametrize("name,df", list(_degenerate()), ids=[n for n, _ in _degenerate()])
def test_every_analysis_on_degenerate_data_never_500(name, df):
    c = client()
    did = upload(c, df)
    bad = []
    for aid, a in analyses.ANALYSES.items():
        body = {"dataset_id": did}
        body.update({"columns": ["a", "b"]} if a.kind == "panel" else {"column": "a"})
        for kind in ("price", "level"):
            if any(p["name"] == "input_kind" for p in a.params):
                body["params"] = {"input_kind": kind}
            r = c.post(f"/api/analyses/{aid}/run", json=body)
            if r.status_code >= 500 and r.status_code != 501:
                bad.append((aid, r.status_code, r.json()))
    assert not bad, bad
    for preset in ("quick", "risk_focus", "full_stock"):
        r = c.post("/api/research/bundle", json={"dataset_id": did, "preset": preset, "column": "a"})
        assert r.status_code < 500, r.text


JUNK = [None, True, 0, -1, 10**400, 1e308, "", "x", "\ud800", "a" * 5000, [], [[]], [None], [1], {}, {"a": 1}, {"a": {"b": []}},
        [{"a": 1}]]


def _nested(k):
    o: object = 1
    for _ in range(k):
        o = [o]
    return o


def _send(c, method, path, payload):
    limit = sys.getrecursionlimit()
    sys.setrecursionlimit(20_000)  # Python < 3.12 cannot encode the deep payloads otherwise; the server keeps its own limit
    try:
        body = json.dumps(payload).encode()
    finally:
        sys.setrecursionlimit(limit)
    return c.request(method, path, content=body, headers={"Content-Type": "application/json"})


FIELDS = {
    "/api/providers/fred/key": ["key", "secret"],
    "/api/providers/fred/fetch": ["symbol", "start", "end", "params", "asset_class", "interval"],
    "/api/providers/batch-fetch": ["provider", "symbols", "start", "end", "params"],
    "/api/webhooks/tradingview/token": ["token"],
    "/api/indicators": ["indicators", "dataset_id", "column", "columns"],
    "/api/saves": ["kind", "title", "notes", "request", "response", "include_data"],
    "/api/analyses/describe/run": ["dataset_id", "column", "params"],
    "/api/analyses/pf_hrp/run": ["dataset_id", "columns", "series", "params"],
    "/api/analyses/chain_iv/run": ["dataset_id", "columns", "params"],
    "/api/research/bundle": ["dataset_id", "column", "preset", "params"],
    "/api/simlab/run": ["simulator", "params", "seed", "dataset_id", "column"],
    "/api/watchlists": ["name", "items"],
    "/api/resample": ["dataset_id", "rule"],
    "/api/compare": ["datasets"],
    "/api/replay/sessions": ["dataset_id", "column", "start", "initial_cash", "fee_bps", "slippage_bps", "allow_short"],
    "/api/replay/sessions/x/step": ["n"],
    "/api/replay/sessions/x/orders": ["side", "qty"],
    "/api/reports": ["title", "notes", "save_ids"],
}


def test_fuzz_every_write_endpoint_never_500():
    c = client(mock_app(lambda req: httpx.Response(200, json={"observations": [{"date": "2020-01-01", "value": "1"}]})))
    c.post("/api/providers/fred/key", json={"key": KEY})
    did = upload(c, frame(120))
    good = {"dataset_id": did, "column": "close", "symbol": "GDP", "provider": "fred", "symbols": ["GDP"], "title": "t",
            "name": "n", "kind": "analysis", "request": {}, "response": {}, "save_ids": ["x"], "rule": "1d", "key": KEY,
            "indicators": [{"name": "sma"}], "simulator": next(iter(simlab.SIMULATORS)) if hasattr(simlab, "SIMULATORS") else "x",
            "token": TOKEN, "columns": ["open", "close"], "preset": "quick"}
    bad = []

    def check(path, payload, method="POST"):
        r = _send(c, method, path, payload)
        if r.status_code >= 500 and r.status_code not in (501, 502, 503):
            bad.append((path, repr(payload)[:120], r.status_code, r.text[:160]))

    for path, fields in FIELDS.items():
        base = {f: good[f] for f in fields if f in good}
        for payload in (None, [], "x", 1, {}, {"nope": 1}):
            check(path, payload)
        for f in fields:
            for j in [*JUNK, _nested(200), _nested(3000)]:
                check(path, {**base, f: j})
                check(path, {**base, f: [j]})
                check(path, {**base, f: {"symbol": j, "self": j, "name": j, "provider": j}})
        for raw in (b"{", b"[" * 100_000, b"NaN", b"\xff\xfe"):
            r = c.post(path, content=raw, headers={"Content-Type": "application/json"})
            assert r.status_code < 500, (path, raw[:10], r.text)
    wl = c.post("/api/watchlists", json={"name": "w"}).json()["id"]
    for j in JUNK:
        check(f"/api/watchlists/{wl}", {"items": [{"provider": j, "symbol": j, "asset_class": j}]}, "PUT")
        check(f"/api/annotations/{'a' * 64}", {"annotations": j}, "PUT")
        check(f"/api/annotations/{'a' * 64}", {"annotations": [{"id": j, "type": j, "points": j, "color": j}]}, "PUT")
    assert not bad, f"{len(bad)}: {bad[:12]}"


def test_fuzz_get_and_delete_paths():
    c = client()
    did = upload(c, frame(20))
    huge = "9" * 30
    paths = [f"/api/datasets/{did}?offset={huge}", f"/api/datasets/{did}?limit={huge}", "/api/datasets/%00", "/api/saves/%00",
             "/api/saves/..%2f..", "/api/saves/x/export?format=%00", "/api/reports/x/export?format=a", "/api/annotations/%00",
             "/api/replay/sessions/%00", "/api/providers/%00/search?q=a", "/api/webhooks/tradingview?limit=a", "/%00",
             "/" + "a" * 3000, "/..%2f..%2fpyproject.toml"]
    for p in paths:
        for m in ("GET", "DELETE"):
            r = c.request(m, p)
            assert r.status_code < 500, (m, p, r.text)
    assert c.post("/api/uploads", files={"file": ("a.csv", b"a\n1\n")}, data={"sheet": "9" * 5000}).status_code < 500


def test_reserved_fetch_params_and_wrong_types_are_422():
    c = client(mock_app(lambda req: httpx.Response(200, json={"observations": []})))
    c.post("/api/providers/fred/key", json={"key": KEY})
    for name in ("symbol", "start", "end", "self"):
        r = c.post("/api/providers/fred/fetch", json={"symbol": "G", "params": {name: "y"}})
        assert r.status_code == 422, (name, r.text)
    did = upload(c, frame(50))
    assert c.post("/api/resample", json={"dataset_id": did, "rule": []}).status_code == 422
    assert c.post("/api/watchlists", json={"name": "n", "items": [{"provider": [], "symbol": "A"}]}).status_code == 422
    assert _send(c, "POST", "/api/watchlists", {"name": "\ud800"}).status_code == 422


@pytest.mark.parametrize("payload", [b"[" * 100_000, b'{"results":1,"status":"OK"}', b"[1,2]", b'{"observations":[1]}'])
@pytest.mark.parametrize("name", ["fred", "polygon", "tiingo", "fmp", "eodhd", "finnhub", "twelvedata", "alphavantage",
                                  "alpaca", "nasdaqdata"])
def test_hostile_provider_responses_are_typed_errors(name, payload):
    c = client(mock_app(lambda req: httpx.Response(200, content=payload)))
    c.post(f"/api/providers/{name}/key", json={"key": KEY, "secret": KEY})
    for r in (c.post(f"/api/providers/{name}/fetch", json={"symbol": "A", "start": "2020-01-01", "end": "2020-02-01"}),
              c.get(f"/api/providers/{name}/search?q=a"), c.post(f"/api/providers/{name}/test")):
        assert r.status_code < 500 or r.status_code == 502, r.text


@pytest.mark.parametrize("result", [{"tables": [1]}, {"tables": "a"}, {"series": 5}, {"series": ["a"]}, {"text": 3},
                                    {"tables": [{"columns": 1}]}, {"tables": [{"rows": [1]}]}, {"series": [{"columns": [1]}]}])
def test_malformed_result_shapes_refused_or_exportable(result, tmp_path):
    c = client()
    r = c.post("/api/saves", json={"kind": "analysis", "title": "t", "request": {}, "response": {"result": result}})
    assert r.status_code in (200, 422), r.text
    # a hand-written / older bad file must still export
    d = saves.saves_dir()
    d.mkdir(parents=True, exist_ok=True)
    (d / "sv_bad.json").write_text(json.dumps({"save_id": "sv_bad", "kind": "analysis", "title": "t", "saved_at": "x",
                                               "response": {"result": result, "sections": [{"status": "ok", "result": result}]},
                                               "provenance": 5, "notices": 5}))
    for fmt in ("json", "md", "html"):
        assert c.get(f"/api/saves/sv_bad/export?format={fmt}").status_code == 200, fmt
    r = c.post("/api/reports", json={"title": "r", "save_ids": ["sv_bad"]})
    assert r.status_code == 200, r.text
    for fmt in ("md", "html", "json"):
        assert c.get(f"/api/reports/{r.json()['report_id']}/export?format={fmt}").status_code == 200, fmt


def test_one_bad_file_does_not_break_listing():
    c = client()
    good = c.post("/api/watchlists", json={"name": "ok"}).json()["id"]
    for d, pre in ((saves.saves_dir(), "sv_"), (extras.watchlists_dir(), "wl_"), (extras.reports_dir(), "rp_")):
        d.mkdir(parents=True, exist_ok=True)
        for k, text in enumerate(("[]", "1", '"s"', "{", '{"save_id":1,"kind":1,"title":1,"saved_at":1}',
                                  '{"id":1,"name":1,"items":1,"created_at":1,"updated_at":1}',
                                  '{"report_id":1,"title":1,"created_at":1,"sections":1}', "[" * 100_000)):
            (d / f"{pre}{k}.json").write_text(text)
    assert [w["id"] for w in c.get("/api/watchlists").json()["watchlists"]] == [good]
    for p in ("/api/saves", "/api/reports"):
        assert c.get(p).status_code == 200
    assert c.post("/api/watchlists", json={"name": "two"}).status_code == 200
    for p in ("/api/saves/sv_0", "/api/saves/sv_0/export?format=md", "/api/reports/rp_0/export"):
        assert c.get(p).status_code == 404, p
    assert c.put("/api/watchlists/wl_0", json={"name": "z"}).status_code == 404


def test_unhandled_error_logs_traceback_without_secrets(monkeypatch, caplog):
    def boom_inner_function(*a, **k):
        raise RuntimeError(f"boom {KEY} api_key=abcdef123456")

    c = client()
    c.post("/api/providers/fred/key", json={"key": KEY})
    monkeypatch.setattr(extras, "list_watchlists", boom_inner_function)
    caplog.set_level(logging.DEBUG)
    r = c.get("/api/watchlists")
    assert r.status_code == 500 and etype(r) == "InternalError" and KEY not in r.text
    eid = r.json()["error"]["id"]
    assert eid in caplog.text and "boom_inner_function" in caplog.text and "Traceback" in caplog.text
    assert KEY not in caplog.text and "abcdef123456" not in caplog.text
    # nothing is re-raised to the server (uvicorn would log the unredacted traceback)
    TestClient(c.app, raise_server_exceptions=True).get("/api/watchlists")


# ------------------------------------------------------------------------------------------------ 6. stores, saves, providers
def test_watchlist_updates_are_not_lost_and_limit_holds():
    wid = extras.create_watchlist({"name": "a"})["id"]
    for k in range(40):
        ts = [threading.Thread(target=extras.update_watchlist, args=(wid, {"name": f"n{k}"})),
              threading.Thread(target=extras.update_watchlist, args=(wid, {"items": [{"provider": "fred", "symbol": f"S{k}"}]}))]
        [t.start() for t in ts]
        [t.join() for t in ts]
        w = [x for x in extras.list_watchlists() if x["id"] == wid][0]
        assert w["name"] == f"n{k}" and w["items"][0]["symbol"] == f"S{k}", k

    def make():
        try:
            extras.create_watchlist({"name": "x"})
        except ValueError:
            pass

    ts = [threading.Thread(target=make) for _ in range(120)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(extras.list_watchlists()) == extras.MAX_WL


def test_data_store_manifest_survives_concurrency(tmp_path, monkeypatch):
    from axiom.data import store

    monkeypatch.setattr(store, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(store, "MANIFEST", tmp_path / "MANIFEST.json")
    monkeypatch.setattr(store, "_download", lambda url, **kw: url.encode() * 50)
    errors = []

    def go(k):
        try:
            store.fetch(f"d{k}", f"http://x/{k}")
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    ts = [threading.Thread(target=go, args=(k,)) for k in range(30)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errors and len(json.loads((tmp_path / "MANIFEST.json").read_text())) == 30


FRED_VALUES = [101.25, 102.5, 99.125, 103.75, 104.875, 98.5, 105.25, 106.0, 97.75, 107.5] * 4


def _fred_client():
    rows = [{"date": f"2020-{1 + i // 28:02d}-{1 + i % 28:02d}", "value": str(v + i * 0.001)} for i, v in enumerate(FRED_VALUES)]
    c = client(mock_app(lambda req: httpx.Response(200, json={"observations": rows})))
    c.post("/api/providers/fred/key", json={"key": KEY})
    did = c.post("/api/providers/fred/fetch", json={"symbol": "G"}).json()["dataset_id"]
    vals = [v + i * 0.001 for i, v in enumerate(FRED_VALUES)]
    return c, did, vals


def _save(c, did, values, **kw):
    return c.post("/api/saves", json={"kind": "analysis", "title": "t", "request": {"dataset_id": did},
                                      "response": {"result": {"series": [{"title": "s", "columns": {"v": values}}]}}, **kw})


def test_raw_provider_rows_never_persisted():
    c, did, vals = _fred_client()
    up = upload(c, frame(40))
    derived = c.post("/api/resample", json={"dataset_id": did, "rule": "1w"}).json()["dataset_id"]
    r = c.post("/api/saves", json={"kind": "analysis", "title": "t", "request": {"dataset_ids": [derived, up]},
                                   "response": {"result": {}}, "include_data": True})
    assert r.status_code == 422, r.text
    r = _save(c, did, vals[:39])  # a sub-slice of a raw column
    assert r.status_code == 200
    assert str(vals[5]) not in json.dumps(c.get(f"/api/saves/{r.json()['save_id']}").json())
    c.delete(f"/api/datasets/{did}")
    assert _save(c, did, vals).status_code == 422


def test_save_of_derived_data_keeps_provider_notice():
    c, did, _ = _fred_client()
    derived = c.post("/api/resample", json={"dataset_id": did, "rule": "1w"}).json()["dataset_id"]
    sid = _save(c, derived, [1.0, 2.0]).json()["save_id"]
    s = c.get(f"/api/saves/{sid}").json()
    assert any("fred" in n for n in s["notices"]), s["notices"]
    rid = c.post("/api/reports", json={"title": "r", "save_ids": [sid]}).json()["report_id"]
    assert "fred" in c.get(f"/api/reports/{rid}/export?format=md").text


def test_markdown_exports_escape_html_and_links():
    c = client()
    evil = "<script>alert(1)</script> [c](javascript:alert(1)) <img src=x onerror=a>\n# h"
    resp = {"result": {"tables": [{"title": evil, "columns": [evil], "rows": [[evil]], "note": evil}],
                       "series": [{"title": evil, "columns": {evil: [1, 2]}}], "text": [evil]},
            "sections": [{"title": evil, "status": "ok", "result": {"text": [evil]}},
                         {"title": evil, "status": "error", "reason": evil}]}
    r = c.post("/api/saves", json={"kind": "analysis", "title": evil[:200], "notes": evil, "request": {"a": evil}, "response": resp})
    sid = r.json()["save_id"]
    rid = c.post("/api/reports", json={"title": evil[:200], "notes": evil, "save_ids": [sid]}).json()["report_id"]
    for url in (f"/api/saves/{sid}/export?format=md", f"/api/reports/{rid}/export?format=md"):
        fence, outside = False, []
        for line in c.get(url).text.splitlines():
            if line.startswith("```"):
                fence = not fence
            elif not fence:
                outside.append(line)
        text = "\n".join(outside)
        assert "<script" not in text and "<img" not in text and "](javascript" not in text, url


def _provider(handler):
    from axiom.data.providers.fred_api import FredApi

    p = FredApi(client=httpx.Client(transport=httpx.MockTransport(handler)))
    p._resolve_key = lambda: KEY
    return p


def test_provider_retries_transient_errors_once_bounded(monkeypatch):
    from axiom.data.providers import ProviderRequestError, base

    monkeypatch.setattr(base, "RETRY_BACKOFF_S", 0.0)
    calls = []

    def flaky(req):
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(503)
        return httpx.Response(200, json={"observations": [{"date": "2020-01-01", "value": "1"}]})

    assert len(_provider(flaky).fetch_series("G").data) == 1 and len(calls) == 2
    calls.clear()

    def down(req):
        calls.append(1)
        raise httpx.ConnectError("nope", request=req)

    with pytest.raises(ProviderRequestError):
        _provider(down).fetch_series("G")
    assert len(calls) == 1 + base.MAX_RETRIES
    calls.clear()
    with pytest.raises(ProviderRequestError):
        _provider(lambda r: calls.append(1) or httpx.Response(403)).fetch_series("G")
    assert len(calls) == 1


def test_provider_response_size_cap(monkeypatch):
    from axiom.data.providers import ProviderError, base

    monkeypatch.setattr(base, "MAX_RESPONSE_BYTES", 1000)
    with pytest.raises(ProviderError, match="larger"):
        _provider(lambda r: httpx.Response(200, content=b"[" + b"1," * 5000 + b"1]")).fetch_series("G")


def test_twelvedata_full_page_refused():
    from axiom.data.providers import ProviderRequestError
    from axiom.data.providers.twelvedata import TwelveData

    seen = {}
    row = {"datetime": "2020-01-01", "open": "1", "high": "1", "low": "1", "close": "1"}

    def h(req):
        seen.update(dict(req.url.params))
        return httpx.Response(200, json={"values": [row] * 5000})

    p = TwelveData(client=httpx.Client(transport=httpx.MockTransport(h)))
    p._resolve_key = lambda: KEY
    with pytest.raises(ProviderRequestError, match="truncat"):
        p.fetch_series("A", "2000-01-01", "2020-01-02")
    assert seen["outputsize"] == "5000"


# ------------------------------------------------------------------------------------------------ 7. packaging
def test_code_version_covers_all_math_sources(tmp_path):
    from axiom.core.codehash import source_hash

    (tmp_path / "a.py").write_text("x = 1\n")
    (tmp_path / "pricing").mkdir()
    (tmp_path / "pricing" / "b.py").write_text("y = 1\n")
    h = source_hash(tmp_path)
    (tmp_path / "pricing" / "b.py").write_text("y = 2\n")
    assert source_hash(tmp_path) != h
    assert analyses.CODE_VERSION.endswith(source_hash(ROOT / "axiom")[:12]) or "+app." in analyses.CODE_VERSION


def test_extras_cover_top_level_imports():
    text = (ROOT / "pyproject.toml").read_text()
    decide = text.split("\ndecide = ", 1)[1].split("\n")[0]
    geometry = text.split("\ngeometry = ", 1)[1].split("\n")[0]
    assert "scikit-learn" in decide and "threadpoolctl" in decide and "jax" in geometry


def test_data_paths_in_installed_mode(tmp_path, monkeypatch):
    from axiom.core import paths

    monkeypatch.setattr(paths, "CHECKOUT_ROOT", None)
    monkeypatch.setenv("AXIOM_HOME", str(tmp_path))
    d = paths.data_dir()
    assert d == tmp_path / "data"
    pins = json.loads(paths.manifest_path().read_text())
    assert pins == json.loads((ROOT / "data" / "MANIFEST.json").read_text())  # the committed pins apply
    monkeypatch.setenv("AXIOM_DATA_DIR", str(tmp_path / "other"))
    assert paths.data_dir() == tmp_path / "other"


def test_wheel_ships_front_end_and_pins(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    for f in ("pyproject.toml", "README.md", "LICENSE"):
        shutil.copy(ROOT / f, src / f)
    shutil.copytree(ROOT / "axiom", src / "axiom", ignore=shutil.ignore_patterns("__pycache__"), symlinks=True)
    (src / "data").mkdir()
    shutil.copy(ROOT / "data" / "MANIFEST.json", src / "data" / "MANIFEST.json")
    out = tmp_path / "dist"
    cmds = [[sys.executable, "-m", "pip", "wheel", ".", "--no-deps", "-q", "-w", str(out)]]
    if shutil.which("uv"):
        cmds.append(["uv", "build", "--wheel", "-q", "-o", str(out)])
    logs = []
    for cmd in cmds:
        p = subprocess.run(cmd, cwd=src, capture_output=True, text=True, timeout=600)
        logs.append(p.stderr[-500:])
        if p.returncode == 0:
            break
    else:
        pytest.skip(f"cannot build a wheel here: {logs}")
    names = zipfile.ZipFile(next(out.glob("*.whl"))).namelist()
    static = [p.relative_to(ROOT).as_posix() for p in (ROOT / "axiom" / "app" / "static").rglob("*") if p.is_file()]
    assert not sorted(set(static) - set(names))
    assert "axiom/data/MANIFEST.json" in names
    body = zipfile.ZipFile(next(out.glob("*.whl"))).read("axiom/data/MANIFEST.json")
    assert json.loads(body) == json.loads((ROOT / "data" / "MANIFEST.json").read_text())


# ------------------------------------------------------------------------------------------------ 8. CI
def test_ci_configuration():
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
    for needle in ("permissions:", "contents: read", "playwright install", "-m slow", "--cfg loom", "pip wheel", "AXIOM_REQUIRE_BROWSER"):
        assert needle in ci, needle
    mk = (ROOT / "Makefile").read_text()
    assert '".[dev,verify,app,quantum]"' in mk.split("\ninstall:")[1].split("\n\n")[0]
    for f in ("test_app_e2e.py", "test_app_e2e_v3.py"):
        assert "AXIOM_REQUIRE_BROWSER" in (ROOT / "tests" / f).read_text()


def test_field_analyses_still_receive_bar_columns_by_default():
    c = client()
    did = upload(c, frame(400, volume=np.arange(1.0, 401)))
    for aid in ("rv_estimators", "rv_cone", "microstructure"):
        r = c.post(f"/api/analyses/{aid}/run", json={"dataset_id": did})
        assert r.status_code == 200, (aid, r.text)


@pytest.mark.parametrize("sid", [m["id"] for m in simlab.list_meta()])
def test_simulators_with_minimum_parameters_never_500(sid):
    meta = next(m for m in simlab.list_meta() if m["id"] == sid)
    params = {p["name"]: p["min"] for p in meta["params"] if p.get("min") is not None}
    r = client().post("/api/simlab/run", json={"simulator": sid, "params": params, "seed": 0})
    assert r.status_code < 500, r.text
