"""Saved research: local files, atomic writes, branding, watermark in every export, raw provider rows never saved, XSS-safe HTML,
path-traversal rejection, saves never become datasets. Prices are seeded TEST DATA, not app content."""

from __future__ import annotations

import json
import os
import re
import stat

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from axiom.app import branding, saves
from axiom.app.server import create_app
from axiom.app.state import InvalidInputError
from axiom.data.providers.base import httpx
from tests.test_indicators import ohlcv_csv

KEY = "saves-test-key-0123456789"


@pytest.fixture()
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("AXIOM_HOME", str(tmp_path / "axhome"))
    return tmp_path / "axhome"


@pytest.fixture()
def api(home):
    c = TestClient(create_app())
    df, raw = ohlcv_csv(300, seed=23)
    did = c.post("/api/uploads", files={"file": ("mine.csv", raw, "text/csv")}).json()["dataset_id"]
    return c, did, df


def provider_app(n=300):
    """App whose 'fred' fetch is served by a mock transport (no network); the series is seeded test data."""
    vals = 100 + np.cumsum(np.random.default_rng(31).standard_normal(n))
    dates = pd.bdate_range("2020-01-01", periods=n).strftime("%Y-%m-%d")
    body = {"observations": [{"date": d, "value": f"{v:.6f}"} for d, v in zip(dates, vals)]}
    c = TestClient(create_app(provider_factory=lambda name, cls: cls(client=httpx.Client(transport=httpx.MockTransport(
        lambda req: httpx.Response(200, json=body))))))
    c.post("/api/providers/fred/key", json={"key": KEY})
    f = c.post("/api/providers/fred/fetch", json={"symbol": "TESTSERIES"}).json()
    return c, f["dataset_id"], vals


def strategy(c, did, **p):
    r = c.post("/api/simlab/run", json={"simulator": "strategy_tester", "dataset_id": did, "params": {"rule": "sma_cross", **p}})
    assert r.status_code == 200, r.text
    return {"simulator": "strategy_tester", "dataset_id": did, "params": {"rule": "sma_cross", **p}}, r.json()


def save(c, kind, req, resp, **kw):
    r = c.post("/api/saves", json={"kind": kind, "title": "T", "request": req, "response": resp, **kw})
    return r


# ------------------------------------------------------------------------------------------------ branding
def test_health_and_branding(home):
    j = TestClient(create_app()).get("/api/health").json()
    assert j["app"] == "AXIOM" and j["developer"] == "kivitas" and j["ok"] is True
    assert (branding.APP_NAME, branding.DEVELOPER, branding.HEADER) == ("AXIOM", "kivitas", "AXIOM by kivitas")


# ------------------------------------------------------------------------------------------------ CRUD and files
def test_save_list_get_delete_roundtrip_and_file_layout(api, home):
    c, did, _ = api
    req = {"dataset_id": did, "column": "close", "params": {}}
    resp = c.post("/api/analyses/describe/run", json=req).json()
    r = save(c, "analysis", req, resp, title="My describe", notes="hello")
    assert r.status_code == 200, r.text
    sid = r.json()["save_id"]
    assert re.fullmatch(r"sv_\d{8}T\d{6}_[0-9a-f]{8}", sid) and r.json()["saved_at"]
    path = home / "saves" / f"{sid}.json"
    assert path.is_file() and (os.name != "posix" or stat.S_IMODE(path.stat().st_mode) == 0o600)
    assert not [p for p in (home / "saves").iterdir() if p.name.startswith(".")]  # no temp files left behind
    full = c.get(f"/api/saves/{sid}").json()
    assert full["header"] == "AXIOM by kivitas" and full["app"] == "AXIOM" and full["developer"] == "kivitas"
    assert full["title"] == "My describe" and full["notes"] == "hello" and full["kind"] == "analysis"
    assert full["code_version"].startswith("axiom-") and full["response"]["result"] == resp["result"]
    assert any(p.get("kind") == "upload" and p["sha256"] and p["dataset_id"] == did for p in full["provenance"])
    assert "watermark" not in full
    lst = c.get("/api/saves").json()
    assert lst == [{"save_id": sid, "kind": "analysis", "title": "My describe", "saved_at": full["saved_at"]}]
    assert c.delete(f"/api/saves/{sid}").json() == {"deleted": sid}
    assert c.get(f"/api/saves/{sid}").status_code == 404 and c.get("/api/saves").json() == [] and not path.exists()
    assert c.delete(f"/api/saves/{sid}").status_code == 404


def test_default_home_is_dot_axiom(monkeypatch, tmp_path):
    monkeypatch.delenv("AXIOM_HOME", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))  # Windows
    assert saves.saves_dir() == tmp_path / ".axiom" / "saves"


def test_atomic_write_failure_leaves_no_partial_file(api, home, monkeypatch):
    c, did, _ = api
    req = {"dataset_id": did, "column": "close"}
    resp = c.post("/api/analyses/describe/run", json=req).json()
    sid = save(c, "analysis", req, resp).json()["save_id"]
    before = (home / "saves" / f"{sid}.json").read_bytes()

    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(saves.os, "replace", boom)
    with pytest.raises(OSError):
        saves._atomic_write(home / "saves" / f"{sid}.json", b"{ partial")
    monkeypatch.undo()
    assert (home / "saves" / f"{sid}.json").read_bytes() == before  # the old file is intact
    assert not [p for p in (home / "saves").iterdir() if p.name.endswith(".tmp")]


def test_validation_errors(api, home):
    c, did, _ = api
    good = {"kind": "analysis", "title": "t", "request": {}, "response": {"result": {}}}
    assert c.post("/api/saves", json=good).status_code == 200
    for bad in ({**good, "kind": "nope"}, {**good, "title": ""}, {**good, "title": "x" * 201}, {**good, "request": []},
                {**good, "notes": 5}, {**good, "include_data": "yes"}, {**good, "extra": 1}):
        assert c.post("/api/saves", json=bad).status_code == 422, bad
    r = c.post("/api/saves", json={**good, "response": {"watermark": "SIMULATION - not market data", "result": {}}})
    assert r.status_code == 422 and "simulation" in r.json()["error"]["message"]


# ------------------------------------------------------------------------------------------------ path traversal
@pytest.mark.parametrize("bad", ["../x", "..", "a/b", "..%2f..%2fetc%2fpasswd", "%2e%2e", "x.json", "a b", "é", "x" * 81])
def test_path_traversal_and_bad_ids_rejected(api, home, bad):
    c, _, _ = api
    secret = home.parent / "secret.json"
    secret.write_text("{}")
    for method, url in (("get", f"/api/saves/{bad}"), ("delete", f"/api/saves/{bad}"), ("get", f"/api/saves/{bad}/export?format=json")):
        r = getattr(c, method)(url)
        assert r.status_code in (404, 405, 422), (url, r.status_code)
    assert secret.exists()
    for fn in (saves.load, saves.delete):
        with pytest.raises(InvalidInputError):
            fn("../secret")
    with pytest.raises(InvalidInputError):
        saves.validate_id("../secret")
    assert saves.validate_id("sv_20260101T000000_abcdef12")


def test_listing_ignores_foreign_or_corrupt_files(api, home):
    c, did, _ = api
    d = home / "saves"
    d.mkdir(parents=True)
    (d / "garbage.json").write_text("{nope")
    (d / "not a valid id.json").write_text("{}")
    assert c.get("/api/saves").json() == []
    assert c.get("/api/saves/garbage").status_code == 404


# ------------------------------------------------------------------------------------------------ simulations
def test_strategy_save_carries_watermark_banner_provenance_in_all_exports(api, home):
    c, did, df = api
    req, resp = strategy(c, did, stop_loss_pct=5)
    sid = save(c, "strategy_test", req, resp, title="SMA test").json()["save_id"]
    full = c.get(f"/api/saves/{sid}").json()
    assert full["watermark"] == "SIMULATION - not market data" and full["watermark_secondary"] == "SIMULATED ON REAL DATA - no real orders"
    assert full["banner"].startswith("simulated trading on real data - no real orders") and full["not_a_dataset"]
    assert c.get("/api/saves").json()[0]["watermark"] == "SIMULATION - not market data"
    sim = [p for p in full["provenance"] if p.get("kind") == "simulation"]
    assert sim and sim[0]["code_version"] and sim[0]["on_real_data"] == {"dataset_ids": [did]}
    # json
    j = c.get(f"/api/saves/{sid}/export?format=json")
    assert j.headers["content-type"].startswith("application/json") and "attachment" in j.headers["content-disposition"]
    assert j.json()["header"] == "AXIOM by kivitas" and j.json()["watermark"] == full["watermark"]
    # markdown
    md = c.get(f"/api/saves/{sid}/export?format=md")
    assert md.status_code == 200 and md.text.startswith("# AXIOM by kivitas")
    assert md.text.count("SIMULATION - not market data") >= 2 and "simulated trading on real data - no real orders" in md.text
    assert "SMA test" in md.text and "Code version" in md.text and "Strategy vs buy-and-hold" in md.text
    # html: header, watermark on top, in every chart, banner
    h = c.get(f"/api/saves/{sid}/export?format=html")
    assert h.status_code == 200 and "AXIOM by kivitas" in h.text and "<script" not in h.text.lower()
    assert h.headers["content-security-policy"].startswith("default-src 'none'")
    assert h.text.index("SIMULATION - not market data") < h.text.index("<h2>")
    charts = h.text.count("<svg")
    assert charts == 3 and h.text.count("SIMULATION - not market data / SIMULATED ON REAL DATA - no real orders") >= 2 * charts
    assert "not evidence of future performance" in h.text
    assert c.get(f"/api/saves/{sid}/export?format=pdf").status_code == 422


def test_pure_simulation_save_and_exports(home):
    c = TestClient(create_app())
    req = {"simulator": "gbm", "params": {"n_paths": 5}, "seed": 1}
    resp = c.post("/api/simlab/run", json=req).json()
    sid = save(c, "simulation", req, resp).json()["save_id"]
    full = c.get(f"/api/saves/{sid}").json()
    assert full["watermark"] == "SIMULATION - not market data" and full["watermark_secondary"] is None
    assert "not real market data" in full["banner"]
    for fmt in ("md", "html", "json"):
        t = c.get(f"/api/saves/{sid}/export?format={fmt}").text
        assert "SIMULATION - not market data" in t and "AXIOM by kivitas" in t and "not real market data" in t
    # even if the client leaves the watermark out, the saved simulation still carries it
    stripped = {k: v for k, v in resp.items() if k not in ("watermark", "banner")}
    stripped["result"] = {k: v for k, v in resp["result"].items() if k != "watermark"}
    sid2 = save(c, "simulation", req, stripped).json()["save_id"]
    assert c.get(f"/api/saves/{sid2}").json()["watermark"] == "SIMULATION - not market data"


def test_saved_simulations_are_never_datasets(api, home):
    c, did, _ = api
    req, resp = strategy(c, did)
    sid = save(c, "strategy_test", req, resp).json()["save_id"]
    before = c.get("/api/state").json()["datasets"]
    assert [d["id"] for d in before] == [did]
    assert c.get(f"/api/datasets/{sid}").status_code == 404
    assert c.post("/api/analyses/describe/run", json={"dataset_id": sid, "column": "x"}).status_code == 404
    assert c.post("/api/simlab/run", json={"simulator": "strategy_tester", "dataset_id": sid}).status_code == 404
    assert [d["id"] for d in c.get("/api/state").json()["datasets"]] == [did]
    # and an exported file cannot be uploaded back in (any format)
    for fmt, name in (("json", "x.csv"), ("md", "x.csv"), ("html", "x.csv"), ("json", "x.parquet")):
        body = c.get(f"/api/saves/{sid}/export?format={fmt}").content
        r = c.post("/api/uploads", files={"file": (name, body, "text/csv")})
        assert r.status_code == 422 and "never data" in r.json()["error"]["message"], (fmt, name)
    assert [d["id"] for d in c.get("/api/state").json()["datasets"]] == [did]


# ------------------------------------------------------------------------------------------------ raw data policy
def flat(o):
    return json.dumps(o)


def test_provider_saves_contain_no_raw_rows_and_carry_the_notice(home):
    c, did, vals = provider_app()
    raw_strings = [f"{v:.6f}" for v in vals[:40]]
    req = {"simulator": "strategy_tester", "dataset_id": did, "column": "value", "params": {"rule": "sma_cross", "sma_fast": 5, "sma_slow": 20}}
    resp = c.post("/api/simlab/run", json=req).json()
    assert resp["result"]["series"][-1]["columns"]["close"][:3] == pytest.approx(list(vals[:3]), abs=1e-5)  # the run itself shows prices
    ds_view = c.get(f"/api/datasets/{did}").json()
    fetch = c.post("/api/providers/fred/fetch", json={"symbol": "TESTSERIES"}).json()
    assert fetch["preview_rows"]
    for kind, rq, rp in (("strategy_test", req, resp), ("analysis", {"dataset_id": did}, ds_view),
                         ("analysis", {"dataset_id": did}, fetch)):
        sid = save(c, kind, rq, rp).json()["save_id"]
        txt = (home / "saves" / f"{sid}.json").read_text()
        assert not any(s in txt for s in raw_strings), kind
        s = json.loads(txt)
        assert any("redistribution" in n.lower() and "UNVERIFIED" in n and "fred" in n for n in s["notices"])
        assert s["omitted_raw_data"] and s["include_data"] is False
        for fmt in ("md", "html"):
            out = c.get(f"/api/saves/{sid}/export?format={fmt}").text
            assert not any(x in out for x in raw_strings) and "redistribution" in out.lower()
    # derived output is kept
    sid = save(c, "strategy_test", req, resp).json()["save_id"]
    s = c.get(f"/api/saves/{sid}").json()
    eq = [x for x in s["response"]["result"]["series"] if x["title"].startswith("Equity")]
    assert eq and len(eq[0]["columns"]["strategy"]) == 300
    price = [x for x in s["response"]["result"]["series"] if x["title"] == "Price and trades"][0]
    assert price == {"title": "Price and trades", "omitted": "raw data (not saved by default)"}


def test_any_list_equal_to_a_raw_column_is_dropped_whatever_its_name(home):
    c, did, vals = provider_app()
    sneaky = {"result": {"tables": [], "series": [{"title": "innocent", "columns": {"y": [float(f"{v:.6f}") for v in vals]}}],
                         "text": []}, "provenance": []}
    sid = save(c, "analysis", {"dataset_id": did}, sneaky).json()["save_id"]
    s = c.get(f"/api/saves/{sid}").json()
    assert s["response"]["result"]["series"][0]["columns"]["y"] == {"omitted": "raw data (not saved by default)", "length": 300}


def test_include_data_only_for_uploads(home):
    c, did, vals = provider_app()
    req = {"dataset_id": did, "column": "value"}
    resp = c.post("/api/analyses/describe/run", json=req).json()
    r = save(c, "analysis", req, resp, include_data=True)
    assert r.status_code == 422 and "your own uploads" in r.json()["error"]["message"]
    assert c.get("/api/saves").json() == []
    # uploads: data included on request, absent by default
    c2 = TestClient(create_app())
    df, raw = ohlcv_csv(120, seed=2)
    uid = c2.post("/api/uploads", files={"file": ("u.csv", raw, "text/csv")}).json()["dataset_id"]
    rq = {"dataset_id": uid, "column": "close"}
    rp = c2.post("/api/analyses/describe/run", json=rq).json()
    s0 = c2.get(f"/api/saves/{save(c2, 'analysis', rq, rp).json()['save_id']}").json()
    assert "data" not in s0 and s0["include_data"] is False
    s1 = c2.get(f"/api/saves/{save(c2, 'analysis', rq, rp, include_data=True).json()['save_id']}").json()
    assert s1["include_data"] is True and s1["data"][0]["dataset_id"] == uid
    assert s1["data"][0]["series"]["columns"]["close"][:3] == pytest.approx(list(df["close"][:3]))
    assert s1["data"][0]["provenance"]["filename"] == "u.csv" and any("uploaded data" in n for n in s1["notices"])
    # include_data with nothing loaded to include is refused, not silently ignored
    r = save(c2, "analysis", {}, {"result": {}}, include_data=True)
    assert r.status_code == 422


def test_keys_are_scrubbed_from_saves(home):
    c, did, _ = provider_app()
    r = save(c, "analysis", {"dataset_id": did, "note": f"oops {KEY}"}, {"result": {"text": [f"leak {KEY}"]}}, notes=f"n {KEY}")
    sid = r.json()["save_id"]
    assert KEY not in (home / "saves" / f"{sid}.json").read_text()


# ------------------------------------------------------------------------------------------------ XSS
def test_html_export_escapes_all_user_text(api, home):
    c, did, _ = api
    x = "<script>alert(1)</script>"
    y = '"><img src=x onerror=alert(2)>'
    resp = {"result": {"tables": [{"title": x, "columns": [y, "b"], "rows": [[x, y]], "note": x}],
                       "series": [{"title": y, "columns": {x: [1, 2, 3, 4, 5, 6.0]}, "dates": [x] * 6}], "text": [x, y]},
            "provenance": [{"kind": "upload", "filename": y, "label": x, "dataset_id": "zz"}], "banner": x, "watermark": y}
    sid = save(c, "simulation", {"note": x, "params": {y: x}}, resp, title=f"title {x}", notes=y + x).json()["save_id"]
    out = c.get(f"/api/saves/{sid}/export?format=html").text
    low = out.lower()
    assert "<script" not in low and "<img" not in low
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in out
    assert "&lt;img src=x onerror=alert(2)&gt;" in out
    # the only tags in the document are ones we wrote: no tag name outside the known safe set
    tags = set(re.findall(r"<\s*/?\s*([a-zA-Z][a-zA-Z0-9]*)", out))
    assert tags <= {"html", "head", "meta", "title", "style", "body", "h1", "h2", "h3", "h4", "div", "br", "strong", "ul", "li", "p",
                    "pre", "table", "tr", "th", "td", "svg", "rect", "path", "text", "tspan", "circle"}, tags
    assert "javascript:" not in low
    md = c.get(f"/api/saves/{sid}/export?format=md")
    assert md.status_code == 200 and md.text.startswith("# AXIOM by kivitas")


def test_html_attribute_context_is_escaped(api, home):
    c, did, _ = api
    q = '" onmouseover="alert(1)'
    resp = {"result": {"tables": [], "series": [{"title": q, "columns": {"a": [1, 2, 3, 4.0]}, "dates": list("abcd")}], "text": []}}
    sid = save(c, "analysis", {}, resp, title=q).json()["save_id"]
    out = c.get(f"/api/saves/{sid}/export?format=html").text
    assert 'aria-label="&quot; onmouseover=&quot;alert(1)"' in out and '" onmouseover=' not in out


def test_server_never_writes_outside_axiom_home(api, home, tmp_path):
    c, did, _ = api
    req = {"dataset_id": did, "column": "close"}
    save(c, "analysis", req, c.post("/api/analyses/describe/run", json=req).json())
    assert {p.name for p in home.iterdir()} == {"saves"}
    assert all(p.suffix == ".json" for p in (home / "saves").iterdir())
    assert os.listdir(tmp_path) == ["axhome"]


def test_saves_module_has_no_path_into_the_dataset_store():
    import pathlib

    src = pathlib.Path(saves.__file__).read_text()
    assert "add_upload" not in src and "add_provider_result" not in src and "_add(" not in src and "default_rng" not in src


@pytest.mark.parametrize("windows", [True, False])
def test_replace_waits_for_a_file_that_is_open_elsewhere_on_windows_only(tmp_path, monkeypatch, windows):
    from axiom.core import paths

    src, dst, real, calls = tmp_path / "a", tmp_path / "b", os.replace, []
    src.write_text("new")
    dst.write_text("old")

    def busy(a, b):
        calls.append(1)
        if len(calls) < 3:
            raise PermissionError(13, "Access is denied")
        real(a, b)

    monkeypatch.setattr(paths, "WINDOWS", windows)
    monkeypatch.setattr(paths.os, "replace", busy)
    if windows:
        paths.replace_file(src, dst)
        assert dst.read_text() == "new" and len(calls) == 3
    else:
        with pytest.raises(PermissionError):
            paths.replace_file(src, dst)
        assert dst.read_text() == "old"
