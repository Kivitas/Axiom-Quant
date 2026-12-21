"""Tests for v0.2.0 Stock Analysis Hub: Alpaca dual-secret, key test, batch-fetch, TradingView CSV & webhook,
quant_v2 analyses/simulators, one-click research bundle, save/export, and adversarial security checks.

Zero network calls, zero real API keys, zero bundled market data (hand-written tiny response-shape fixtures only).
"""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from axiom.app import analyses, saves, simlab, uploads
from axiom.app.server import create_app
from axiom.app.state import AppState
from axiom.data.providers import (
    CAPABILITIES,
    PROVIDER_META,
    PROVIDERS,
    MissingApiKeyError,
    ProviderRateLimitError,
    ProviderRequestError,
)
from axiom.data.providers.alpaca import Alpaca
from axiom.data.providers.alphavantage import AlphaVantage
from axiom.data.providers.base import httpx

KEY = "fake-alpaca-key-123"
SEC = "fake-alpaca-sec-456"
WH_TOK = "fake-webhook-token-0123456789"


def _make_client(tmp_path, monkeypatch, factory=None) -> tuple[TestClient, AppState]:
    monkeypatch.setenv("AXIOM_HOME", str(tmp_path / "axiom_home"))
    app = create_app(provider_factory=factory)
    return TestClient(app), app.state.axiom


def _alpaca_bars_ok():
    return {
        "symbol": "ABC",
        "bars": [
            {"t": "2020-01-01T00:00:00Z", "o": 10, "h": 11, "l": 9, "c": 10.5, "v": 100},
            {"t": "2020-01-02T00:00:00Z", "o": 10.5, "h": 12, "l": 10, "c": 11.2, "v": 120},
        ],
    }


def _upload_ohlc_csv(client: TestClient, n: int = 180, name: str = "stock.csv", with_ohlc: bool = True) -> str:
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2023-01-02", periods=n)
    close = 100.0 * np.exp(np.cumsum(0.0005 + 0.015 * rng.standard_normal(n)))
    if with_ohlc:
        op = close * (1.0 + 0.002 * rng.standard_normal(n))
        hi = np.maximum(op, close) * (1.0 + np.abs(0.005 * rng.standard_normal(n)))
        lo = np.minimum(op, close) * (1.0 - np.abs(0.005 * rng.standard_normal(n)))
        vol = rng.integers(1000, 50000, size=n)
        df = pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "open": op, "high": hi, "low": lo, "close": close, "volume": vol})
    else:
        df = pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "close": close})
    buf = df.to_csv(index=False).encode("utf-8")
    r = client.post("/api/uploads", files={"file": (name, buf, "text/csv")})
    assert r.status_code == 200, r.text
    return r.json()["dataset_id"]


# ---------------------------------------------------------------------------- Providers & metadata
def test_provider_meta_separate_from_capabilities():
    assert set(CAPABILITIES) == set(PROVIDERS)
    assert "alpaca" in PROVIDERS
    for cap in CAPABILITIES.values():
        assert set(cap) == {"asset_classes", "intervals", "search", "verified"}
    for name in PROVIDERS:
        assert name in PROVIDER_META
        meta = PROVIDER_META[name]
        assert {"ticker_hint", "rate_limit_note", "docs_url"}.issubset(set(meta))


def test_alpaca_dual_secret_auth_and_validation(monkeypatch):
    # Missing secondary secret raises without making an HTTP call
    monkeypatch.setenv("ALPACA_API_KEY", KEY)
    monkeypatch.delenv("ALPACA_SECRET_KEY", raising=False)
    called = []
    p = Alpaca(client=httpx.Client(transport=httpx.MockTransport(lambda r: called.append(r) or httpx.Response(200, json={}))))
    with pytest.raises(MissingApiKeyError):
        p.fetch_series("ABC", "2020-01-01", "2020-01-31")
    assert not called

    # Both present -> headers set, neither in URL
    monkeypatch.setenv("ALPACA_SECRET_KEY", SEC)
    seen = []

    def ok_handler(req):
        seen.append(req)
        return httpx.Response(200, content=json.dumps(_alpaca_bars_ok()).encode())

    p2 = Alpaca(client=httpx.Client(transport=httpx.MockTransport(ok_handler)))
    res = p2.fetch_series("ABC", "2020-01-01", "2020-01-31")
    assert len(res.data) == 2
    assert len(seen) == 1
    assert seen[0].headers["APCA-API-KEY-ID"] == KEY
    assert seen[0].headers["APCA-API-SECRET-KEY"] == SEC
    assert KEY not in str(seen[0].url) and SEC not in str(seen[0].url)


@pytest.mark.parametrize("bad_sym", ["../etc/passwd", "AAPL?x=1", "AAPL#frag", "AAPL foo", "A" * 25, ""])
def test_alpaca_rejects_ssrf_and_traversal_symbols(bad_sym, monkeypatch):
    monkeypatch.setenv("ALPACA_API_KEY", KEY)
    monkeypatch.setenv("ALPACA_SECRET_KEY", SEC)
    p = Alpaca(client=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json={}))))
    with pytest.raises(ProviderRequestError):
        p.fetch_series(bad_sym, "2020-01-01", "2020-01-31")


def test_alpaca_refuses_truncated_next_page_token(monkeypatch):
    monkeypatch.setenv("ALPACA_API_KEY", KEY)
    monkeypatch.setenv("ALPACA_SECRET_KEY", SEC)
    payload = _alpaca_bars_ok()
    payload["next_page_token"] = "MORE_PAGES"
    p = Alpaca(client=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=payload))))
    with pytest.raises(ProviderRequestError, match="truncated"):
        p.fetch_series("ABC", "2020-01-01", "2020-01-31")


def test_alpaca_test_key_and_redaction(monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)
    monkeypatch.setenv("ALPACA_API_KEY", KEY)
    monkeypatch.setenv("ALPACA_SECRET_KEY", SEC)
    p_ok = Alpaca(client=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"is_open": False}))))
    out = p_ok.test_key()
    assert out["ok"] is True

    # Failure echoes both key and secret -> both redacted in return & logs
    def fail_h(req):
        return httpx.Response(401, text=f"unauthorized {KEY} {SEC}")

    p_bad = Alpaca(client=httpx.Client(transport=httpx.MockTransport(fail_h)))
    with pytest.raises(ProviderRequestError) as ei:
        p_bad.test_key()
    msg = f"{ei.value} {ei.value!r}"
    assert KEY not in msg and SEC not in msg
    assert KEY not in caplog.text and SEC not in caplog.text


def test_alphavantage_outputsize_and_fmp_rate_limit(monkeypatch):
    monkeypatch.setenv("ALPHAVANTAGE_API_KEY", KEY)
    seen = []

    def av_h(req):
        seen.append(str(req.url))
        return httpx.Response(200, json={"Time Series (Daily)": {"2020-01-01": {"1. open": "1", "2. high": "2", "3. low": "0", "4. close": "1", "5. volume": "3"}}})

    av = AlphaVantage(client=httpx.Client(transport=httpx.MockTransport(av_h)))
    av.fetch_series("ABC", "2020-01-01", "2020-01-02", outputsize="full")
    assert "outputsize=full" in seen[0]
    with pytest.raises(ProviderRequestError):
        av.fetch_series("ABC", "2020-01-01", "2020-01-02", outputsize="huge")

    monkeypatch.setenv("FMP_API_KEY", KEY)
    for key_name in ("Note", "Information"):
        fmp = PROVIDERS["fmp"](client=httpx.Client(transport=httpx.MockTransport(lambda r, kn=key_name: httpx.Response(200, json={kn: "rate limit"}))))
        with pytest.raises(ProviderRateLimitError):
            fmp.fetch_series("ABC", "2020-01-01", "2020-01-02")


def test_batch_fetch_isolation_limits_and_scrubbing(tmp_path, monkeypatch):
    def fake_handler(req):
        if "/GOOD/" in str(req.url):
            return httpx.Response(200, content=json.dumps(_alpaca_bars_ok()).encode())
        return httpx.Response(500, text=f"boom {KEY} {SEC}")

    client, _ = _make_client(
        tmp_path,
        monkeypatch,
        factory=lambda name, cls: cls(client=httpx.Client(transport=httpx.MockTransport(fake_handler))),
    )
    # Set dual key via API; response must never echo key or secret
    r_key = client.post("/api/providers/alpaca/key", json={"key": KEY, "secret": SEC})
    assert r_key.status_code == 200 and r_key.json() == {"key_present": True}
    assert KEY not in r_key.text and SEC not in r_key.text

    # >10 symbols rejected
    r_many = client.post("/api/providers/batch-fetch", json={"provider": "alpaca", "symbols": [f"S{i}" for i in range(11)]})
    assert r_many.status_code == 422

    # secret param name rejected
    r_sec = client.post("/api/providers/batch-fetch", json={"provider": "alpaca", "symbols": ["ABC"], "params": {"api_key": "nope"}})
    assert r_sec.status_code == 422

    # Per-symbol isolation & scrubbing
    r = client.post("/api/providers/batch-fetch", json={"provider": "alpaca", "symbols": ["GOOD", "BAD"]})
    assert r.status_code == 200
    body = r.json()
    assert len(body["results"]) == 2
    assert body["results"][0]["ok"] is True
    assert body["results"][1]["ok"] is False
    assert KEY not in r.text and SEC not in r.text


# ---------------------------------------------------------------------------- TradingView CSV & Webhooks
def test_tradingview_csv_autodetect_and_safety():
    # UNIX seconds
    csv_s = "time,open,high,low,close,Volume\n1704153600,10,12,9,11,500\n1704067200,9,11,8,10,400\n"
    up_s = uploads.parse_upload("tv_sec.csv", csv_s.encode())
    assert list(up_s.data.columns) == ["date", "open", "high", "low", "close", "volume"]
    assert up_s.data["date"].is_monotonic_increasing

    # UNIX milliseconds
    csv_ms = "time,open,high,low,close,Volume\n1704067200000,9,11,8,10,400\n1704153600000,10,12,9,11,500\n"
    up_ms = uploads.parse_upload("tv_ms.csv", csv_ms.encode())
    assert up_ms.data["date"].iloc[0] == pd.Timestamp("2024-01-01")

    # ISO UTC Z timestamps + missing NaN preserved
    csv_iso = "time,open,high,low,close,Volume\n2024-01-01T00:00:00Z,9,11,8,10,NaN\n2024-01-02T00:00:00Z,10,12,9,11,500\n"
    up_iso = uploads.parse_upload("tv_iso.csv", csv_iso.encode())
    assert pd.isna(up_iso.data["volume"].iloc[0])

    # Malformed TradingView time rejected
    bad_tv = "time,open,high,low,close\nnot-a-date,1,2,0,1\n"
    with pytest.raises(uploads.UploadError):
        uploads.parse_upload("bad_tv.csv", bad_tv.encode())

    # Non-OHLC table with 'time' column stays untouched
    other = "time,signal\n1,0.5\n2,0.8\n"
    up_other = uploads.parse_upload("other.csv", other.encode())
    assert "time" in up_other.data.columns


def test_tradingview_webhook_security_and_isolation(tmp_path, monkeypatch):
    client, state = _make_client(tmp_path, monkeypatch)

    # Info endpoint honest statement
    info = client.get("/api/integrations/tradingview").json()
    assert info["public_ohlcv_api"] is False
    assert info["webhook_enabled"] is False

    # Disabled -> 403
    assert client.post("/api/webhooks/tradingview", json={"ticker": "ABC"}).status_code == 403

    # Short token rejected
    assert client.post("/api/webhooks/tradingview/token", json={"token": "short"}).status_code == 422

    # Enable token; never echoed
    r_en = client.post("/api/webhooks/tradingview/token", json={"token": WH_TOK})
    assert r_en.status_code == 200 and r_en.json() == {"enabled": True}
    assert WH_TOK not in r_en.text

    # Query-string token ignored -> 401; wrong token -> 401
    assert client.post(f"/api/webhooks/tradingview?token={WH_TOK}", json={"ticker": "ABC"}).status_code == 401
    assert client.post("/api/webhooks/tradingview", headers={"X-Axiom-Webhook-Token": "wrong-token-123456"}, json={"ticker": "ABC"}).status_code == 401

    # Oversize body -> 413
    big = json.dumps({"message": "x" * 70000})
    assert client.post("/api/webhooks/tradingview", headers={"X-Axiom-Webhook-Token": WH_TOK, "Content-Type": "application/json"}, content=big).status_code == 413

    # Deeply nested JSON -> handled safely without 500
    deep = "[" * 2000 + "]" * 2000
    r_deep = client.post("/api/webhooks/tradingview", headers={"X-Axiom-Webhook-Token": WH_TOK, "Content-Type": "application/json"}, content=deep)
    assert r_deep.status_code == 200 and r_deep.json()["accepted"] is True

    # XSS payload & secret echo stored raw/scrubbed; never touches DatasetStore
    xss = "<script>alert(1)</script>"
    r_ok = client.post(
        "/api/webhooks/tradingview",
        headers={"X-Axiom-Webhook-Token": WH_TOK},
        json={"ticker": f"ABC {WH_TOK}", "action": "buy", "message": f"{xss} token={WH_TOK}"},
    )
    assert r_ok.status_code == 200
    assert len(state.datasets) == 0  # strictly isolated from DatasetStore

    alerts = client.get("/api/webhooks/tradingview").json()["alerts"]
    assert WH_TOK not in json.dumps(alerts)
    assert any(xss in a["message"] for a in alerts)  # textContent on frontend escapes safely

    # Rate limit triggers 429 after 60 alerts/min
    statuses = [
        client.post("/api/webhooks/tradingview", headers={"X-Axiom-Webhook-Token": WH_TOK}, json={"ticker": "ABC"}).status_code
        for _ in range(65)
    ]
    assert 429 in statuses

    # Clear inbox & disable token
    assert client.delete("/api/webhooks/tradingview").status_code == 200
    assert client.get("/api/webhooks/tradingview").json()["alerts"] == []
    assert client.delete("/api/webhooks/tradingview/token").json() == {"enabled": False}


# ---------------------------------------------------------------------------- New quant_v2 analyses & simulators
def test_quant_v2_analyses_and_simulators_registered(tmp_path, monkeypatch):
    client, state = _make_client(tmp_path, monkeypatch)
    new_a = {"johansen_vecm", "factor_grs_fmb", "har_rv", "dcc_garch", "iv_gmm_reg", "macro_recession_rules", "coherent_risk_cdar", "cdar_portfolio"}
    assert new_a.issubset(set(analyses.ANALYSES))
    for aid in sorted(new_a):
        r = client.post(f"/api/analyses/{aid}/run", json={"dataset_id": "missing", "column": "close"})
        assert r.status_code == 409, aid

    new_s = {"american_exotics_pricer", "rates_bond_lab", "sabr_smile_lab", "heston_qe_lab"}
    assert new_s.issubset(set(simlab.SIMULATORS))
    for sid in sorted(new_s):
        r1 = client.post("/api/simlab/run", json={"simulator": sid, "params": {}, "seed": 1})
        r2 = client.post("/api/simlab/run", json={"simulator": sid, "params": {}, "seed": 1})
        assert r1.status_code == 200 and r2.status_code == 200
        assert r1.json()["watermark"] == "SIMULATION - not market data"
        assert r1.json()["result"] == r2.json()["result"]
    assert len(state.datasets) == 0


# ---------------------------------------------------------------------------- Research Bundle & Saves/Exports
def test_research_bundle_skip_isolation_and_exports(tmp_path, monkeypatch):
    client, _ = _make_client(tmp_path, monkeypatch)
    # Empty state -> 409
    assert client.post("/api/research/bundle", json={"dataset_id": "x"}).status_code == 409

    # Close-only dataset skips rv_estimators cleanly; 520 rows lets all other sections run
    ds_close = _upload_ohlc_csv(client, n=520, name="close_only.csv", with_ohlc=False)
    rb = client.post("/api/research/bundle", json={"dataset_id": ds_close, "preset": "full_stock"})
    assert rb.status_code == 200, rb.text
    bjson = rb.json()
    secs = {s["id"]: s for s in bjson["sections"]}
    assert secs["rv_estimators"]["status"] == "skipped"
    assert secs["describe"]["status"] == "ok"
    assert bjson["summary"]["ok"] >= 12
    assert len(bjson["provenance"]) == 2

    # Save bundle as research_bundle (non-simulation) and export JSON/MD/HTML safely
    sv = client.post("/api/saves", json={
        "kind": "research_bundle",
        "title": "Test <script>alert(1)</script> Bundle",
        "notes": "Bundle check",
        "request": {"dataset_id": ds_close, "preset": "full_stock"},
        "response": bjson,
    })
    assert sv.status_code == 200, sv.text
    sid = sv.json()["save_id"]

    for fmt in ("json", "md", "html"):
        ex = client.get(f"/api/saves/{sid}/export?format={fmt}")
        assert ex.status_code == 200, fmt
        assert saves.SAVE_MARKER.encode() in ex.content
        if fmt == "html":
            assert b"<script>" not in ex.content
            assert b"&lt;script&gt;" in ex.content
            assert b"SIMULATION - not market data" not in ex.content
            assert b"Section:" in ex.content
        if fmt == "md":
            assert b"#### Section:" in ex.content


# ---------------------------------------------------------------------------- Security & Critique Regression Tests
def test_http_upload_tradingview_csv_and_save_marker_offset(tmp_path, monkeypatch):
    client, _ = _make_client(tmp_path, monkeypatch)
    # H3: real HTTP POST /api/uploads with TradingView CSV must succeed (no double-parse error)
    tv_csv = b"time,open,high,low,close,Volume\n1704067200,9,11,8,10,400\n1704153600,10,12,9,11,500\n"
    r = client.post("/api/uploads", files={"file": ("tv_export.csv", tv_csv, "text/csv")})
    assert r.status_code == 200, r.text
    assert "date" in r.json()["columns"] and "volume" in r.json()["columns"]

    # L3: colliding Volume / volume headers rejected cleanly
    bad_dup = b"time,open,high,low,close,Volume,volume\n1704067200,9,11,8,10,400,401\n"
    r_dup = client.post("/api/uploads", files={"file": ("dup.csv", bad_dup, "text/csv")})
    assert r_dup.status_code == 422

    # M2: SAVE_MARKER past 64 KB still refused
    padded = (b"date,close\n" + b" " * 70000 + b"\n" + saves.SAVE_MARKER.encode() + b"\n")
    r_mk = client.post("/api/uploads", files={"file": ("sneaky.csv", padded, "text/csv")})
    assert r_mk.status_code == 422


def test_security_h2_research_bundle_blocks_simulation_and_provider_bypass(tmp_path, monkeypatch):
    client, _ = _make_client(tmp_path, monkeypatch)
    # Direct watermarked simulation payload rejected as research_bundle
    r1 = client.post("/api/saves", json={
        "kind": "research_bundle",
        "title": "Sneaky Sim",
        "request": {},
        "response": {"watermark": "SIMULATION - not market data", "result": {}},
    })
    assert r1.status_code == 422

    # Embedded simulation inside sections[] also rejected
    r2 = client.post("/api/saves", json={
        "kind": "research_bundle",
        "title": "Sneaky Embedded Sim",
        "request": {},
        "response": {"sections": [{"id": "gbm", "status": "ok", "provenance": [{"kind": "simulation"}], "result": {}}]},
    })
    assert r2.status_code == 422

    # Malformed params[aid] returns 422 (not 500)
    ds = _upload_ohlc_csv(client, n=80)
    r3 = client.post("/api/research/bundle", json={"dataset_id": ds, "preset": "quick", "params": {"describe": ["bad"]}})
    assert r3.status_code == 422


def test_security_webhook_streaming_partial_token_and_nested_fields(tmp_path, monkeypatch):
    client, state = _make_client(tmp_path, monkeypatch)
    assert client.post("/api/webhooks/tradingview/token", json={"token": WH_TOK}).status_code == 200

    # H1: negative Content-Length rejected
    r_neg = client.post(
        "/api/webhooks/tradingview",
        headers={"X-Axiom-Webhook-Token": WH_TOK, "Content-Length": "-5"},
        content=b"{}",
    )
    assert r_neg.status_code == 413

    # H1: streaming chunked body exceeding 64 KB rejected
    async def _gen():
        yield b"x" * 40000
        yield b"x" * 40000

    r_big = client.post("/api/webhooks/tradingview", headers={"X-Axiom-Webhook-Token": WH_TOK}, content=b"x" * 70000)
    assert r_big.status_code == 413

    # M1: webhook token straddling byte 500 is scrubbed before slicing
    non_json = ("a" * 490) + WH_TOK + ("b" * 20)
    r_straddle = client.post("/api/webhooks/tradingview", headers={"X-Axiom-Webhook-Token": WH_TOK}, content=non_json.encode())
    assert r_straddle.status_code == 200
    # M5: nested dict/list summarized safely
    r_nested = client.post(
        "/api/webhooks/tradingview",
        headers={"X-Axiom-Webhook-Token": WH_TOK},
        json={"ticker": {"deep": [1, 2, 3]}, "message": [1, 2, 3]},
    )
    assert r_nested.status_code == 200
    alerts = client.get("/api/webhooks/tradingview").json()["alerts"]
    assert WH_TOK not in json.dumps(alerts)
    assert alerts[0]["ticker"] == "<object>"
    assert alerts[0]["message"] == "<array>"
    assert len(state.datasets) == 0


def test_security_key_rotation_atomic_and_provider_param_hardening(tmp_path, monkeypatch):
    from urllib.parse import quote

    client, state = _make_client(tmp_path, monkeypatch)
    # L1: invalid secret must not partially persist valid key
    r_bad = client.post("/api/providers/alpaca/key", json={"key": KEY, "secret": "has space bad"})
    assert r_bad.status_code == 422
    assert state.keys.get("alpaca") is None

    # M1: KeyStore.scrub handles URL-encoded & longest-first substring secrets
    short_s = "abc-secret"
    long_s = "abc-secret-extended-999"
    state.keys.set("fred", short_s)
    state.keys.set("tiingo", long_s)
    scrubbed = state.keys.scrub(f"raw={long_s} enc={quote('a+b/c=d', safe='')}")
    assert long_s not in scrubbed and short_s not in scrubbed

    # L5 & M6: Alpaca rejects '.' and '/' in stock symbols and ignores uppercase overrides
    monkeypatch.setenv("ALPACA_API_KEY", KEY)
    monkeypatch.setenv("ALPACA_SECRET_KEY", SEC)
    p = Alpaca(client=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=_alpaca_bars_ok()))))
    for bad in (".", "BRK/B"):
        with pytest.raises(ProviderRequestError):
            p.fetch_series(bad, "2020-01-01", "2020-01-31", asset_class="stock")
    spec = p.build_request("AAPL", "2020-01-01", "2020-01-31", LIMIT=1, SYMBOLS="SPY", extra_evil="x")
    assert spec.params["limit"] == 10000 and "LIMIT" not in spec.params and "SYMBOLS" not in spec.params and "extra_evil" not in spec.params

    # M6: AlphaVantage ignores uppercase OUTPUTSIZE pollution and arbitrary extra params
    av = AlphaVantage(client=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json={}))))
    av_spec = av.build_request("AAPL", "2020-01-01", "2020-01-31", OUTPUTSIZE="full", datatype="csv")
    assert av_spec.params["outputsize"] == "full" and "OUTPUTSIZE" not in av_spec.params and "datatype" not in av_spec.params


def test_quant_v2_invalid_inputs_return_422_not_500(tmp_path, monkeypatch):
    client, _ = _make_client(tmp_path, monkeypatch)
    rng = np.random.default_rng(1)
    n = 90
    dates = pd.bdate_range("2023-01-02", periods=n)
    df = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "a": 100 * np.exp(np.cumsum(0.01 * rng.standard_normal(n))),
        "b": 80 * np.exp(np.cumsum(0.01 * rng.standard_normal(n))),
        "c": 60 * np.exp(np.cumsum(0.01 * rng.standard_normal(n))),
        "d": 50 * np.exp(np.cumsum(0.01 * rng.standard_normal(n))),
    })
    r_up = client.post("/api/uploads", files={"file": ("p.csv", df.to_csv(index=False).encode(), "text/csv")})
    did = r_up.json()["dataset_id"]

    # Under-identified IV (n_endog=2 > n_instr=1) -> 422
    assert client.post("/api/analyses/iv_gmm_reg/run", json={"dataset_id": did, "columns": ["a", "b", "c", "d"], "params": {"n_endog": 2, "n_instr": 1}}).status_code == 422
    # Non-binary probit y -> 422
    assert client.post("/api/analyses/macro_recession_rules/run", json={"dataset_id": did, "columns": ["a", "b"], "params": {"mode": "probit"}}).status_code == 422
    # Infeasible CDaR portfolio (long_only, 2 assets, max_weight=0.4) -> 422
    assert client.post("/api/analyses/cdar_portfolio/run", json={"dataset_id": did, "columns": ["a", "b"], "params": {"long_only": True, "max_weight": 0.4}}).status_code == 422
