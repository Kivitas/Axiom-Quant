"""Runtime enforcement of docs/APP_DATA_POLICY.md against the live app (no real provider endpoint is ever called).

Frames below are TEST INPUTS synthesised with a seeded RNG; they are not app content.
"""

from __future__ import annotations

import ast
import hashlib
import logging
import pathlib

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from axiom.app.analyses import ANALYSES
from axiom.app.server import create_app
from axiom.data.providers import PROVIDERS
from axiom.data.providers.base import httpx

ROOT = pathlib.Path(__file__).resolve().parents[1]
APP = ROOT / "axiom" / "app"
KEY = "runtime-policy-key-0123456789"


def csv_bytes(n: int = 400, seed: int = 4) -> bytes:
    r = np.random.default_rng(seed)
    p = 100 * np.exp(np.cumsum(0.01 * r.standard_normal(n)))
    df = pd.DataFrame({"date": pd.bdate_range("2019-01-01", periods=n).strftime("%Y-%m-%d"), "close": p})
    return df.to_csv(index=False).encode()


def keyed_app(handler):
    return create_app(provider_factory=lambda name, cls: cls(client=httpx.Client(transport=httpx.MockTransport(handler))))


# ------------------------------------------------------------------------------------------------ empty state
def test_empty_state_everywhere():
    c = TestClient(create_app())
    assert c.get("/api/state").json()["datasets"] == []
    for aid in ANALYSES:
        r = c.post(f"/api/analyses/{aid}/run", json={"dataset_id": "ds_x", "column": "close", "columns": ["a", "b"]})
        assert r.status_code == 409 and r.json()["error"]["type"] == "NoDataError", aid
        r = c.post(f"/api/analyses/{aid}/run", json={})
        assert r.status_code == 409, aid
    r = c.post("/api/simlab/run", json={"simulator": "paper_trading", "dataset_id": "ds_x"})
    assert r.status_code == 409 and r.json()["error"]["type"] == "NoDataError"
    assert c.get("/api/datasets/anything").status_code == 404


def test_api_serves_no_numeric_series_when_empty():
    c = TestClient(create_app())
    state = c.get("/api/state").json()
    assert state["datasets"] == []
    nums = [v for p in state["providers"] for v in p.values() if isinstance(v, (int, float)) and not isinstance(v, bool)]
    assert nums == []


# ------------------------------------------------------------------------------------------------ providers
@pytest.mark.parametrize("name", sorted(PROVIDERS))
def test_no_key_raises_typed_error_and_no_fallback(name, monkeypatch):
    monkeypatch.delenv(PROVIDERS[name].env_var, raising=False)
    calls = []
    c = TestClient(keyed_app(lambda req: calls.append(req) or httpx.Response(200, json={})))
    r = c.post(f"/api/providers/{name}/fetch", json={"symbol": "ABC"})
    assert r.status_code == 401 and r.json()["error"]["type"] == "MissingApiKeyError"
    assert PROVIDERS[name].env_var in r.json()["error"]["message"]
    assert not calls  # no request made, nothing substituted
    assert c.get("/api/state").json()["datasets"] == []


@pytest.mark.parametrize("status", [401, 403, 404, 500])
def test_provider_failure_is_shown_not_replaced(status, monkeypatch):
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    c = TestClient(keyed_app(lambda req: httpx.Response(status, text="denied")))
    c.post("/api/providers/fred/key", json={"key": KEY})
    r = c.post("/api/providers/fred/fetch", json={"symbol": "ABC"})
    err = r.json()["error"]
    assert r.status_code >= 400 and err["type"] == "ProviderRequestError" and str(status) in err["message"]
    assert c.get("/api/state").json()["datasets"] == []


def test_rate_limit_and_schema_errors_are_typed(monkeypatch):
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    c = TestClient(keyed_app(lambda req: httpx.Response(429, text="slow down")))
    c.post("/api/providers/fred/key", json={"key": KEY})
    r = c.post("/api/providers/fred/fetch", json={"symbol": "ABC"})
    assert r.status_code == 429 and r.json()["error"]["type"] == "ProviderRateLimitError"
    c2 = TestClient(keyed_app(lambda req: httpx.Response(200, json={"unexpected": 1})))
    c2.post("/api/providers/fred/key", json={"key": KEY})
    r = c2.post("/api/providers/fred/fetch", json={"symbol": "ABC"})
    assert r.status_code == 502 and r.json()["error"]["type"] == "ProviderSchemaError"


def test_key_never_in_any_response_or_log(monkeypatch, caplog):
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    caplog.set_level(logging.DEBUG)
    seen = []

    def handler(req):
        seen.append(req)
        return httpx.Response(401, text=f"bad key {KEY} for {req.url}")

    c = TestClient(keyed_app(handler), raise_server_exceptions=False)
    texts = [c.post("/api/providers/fred/key", json={"key": KEY}).text]
    texts.append(c.post("/api/providers/fred/fetch", json={"symbol": "ABC"}).text)
    texts.append(c.get("/api/state").text)
    texts.append(c.get("/api/health").text)
    texts.append(c.get("/api/analyses").text)
    # malformed key payloads must not be echoed in validation errors
    for bad in ({"key": KEY + " with space"}, {"key": [KEY]}, {"nokey": KEY}):
        r = c.post("/api/providers/fred/key", json=bad)
        assert r.status_code == 422
        texts.append(r.text)
    texts.append(c.post("/api/providers/fred/key", content=("{" + KEY).encode(), headers={"content-type": "application/json"}).text)
    texts.append(c.post("/api/providers/fred/fetch", json={"symbol": KEY * 4}).text)  # over-long symbol
    texts.append(c.delete("/api/providers/fred/key").text)
    assert seen, "the mocked provider was called with the key"
    for t in texts:
        assert KEY not in t
    assert KEY not in caplog.text
    assert KEY not in repr(c.app.state.axiom.keys)


def test_key_is_memory_only():
    app = create_app()
    TestClient(app).post("/api/providers/fred/key", json={"key": KEY})
    assert app.state.axiom.keys.get("fred") == KEY
    assert create_app().state.axiom.keys.get("fred") is None  # no cross-app / on-disk persistence
    assert not any(KEY in p.read_text(errors="ignore") for p in APP.rglob("*.py"))


# ------------------------------------------------------------------------------------------------ uploads -> analyses
def test_upload_provenance_reaches_analysis_provenance():
    raw = csv_bytes(600)
    c = TestClient(create_app())
    up = c.post("/api/uploads", files={"file": ("mydata.csv", raw, "text/csv")}).json()
    pv = up["provenance"][0]
    assert pv["sha256"] == hashlib.sha256(raw).hexdigest() and pv["filename"] == "mydata.csv" and pv["uploaded_at"]
    assert (pv["rows"], pv["cols"]) == (600, 2) and pv["transformations"]
    for aid, extra in (("describe", {}), ("paper_backtest", {}), ("evt", {"params": {"threshold_quantile": 0.9}})):
        j = c.post(f"/api/analyses/{aid}/run", json={"dataset_id": up["dataset_id"], "column": "close", **extra}).json()
        assert j["provenance"][0]["sha256"] == pv["sha256"] and j["provenance"][0]["filename"] == "mydata.csv"
        assert j["provenance"][-1]["dataset_sha256"] == [pv["sha256"]]
        assert j["provenance"][0]["transformations"] == pv["transformations"]


def test_provider_provenance_reaches_analysis(monkeypatch):
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    vals = 100 + np.cumsum(np.random.default_rng(8).standard_normal(200))
    dates = pd.bdate_range("2020-01-01", periods=200).strftime("%Y-%m-%d")
    body = {"observations": [{"date": d, "value": f"{v:.5f}"} for d, v in zip(dates, vals)]}
    c = TestClient(keyed_app(lambda req: httpx.Response(200, json=body)))
    c.post("/api/providers/fred/key", json={"key": KEY})
    f = c.post("/api/providers/fred/fetch", json={"symbol": "TESTSERIES"}).json()
    req = {"dataset_id": f["dataset_id"], "column": "value", "params": {"input_kind": "level"}}
    j = c.post("/api/analyses/describe/run", json=req).json()
    pv = j["provenance"][0]
    assert pv["kind"] == "provider" and pv["provider"] == "fred" and pv["sha256"] == f["provenance"][0]["sha256"]
    assert pv["retrieved_at"] and pv["params"]["series_id"] == "TESTSERIES" and "api_key" not in pv["params"]
    assert KEY not in str(j)


# ------------------------------------------------------------------------------------------------ simulation lab
def test_simulation_responses_are_watermarked_and_never_datasets():
    c = TestClient(create_app())
    sims = c.get("/api/simlab/simulators").json()
    pure = [s["id"] for s in sims if not s["needs_dataset"]]
    assert len(pure) >= 10
    for sid in pure:
        r = c.post("/api/simlab/run", json={"simulator": sid, "seed": 1, "params": {}})
        assert r.status_code == 200, (sid, r.text)
        j = r.json()
        assert j["watermark"] == "SIMULATION - not market data" and j["result"]["watermark"] == j["watermark"]
        assert "not real market data" in j["banner"]
        assert j["provenance"][0]["kind"] == "simulation" and j["provenance"][0]["on_real_data"] is False
        assert j["provenance"][0]["watermark"] == "SIMULATION - not market data"
        assert "dataset_id" not in j and "dataset_id" not in j["result"]
    assert c.get("/api/state").json()["datasets"] == []  # nothing a simulation produced is a dataset
    assert all(c.get(f"/api/datasets/{k}").status_code == 404 for k in ("gbm", "sim", "ds_0"))
    # a simulation cannot be fed back as data
    assert c.post("/api/analyses/describe/run", json={"dataset_id": "gbm", "column": "x"}).status_code == 409


def test_simulation_on_real_data_labels_and_provenance():
    c = TestClient(create_app())
    did = c.post("/api/uploads", files={"file": ("p.csv", csv_bytes(), "text/csv")}).json()["dataset_id"]
    body = {"simulator": "paper_trading", "dataset_id": did, "column": "close", "params": {"rule": "momentum"}}
    r = c.post("/api/simlab/run", json=body)
    j = r.json()
    assert r.status_code == 200 and j["banner"].startswith("simulated trading on real data - no real orders")
    assert j["watermark"] == "SIMULATION - not market data"
    assert j["result"]["watermark_secondary"] == "SIMULATED ON REAL DATA - no real orders"
    assert j["provenance"][0]["on_real_data"] == {"dataset_ids": [did]}
    assert j["provenance"][1]["kind"] == "upload" and j["provenance"][1]["dataset_id"] == did
    assert [d["id"] for d in c.get("/api/state").json()["datasets"]] == [did]  # still not stored as data
    # simulators that take only typed parameters refuse a dataset
    assert c.post("/api/simlab/run", json={"simulator": "heston", "dataset_id": did}).status_code == 422
    g = c.post("/api/simlab/run", json={"simulator": "gbm", "dataset_id": did, "column": "close"}).json()
    assert g["banner"].startswith("simulated trading on real data") and g["provenance"][0]["on_real_data"]["dataset_ids"] == [did]


# ------------------------------------------------------------------------------------------------ source scans
def _num(n):
    if isinstance(n, ast.UnaryOp):
        n = n.operand
    return isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool)


DATA_EXT = {".csv", ".tsv", ".parquet", ".xlsx", ".xls", ".json", ".feather", ".pkl", ".npy", ".npz", ".h5", ".db", ".sqlite",
            ".txt", ".dat"}


def test_app_package_has_no_literal_numeric_arrays_or_data_files():
    bad = []
    for p in APP.rglob("*"):
        if p.is_dir() or "__pycache__" in p.parts:
            continue
        rel = str(p.relative_to(ROOT))
        if p.suffix.lower() in DATA_EXT:
            bad.append(rel)
        if p.suffix == ".py":
            tree = ast.parse(p.read_text())
            # documentation strings are prose, not data consumed by code: exclude them from the numeric-string rule
            doc_ids = {id(b[0].value) for t in ast.walk(tree)
                       if isinstance(t, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                       and (b := t.body) and isinstance(b[0], ast.Expr) and isinstance(b[0].value, ast.Constant)}
            for n in ast.walk(tree):
                if isinstance(n, (ast.List, ast.Tuple, ast.Set)) and sum(_num(e) for e in n.elts) >= 4:
                    bad.append(f"{rel}:{n.lineno} numeric sequence")
                if isinstance(n, ast.Dict) and sum(_num(v) for v in n.values) >= 5:
                    bad.append(f"{rel}:{n.lineno} numeric dict")
                if isinstance(n, ast.Constant) and isinstance(n.value, str) and len(n.value) > 40 and id(n) not in doc_ids:
                    tokens = n.value.replace(",", " ").split()
                    if sum(t.replace(".", "", 1).lstrip("-").isdigit() for t in tokens) >= 8:
                        bad.append(f"{rel}:{n.lineno} numeric string")
    assert not bad, bad


def test_server_and_analysis_layers_generate_no_random_numbers():
    """Randomness belongs to the labelled simulators only; the server, state and analysis layers never invent numbers."""
    routes = [f"routes/{p.name}" for p in sorted((APP / "routes").glob("*.py"))]
    for name in ("server.py", "errors.py", "kernel.py", "state.py", "analyses.py", "uploads.py", "__main__.py", *routes):
        src = (APP / name).read_text()
        assert "default_rng" not in src and "np.random" not in src and "import random" not in src, name


def test_simlab_module_does_not_write_to_the_dataset_store():
    tree = ast.parse((APP / "simlab.py").read_text())
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)} | {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    assert not {"add_upload", "add_provider_result", "_add", "DatasetStore"} & names
