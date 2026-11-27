"""HTTP contract tests for the AXIOM app server (docs/APP_API.md). Test inputs are synthesised here with a seeded RNG: they are
fixtures for the tests, not app content."""

from __future__ import annotations

import io
import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from axiom.app import analyses, simlab
from axiom.app.analyses import paper_trade
from axiom.app.server import create_app
from axiom.data.providers.base import httpx


def make_prices(n: int, k: int, seed: int) -> np.ndarray:
    r = np.random.default_rng(seed)
    f = r.standard_normal((n, 1)) * 0.01
    rets = 0.0003 + f + 0.008 * r.standard_normal((n, k))
    return 100 * np.exp(np.cumsum(rets, axis=0))


def make_csv(n: int = 700, k: int = 5, seed: int = 1, nan_at: int | None = 10) -> bytes:
    df = pd.DataFrame(make_prices(n, k, seed), columns=[f"A{i}" for i in range(k)])
    df.insert(0, "date", pd.bdate_range("2016-01-01", periods=n).strftime("%Y-%m-%d"))
    if nan_at is not None:
        df.loc[nan_at, "A0"] = np.nan
    return df.to_csv(index=False).encode()


def fred_factory(values: np.ndarray):
    from axiom.data.providers import PROVIDERS  # noqa: F401

    def handler(req):
        obs = [{"date": d, "value": ("." if i == 3 else f"{v:.6f}")}
               for i, (d, v) in enumerate(zip(pd.bdate_range("2018-01-01", periods=len(values)).strftime("%Y-%m-%d"), values))]
        return httpx.Response(200, json={"observations": obs})

    return lambda name, cls: cls(client=httpx.Client(transport=httpx.MockTransport(handler)))


@pytest.fixture()
def client():
    return TestClient(create_app())


@pytest.fixture()
def loaded(client):
    r = client.post("/api/uploads", files={"file": ("panel.csv", make_csv(), "text/csv")})
    assert r.status_code == 200, r.text
    return client, r.json()["dataset_id"]


COLS = [f"A{i}" for i in range(5)]


def test_health_and_empty_state(client):
    assert client.get("/api/health").json()["ok"] is True
    s = client.get("/api/state").json()
    assert s["datasets"] == [] and len(s["providers"]) >= 9
    assert all(set(p) >= {"name", "env_var", "key_present", "status"} for p in s["providers"])


def test_upload_and_dataset_view(loaded):
    c, did = loaded
    st = c.get("/api/state").json()["datasets"]
    assert [d["id"] for d in st] == [did] and st[0]["kind"] == "upload" and st[0]["rows"] == 700
    d = c.get(f"/api/datasets/{did}", params={"limit": 5, "offset": 8}).json()
    assert len(d["series"]["dates"]) == 5 and d["series"]["dates"][0] == "2016-01-13"
    assert d["series"]["columns"]["A0"][2] is None  # row 10 is missing and stays null (never filled)
    assert d["provenance"][0]["kind"] == "upload" and len(d["provenance"][0]["sha256"]) == 64
    assert c.delete(f"/api/datasets/{did}").status_code == 200
    r = c.get(f"/api/datasets/{did}")
    assert r.status_code == 404 and r.json()["error"]["type"] == "DatasetNotFound"


def test_upload_errors_are_typed(client):
    r = client.post("/api/uploads", files={"file": ("x.txt", b"a,b\n1,2\n", "text/plain")})
    assert r.status_code == 422 and r.json()["error"]["type"] == "UploadError"
    r = client.post("/api/uploads", files={"file": ("x.csv", b"a,a\n1,2\n", "text/csv")})
    assert r.status_code == 422 and "duplicate" in r.json()["error"]["message"]
    assert client.get("/api/state").json()["datasets"] == []


def test_provider_key_roundtrip_and_fetch(monkeypatch):
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    vals = 100 + np.cumsum(np.random.default_rng(3).standard_normal(120))
    c = TestClient(create_app(provider_factory=fred_factory(vals)))
    assert c.post("/api/providers/fred/key", json={"key": "abcdefgh12345678"}).json() == {"key_present": True}
    assert next(p for p in c.get("/api/state").json()["providers"] if p["name"] == "fred")["key_present"] is True
    r = c.post("/api/providers/fred/fetch", json={"symbol": "TEST", "start": "2018-01-01", "end": "2019-01-01"})
    assert r.status_code == 200, r.text
    j = r.json()
    assert len(j["preview_rows"]) == 20 and j["provenance"][0]["kind"] == "provider" and j["provenance"][0]["provider"] == "fred"
    assert len(j["provenance"][0]["sha256"]) == 64 and "abcdefgh" not in r.text
    series = c.get(f"/api/datasets/{j['dataset_id']}").json()["series"]
    assert series["columns"]["value"][3] is None and len(series["dates"]) == 120  # provider's missing marker stays null
    assert c.delete("/api/providers/fred/key").json()["key_present"] is False
    r = c.post("/api/providers/fred/fetch", json={"symbol": "TEST"})
    assert r.status_code == 401 and r.json()["error"]["type"] == "MissingApiKeyError"


def test_fetch_input_validation(client):
    assert client.post("/api/providers/nope/key", json={"key": "abcdefgh"}).status_code == 404
    assert client.post("/api/providers/fred/key", json={"key": "has space"}).status_code == 422
    assert client.post("/api/providers/fred/fetch", json={"symbol": ""}).status_code == 422
    r = client.post("/api/providers/fred/fetch", json={"symbol": "X", "params": {"api_key": "zzz"}})
    assert r.status_code == 422 and "zzz" not in r.text


def test_analyses_listing(client):
    lst = client.get("/api/analyses").json()
    ids = {a["id"] for a in lst}
    # the core nine plus whatever analysis packs (axiom/app/analyses_*.py) are installed; packs have their own tests
    assert {"describe", "volatility", "regimes", "var_es", "evt", "forecast", "portfolio", "rmt", "paper_backtest"} <= ids
    for a in lst:
        assert a["inputs"][0]["min_rows"] > 0 and a["inputs"][0]["kind"] in ("series", "panel")
        assert all({"name", "type", "default", "min", "max"} <= set(p) for p in a["params"])


RUNS = {
    "describe": dict(column="A0"),
    "volatility": dict(column="A0"),
    "regimes": dict(column="A0", params={"n_starts": 1}),
    "var_es": dict(column="A0", params={"window": 200}),
    "evt": dict(column="A0", params={"threshold_quantile": 0.9}),
    "forecast": dict(column="A0"),
    "portfolio": dict(columns=COLS),
    "rmt": dict(columns=COLS),
    "paper_backtest": dict(column="A0", params={"rule": "momentum"}),
}


@pytest.mark.parametrize("aid", sorted(RUNS))
def test_every_analysis_runs_with_provenance(loaded, aid):
    c, did = loaded
    r = c.post(f"/api/analyses/{aid}/run", json={"dataset_id": did, **RUNS[aid]})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["result"]["tables"] and "text" in j["result"]
    ds_prov = j["provenance"][0]
    assert ds_prov["kind"] == "upload" and ds_prov["dataset_id"] == did and len(ds_prov["sha256"]) == 64
    ap = j["provenance"][-1]
    assert ap["kind"] == "analysis" and ap["dataset_ids"] == [did] and ap["code_version"].startswith("axiom-")
    assert ap["dataset_sha256"] == [ds_prov["sha256"]] and ap["table_sha256"] == [ds_prov["table_sha256"]]
    def _no_const(c):
        raise AssertionError(f"non-JSON constant {c}")

    json.loads(r.text, parse_constant=_no_const)  # JSON-safe: missing is null, never NaN/Infinity


def test_analysis_is_reproducible(loaded):
    c, did = loaded
    body = {"dataset_id": did, **RUNS["regimes"]}
    a = c.post("/api/analyses/regimes/run", json=body).json()
    b = c.post("/api/analyses/regimes/run", json=body).json()
    assert a["result"] == b["result"]
    for x in (a, b):
        x["provenance"][-1].pop("computed_at")
    assert a["provenance"][1:] == b["provenance"][1:]


def test_describe_matches_numpy_and_reports_missing(loaded):
    c, did = loaded
    j = c.post("/api/analyses/describe/run", json={"dataset_id": did, "column": "A0"}).json()
    raw = pd.read_csv(io.BytesIO(make_csv()))["A0"].dropna().to_numpy()
    r = np.diff(np.log(raw))
    tab = dict(j["result"]["tables"][0]["rows"])
    assert tab["n"] == len(r) and tab["mean"] == pytest.approx(r.mean()) and tab["std"] == pytest.approx(r.std(ddof=1))
    assert j["result"]["missing"]["n_missing"] == 1
    assert any("1 of 700 observations are missing" in t for t in j["result"]["text"])


def test_rmt_known_answer(loaded):
    c, did = loaded
    j = c.post("/api/analyses/rmt/run", json={"dataset_id": did, "columns": COLS}).json()
    ev = j["result"]["series"][0]["columns"]["eigenvalue"]
    assert sum(ev) == pytest.approx(5.0)  # trace of a correlation matrix
    t = dict(j["result"]["tables"][0]["rows"])
    q = t["q = N/T"]
    assert t["MP upper edge"] == pytest.approx((1 + q**0.5) ** 2)
    assert ev[0] > t["MP upper edge"]  # the synthetic one-factor structure is visible


def test_portfolio_weights_and_oos_split(loaded):
    c, did = loaded
    j = c.post("/api/analyses/portfolio/run", json={"dataset_id": did, "columns": COLS}).json()
    rows = j["result"]["tables"][0]["rows"]
    for k in (1, 2, 3):
        assert sum(r[k] for r in rows) == pytest.approx(1.0, abs=1e-8) and all(r[k] >= -1e-12 for r in rows)
    assert all(abs(r[1] - 0.2) < 1e-12 for r in rows)
    split = dict(j["result"]["tables"][2]["rows"])
    assert split["train rows"] + split["test rows"] == 698  # 700 rows, one dropped for the NaN, minus one return
    assert len(j["result"]["series"][0]["dates"]) == split["test rows"]


def test_portfolio_from_two_datasets(client):
    ids = []
    for s in (1, 2, 3):
        p = make_prices(400, 1, s)[:, 0]
        df = pd.DataFrame({"date": pd.bdate_range("2017-01-02", periods=400).strftime("%Y-%m-%d"), "close": p})
        r = client.post("/api/uploads", files={"file": (f"s{s}.csv", df.to_csv(index=False).encode(), "text/csv")})
        ids.append(r.json()["dataset_id"])
    r = client.post("/api/analyses/portfolio/run", json={"series": [{"dataset_id": i, "column": "close"} for i in ids]})
    assert r.status_code == 200, r.text
    assert [p["dataset_id"] for p in r.json()["provenance"][:-1]] == ids


def test_forecast_reports_timesfm_honestly(loaded):
    c, did = loaded
    j = c.post("/api/analyses/forecast/run", json={"dataset_id": did, "column": "A0"}).json()
    un = {u["model"]: u["reason"] for u in j["result"]["unavailable"]}
    assert "timesfm" in un and un["timesfm"].startswith("unavailable:")  # licence not acknowledged: no silent run
    names = [s["title"] for s in j["result"]["series"]]
    assert not any("timesfm" in n for n in names) and any("naive" in n for n in names)


def test_validation_errors(loaded):
    c, did = loaded
    r = c.post("/api/analyses/describe/run", json={"dataset_id": did, "column": "A0", "params": {"bogus": 1}})
    assert r.status_code == 422 and r.json()["error"]["type"] == "InvalidInput"
    r = c.post("/api/analyses/var_es/run", json={"dataset_id": did, "column": "A0", "params": {"p": 0.9}})
    assert r.status_code == 422
    r = c.post("/api/analyses/describe/run", json={"dataset_id": did, "column": "nope"})
    assert r.status_code == 422 and "numeric columns" in r.json()["error"]["message"]
    r = c.post("/api/analyses/describe/run", json={"dataset_id": did})
    assert r.status_code == 422 and "choose a column" in r.json()["error"]["message"]
    r = c.post("/api/analyses/describe/run", json={"dataset_id": "ds_unknown", "column": "A0"})
    assert r.status_code == 404
    r = c.post("/api/analyses/portfolio/run", json={"dataset_id": did, "columns": ["A0"]})
    assert r.status_code == 422
    assert c.post("/api/analyses/nope/run", json={}).status_code == 404


def test_minimum_rows_enforced(client):
    df = pd.DataFrame({"date": pd.bdate_range("2020-01-01", periods=40).strftime("%Y-%m-%d"), "p": make_prices(40, 1, 5)[:, 0]})
    did = client.post("/api/uploads", files={"file": ("s.csv", df.to_csv(index=False).encode(), "text/csv")}).json()["dataset_id"]
    for aid in ("volatility", "regimes", "var_es", "evt"):
        r = client.post(f"/api/analyses/{aid}/run", json={"dataset_id": did, "column": "p"})
        assert r.status_code == 422 and r.json()["error"]["type"] == "InsufficientDataError", aid
        assert "required" in r.json()["error"]["message"]


def test_nonpositive_price_rejected(client):
    df = pd.DataFrame({"x": np.linspace(-1, 1, 100)})
    did = client.post("/api/uploads", files={"file": ("x.csv", df.to_csv(index=False).encode(), "text/csv")}).json()["dataset_id"]
    r = client.post("/api/analyses/describe/run", json={"dataset_id": did, "column": "x"})
    assert r.status_code == 422 and "strictly positive" in r.json()["error"]["message"]
    r = client.post("/api/analyses/describe/run", json={"dataset_id": did, "column": "x", "params": {"input_kind": "return"}})
    assert r.status_code == 200


# ---------------------------------------------------------------------------------------------- paper trading rules
def test_paper_trade_no_lookahead_and_costs():
    px = make_prices(500, 1, 9)[:, 0]
    full = paper_trade(px, "sma_cross", fast=10, slow=40, cost_bps=5, slippage_bps=2)
    pre = paper_trade(px[:300], "sma_cross", fast=10, slow=40, cost_bps=5, slippage_bps=2)
    assert np.allclose(full["net"][: len(pre["net"]) - 1], pre["net"][:-1])  # a prefix of the data gives the same past
    free = paper_trade(px, "sma_cross", fast=10, slow=40, cost_bps=0, slippage_bps=0)
    assert full["total_cost"] > 0 and full["net"].sum() < free["net"].sum()
    bh = paper_trade(px, "buy_hold", cost_bps=0)
    assert np.allclose(bh["net"], px[1:] / px[:-1] - 1)


# ---------------------------------------------------------------------------------------------- simulation lab
def test_simlab_listing_and_all_simulators_run(loaded):
    c, did = loaded
    sims = c.get("/api/simlab/simulators").json()
    assert {s["id"] for s in sims} >= {"gbm", "heston", "rough_bergomi", "ising", "hawkes", "almgren_chriss", "order_book",
                                       "kyle", "glosten_milgrom", "amplitude_estimation", "paper_trading"}
    for s in sims:
        body = {"simulator": s["id"], "params": {}, "seed": 2}
        if s["needs_dataset"]:
            body.update(dataset_id=did, column="A0")
        r = c.post("/api/simlab/run", json=body)
        assert r.status_code == 200, (s["id"], r.text)
        j = r.json()
        assert j["watermark"] == "SIMULATION - not market data" and j["banner"] and j["provenance"][0]["kind"] == "simulation"
        assert j["provenance"][0]["on_real_data"] == ({"dataset_ids": [did]} if s["needs_dataset"] else False)


def test_gbm_matches_closed_form(client):
    r = client.post("/api/simlab/run", json={"simulator": "gbm", "seed": 5, "params": {"n_paths": 4000, "n_steps": 50}}).json()
    t = dict(r["result"]["tables"][0]["rows"])
    se = t["standard error of simulated mean"]
    assert abs(t["simulated mean S_T"] - t["closed-form E[S_T] = S0 exp(mu T)"]) < 4 * se


def test_kyle_matches_closed_form(client):
    r = client.post("/api/simlab/run", json={"simulator": "kyle", "seed": 1, "params": {"n": 50000}}).json()
    row = {x[0]: x for x in r["result"]["tables"][0]["rows"]}["lambda (price impact)"]
    assert row[2] == pytest.approx(row[1], rel=0.03)


def test_simlab_is_deterministic_per_seed(client):
    body = {"simulator": "hawkes", "seed": 11, "params": {}}
    a, b = client.post("/api/simlab/run", json=body).json(), client.post("/api/simlab/run", json=body).json()
    assert a["result"] == b["result"]
    c2 = client.post("/api/simlab/run", json={**body, "seed": 12}).json()
    assert c2["result"] != a["result"]


def test_simlab_input_validation(client):
    assert client.post("/api/simlab/run", json={"simulator": "nope"}).status_code == 422
    assert client.post("/api/simlab/run", json={"simulator": "gbm", "params": {"n_paths": 10**9}}).status_code == 422
    assert client.post("/api/simlab/run", json={"simulator": "hawkes", "params": {"alpha": 2.0, "beta": 1.0}}).status_code == 422
    assert simlab.list_meta() and analyses.list_meta()
