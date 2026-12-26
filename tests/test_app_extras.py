"""Workstation extras: annotations, watchlists, resample (vs independent pandas), compare, bar replay + manual paper trading
(future bars hidden, next-bar fills), reports. All price paths are seeded TEST DATA generated inside this file, not app content."""

from __future__ import annotations

import json
import math
import os
import re

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from axiom.app import extras, replay
from axiom.app.server import create_app

SHA = "a" * 64


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("AXIOM_HOME", str(tmp_path / "axhome"))
    return tmp_path / "axhome"


@pytest.fixture
def client(home):
    return TestClient(create_app())


def ohlcv(n, seed=3, freq="B", start="2021-01-04", intraday=False):
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, n)))
    o = np.r_[c[0], c[:-1]] * (1 + rng.normal(0, 0.002, n))
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.003, n)))
    lo = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.003, n)))
    idx = pd.date_range(start, periods=n, freq=freq)
    v = rng.integers(1000, 9000, n).astype(float)
    return pd.DataFrame({"date": idx, "open": o, "high": h, "low": lo, "close": c, "volume": v})


def upload(client, df, name="t.csv"):
    r = client.post("/api/uploads", files={"file": (name, df.to_csv(index=False).encode(), "text/csv")})
    assert r.status_code == 200, r.text
    return r.json()["dataset_id"], r.json()["provenance"][0]


# ================================================================================================ annotations
def good_ann(**kw):
    return {"id": "a1", "type": "trend", "points": [{"t": "2021-01-04", "p": 100.5}, {"t": "2021-02-01", "p": 110}], **kw}


def test_annotations_roundtrip_atomic_and_private_files(client, home):
    assert client.get(f"/api/annotations/{SHA}").json() == {"sha256": SHA, "annotations": [], "updated_at": None}
    anns = [good_ann(), {"id": "n1", "type": "text", "points": [{"t": "2021-01-05", "p": 99}], "text": "note\nline <b>x</b>", "color": "c2"},
            {"id": "h1", "type": "hline", "points": [{"t": "2021-01-05", "p": 99}]}]
    r = client.put(f"/api/annotations/{SHA}", json={"annotations": anns})
    assert r.status_code == 200
    back = client.get(f"/api/annotations/{SHA}").json()
    assert [a["id"] for a in back["annotations"]] == ["a1", "n1", "h1"]
    assert back["annotations"][1]["text"] == "note line <b>x</b>"  # newline -> space; markup kept as literal text, never interpreted
    files = list((home / "annotations").iterdir())
    assert [f.name for f in files] == [f"{SHA}.json"]  # no temp files left behind
    if os.name == "posix":  # Windows has no mode bits: the user profile's permissions protect the file
        assert oct(files[0].stat().st_mode & 0o777) == "0o600"
    doc = json.loads(files[0].read_text())
    assert doc["format"] == "axiom-annotations/1" and doc["sha256"] == SHA
    assert client.delete(f"/api/annotations/{SHA}").json() == {"deleted": SHA, "existed": True}
    assert client.delete(f"/api/annotations/{SHA}").json()["existed"] is False
    assert client.get(f"/api/annotations/{SHA}").json()["annotations"] == []


@pytest.mark.parametrize("bad", ["A" * 64, "a" * 63, "a" * 65, "..", "../x", "a" * 64 + "/..", "zz" * 32])
def test_annotations_reject_bad_sha(client, bad):
    for m in ("get", "put", "delete"):
        r = getattr(client, m)(f"/api/annotations/{bad}", **({"json": {"annotations": []}} if m == "put" else {}))
        assert r.status_code in (404, 405, 422), (bad, m, r.status_code)
        assert r.status_code != 200


@pytest.mark.parametrize("mut", [
    {"id": "bad id!"}, {"id": ""}, {"id": "x" * 41}, {"type": "arrow"}, {"points": []}, {"points": [{"t": "2021-01-04", "p": 1}]},
    {"points": [{"t": "2021-01-04", "p": float("inf")}, {"t": "2021-01-04", "p": 1}]},
    {"points": [{"t": "<script>", "p": 1}, {"t": "2021-01-04", "p": 1}]}, {"points": [{"t": "2021-01-04", "p": "1"}, {"t": "x", "p": 1}]},
    {"points": [{"t": "2021-01-04", "p": 1, "extra": 1}, {"t": "2021-01-04", "p": 1}]}, {"color": "red"}, {"text": "not allowed here"},
    {"evil": 1}])
def test_annotations_validation(client, mut):
    body = {"annotations": [{**good_ann(), **mut}]}
    r = client.request("PUT", f"/api/annotations/{SHA}", content=json.dumps(body, allow_nan=True), headers={"content-type": "application/json"})
    assert r.status_code == 422 and r.json()["error"]["type"] == "InvalidInput", r.text


def test_annotations_limits_and_text(client):
    r = client.put(f"/api/annotations/{SHA}", json={"annotations": [{"id": "t", "type": "text", "points": [{"t": "1", "p": 1}], "text": "x" * 281}]})
    assert r.status_code == 422
    r = client.put(f"/api/annotations/{SHA}", json={"annotations": [{"id": "t", "type": "text", "points": [{"t": "1", "p": 1}], "text": "  "}]})
    assert r.status_code == 422
    r = client.put(f"/api/annotations/{SHA}", json={"annotations": [{"id": "t", "type": "text", "points": [{"t": "1", "p": 1}], "text": "a\x01b"}]})
    assert r.status_code == 422
    many = [{"id": f"i{k}", "type": "hline", "points": [{"t": "1", "p": 1}]} for k in range(501)]
    assert client.put(f"/api/annotations/{SHA}", json={"annotations": many}).status_code == 422
    dup = [good_ann(), good_ann()]
    assert client.put(f"/api/annotations/{SHA}", json={"annotations": dup}).status_code == 422
    assert client.put(f"/api/annotations/{SHA}", json={"annotations": [], "x": 1}).status_code == 422
    assert client.put(f"/api/annotations/{SHA}", json={"annotations": "no"}).status_code == 422
    # a failed PUT never clobbers what was stored
    client.put(f"/api/annotations/{SHA}", json={"annotations": [good_ann()]})
    client.put(f"/api/annotations/{SHA}", json={"annotations": [{**good_ann(), "type": "nope"}]})
    assert len(client.get(f"/api/annotations/{SHA}").json()["annotations"]) == 1


def test_annotations_size_limit(client, monkeypatch):
    monkeypatch.setattr(extras, "MAX_ANN_BYTES", 300)
    r = client.put(f"/api/annotations/{SHA}", json={"annotations": [good_ann(id=f"i{k}") for k in range(5)]})
    assert r.status_code == 422 and "limit" in r.json()["error"]["message"]


# ================================================================================================ watchlists
def test_watchlist_crud_and_no_market_data(client, home):
    r = client.post("/api/watchlists", json={"name": "Core", "items": [{"provider": "fred", "symbol": "DGS10", "asset_class": "macro"},
                                                                         {"provider": "tiingo", "symbol": "AAPL"}]})
    assert r.status_code == 200, r.text
    wid = r.json()["id"]
    assert wid.startswith("wl_")
    lst = client.get("/api/watchlists").json()["watchlists"]
    assert [w["name"] for w in lst] == ["Core"] and lst[0]["items"][1] == {"provider": "tiingo", "symbol": "AAPL", "asset_class": None}
    r = client.put(f"/api/watchlists/{wid}", json={"name": "Renamed", "items": [{"provider": "fred", "symbol": "GDP"}]})
    assert r.json()["name"] == "Renamed" and len(r.json()["items"]) == 1
    raw = (home / "watchlists" / f"{wid}.json").read_text()
    assert not re.search(r"\d+\.\d+|price|close", raw.replace("2026", "").replace("T", " ").split('"created_at"')[0])
    assert client.delete(f"/api/watchlists/{wid}").status_code == 200
    assert client.delete(f"/api/watchlists/{wid}").status_code == 404
    assert client.get("/api/watchlists").json()["watchlists"] == []


@pytest.mark.parametrize("item", [
    {"provider": "fred", "symbol": "X", "price": 12.5}, {"provider": "fred", "symbol": "X", "close": [1, 2]}, {"provider": "nope", "symbol": "X"},
    {"provider": "fred", "symbol": "<img>"}, {"provider": "fred", "symbol": ""}, {"provider": "fred", "symbol": "X", "asset_class": "bond"},
    {"provider": "fred", "symbol": "X" * 65}, {"symbol": "X"}])
def test_watchlist_rejects_data_and_garbage(client, item):
    r = client.post("/api/watchlists", json={"name": "L", "items": [item]})
    assert r.status_code == 422 and r.json()["error"]["type"] == "InvalidInput"


def test_watchlist_id_validation_and_limits(client):
    for bad in ("x", "wl_..%2F..%2Fetc", "wl_a.b"):
        assert client.put(f"/api/watchlists/{bad}", json={"name": "x"}).status_code in (404, 405, 422)
        assert client.delete(f"/api/watchlists/{bad}").status_code in (404, 405, 422)
    assert client.put("/api/watchlists/wl_missing", json={"name": "x"}).status_code == 404
    assert client.post("/api/watchlists", json={"name": "", "items": []}).status_code == 422
    assert client.post("/api/watchlists", json={"name": "n" * 61}).status_code == 422
    dup = {"provider": "fred", "symbol": "A"}
    assert client.post("/api/watchlists", json={"name": "d", "items": [dup, dup]}).status_code == 422
    assert client.post("/api/watchlists", json={"name": "x", "bars": 1}).status_code == 422


# ================================================================================================ resample vs independent pandas
AGG = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}


def pandas_ref(df, rule):
    """Independent reference: pandas resample (not the code path used by the app)."""
    kw = {"5m": dict(rule="5min"), "15m": dict(rule="15min"), "1h": dict(rule="1h"), "4h": dict(rule="4h"), "1d": dict(rule="1D"),
          "1w": dict(rule="W-MON", closed="left", label="left"), "1mo": dict(rule="MS")}[rule]
    out = df.set_index("date").resample(**kw).agg(AGG).dropna(how="all")
    return out


@pytest.mark.parametrize("src,rule,n", [("5min", "1h", 700), ("5min", "15m", 400), ("1h", "4h", 500), ("1h", "1d", 900), ("B", "1w", 400), ("B", "1mo", 700),
                                         ("D", "1w", 300)])
def test_resample_matches_independent_pandas_aggregation(client, src, rule, n):
    df = ohlcv(n, seed=5, freq=src, start="2021-01-04 00:00" if src != "B" and src != "D" else "2021-01-04")
    did, prov = upload(client, df)
    r = client.post("/api/resample", json={"dataset_id": did, "rule": rule})
    assert r.status_code == 200, r.text
    j = r.json()
    new = client.get(f"/api/datasets/{j['dataset_id']}?limit=100000").json()
    got = pd.DataFrame(new["series"]["columns"], index=pd.to_datetime(new["series"]["dates"], format="mixed"))
    ref = pandas_ref(df, rule)
    assert len(got) == len(ref) < n
    assert list(got.index) == list(ref.index)
    for c in AGG:
        np.testing.assert_allclose(got[c].to_numpy(float), ref[c].to_numpy(float), rtol=1e-12, err_msg=c)
    # provenance: parent id + hash + transformation; derived, never provider/upload
    p = j["provenance"][0]
    assert p["kind"] == "derived" and p["parent"]["dataset_id"] == did and p["parent"]["sha256"] == prov["sha256"]
    assert p["transformation"]["type"] == "resample" and p["transformation"]["rule"] == rule
    assert p["parent_provenance"]["kind"] == "upload" and len(p["sha256"]) == 64 and p["sha256"] != prov["sha256"]
    assert any("aggregation" in t for t in p["transformations"]) and "No finer bars" in p["note"]
    st = client.get("/api/state").json()["datasets"]
    assert {d["id"]: d["kind"] for d in st}[j["dataset_id"]] == "derived"


def test_resample_chain_5m_1h_1d_1w_matches_direct_pandas(client):
    df = ohlcv(5000, seed=9, freq="5min", start="2021-03-01 00:00")
    did, _ = upload(client, df)
    cur = did
    for rule in ("1h", "1d", "1w"):
        cur = client.post("/api/resample", json={"dataset_id": cur, "rule": rule}).json()["dataset_id"]
    final = client.get(f"/api/datasets/{cur}?limit=100000").json()["series"]
    got = pd.DataFrame(final["columns"], index=pd.to_datetime(final["dates"], format="mixed"))
    ref = pandas_ref(df, "1w")
    assert list(got.index) == list(ref.index)
    for c in AGG:
        np.testing.assert_allclose(got[c].to_numpy(float), ref[c].to_numpy(float), rtol=1e-12)


def test_resample_missing_values_stay_missing(client):
    df = ohlcv(120, seed=2, freq="1h", start="2021-01-04 00:00")
    df.loc[0:23, "volume"] = np.nan  # a whole day with no volume
    df.loc[30, "close"] = np.nan
    did, _ = upload(client, df)
    j = client.post("/api/resample", json={"dataset_id": did, "rule": "1d"}).json()
    s = client.get(f"/api/datasets/{j['dataset_id']}").json()["series"]
    assert s["columns"]["volume"][0] is None  # not 0: an all-missing bucket sums to missing
    ref = pandas_ref(df, "1d")
    np.testing.assert_allclose(np.array(s["columns"]["close"], float), ref["close"].to_numpy(float))
    assert not any(s["columns"]["close"][i] is None for i in range(len(s["dates"])))  # last valid close of the day is used, no fill across days


@pytest.mark.parametrize("src,rule", [("B", "1d"), ("B", "1h"), ("1h", "1h"), ("1h", "5m"), ("D", "1d"), ("W-FRI", "1w"), ("MS", "1mo")])
def test_resample_refuses_upsampling_and_same_size(client, src, rule):
    df = ohlcv(80, freq=src)
    did, _ = upload(client, df)
    n_before = len(client.get("/api/state").json()["datasets"])
    r = client.post("/api/resample", json={"dataset_id": did, "rule": rule})
    assert r.status_code == 422 and "upsample" in r.json()["error"]["message"]
    assert len(client.get("/api/state").json()["datasets"]) == n_before  # nothing was created


def test_resample_input_errors(client):
    did, _ = upload(client, ohlcv(50))
    assert client.post("/api/resample", json={"dataset_id": did, "rule": "7m"}).status_code == 422
    assert client.post("/api/resample", json={"dataset_id": did}).status_code == 422
    assert client.post("/api/resample", json={"dataset_id": "ds_nope", "rule": "1w"}).status_code == 404
    assert client.post("/api/resample", json={"dataset_id": did, "rule": "1w", "x": 1}).status_code == 422
    nodate = client.post("/api/uploads", files={"file": ("n.csv", b"a,b\n1,2\n3,4\n5,6\n", "text/csv")}).json()["dataset_id"]
    r = client.post("/api/resample", json={"dataset_id": nodate, "rule": "1w"})
    assert r.status_code == 422 and "date" in r.json()["error"]["message"]


def test_resample_single_value_column_keeps_last(client):
    d = pd.DataFrame({"date": pd.date_range("2021-01-04", periods=30, freq="B"), "px": np.arange(30.0) + 1})
    did, _ = upload(client, d)
    j = client.post("/api/resample", json={"dataset_id": did, "rule": "1w"}).json()
    s = client.get(f"/api/datasets/{j['dataset_id']}").json()["series"]
    ref = d.set_index("date")["px"].resample("W-MON", closed="left", label="left").last().dropna()
    np.testing.assert_allclose(s["columns"]["px"], ref.to_numpy())
    assert any("not OHLCV" in t for t in j["provenance"][0]["transformations"])


def test_derived_dataset_works_downstream_and_is_not_saved_as_data(client):
    did, _ = upload(client, ohlcv(300))
    j = client.post("/api/resample", json={"dataset_id": did, "rule": "1w"}).json()
    r = client.post("/api/indicators", json={"dataset_id": j["dataset_id"], "indicators": [{"name": "sma", "params": {"period": 5}}]})
    assert r.status_code == 200 and r.json()["provenance"][0]["kind"] == "derived"


# ================================================================================================ compare
def test_compare_percent_ratio_spread_against_numpy(client):
    a, b, c = ohlcv(300, seed=1), ohlcv(300, seed=2), ohlcv(300, seed=3)
    ids = [upload(client, d, f"d{k}.csv")[0] for k, d in enumerate((a, b, c))]
    r = client.post("/api/compare", json={"datasets": [{"dataset_id": i} for i in ids]})
    assert r.status_code == 200, r.text
    j = r.json()
    pct, ratio, spread = j["result"]["series"]
    cols = list(pct["columns"].values())
    for col, d in zip(cols, (a, b, c)):
        np.testing.assert_allclose(col, 100 * d["close"].to_numpy() / d["close"].iloc[0], rtol=1e-12)
    assert cols[0][0] == pytest.approx(100.0) and len(pct["dates"]) == 300
    rr = list(ratio["columns"].values())
    np.testing.assert_allclose(rr[0], a["close"].to_numpy() / b["close"].to_numpy(), rtol=1e-12)
    np.testing.assert_allclose(rr[1], a["close"].to_numpy() / c["close"].to_numpy(), rtol=1e-12)
    for k, other in enumerate((b, c)):
        slope, icpt = np.polyfit(other["close"].to_numpy(), a["close"].to_numpy(), 1)
        beta = list(j["beta"].values())[k]
        assert beta == pytest.approx(slope, rel=1e-9)
        np.testing.assert_allclose(list(spread["columns"].values())[k], a["close"].to_numpy() - slope * other["close"].to_numpy(), rtol=1e-9)
        row = j["result"]["tables"][0]["rows"][k]
        assert row[1] == pytest.approx(slope, rel=1e-9) and row[2] == pytest.approx(icpt, rel=1e-8)
        r2 = np.corrcoef(a["close"], other["close"])[0, 1] ** 2
        assert row[3] == pytest.approx(r2, rel=1e-8)
    assert j["provenance"][-1]["kind"] == "compare" and len(j["provenance"][-1]["dataset_sha256"]) == 3


def test_compare_aligns_on_exact_timestamps_and_validates(client):
    a = ohlcv(100, seed=1)
    b = ohlcv(100, seed=2, start="2021-02-01")
    ia, ib = upload(client, a, "a.csv")[0], upload(client, b, "b.csv")[0]
    j = client.post("/api/compare", json={"datasets": [{"dataset_id": ia}, {"dataset_id": ib}]}).json()
    common = a.merge(b, on="date")
    assert len(j["result"]["series"][0]["dates"]) == len(common)
    assert any("common timestamps" in t for t in j["result"]["text"])
    assert client.post("/api/compare", json={"datasets": [{"dataset_id": ia}]}).status_code == 422
    assert client.post("/api/compare", json={"datasets": [{"dataset_id": ia}] * 2}).status_code == 422
    assert client.post("/api/compare", json={"datasets": [{"dataset_id": ia}] * 6}).status_code == 422
    far = upload(client, ohlcv(20, start="2010-01-04"), "far.csv")[0]
    r = client.post("/api/compare", json={"datasets": [{"dataset_id": ia}, {"dataset_id": far}]})
    assert r.status_code == 422 and "common" in r.json()["error"]["message"]
    nodate = client.post("/api/uploads", files={"file": ("n.csv", b"close\n1\n2\n3\n4\n", "text/csv")}).json()["dataset_id"]
    assert client.post("/api/compare", json={"datasets": [{"dataset_id": ia}, {"dataset_id": nodate}]}).status_code == 422
    assert client.post("/api/compare", json={"datasets": [{"dataset_id": ia}, {"dataset_id": "ds_x"}]}).status_code == 404


# ================================================================================================ replay engine
def test_parse_orders_strict():
    assert replay.parse_orders("1:buy:10;3:sell:2.5;4:close") == [replay.Order(1, "buy", 10.0), replay.Order(3, "sell", 2.5), replay.Order(4, "close", None)]
    assert replay.format_orders(replay.parse_orders("1:buy:10;4:close")) == "1:buy:10.0;4:close"
    for bad in ("x", "1:buy", "1:close:3", "1:short:1", "-1:buy:1", "1:buy:0", "1:buy:nan", "1:buy:-3", "3:buy:1;2:buy:1", "1:buy:abc", "a:buy:1",
                "1:buy:1e99"):
        with pytest.raises(Exception, match="order|quantity|bar"):
            replay.parse_orders(bad)


def test_fills_only_at_next_bar_open_with_costs():
    o = np.array([10, 11, 12, 13, 14, 15.0])
    c = o + 0.5
    r = replay.play(o, c, replay.parse_orders("1:buy:10;3:close"), start=1, upto=5, initial_cash=1000, fee_bps=10, slippage_bps=5, allow_short=False)
    b, s = r["orders"]
    assert (b["fill_bar"], s["fill_bar"]) == (2, 4)
    assert b["fill_price"] == pytest.approx(12 * 1.0005) and s["fill_price"] == pytest.approx(14 * (1 - 0.0005))
    assert b["fee"] == pytest.approx(10 * 12 * 1.0005 * 0.001)
    cash = 1000 - 10 * 12 * 1.0005 * 1.001
    assert r["equity"][0] == 1000 and r["equity"][1] == pytest.approx(cash + 10 * c[2])
    assert r["equity"][-1] == pytest.approx(r["book"].cash)  # flat at the end
    # an order placed on the last bar has no next bar: it stays pending and nothing is filled
    r2 = replay.play(o, c, replay.parse_orders("5:buy:1"), start=1, upto=5, initial_cash=1000, fee_bps=0, slippage_bps=0, allow_short=False)
    assert r2["orders"][0]["status"] == "pending" and r2["book"].sh == 0


def test_rejections_are_recorded_not_resized():
    o = np.full(8, 10.0)
    r = replay.play(o, o, replay.parse_orders("1:buy:1000;2:sell:1;3:close"), start=1, upto=7, initial_cash=100, fee_bps=0, slippage_bps=0,
                    allow_short=False)
    assert [x["status"] for x in r["orders"]] == ["rejected"] * 3
    assert "insufficient cash" in r["orders"][0]["reason"] and "shorting is off" in r["orders"][1]["reason"] and "no open position" in r["orders"][2]["reason"]
    assert r["book"].sh == 0 and r["book"].cash == 100
    r = replay.play(o, o, replay.parse_orders("1:sell:5"), start=1, upto=7, initial_cash=100, fee_bps=0, slippage_bps=0, allow_short=True)
    assert r["orders"][0]["status"] == "filled" and r["book"].sh == -5


def test_engine_never_reads_bars_after_the_cursor():
    rng = np.random.default_rng(4)
    o = 100 + np.cumsum(rng.normal(0, 1, 80))
    c = o + rng.normal(0, 0.3, 80)
    orders = replay.parse_orders("10:buy:5;20:sell:2;30:close;31:buy:3;40:close")
    kw = dict(start=5, initial_cash=5000, fee_bps=3, slippage_bps=2, allow_short=False)
    base = replay.play(o, c, orders[:4], upto=35, **kw)
    for poison in (np.nan, 1e9, -1e9, 0.0):
        o2, c2 = o.copy(), c.copy()
        o2[36:] = poison
        c2[36:] = poison
        again = replay.play(o2, c2, orders[:4], upto=35, **kw)
        np.testing.assert_array_equal(base["equity"], again["equity"])
        assert base["orders"][:4] == again["orders"]
        assert again["book"].cash == base["book"].cash and again["book"].sh == base["book"].sh


# ================================================================================================ replay API: future bars are never sent
def start_replay(client, did, **kw):
    r = client.post("/api/replay/sessions", json={"dataset_id": did, "start": 20, "fee_bps": 2, "slippage_bps": 1, **kw})
    assert r.status_code == 200, r.text
    return r.json()


def floats_in(obj):
    out = []
    if isinstance(obj, dict):
        for v in obj.values():
            out += floats_in(v)
    elif isinstance(obj, list):
        for v in obj:
            out += floats_in(v)
    elif isinstance(obj, float):
        out.append(obj)
    return out


def test_replay_never_sends_future_bars_in_any_response(client):
    df = ohlcv(200, seed=8)
    did, _ = upload(client, df)
    s = start_replay(client, did)
    rid, cur = s["replay_id"], s["cursor"]
    assert cur == 20 and s["total_bars"] == 200
    texts = [json.dumps(s)]
    assert len(s["series"]["dates"]) == 21 and s["series"]["dates"][-1] == str(df["date"].iloc[20].date())
    assert s["series"]["columns"]["close"] == pytest.approx(df["close"].iloc[:21].tolist())

    def leaked(text, upto):
        """True if any value of a bar after ``upto`` appears verbatim in the response text."""
        for col in ("open", "high", "low", "close"):
            for v in df[col].iloc[upto + 1:]:
                if repr(float(v)) in text:
                    return True
        return any(str(d.date()) in text for d in df["date"].iloc[upto + 1:])

    assert not leaked(texts[0], 20)
    n_seen = 21
    for k in (1, 1, 5, 3):
        r = client.post(f"/api/replay/sessions/{rid}/step", json={"n": k})
        j = r.json()
        assert r.status_code == 200 and j["cursor"] == cur + k and j["new_from"] == cur + 1
        assert len(j["new_bars"]["dates"]) == k and j["new_bars"]["dates"][-1] == str(df["date"].iloc[cur + k].date())
        assert j["new_bars"]["columns"]["close"] == pytest.approx(df["close"].iloc[cur + 1: cur + k + 1].tolist())
        cur += k
        n_seen += k
        assert not leaked(r.text, cur), "a bar after the cursor was sent"
        assert "series" not in j
    g = client.get(f"/api/replay/sessions/{rid}").json()
    assert g["cursor"] == cur and not leaked(json.dumps(g), cur) and "series" not in g
    # the order list / state responses also contain no future bar
    o = client.post(f"/api/replay/sessions/{rid}/orders", json={"side": "buy", "qty": 3})
    assert o.status_code == 200 and not leaked(o.text, cur)
    # the cursor cannot be moved past the end and never goes back
    r = client.post(f"/api/replay/sessions/{rid}/step", json={"n": 500}).json()
    assert r["cursor"] == 199 and r["state"]["finished"] is True and len(r["new_bars"]["dates"]) == 199 - cur
    r = client.post(f"/api/replay/sessions/{rid}/step", json={"n": 1}).json()
    assert r["cursor"] == 199 and r["new_bars"]["dates"] == []
    assert client.post(f"/api/replay/sessions/{rid}/orders", json={"side": "buy", "qty": 1}).status_code == 422  # last bar: nothing to fill on


def test_replay_session_state_matches_independent_computation_and_fills_next_bar(client):
    df = ohlcv(120, seed=6)
    did, _ = upload(client, df)
    s = start_replay(client, did, start=10, initial_cash=5000.0, fee_bps=5, slippage_bps=3)
    rid = s["replay_id"]
    assert s["state"]["equity"] == 5000.0 and s["state"]["cash"] == 5000.0
    r = client.post(f"/api/replay/sessions/{rid}/orders", json={"side": "buy", "qty": 7}).json()
    assert r["state"]["orders"][0]["status"] == "pending" and r["state"]["shares"] == 0  # nothing happens on the same bar
    r = client.post(f"/api/replay/sessions/{rid}/step", json={"n": 1}).json()
    st = r["state"]
    o11 = float(df["open"].iloc[11])
    px = o11 * 1.0003
    assert st["orders"][0]["status"] == "filled" and st["orders"][0]["fill_bar"] == 11
    assert st["orders"][0]["fill_price"] == pytest.approx(px) and st["orders"][0]["fill_price"] != pytest.approx(float(df["close"].iloc[10]))
    assert st["shares"] == 7 and st["cash"] == pytest.approx(5000 - 7 * px * 1.0005)
    assert st["equity"] == pytest.approx(st["cash"] + 7 * float(df["close"].iloc[11]))
    client.post(f"/api/replay/sessions/{rid}/step", json={"n": 4})
    r = client.post(f"/api/replay/sessions/{rid}/orders", json={"side": "close"}).json()
    r = client.post(f"/api/replay/sessions/{rid}/step", json={"n": 1}).json()
    st = r["state"]
    assert st["shares"] == 0 and st["closed_trades"] == 1 and st["orders_string"] == "10:buy:7.0;15:close"
    px_out = float(df["open"].iloc[16]) * (1 - 0.0003)
    assert st["realized_pnl"] == pytest.approx(7 * (px_out - px) - 7 * px * 0.0005 - 7 * px_out * 0.0005)
    assert st["equity"] == pytest.approx(st["cash"]) and st["markers"][0]["side"] == "buy" and st["markers"][1]["side"] == "sell"
    # score the same orders through the simulator: identical equity and trades
    sc = client.post("/api/simlab/run", json={"simulator": "manual_replay", "dataset_id": did, "seed": 0, "params": {
        "orders": st["orders_string"], "start_bar": 10, "end_bar": st["cursor"], "initial_cash": 5000, "fee_bps": 5, "slippage_bps": 3}})
    assert sc.status_code == 200, sc.text
    res = sc.json()["result"]
    eq = res["series"][0]["columns"]["your session"]
    assert eq[-1] == pytest.approx(st["equity"]) and len(eq) == st["cursor"] - 10 + 1
    assert eq == pytest.approx([5000.0] + [v for v in st["equity_series"][1:]])


def test_replay_input_validation(client):
    df = ohlcv(60)
    did, _ = upload(client, df)
    post = lambda **kw: client.post("/api/replay/sessions", json={"dataset_id": did, **kw})  # noqa: E731
    assert post(start=0).status_code == 422 and post(start=59).status_code == 422 and post(start=True).status_code == 422
    assert post(fee_bps=-1).status_code == 422 and post(initial_cash=0).status_code == 422 and post(bogus=1).status_code == 422
    assert post(allow_short="yes").status_code == 422
    assert client.post("/api/replay/sessions", json={"dataset_id": "ds_nope"}).status_code == 404
    s = post(start=10).json()
    rid = s["replay_id"]
    for body in ({"side": "hold", "qty": 1}, {"side": "buy"}, {"side": "buy", "qty": 0}, {"side": "buy", "qty": "3"}, {"side": "buy", "qty": float(1e13)},
                 {"side": "close", "qty": 4}):
        assert client.post(f"/api/replay/sessions/{rid}/orders", json=body).status_code == 422, body
    assert client.post(f"/api/replay/sessions/{rid}/step", json={"n": 0}).status_code == 422
    assert client.post(f"/api/replay/sessions/{rid}/step", json={"n": 501}).status_code == 422
    assert client.post("/api/replay/sessions/rs_missing/step", json={"n": 1}).status_code == 422
    assert client.delete(f"/api/replay/sessions/{rid}").status_code == 200
    assert client.post(f"/api/replay/sessions/{rid}/step", json={"n": 1}).status_code == 422
    miss = ohlcv(60)
    miss.loc[40, "open"] = np.nan
    mid, _ = upload(client, miss, "m.csv")
    r = client.post("/api/replay/sessions", json={"dataset_id": mid})
    assert r.status_code == 422 and "missing" in r.json()["error"]["message"]


def test_replay_old_sessions_are_evicted(client, monkeypatch):
    monkeypatch.setattr(replay, "MAX_SESSIONS", 3)
    did, _ = upload(client, ohlcv(40))
    ids = [client.post("/api/replay/sessions", json={"dataset_id": did, "start": 5}).json()["replay_id"] for _ in range(5)]
    assert client.post(f"/api/replay/sessions/{ids[0]}/step", json={"n": 1}).status_code == 422
    assert client.post(f"/api/replay/sessions/{ids[-1]}/step", json={"n": 1}).status_code == 200


# ================================================================================================ the manual_replay simulator
def test_manual_replay_listed_and_needs_dataset(client):
    sims = {s["id"]: s for s in client.get("/api/simlab/simulators").json()}
    assert sims["manual_replay"]["needs_dataset"] is True
    assert {p["name"] for p in sims["manual_replay"]["params"]} >= {"orders", "start_bar", "end_bar", "fee_bps", "slippage_bps", "initial_cash"}
    r = client.post("/api/simlab/run", json={"simulator": "manual_replay", "params": {"orders": ""}})
    assert r.status_code == 409 and r.json()["error"]["type"] == "NoDataError"


def run_score(client, did, orders, **kw):
    params = {"orders": orders, "start_bar": 20, "end_bar": -1, "initial_cash": 10000, "fee_bps": 4, "slippage_bps": 2, **kw}
    return client.post("/api/simlab/run", json={"simulator": "manual_replay", "dataset_id": did, "seed": 0, "params": params})


def test_manual_replay_metrics_versus_independent_loop_and_buy_hold(client):
    df = ohlcv(150, seed=12)
    did, _ = upload(client, df)
    orders = "20:buy:30;50:sell:10;80:buy:5;100:close"
    r = run_score(client, did, orders)
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["watermark"] == "SIMULATION - not market data" and "no real orders" in j["banner"]
    assert j["result"]["watermark_secondary"] == "SIMULATED ON REAL DATA - no real orders"
    prov = j["provenance"]
    assert prov[0]["simulator"] == "manual_replay" and prov[0]["on_real_data"] == {"dataset_ids": [did]} and prov[1]["kind"] == "upload"
    # independent re-implementation: plain loop, no shared code
    o, c = df["open"].to_numpy(), df["close"].to_numpy()
    cash, sh, fee, slip = 10000.0, 0.0, 4e-4, 2e-4
    plan = {20: ("buy", 30), 50: ("sell", 10), 80: ("buy", 5), 100: ("close", None)}
    eq = [cash]
    for t in range(21, 150):
        if t - 1 in plan:
            side, q = plan[t - 1]
            q = sh if side == "close" else q
            if side == "buy":
                px = o[t] * (1 + slip)
                cash -= q * px * (1 + fee)
                sh += q
            else:
                px = o[t] * (1 - slip)
                cash += q * px * (1 - fee)
                sh -= q
        eq.append(cash + sh * c[t])
    s = j["result"]["series"][0]["columns"]
    np.testing.assert_allclose(s["your session"], eq, rtol=1e-10)
    # buy and hold: all cash at open[21]
    px = o[21] * (1 + slip)
    n_sh = 10000.0 / (px * (1 + fee))
    bh = [10000.0] + [10000.0 - n_sh * px * (1 + fee) + n_sh * c[t] for t in range(21, 150)]
    np.testing.assert_allclose(s["buy and hold"], bh, rtol=1e-10)
    metrics = {row[0]: row for row in j["result"]["tables"][0]["rows"]}
    assert metrics["final equity"][1] == pytest.approx(eq[-1]) and metrics["final equity"][2] == pytest.approx(bh[-1])
    assert metrics["total return"][1] == pytest.approx(eq[-1] / 10000 - 1)
    tnames = [t["title"] for t in j["result"]["tables"]]
    assert tnames == ["Metrics: session vs buy-and-hold", "Trades", "Order log"]
    log = j["result"]["tables"][2]["rows"]
    assert [row[4] for row in log] == ["filled"] * 4 and log[0][6] == pytest.approx(o[21] * (1 + slip))
    assert j["result"]["series"][2]["raw_data"] is True and j["result"]["markers"]
    assert any("no real orders" in t for t in j["result"]["text"])


def test_manual_replay_cannot_see_bars_after_end_bar(client):
    df = ohlcv(150, seed=14)
    did, _ = upload(client, df)
    base = run_score(client, did, "25:buy:10;60:close", end_bar=100).json()["result"]
    poisoned = df.copy()
    poisoned.loc[101:, ["open", "high", "low", "close"]] = 1e7
    pid, _ = upload(client, poisoned, "p.csv")
    again = run_score(client, pid, "25:buy:10;60:close", end_bar=100).json()["result"]
    assert base["series"][0]["columns"] == again["series"][0]["columns"]
    assert base["tables"][0]["rows"] == again["tables"][0]["rows"]
    assert base["series"][2]["dates"][-1] == str(df["date"].iloc[100].date())


@pytest.mark.parametrize("orders,kw,msg", [
    ("bad", {}, "order"), ("5:buy:1", {}, "before the start"), ("20:buy:1", {"end_bar": 20}, "start_bar"), ("120:buy:1", {"end_bar": 100}, "after the end"),
    ("20:buy:1", {"end_bar": 500}, "start_bar"), ("20:buy:1", {"start_bar": 0}, "start_bar")])
def test_manual_replay_validation(client, orders, kw, msg):
    did, _ = upload(client, ohlcv(150))
    r = run_score(client, did, orders, **kw)
    assert r.status_code == 422 and msg in r.json()["error"]["message"], r.text


def test_manual_replay_with_no_orders_equals_cash(client):
    did, _ = upload(client, ohlcv(80))
    r = run_score(client, did, "", start_bar=10, fee_bps=3, slippage_bps=1)
    assert r.status_code == 200
    eq = r.json()["result"]["series"][0]["columns"]["your session"]
    assert set(eq) == {10000.0}


def test_manual_replay_can_be_saved_and_is_never_a_dataset(client, home):
    did, _ = upload(client, ohlcv(120, seed=2))
    body = {"simulator": "manual_replay", "dataset_id": did, "seed": 0, "params": {"orders": "20:buy:5;60:close", "start_bar": 20}}
    j = client.post("/api/simlab/run", json=body).json()
    r = client.post("/api/saves", json={"kind": "strategy_test", "title": "my replay", "request": {**body, "annotations": [good_ann()]}, "response": j})
    assert r.status_code == 200, r.text
    sv = client.get(f"/api/saves/{r.json()['save_id']}").json()
    assert sv["watermark"] == "SIMULATION - not market data" and sv["watermark_secondary"] == "SIMULATED ON REAL DATA - no real orders"
    assert sv["request"]["annotations"][0]["id"] == "a1"  # drawings travel with the saved research
    assert "dates" not in json.dumps(sv["response"]["result"]["series"][2].get("columns", {}))  # raw price series stripped
    exp = client.get(f"/api/saves/{r.json()['save_id']}/export?format=html").text
    assert "SIMULATED ON REAL DATA - no real orders" in exp and "AXIOM by kivitas" in exp


# ================================================================================================ reports
def make_saves(client):
    did, _ = upload(client, ohlcv(200, seed=21), "rep.csv")
    ana = client.post("/api/analyses/describe/run", json={"dataset_id": did, "column": "close", "params": {}})
    if ana.status_code != 200:  # fall back to whichever analysis exists
        aid = client.get("/api/analyses").json()[0]["id"]
        ana = client.post(f"/api/analyses/{aid}/run", json={"dataset_id": did, "column": "close", "params": {}})
    assert ana.status_code == 200, ana.text
    s1 = client.post("/api/saves", json={"kind": "analysis", "title": "Describe <b>x</b>", "notes": "note <script>alert(1)</script>",
                                         "request": {"dataset_id": did, "column": "close"}, "response": ana.json()}).json()["save_id"]
    body = {"simulator": "strategy_tester", "dataset_id": did, "seed": 0, "params": {"rule": "sma_cross"}}
    sim = client.post("/api/simlab/run", json=body).json()
    s2 = client.post("/api/saves", json={"kind": "strategy_test", "title": "SMA test", "request": body, "response": sim}).json()["save_id"]
    rb = {"simulator": "manual_replay", "dataset_id": did, "seed": 0, "params": {"orders": "30:buy:4;80:close", "start_bar": 30}}
    s3 = client.post("/api/saves", json={"kind": "strategy_test", "title": "Replay", "request": rb,
                                         "response": client.post("/api/simlab/run", json=rb).json()}).json()["save_id"]
    return did, [s1, s2, s3]


def test_report_build_list_export_delete(client, home):
    did, ids = make_saves(client)
    r = client.post("/api/reports", json={"title": "Weekly <i>pack</i>", "notes": "n <b>", "save_ids": ids})
    assert r.status_code == 200, r.text
    rid = r.json()["report_id"]
    assert r.json()["sections"] == 3
    lst = client.get("/api/reports").json()
    assert lst[0]["report_id"] == rid and lst[0]["sections"] == 3 and lst[0]["contains_simulation"] is True
    full = client.get(f"/api/reports/{rid}").json()
    assert [s["save_id"] for s in full["sections"]] == ids and full["simulation_sections"] == [2, 3]
    html = client.get(f"/api/reports/{rid}/export?format=html")
    assert html.status_code == 200 and "attachment" in html.headers["content-disposition"] and "default-src 'none'" in html.headers["content-security-policy"]
    t = html.text
    assert t.count("<h1>AXIOM by kivitas</h1>") == 1
    assert "Table of contents" in t and all(f'href="#sec-{k}"' in t and f'id="sec-{k}"' in t for k in (1, 2, 3))
    assert "<script" not in t.replace("&lt;script", "") and "&lt;script&gt;alert(1)" in t and "<i>pack" not in t and "&lt;i&gt;pack" in t
    # every simulation section carries both watermarks at the top and bottom; the analysis section none
    secs = t.split('<section id="sec-')[1:]
    assert 'class="wm"' not in secs[0]
    for sec in secs[1:]:
        assert sec.count('class="wm"') == 2 and "SIMULATION - not market data" in sec and "SIMULATED ON REAL DATA - no real orders" in sec
        assert "<svg" in sec and "SIMULATION - not market data / SIMULATED ON REAL DATA" in sec  # watermark drawn inside the charts too
    assert t.count("<h1>") == 1 and "Provenance" in t and did in t and "table_sha256" in t
    md = client.get(f"/api/reports/{rid}/export?format=md").text
    assert md.startswith("# AXIOM by kivitas") and md.count("SIMULATION - not market data") >= 5 and "Table of contents" in md
    assert "[1. Describe" in md or "[Describe" in md
    js = client.get(f"/api/reports/{rid}/export?format=json").json()
    assert js["header"] == "AXIOM by kivitas" and js["marker"] == "axiom-save/1"
    assert client.get(f"/api/reports/{rid}/export?format=pdf").status_code == 422
    # no raw provider rows / series equal to dataset columns anywhere in the export
    df = ohlcv(200, seed=21)
    blob = json.dumps(js)
    assert repr(float(df["close"].iloc[100])) not in blob
    assert client.delete(f"/api/reports/{rid}").status_code == 200
    assert client.get(f"/api/reports/{rid}").status_code == 404 and client.get("/api/reports").json() == []
    assert client.delete(f"/api/reports/{rid}").status_code == 404


def test_report_is_not_loadable_as_a_dataset(client):
    _, ids = make_saves(client)
    rid = client.post("/api/reports", json={"title": "R", "save_ids": ids}).json()["report_id"]
    for fmt, name in (("md", "r.csv"), ("html", "r.csv"), ("json", "r.csv")):
        body = client.get(f"/api/reports/{rid}/export?format={fmt}").content
        r = client.post("/api/uploads", files={"file": (name, body, "text/csv")})
        assert r.status_code == 422, fmt


def test_report_validation_and_ids(client):
    _, ids = make_saves(client)
    for body in ({"title": "", "save_ids": ids}, {"title": "t", "save_ids": []}, {"title": "t", "save_ids": ids + ids}, {"title": "t"},
                 {"title": "t", "save_ids": ["../x"]}, {"title": "t", "save_ids": ids, "x": 1}, {"title": "t", "save_ids": [1]}):
        assert client.post("/api/reports", json=body).status_code in (422, 404), body
    assert client.post("/api/reports", json={"title": "t", "save_ids": ["sv_missing"]}).status_code == 404
    for bad in ("x", "rp_..%2F..%2Fx", "rp_a.b"):
        assert client.get(f"/api/reports/{bad}").status_code in (404, 405, 422)
        assert client.delete(f"/api/reports/{bad}").status_code in (404, 405, 422)
    assert client.get("/api/reports/rp_nope").status_code == 404
    assert not os.path.exists(os.environ["AXIOM_HOME"] + "/reports") or not list((__import__("pathlib").Path(os.environ["AXIOM_HOME"]) / "reports").iterdir())


def test_status_metadata_in_state(client):
    did, _ = upload(client, ohlcv(30))
    d = client.get("/api/state").json()["datasets"][0]
    assert d["first_bar"].startswith("2021-01-04") and d["last_bar"].startswith("2021-02-12")
    nd = client.post("/api/uploads", files={"file": ("n.csv", b"a\n1\n2\n3\n", "text/csv")}).json()["dataset_id"]
    d2 = [x for x in client.get("/api/state").json()["datasets"] if x["id"] == nd][0]
    assert d2["first_bar"] is None and d2["last_bar"] is None and not math.isnan(d2["rows"])
