"""Indicators validated against independent references: hand-computable cases, plain-Python loops written from the textbook
definitions (not sharing code with axiom.app.indicators) and pandas. Inputs are seeded TEST DATA, not app content."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from axiom.app import indicators as ind
from axiom.app.server import create_app

nan = float("nan")


def bars(n: int = 300, seed: int = 3):
    r = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(0.012 * r.standard_normal(n)))
    o = np.concatenate([[c[0]], c[:-1]]) * (1 + 0.002 * r.standard_normal(n))
    h = np.maximum(o, c) * (1 + 0.006 * r.random(n))
    l = np.minimum(o, c) * (1 - 0.006 * r.random(n))
    v = np.round(1000 + 500 * r.random(n))
    return o, h, l, c, v


def close_eq(a, b, tol=1e-10):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape
    assert np.array_equal(np.isnan(a), np.isnan(b)), "NaN pattern differs"
    m = ~np.isnan(a)
    assert np.allclose(a[m], b[m], rtol=tol, atol=tol)


# ----------------------------------------------------------------------------------------- reference implementations
def ref_sma(x, n):
    return [nan if i < n - 1 else sum(x[i - n + 1: i + 1]) / n for i in range(len(x))]


def ref_wma(x, n):
    out = []
    for i in range(len(x)):
        if i < n - 1:
            out.append(nan)
        else:
            out.append(sum((k + 1) * x[i - n + 1 + k] for k in range(n)) / (n * (n + 1) / 2))
    return out


def ref_ema(x, n):
    out, a = [nan] * len(x), 2 / (n + 1)
    out[n - 1] = sum(x[:n]) / n
    for i in range(n, len(x)):
        out[i] = a * x[i] + (1 - a) * out[i - 1]
    return out


def ref_rsi(c, n):
    out = [nan] * len(c)
    ch = [c[i] - c[i - 1] for i in range(1, len(c))]
    g = sum(max(x, 0) for x in ch[:n]) / n
    lo = sum(max(-x, 0) for x in ch[:n]) / n
    for i in range(n, len(c)):
        if i > n:
            g = (g * (n - 1) + max(ch[i - 1], 0)) / n
            lo = (lo * (n - 1) + max(-ch[i - 1], 0)) / n
        out[i] = 100.0 if lo == 0 and g > 0 else 50.0 if lo == 0 else 100 - 100 / (1 + g / lo)
    return out


def ref_atr(h, l, c, n):
    tr = [h[0] - l[0]] + [max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1])) for i in range(1, len(c))]
    out = [nan] * len(c)
    out[n - 1] = sum(tr[:n]) / n
    for i in range(n, len(c)):
        out[i] = (out[i - 1] * (n - 1) + tr[i]) / n
    return out


def ref_adx(h, l, c, n):
    """Wilder's original form: running *sums* S_t = S_{t-1} - S_{t-1}/n + x_t (different arithmetic from the code's means)."""
    m = len(c)
    pdm, mdm, tr = [], [], []
    for i in range(1, m):
        up, dn = h[i] - h[i - 1], l[i - 1] - l[i]
        pdm.append(up if (up > dn and up > 0) else 0.0)
        mdm.append(dn if (dn > up and dn > 0) else 0.0)
        tr.append(max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1])))
    sp, sm, st = sum(pdm[:n]), sum(mdm[:n]), sum(tr[:n])
    pdi, mdi, dx = [nan] * m, [nan] * m, []
    for j in range(n - 1, m - 1):
        if j > n - 1:
            sp, sm, st = sp - sp / n + pdm[j], sm - sm / n + mdm[j], st - st / n + tr[j]
        p, q = 100 * sp / st, 100 * sm / st
        pdi[j + 1], mdi[j + 1] = p, q
        dx.append(100 * abs(p - q) / (p + q) if p + q > 0 else 0.0)
    adx = [nan] * m
    a = sum(dx[:n]) / n
    adx[(n - 1) + n] = a  # dx[0] is price index n; the n-th dx is at price index 2n-1
    for k in range(n, len(dx)):
        a = (a * (n - 1) + dx[k]) / n
        adx[n + k] = a
    return pdi, mdi, adx


# ----------------------------------------------------------------------------------------- hand-verifiable cases
def test_sma_wma_hand():
    close_eq(ind.sma([1, 2, 3, 4, 5], 3), [nan, nan, 2, 3, 4])
    close_eq(ind.wma([1, 2, 3, 4], 3), [nan, nan, 14 / 6, 20 / 6])


def test_ema_hand_seed_is_sma():
    close_eq(ind.ema([1, 2, 3, 4, 5], 3), [nan, nan, 2, 3, 4])  # alpha=.5: .5*4+.5*2=3, .5*5+.5*3=4
    close_eq(ind.ema([2, 2, 2, 2], 2), [nan, 2, 2, 2])


def test_rsi_hand():
    out = ind.rsi([10, 11, 10, 12], 2)
    assert np.isnan(out[:2]).all() and out[2] == pytest.approx(50.0)
    assert out[3] == pytest.approx(100 - 100 / 6)  # avg gain (0.5*1+2)/2=1.25, avg loss (0.5*1+0)/2=.25, RS=5
    assert ind.rsi(np.arange(1.0, 20.0), 5)[5:].tolist() == [100.0] * 14  # no losses
    assert ind.rsi(np.arange(20.0, 1.0, -1.0), 5)[5:].tolist() == [0.0] * 14  # no gains


def test_atr_hand():
    h, l, c = [10, 12, 13], [8, 9, 11], [9, 11, 12]
    # TR = 2, max(3, 3, 0)=3, max(2, 2, 0)=2; ATR_1 = 2.5, ATR_2 = (2.5 + 2)/2
    close_eq(ind.atr(h, l, c, 2), [nan, 2.5, 2.25])


def test_obv_vwap_hand():
    close_eq(ind.obv([1, 2, 2, 1], [10, 20, 30, 40]), [0, 20, 20, -20])
    close_eq(ind.vwap([10, 20], [10, 20], [10, 20], [1, 3]), [10, 17.5])
    close_eq(ind.vwap([10, 20, 30], [10, 20, 30], [10, 20, 30], [1, 3, 1], groups=np.array([0, 0, 1])), [10, 17.5, 30])


def test_bollinger_donchian_stochastic_hand():
    up, mid, lo = ind.bollinger([1, 2, 3], 3, 2.0)
    s = math.sqrt(2 / 3)  # population std of (1,2,3)
    assert (mid[2], up[2], lo[2]) == pytest.approx((2.0, 2 + 2 * s, 2 - 2 * s)) and np.isnan(up[:2]).all()
    u, m, d = ind.donchian([1, 3, 2, 5], [0, 1, 1, 2], 2)
    close_eq(u, [nan, 3, 3, 5])
    close_eq(d, [nan, 0, 1, 1])
    close_eq(m, [nan, 1.5, 2, 3])
    k, dd = ind.stochastic([10, 12, 14], [8, 9, 10], [9, 12, 11], 3, 2)
    assert k[2] == pytest.approx(100 * (11 - 8) / (14 - 8)) and np.isnan(k[:2]).all() and np.isnan(dd).all()
    k2, _ = ind.stochastic([5, 5, 5], [5, 5, 5], [5, 5, 5], 2, 1)
    assert np.isnan(k2).all()  # flat range: undefined, never filled


def test_adx_pure_uptrend_hand():
    c = np.arange(10.0, 40.0)
    pdi, mdi, adx = ind.adx(c + 0.5, c - 0.5, c, 5)
    assert np.allclose(pdi[5:], 100 * 1 / 1.5) and np.allclose(mdi[5:], 0) and np.allclose(adx[9:], 100)  # TR=1.5, +DM=1
    assert np.isnan(adx[:9]).all() and np.isnan(pdi[:5]).all()


def test_rolling_vol_constant_growth_is_zero_and_scaling():
    c = 100 * 1.01 ** np.arange(30)
    v = ind.rolling_vol(c, 10, 252)
    assert np.isnan(v[:10]).all() and np.allclose(v[10:], 0, atol=1e-12)
    x = np.array([100, 101, 99, 102, 100, 103.0])
    lr = np.diff(np.log(x))
    assert ind.rolling_vol(x, 4, 252)[4] == pytest.approx(np.std(lr[:4], ddof=1) * math.sqrt(252))


# ----------------------------------------------------------------------------------------- independent reference loops
@pytest.mark.parametrize("n", [1, 2, 5, 20])
def test_window_indicators_match_reference_loops(n):
    _, _, _, c, _ = bars()
    close_eq(ind.sma(c, n), ref_sma(list(c), n))
    close_eq(ind.wma(c, n), ref_wma(list(c), n))


@pytest.mark.parametrize("n", [2, 5, 14, 26])
def test_recursive_indicators_match_reference_loops(n):
    o, h, l, c, v = bars()
    close_eq(ind.ema(c, n), ref_ema(list(c), n))
    close_eq(ind.rsi(c, n), ref_rsi(list(c), n))
    close_eq(ind.atr(h, l, c, n), ref_atr(list(h), list(l), list(c), n))
    for got, ref in zip(ind.adx(h, l, c, n), ref_adx(list(h), list(l), list(c), n)):
        close_eq(got, ref, 1e-9)


def test_macd_matches_reference():
    _, _, _, c, _ = bars()
    f, s = np.array(ref_ema(list(c), 12)), np.array(ref_ema(list(c), 26))
    line = f - s
    first = int(np.argmax(~np.isnan(line)))
    sig = np.full(len(c), nan)
    sig[first:] = ref_ema(list(line[first:]), 9)
    got = ind.macd(c, 12, 26, 9)
    close_eq(got[0], line)
    close_eq(got[1], sig)
    close_eq(got[2], line - sig)
    assert first == 25 and np.isnan(got[1][:33]).all() and not np.isnan(got[1][33])  # warm-up: 26 bars, then 9 more


# ----------------------------------------------------------------------------------------- pandas cross-checks
def test_against_pandas():
    o, h, l, c, v = bars(400, seed=9)
    sc, sh, sl = pd.Series(c), pd.Series(h), pd.Series(l)
    n = 14
    close_eq(ind.sma(c, 20), sc.rolling(20).mean())
    close_eq(ind.wma(c, 10), sc.rolling(10).apply(lambda w: np.dot(w, np.arange(1, 11)) / 55, raw=True))
    up, mid, lo = ind.bollinger(c, 20, 2.0)
    close_eq(up, sc.rolling(20).mean() + 2 * sc.rolling(20).std(ddof=0))
    close_eq(lo, sc.rolling(20).mean() - 2 * sc.rolling(20).std(ddof=0))
    du, dm, dl = ind.donchian(h, l, 20)
    close_eq(du, sh.rolling(20).max())
    close_eq(dl, sl.rolling(20).min())
    k, d = ind.stochastic(h, l, c, 14, 3)
    pk = 100 * (sc - sl.rolling(14).min()) / (sh.rolling(14).max() - sl.rolling(14).min())
    close_eq(k, pk)
    close_eq(d, pk.rolling(3).mean())
    close_eq(ind.rolling_vol(c, 20, 252), np.log(sc).diff().rolling(20).std(ddof=1) * math.sqrt(252))
    # EMA: pandas' recursion with the first valid value replaced by the SMA seed
    seed = sc.copy()
    seed.iloc[: n - 1] = np.nan
    seed.iloc[n - 1] = sc.iloc[:n].mean()
    close_eq(ind.ema(c, n), seed.ewm(alpha=2 / (n + 1), adjust=False).mean().where(np.arange(len(c)) >= n - 1))
    # Wilder RSI = pandas ewm(alpha=1/n, adjust=False) on gains/losses, seeded with the SMA of the first n changes
    d_ = sc.diff()
    g, ls = d_.clip(lower=0).copy(), (-d_).clip(lower=0).copy()
    for s_ in (g, ls):
        first = s_.iloc[1: n + 1].mean()
        s_.iloc[: n + 1] = np.nan
        s_.iloc[n] = first
    ag, al = g.ewm(alpha=1 / n, adjust=False).mean(), ls.ewm(alpha=1 / n, adjust=False).mean()
    pr = (100 - 100 / (1 + ag / al)).where(np.arange(len(c)) >= n)
    close_eq(ind.rsi(c, n), pr)
    # Wilder ATR the same way
    pc = sc.shift(1)
    tr = pd.concat([sh - sl, (sh - pc).abs(), (sl - pc).abs()], axis=1).max(axis=1)
    tr.iloc[0] = sh.iloc[0] - sl.iloc[0]
    t2 = tr.copy()
    t2.iloc[: n - 1] = np.nan
    t2.iloc[n - 1] = tr.iloc[:n].mean()
    close_eq(ind.atr(h, l, c, n), t2.ewm(alpha=1 / n, adjust=False).mean().where(np.arange(len(c)) >= n - 1))
    # OBV / VWAP
    close_eq(ind.obv(c, v), (np.sign(sc.diff().fillna(0)) * v).cumsum())
    tp = (sh + sl + sc) / 3
    close_eq(ind.vwap(h, l, c, v), (tp * v).cumsum() / pd.Series(v).cumsum())


# ----------------------------------------------------------------------------------------- warm-up and missing values
def test_warmup_lengths_are_nan_exactly():
    o, h, l, c, v = bars(120)
    nn = lambda a: int(np.isnan(a).sum())  # noqa: E731
    assert nn(ind.sma(c, 20)) == 19 and nn(ind.ema(c, 20)) == 19 and nn(ind.wma(c, 20)) == 19
    assert nn(ind.rsi(c, 14)) == 14 and nn(ind.atr(h, l, c, 14)) == 13 and nn(ind.rolling_vol(c, 20)) == 20
    assert nn(ind.adx(h, l, c, 14)[0]) == 14 and nn(ind.adx(h, l, c, 14)[2]) == 27
    assert nn(ind.macd(c)[0]) == 25 and nn(ind.macd(c)[1]) == 33
    assert np.isnan(ind.sma(c[:5], 20)).all() and np.isnan(ind.rsi(c[:10], 14)).all()  # too short: all NaN, no error


def test_missing_values_stay_missing():
    _, _, _, c, _ = bars(100)
    x = c.copy()
    x[50] = nan
    out = ind.sma(x, 5)
    assert np.isnan(out[50:55]).all() and not np.isnan(out[55]) and out[49] == pytest.approx(x[45:50].mean())
    e = ind.ema(x, 5)
    assert np.isnan(e[50]) and not np.isnan(e[51])
    close_eq(e[np.arange(100) != 50], ind.ema(np.delete(x, 50), 5))  # recursion skips the missing bar, nothing is filled
    assert np.isnan(ind.rsi(x, 5)[50])


# ----------------------------------------------------------------------------------------- endpoint
def ohlcv_csv(n=260, seed=5, with_volume=True, rename=None):
    o, h, l, c, v = bars(n, seed)
    df = pd.DataFrame({"date": pd.bdate_range("2020-01-01", periods=n).strftime("%Y-%m-%d"), "open": o, "high": h, "low": l,
                       "close": c})
    if with_volume:
        df["volume"] = v
    if rename:
        df = df.rename(columns=rename)
    return df, df.to_csv(index=False).encode()


@pytest.fixture()
def api():
    c = TestClient(create_app())
    df, raw = ohlcv_csv()
    did = c.post("/api/uploads", files={"file": ("bars.csv", raw, "text/csv")}).json()["dataset_id"]
    return c, did, df


def test_endpoint_computes_all_indicators_from_dataset(api):
    c, did, df = api
    names = sorted(ind.INDICATORS)
    r = c.post("/api/indicators", json={"dataset_id": did, "indicators": [{"name": n, "params": {}} for n in names]})
    assert r.status_code == 200, r.text
    j = r.json()
    assert len(j["series"]) >= len(names)
    panels = {s["title"].split("(")[0]: s["panel"] for s in j["series"]}
    assert panels["SMA"] == "price" and panels["RSI"] == "separate" and panels["Bollinger"] == "price"
    assert j["provenance"][0]["kind"] == "upload" and j["provenance"][-1]["kind"] == "indicators"
    sma = next(s for s in j["series"] if s["title"] == "SMA(20)")
    assert len(sma["x"]) == len(df) and sma["x"][0] == "2020-01-01"
    vals = np.array([nan if v is None else v for v in sma["columns"]["sma"]])
    close_eq(vals, df["close"].rolling(20).mean())
    assert sma["columns"]["sma"][:19] == [None] * 19  # warm-up is null, never a number
    r = c.post("/api/indicators", json={"dataset_id": did, "indicators": [{"name": "macd", "params": {"fast": 5, "slow": 10, "signal": 3}}]})
    assert set(r.json()["series"][0]["columns"]) == {"macd", "signal", "histogram"}


def test_endpoint_errors(api):
    c, did, _ = api
    assert c.post("/api/indicators", json={"dataset_id": did, "indicators": [{"name": "nope"}]}).status_code == 422
    assert c.post("/api/indicators", json={"dataset_id": did, "indicators": []}).status_code == 422
    assert c.post("/api/indicators", json={"dataset_id": did, "indicators": [{"name": "sma", "params": {"period": 0}}]}).status_code == 422
    assert c.post("/api/indicators", json={"dataset_id": did, "indicators": [{"name": "sma", "params": {"bogus": 1}}]}).status_code == 422
    assert c.post("/api/indicators", json={"dataset_id": "ds_zzz", "indicators": [{"name": "sma"}]}).status_code == 404
    assert c.post("/api/indicators", json={"dataset_id": did, "indicators": [{"name": "macd", "params": {"fast": 30, "slow": 10}}]}).status_code == 422
    c2 = TestClient(create_app())
    r = c2.post("/api/indicators", json={"dataset_id": "x", "indicators": [{"name": "sma"}]})
    assert r.status_code == 409 and r.json()["error"]["type"] == "NoDataError"


def test_vwap_needs_volume_and_atr_needs_highlow():
    c = TestClient(create_app())
    _, raw = ohlcv_csv(with_volume=False)
    did = c.post("/api/uploads", files={"file": ("nv.csv", raw, "text/csv")}).json()["dataset_id"]
    r = c.post("/api/indicators", json={"dataset_id": did, "indicators": [{"name": "vwap"}]})
    assert r.status_code == 422 and "volume" in r.json()["error"]["message"]
    assert c.post("/api/indicators", json={"dataset_id": did, "indicators": [{"name": "atr"}]}).status_code == 200
    one = pd.DataFrame({"date": pd.bdate_range("2020-01-01", periods=60).strftime("%Y-%m-%d"), "value": np.linspace(1, 2, 60)})
    d1 = c.post("/api/uploads", files={"file": ("v.csv", one.to_csv(index=False).encode(), "text/csv")}).json()["dataset_id"]
    assert c.post("/api/indicators", json={"dataset_id": d1, "indicators": [{"name": "sma", "params": {"period": 5}}]}).status_code == 200
    r = c.post("/api/indicators", json={"dataset_id": d1, "indicators": [{"name": "atr"}]})
    assert r.status_code == 422 and "high" in r.json()["error"]["message"]


# ----------------------------------------------------------------------------------------- multi-asset provider endpoints
KEYV = "indicator-test-key-0123456789"


def provider_client(handler, monkeypatch):
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    monkeypatch.delenv("TIINGO_API_KEY", raising=False)
    from axiom.data.providers.base import httpx

    c = TestClient(create_app(provider_factory=lambda n, cls: cls(client=httpx.Client(transport=httpx.MockTransport(handler)))))
    for p in ("fred", "tiingo", "nasdaqdata"):
        c.post(f"/api/providers/{p}/key", json={"key": KEYV})
    return c


def test_capabilities_endpoint_lists_every_provider(monkeypatch):
    c = provider_client(lambda r: None, monkeypatch)
    j = c.get("/api/providers/capabilities").json()["providers"]
    from axiom.data.providers import PROVIDERS

    assert set(j) == set(PROVIDERS)
    for v in j.values():
        assert set(v) == {"asset_classes", "intervals", "search", "verified"} and v["verified"] in ("docs", "unverified")
    assert j["fred"]["asset_classes"] == ["macro"] and j["nasdaqdata"]["search"] is False


def test_fetch_passes_asset_class_and_interval_and_unsupported_is_422(monkeypatch):
    from axiom.data.providers.base import httpx

    calls = []

    def handler(req):
        calls.append(req)
        obs = [{"date": "2020-01-0%d" % i, "value": str(i)} for i in range(1, 6)]
        return httpx.Response(200, json={"observations": obs})

    c = provider_client(handler, monkeypatch)
    r = c.post("/api/providers/fred/fetch", json={"symbol": "X", "asset_class": "macro", "interval": "1d"})
    assert r.status_code == 200, r.text
    pv = r.json()["provenance"][0]
    assert pv["params"]["asset_class"] == "macro" and pv["params"]["interval"] == "1d" and calls
    n = len(calls)
    for body in ({"symbol": "X", "asset_class": "stock"}, {"symbol": "X", "interval": "1h"}, {"symbol": "X", "asset_class": "bogus"}):
        r = c.post("/api/providers/fred/fetch", json=body)
        assert r.status_code == 422 and r.json()["error"]["type"] == "UnsupportedRequestError", body
    assert len(calls) == n  # refused before any request, nothing substituted
    assert len(c.get("/api/state").json()["datasets"]) == 1
    assert c.post("/api/providers/fred/fetch", json={"symbol": "X", "asset_class": "macro", "params": {"asset_class": "x"}}).status_code == 422
    assert c.post("/api/providers/fred/fetch", json={"symbol": "X", "interval": 5}).status_code == 422


def test_search_endpoint_returns_provider_reported_rows_only(monkeypatch):
    from axiom.data.providers.base import httpx

    seen = []

    def handler(req):
        seen.append(req)
        return httpx.Response(200, json=[{"ticker": "ZZZ", "name": "Zed Corp", "assetType": "Stock"},
                                         {"ticker": "YYY", "name": "Why Fund", "assetType": "ETF"}])

    c = provider_client(handler, monkeypatch)
    r = c.get("/api/providers/tiingo/search", params={"q": "z"})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["results"] == [{"symbol": "ZZZ", "name": "Zed Corp", "asset_class": "stock", "exchange": None, "currency": None},
                            {"symbol": "YYY", "name": "Why Fund", "asset_class": "etf", "exchange": None, "currency": None}]
    pv = j["provenance"][0]
    assert pv["kind"] == "provider" and pv["provider"] == "tiingo" and pv["sha256"] and pv["retrieved_at"] and "?" not in pv["endpoint"]
    assert KEYV not in r.text and len(seen) == 1
    r = c.get("/api/providers/tiingo/search", params={"q": "z", "asset_class": "etf"})
    assert [x["symbol"] for x in r.json()["results"]] == ["YYY"]
    assert c.get("/api/providers/tiingo/search", params={"q": "z", "asset_class": "crypto"}).status_code == 422
    assert c.get("/api/providers/tiingo/search", params={"q": " "}).status_code == 422
    assert c.get("/api/providers/tiingo/search").status_code == 422
    assert c.get("/api/providers/nope/search", params={"q": "z"}).status_code == 404
    r = c.get("/api/providers/nasdaqdata/search", params={"q": "z"})
    assert r.status_code == 422 and r.json()["error"]["type"] == "UnsupportedRequestError"
