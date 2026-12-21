"""Multi-asset provider adapters (asset classes, intraday intervals, search). Tiny hand-written RESPONSE-SHAPE fixtures served by
httpx.MockTransport; the numbers are arbitrary and only exercise parsing. No network, no keys, no market content."""

from __future__ import annotations

import json
import logging
import re

import numpy as np
import pandas as pd
import pytest

from axiom.data.providers import (
    CAPABILITIES,
    PROVIDERS,
    MissingApiKeyError,
    ProviderError,
    ProviderRequestError,
    ProviderSchemaError,
    UnsupportedRequestError,
)  # fmt: skip
from axiom.data.providers.base import ASSET_CLASSES, INTERVALS, httpx, is_intraday

KEY = "multi-test-key-value"  # fake
T0 = pd.Timestamp("2020-01-02 14:30:00", tz="UTC")
T1 = pd.Timestamp("2020-01-02 14:35:00", tz="UTC")
INTRADAY_DATES = [T0.tz_localize(None), T1.tz_localize(None)]
DAILY_DATES = [pd.Timestamp("2020-01-01"), pd.Timestamp("2020-01-02")]

SYMBOL = {  # provider -> asset class -> a syntactically valid symbol in that provider's own notation
    "default": {"stock": "ABC", "etf": "ABC", "index": "ABC", "crypto": "ABC", "fx": "ABC", "commodity": "ABC"},
    "alphavantage": {"stock": "ABC", "etf": "ABC", "crypto": "ABC/USD", "fx": "ABC/USD", "commodity": "WTI"},
    "twelvedata": {"stock": "ABC", "etf": "ABC", "crypto": "ABC/USD", "fx": "ABC/USD", "commodity": "ABC/USD"},
    "polygon": {"stock": "ABC", "etf": "ABC", "index": "I:ABC", "crypto": "X:ABCUSD", "fx": "C:ABCUSD"},
    "nasdaqdata": {"macro": "DB/CODE"},
    "fred": {"macro": "ABC"},
}


def sym(name: str, ac: str) -> str:
    return SYMBOL.get(name, SYMBOL["default"]).get(ac, SYMBOL["default"].get(ac, "ABC"))


def _ep(ts: pd.Timestamp) -> int:
    return int(ts.timestamp())


def body(name: str, ac: str, iv: str):
    """A minimal valid response in the provider's documented/assumed shape for (asset class, interval)."""
    intra = is_intraday(iv)
    ohlc = {"open": 1, "high": 2, "low": 0, "close": 1}
    if name == "fred":
        return {"observations": [{"date": "2020-01-02", "value": "1"}, {"date": "2020-01-01", "value": "."}]}
    if name == "nasdaqdata":
        return {"dataset": {"column_names": ["Date", "Value"], "data": [["2020-01-02", 1], ["2020-01-01", None]]}}
    if name == "alphavantage":
        if ac == "commodity":
            return {"name": "x", "interval": "daily", "data": [{"date": "2020-01-02", "value": "1"}, {"date": "2020-01-01", "value": "."}]}
        stamps = ["2020-01-02 09:35:00", "2020-01-02 09:30:00"] if intra else ["2020-01-02", "2020-01-01"]
        if ac == "crypto":
            bar = {"1a. open": "1", "1b. open": "9", "2a. high": "2", "2b. high": "9", "3a. low": "0", "3b. low": "9",
                   "4a. close": "1", "4b. close": "9", "5. volume": "3", "6. market cap (USD)": "5"}  # fmt: skip
            tsname = "Time Series Crypto (5min)" if intra else "Time Series (Digital Currency Daily)"
            if intra:
                bar = {"1. open": "1", "2. high": "2", "3. low": "0", "4. close": "1", "5. volume": "3"}
        elif ac == "fx":
            bar = {"1. open": "1", "2. high": "2", "3. low": "0", "4. close": "1"}
            tsname = "Time Series FX (5min)" if intra else "Time Series FX (Daily)"
        else:
            bar = {"1. open": "1", "2. high": "2", "3. low": "0", "4. close": "1", "5. volume": "3"}
            tsname = "Time Series (5min)" if intra else {"1d": "Time Series (Daily)", "1w": "Weekly Time Series"}.get(iv, "Monthly Time Series")
        out = {tsname: {s: dict(bar) for s in stamps}}
        if intra:  # local exchange time is converted with the zone the provider states
            out["Meta Data"] = {"1. Information": "x", "6. Time Zone": "US/Eastern" if ac == "stock" else "UTC"}
            if ac != "stock":
                out[tsname] = {s.replace("09:3", "14:3"): v for s, v in out[tsname].items()}
        return out
    if name == "tiingo":
        if ac == "crypto":
            pd_ = [{"date": "2020-01-02T14:35:00+00:00", **ohlc, "volume": 3}, {"date": "2020-01-02T14:30:00+00:00", **ohlc, "volume": 3}]
            if not intra:
                pd_ = [{"date": "2020-01-02T00:00:00+00:00", **ohlc, "volume": 3}, {"date": "2020-01-01T00:00:00+00:00", **ohlc, "volume": 3}]
            return [{"ticker": "abcusd", "baseCurrency": "abc", "quoteCurrency": "usd", "priceData": pd_}]
        d0, d1 = ("2020-01-02T14:30:00.000Z", "2020-01-02T14:35:00.000Z") if intra else ("2020-01-01T00:00:00.000Z", "2020-01-02T00:00:00.000Z")
        extra = {} if ac == "fx" else {"volume": 3}
        if not intra and ac != "fx":
            extra["adjClose"] = 1
        return [{"date": d, **ohlc, **extra} for d in (d1, d0)]
    if name == "polygon":
        t = [_ep(T0) * 1000, _ep(T1) * 1000] if intra else [_ep(pd.Timestamp("2020-01-01", tz="UTC")) * 1000, _ep(pd.Timestamp("2020-01-02", tz="UTC")) * 1000]
        vol = {} if ac == "index" else {"v": 3}
        return {"status": "OK", "resultsCount": 2, "results": [{"t": x, "o": 1, "h": 2, "l": 0, "c": 1, **vol} for x in t]}
    if name == "twelvedata":
        d = ["2020-01-02 14:35:00", "2020-01-02 14:30:00"] if intra else ["2020-01-02", "2020-01-01"]
        vol = {} if ac in ("fx", "commodity") else {"volume": "3"}
        return {"meta": {"symbol": "ABC"}, "status": "ok",
                "values": [{"datetime": x, "open": "1", "high": "2", "low": "0", "close": "1", **vol} for x in d]}  # fmt: skip
    if name == "finnhub":
        t = [_ep(T0), _ep(T1)] if intra else [_ep(pd.Timestamp("2020-01-01", tz="UTC")), _ep(pd.Timestamp("2020-01-02", tz="UTC"))]
        return {"s": "ok", "t": t, "o": [1, 1], "h": [2, 2], "l": [0, 0], "c": [1, 1], "v": [3, 3]}
    if name == "eodhd":
        if intra:
            return [{"timestamp": _ep(t), "gmtoffset": 0, "datetime": str(t), **ohlc, "volume": 3} for t in (T1, T0)]
        extra = {"adjusted_close": 1, "volume": 3}
        return [{"date": d, **ohlc, **extra} for d in ("2020-01-02", "2020-01-01")]
    if name == "fmp":
        return [{"date": d, **ohlc, "volume": 3} for d in ("2020-01-02", "2020-01-01")]
    if name == "alpaca":
        stamps = ["2020-01-02T14:35:00Z", "2020-01-02T14:30:00Z"] if intra else ["2020-01-02T00:00:00Z", "2020-01-01T00:00:00Z"]
        bars = [{"t": s, "o": 1, "h": 2, "l": 0, "c": 1, "v": 3} for s in stamps]
        if ac == "crypto":
            return {"bars": {"ABC": bars}}
        return {"symbol": "ABC", "bars": bars}
    raise AssertionError(name)


def make(name, handler, monkeypatch, key=KEY):
    cls = PROVIDERS[name]
    if key is None:
        monkeypatch.delenv(cls.env_var, raising=False)
        if cls.env_var_secondary:
            monkeypatch.delenv(cls.env_var_secondary, raising=False)
    else:
        monkeypatch.setenv(cls.env_var, key)
        if cls.env_var_secondary:
            monkeypatch.setenv(cls.env_var_secondary, f"{key}-sec")
    return cls(client=httpx.Client(transport=httpx.MockTransport(handler)))


def serving(payload, seen=None):
    def h(req):
        if seen is not None:
            seen.append(req)
        return httpx.Response(200, content=json.dumps(payload).encode())

    return h


HEADER_KEYED = {"tiingo", "polygon", "twelvedata", "finnhub", "alpaca"}  # the key travels in a header, never in the URL
COMBOS = [(n, ac, iv) for n, c in sorted(PROVIDERS.items()) for ac, ivs in c.SUPPORT.items() for iv in ivs]
REFUSED = [
    (n, ac, iv)
    for n, c in sorted(PROVIDERS.items())
    for ac in ASSET_CLASSES
    for iv in INTERVALS
    if iv not in c.SUPPORT.get(ac, [])
]


# --- capabilities --------------------------------------------------------------------------------------------------------
def test_capabilities_map_shape_and_consistency():
    assert set(CAPABILITIES) == set(PROVIDERS)
    for name, cap in CAPABILITIES.items():
        cls = PROVIDERS[name]
        assert set(cap) == {"asset_classes", "intervals", "search", "verified"}
        assert cap["verified"] in ("docs", "unverified") and isinstance(cap["search"], bool)
        assert cap["asset_classes"] == [c for c in ASSET_CLASSES if c in cls.SUPPORT]
        assert set(cap["intervals"]) == {i for v in cls.SUPPORT.values() for i in v} and cap["asset_classes"]
        assert set(cap["asset_classes"]) <= set(ASSET_CLASSES) and set(cap["intervals"]) <= set(INTERVALS)
        assert cls.CAPABILITIES is cap


def test_every_provider_has_a_docs_note_naming_what_is_unconfirmed():
    for name, cls in PROVIDERS.items():
        mod = __import__(cls.__module__, fromlist=["x"])
        assert "UNVERIFIED" in (mod.__doc__ or "") or "UNCONFIRMED" in (mod.__doc__ or ""), name
        if cls.CAPABILITIES["verified"] == "unverified":
            assert "UNVERIFIED" in mod.__doc__, name


# --- every supported combination parses to the common schema ----------------------------------------------------------------
@pytest.mark.parametrize(("name", "ac", "iv"), COMBOS)
def test_supported_combination_parses(name, ac, iv, monkeypatch):
    seen = []
    p = make(name, serving(body(name, ac, iv), seen), monkeypatch)
    res = p.fetch_series(sym(name, ac), "2020-01-01", "2020-01-31", asset_class=ac, interval=iv)
    df = res.data
    want = INTRADAY_DATES if is_intraday(iv) else DAILY_DATES
    assert list(df["date"]) == want and df["date"].dt.tz is None
    if ac in ("macro",) or (name == "alphavantage" and ac == "commodity"):
        assert "value" in df.columns
    else:
        assert {"open", "high", "low", "close", "volume"} <= set(df.columns)
        assert df[["open", "high", "low", "close"]].notna().all().all()
        if (ac == "fx" and name in ("alphavantage", "twelvedata", "tiingo")) or (name, ac) == ("polygon", "index"):
            assert df["volume"].isna().all()  # reported as missing, never filled
    pv = res.provenance
    assert pv.provider == name and pv.rows == 2 and len(pv.response_sha256) == 64
    assert pv.params["asset_class"] == ac and pv.params["interval"] == iv
    assert len(seen) == 1 and "?" not in pv.endpoint and KEY not in repr(pv) and KEY not in json.dumps(pv.params)
    if name in HEADER_KEYED:
        assert KEY not in str(seen[0].url)


def test_default_asset_class_is_stock_or_macro(monkeypatch):
    for name, cls in PROVIDERS.items():
        ac = "stock" if "stock" in cls.SUPPORT else "macro"
        p = make(name, serving(body(name, ac, "1d")), monkeypatch)
        assert p.fetch_series(sym(name, ac), "2020-01-01", "2020-01-31").provenance.params["asset_class"] == ac


# --- unsupported combinations: typed refusal, no request, no key needed, no substitute ----------------------------------------
@pytest.mark.parametrize(("name", "ac", "iv"), REFUSED)
def test_unsupported_combination_raises_without_request(name, ac, iv, monkeypatch):
    seen = []
    p = make(name, serving({}, seen), monkeypatch, key=None)  # no key: the refusal comes first and needs no key
    with pytest.raises(UnsupportedRequestError) as ei:
        p.fetch_series("ABC", "2020-01-01", "2020-01-31", asset_class=ac, interval=iv)
    assert not seen and name in str(ei.value) and "no substitute" in str(ei.value)
    assert isinstance(ei.value, ProviderError)


@pytest.mark.parametrize("name", sorted(PROVIDERS))
def test_unknown_class_or_interval_is_unsupported(name, monkeypatch):
    p = make(name, serving({}), monkeypatch)
    for kw in ({"asset_class": "bond"}, {"interval": "3m"}, {"asset_class": "stock", "interval": "weekly"}):
        with pytest.raises(UnsupportedRequestError):
            p.fetch_series("ABC", "2020-01-01", "2020-01-31", **kw)


def test_specific_refusals(monkeypatch):
    av = make("alphavantage", serving({}), monkeypatch)
    with pytest.raises(UnsupportedRequestError):  # commodity name outside the documented functions
        av.fetch_series("NOTACOMMODITY", "2020-01-01", "2020-01-31", asset_class="commodity")
    with pytest.raises(UnsupportedRequestError):  # COPPER is monthly/quarterly/annual only
        av.fetch_series("COPPER", "2020-01-01", "2020-01-31", asset_class="commodity", interval="1d")
    fmp = make("fmp", serving({}), monkeypatch)
    with pytest.raises(UnsupportedRequestError):
        fmp.fetch_series("ABC", "2020-01-01", "2020-01-31", interval="5m")
    ed = make("eodhd", serving({}), monkeypatch)
    with pytest.raises(UnsupportedRequestError):  # EODHD serves 1m/5m/1h only
        ed.fetch_series("ABC.US", "2020-01-01", "2020-01-31", interval="15m")
    with pytest.raises(UnsupportedRequestError):  # EODHD index intraday is not documented
        ed.fetch_series("GSPC.INDX", "2020-01-01", "2020-01-31", asset_class="index", interval="5m")


# --- intervals map to the provider's own parameter spelling --------------------------------------------------------------------
def _query(req):
    return dict(req.url.params)


def _fetch_seen(name, ac, iv, monkeypatch):
    seen = []
    p = make(name, serving(body(name, ac, iv), seen), monkeypatch)
    p.fetch_series(sym(name, ac), "2020-01-01", "2020-01-31", asset_class=ac, interval=iv)
    return seen[0]


@pytest.mark.parametrize(
    ("iv", "token"), [("1m", "1min"), ("5m", "5min"), ("15m", "15min"), ("30m", "30min"), ("1h", "60min")]
)
def test_alphavantage_intraday_interval_and_functions(iv, token, monkeypatch):
    for ac, fn in (("stock", "TIME_SERIES_INTRADAY"), ("fx", "FX_INTRADAY"), ("crypto", "CRYPTO_INTRADAY")):
        q = _query(_fetch_seen("alphavantage", ac, iv, monkeypatch))
        assert q["function"] == fn and q["interval"] == token and q["apikey"] == KEY


def test_alphavantage_functions_and_symbol_split(monkeypatch):
    want = {
        ("stock", "1d"): "TIME_SERIES_DAILY", ("etf", "1w"): "TIME_SERIES_WEEKLY", ("stock", "1mo"): "TIME_SERIES_MONTHLY",
        ("fx", "1d"): "FX_DAILY", ("fx", "1w"): "FX_WEEKLY", ("fx", "1mo"): "FX_MONTHLY",
        ("crypto", "1d"): "DIGITAL_CURRENCY_DAILY", ("crypto", "1w"): "DIGITAL_CURRENCY_WEEKLY",
        ("crypto", "1mo"): "DIGITAL_CURRENCY_MONTHLY", ("commodity", "1d"): "WTI",
    }  # fmt: skip
    for (ac, iv), fn in want.items():
        q = _query(_fetch_seen("alphavantage", ac, iv, monkeypatch))
        assert q["function"] == fn
        if ac == "fx":
            assert (q["from_symbol"], q["to_symbol"]) == ("ABC", "USD")
        if ac == "crypto":
            assert (q["symbol"], q["market"]) == ("ABC", "USD")
    assert _query(_fetch_seen("alphavantage", "commodity", "1w", monkeypatch))["interval"] == "weekly"
    with pytest.raises(ProviderRequestError):  # a pair is required for fx/crypto
        make("alphavantage", serving({}), monkeypatch).fetch_series("EURUSD", "2020-01-01", "2020-01-31", asset_class="fx")


@pytest.mark.parametrize(
    ("iv", "token"),
    [("1m", "1min"), ("5m", "5min"), ("15m", "15min"), ("30m", "30min"), ("1h", "1h"), ("4h", "4h"), ("1d", "1day"),
     ("1w", "1week"), ("1mo", "1month")],
)  # fmt: skip
def test_twelvedata_interval_header_and_utc(iv, token, monkeypatch):
    req = _fetch_seen("twelvedata", "stock", iv, monkeypatch)
    q = _query(req)
    assert q["interval"] == token and q["timezone"] == "UTC" and "apikey" not in q
    assert req.headers["authorization"] == f"apikey {KEY}" and KEY not in str(req.url)
    if is_intraday(iv):
        assert q["end_date"] == "2020-01-31T23:59:59"


@pytest.mark.parametrize(
    ("iv", "res"), [("1m", "1"), ("5m", "5"), ("15m", "15"), ("30m", "30"), ("1h", "60"), ("1d", "D"), ("1w", "W"), ("1mo", "M")]
)
def test_finnhub_resolution_and_endpoint(iv, res, monkeypatch):
    for ac, path in (("stock", "/api/v1/stock/candle"), ("crypto", "/api/v1/crypto/candle"), ("fx", "/api/v1/forex/candle")):
        req = _fetch_seen("finnhub", ac, iv, monkeypatch)
        assert req.url.path == path and _query(req)["resolution"] == res
        assert req.headers["x-finnhub-token"] == KEY and "token" not in _query(req)


@pytest.mark.parametrize(
    ("iv", "mult", "span"),
    [("1m", "1", "minute"), ("5m", "5", "minute"), ("15m", "15", "minute"), ("30m", "30", "minute"), ("1h", "1", "hour"),
     ("4h", "4", "hour"), ("1d", "1", "day"), ("1w", "1", "week"), ("1mo", "1", "month")],
)  # fmt: skip
def test_polygon_multiplier_timespan_and_bearer(iv, mult, span, monkeypatch):
    for ac in ("stock", "crypto", "fx", "index"):
        req = _fetch_seen("polygon", ac, iv, monkeypatch)
        assert f"/range/{mult}/{span}/2020-01-01/2020-01-31" in req.url.path
        assert req.url.host == "api.massive.com" and req.headers["authorization"] == f"Bearer {KEY}"
        assert KEY not in str(req.url)


def test_eodhd_intraday_and_period_parameters(monkeypatch):
    for iv, token in (("1m", "1m"), ("5m", "5m"), ("1h", "1h")):
        req = _fetch_seen("eodhd", "stock", iv, monkeypatch)
        q = _query(req)
        assert req.url.path == "/api/intraday/ABC" and q["interval"] == token and q["fmt"] == "json"
        assert q["from"] == str(_ep(pd.Timestamp("2020-01-01", tz="UTC"))) and q["to"] == str(_ep(pd.Timestamp("2020-02-01", tz="UTC")) - 1)
    for iv, period in (("1d", "d"), ("1w", "w"), ("1mo", "m")):
        req = _fetch_seen("eodhd", "fx", iv, monkeypatch)
        assert req.url.path == "/api/eod/ABC" and _query(req)["period"] == period and _query(req)["api_token"] == KEY


def test_tiingo_endpoints_and_freq(monkeypatch):
    req = _fetch_seen("tiingo", "stock", "1d", monkeypatch)
    assert req.url.path == "/tiingo/daily/ABC/prices" and "resampleFreq" not in _query(req)
    assert _query(_fetch_seen("tiingo", "stock", "1mo", monkeypatch))["resampleFreq"] == "monthly"
    for iv, token in (("1m", "1min"), ("5m", "5min"), ("15m", "15min"), ("30m", "30min"), ("1h", "1hour")):
        req = _fetch_seen("tiingo", "etf", iv, monkeypatch)
        assert req.url.path == "/iex/ABC/prices" and _query(req)["resampleFreq"] == token
        assert "volume" in _query(req)["columns"]
    req = _fetch_seen("tiingo", "fx", "5m", monkeypatch)
    assert req.url.path == "/tiingo/fx/ABC/prices" and _query(req)["resampleFreq"] == "5min"
    req = _fetch_seen("tiingo", "crypto", "1d", monkeypatch)
    assert req.url.path == "/tiingo/crypto/prices" and _query(req)["tickers"] == "ABC" and _query(req)["resampleFreq"] == "1day"
    assert req.headers["authorization"] == f"Token {KEY}" and "token" not in _query(req)


# --- parsing details --------------------------------------------------------------------------------------------------------
def test_alphavantage_intraday_zone_converted_to_utc(monkeypatch):
    df = make("alphavantage", serving(body("alphavantage", "stock", "5m")), monkeypatch).fetch_series(
        "ABC", "2020-01-01", "2020-01-31", interval="5m"
    ).data
    assert list(df["date"]) == INTRADAY_DATES  # 09:30/09:35 US/Eastern in January == 14:30/14:35 UTC


def test_alphavantage_intraday_without_zone_is_schema_error(monkeypatch):
    b = body("alphavantage", "stock", "5m")
    del b["Meta Data"]
    with pytest.raises(ProviderSchemaError):
        make("alphavantage", serving(b), monkeypatch).fetch_series("ABC", "2020-01-01", "2020-01-31", interval="5m")
    b["Meta Data"] = {"6. Time Zone": "Not/AZone"}
    with pytest.raises(ProviderSchemaError):
        make("alphavantage", serving(b), monkeypatch).fetch_series("ABC", "2020-01-01", "2020-01-31", interval="5m")


def test_alphavantage_crypto_uses_market_currency_columns(monkeypatch):
    df = make("alphavantage", serving(body("alphavantage", "crypto", "1d")), monkeypatch).fetch_series(
        "ABC/USD", "2020-01-01", "2020-01-31", asset_class="crypto"
    ).data
    assert (df["open"] == 1).all() and (df["volume"] == 3).all()  # the "1a" key, not the USD "1b" key


def test_alphavantage_commodity_missing_marker_is_nan(monkeypatch):
    df = make("alphavantage", serving(body("alphavantage", "commodity", "1d")), monkeypatch).fetch_series(
        "wti", "2020-01-01", "2020-01-31", asset_class="commodity"
    ).data
    assert df["value"].isna().tolist() == [True, False] and list(df.columns) == ["date", "value"]


def test_nan_for_missing_and_volume_columns(monkeypatch):
    df = make("twelvedata", serving(body("twelvedata", "fx", "1d")), monkeypatch).fetch_series(
        "ABC/USD", "2020-01-01", "2020-01-31", asset_class="fx"
    ).data
    assert "volume" in df.columns and np.isnan(df["volume"]).all()
    b = body("polygon", "stock", "5m")
    b["results"][0]["v"] = None
    df = make("polygon", serving(b), monkeypatch).fetch_series("ABC", "2020-01-01", "2020-01-31", interval="5m").data
    assert df["volume"].isna().tolist() == [True, False]


def test_intraday_window_clip_includes_the_end_day(monkeypatch):
    p = make("eodhd", serving(body("eodhd", "stock", "5m")), monkeypatch)
    assert len(p.fetch_series("ABC.US", "2020-01-02", "2020-01-02", interval="5m").data) == 2
    assert len(p.fetch_series("ABC.US", "2020-01-03", "2020-01-04", interval="5m").data) == 0
    assert len(p.fetch_series("ABC.US", "2020-01-02", "2020-01-02 14:30", interval="5m").data) == 1


def test_polygon_prefix_and_truncation_are_loud(monkeypatch):
    p = make("polygon", serving({}), monkeypatch)
    with pytest.raises(ProviderRequestError):
        p.fetch_series("BTCUSD", "2020-01-01", "2020-01-31", asset_class="crypto")
    b = body("polygon", "stock", "5m")
    b["next_url"] = "https://api.massive.com/next"
    with pytest.raises(ProviderRequestError):
        make("polygon", serving(b), monkeypatch).fetch_series("ABC", "2020-01-01", "2020-01-31", interval="5m")


def test_twelvedata_pair_required_and_error_in_200(monkeypatch):
    p = make("twelvedata", serving({"code": 429, "message": "credits", "status": "error"}), monkeypatch)
    from axiom.data.providers import ProviderRateLimitError

    with pytest.raises(ProviderRateLimitError):
        p.fetch_series("ABC/USD", "2020-01-01", "2020-01-31", asset_class="fx")
    with pytest.raises(ProviderRequestError):
        p.fetch_series("EURUSD", "2020-01-01", "2020-01-31", asset_class="fx")


def test_tiingo_crypto_shape_drift(monkeypatch):
    for bad in ([{"ticker": "x", "priceData": {"date": "2020-01-01"}}], [{"ticker": "x"}], [{"priceData": []}, {"priceData": []}]):
        with pytest.raises(ProviderSchemaError):
            make("tiingo", serving(bad), monkeypatch).fetch_series("abcusd", "2020-01-01", "2020-01-31", asset_class="crypto")
    ok = make("tiingo", serving([]), monkeypatch).fetch_series("abcusd", "2020-01-01", "2020-01-31", asset_class="crypto")
    assert len(ok.data) == 0


def test_finnhub_no_data_and_mismatch_intraday(monkeypatch):
    p = make("finnhub", serving({"s": "no_data"}), monkeypatch)
    assert len(p.fetch_series("ABC", "2020-01-01", "2020-01-31", interval="5m").data) == 0
    b = body("finnhub", "crypto", "5m")
    b["v"] = [3]
    with pytest.raises(ProviderSchemaError):
        make("finnhub", serving(b), monkeypatch).fetch_series("ABC", "2020-01-01", "2020-01-31", asset_class="crypto", interval="5m")


@pytest.mark.parametrize(("name", "ac", "iv"), [c for c in COMBOS if c[2] in ("5m", "1d", "1h") and c[1] != "macro"])
def test_schema_drift_on_new_paths(name, ac, iv, monkeypatch):
    for bad in ({"unexpected": 1}, [{"nope": 1}], "text", {}, []):
        if bad in ({}, []) and name in ("eodhd", "fmp", "tiingo"):
            continue  # an empty list is a legitimate empty window for list-shaped providers
        with pytest.raises(ProviderSchemaError):
            make(name, serving(bad), monkeypatch).fetch_series(
                sym(name, ac), "2020-01-01", "2020-01-31", asset_class=ac, interval=iv
            )


# --- the key never leaks on the new paths -------------------------------------------------------------------------------------
def _boom(kind):
    def h(req):
        if kind == "timeout":
            raise httpx.ConnectTimeout(f"timed out for {req.url} with {req.headers.get('authorization')}")
        return httpx.Response(kind, text=f"denied {req.url} {dict(req.headers)}")

    return h


@pytest.mark.parametrize("kind", [401, 429, 500, "timeout"])
@pytest.mark.parametrize(("name", "ac", "iv"), [c for c in COMBOS if c[2] in ("5m", "1d")])
def test_failures_on_new_paths_leak_no_key(name, ac, iv, kind, monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)
    p = make(name, _boom(kind), monkeypatch)
    with pytest.raises(ProviderError) as ei:
        p.fetch_series(sym(name, ac), "2020-01-01", "2020-01-31", asset_class=ac, interval=iv)
    e = ei.value
    assert KEY not in str(e) and KEY not in repr(e) and e.__cause__ is None
    assert KEY not in caplog.text


@pytest.mark.parametrize("name", sorted(PROVIDERS))
def test_key_echoed_in_body_is_redacted_on_intraday_and_search(name, monkeypatch):
    echo = {"error": f"bad {KEY}", "Error Message": f"bad {KEY}", "detail": KEY, "status": "error", "message": KEY,
            "code": 400, "error_code": 400, "error_message": KEY, "Note": KEY, "quandl_error": {"code": "x", "message": KEY}}  # fmt: skip
    cls = PROVIDERS[name]
    p = make(name, serving(echo), monkeypatch)
    ac = "stock" if "stock" in cls.SUPPORT else "macro"
    iv = next(i for i in cls.SUPPORT[ac] if is_intraday(i)) if any(is_intraday(i) for i in cls.SUPPORT[ac]) else "1d"
    with pytest.raises(ProviderError) as ei:
        p.fetch_series(sym(name, ac), "2020-01-01", "2020-01-31", asset_class=ac, interval=iv)
    assert KEY not in str(ei.value)
    if cls.CAPABILITIES["search"]:
        with pytest.raises(ProviderError) as ei:
            p.search("anything")
        assert KEY not in str(ei.value)


def test_search_log_and_url_have_no_key(monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)
    seen = []
    for name in sorted(n for n, c in PROVIDERS.items() if c.CAPABILITIES["search"]):
        make(name, serving(SEARCH[name][0], seen), monkeypatch).search("zed")
    assert KEY not in caplog.text and seen
    for r in seen:  # whichever way the key travels, header-keyed providers never put it in the URL
        if "authorization" in r.headers or "x-finnhub-token" in r.headers:
            assert KEY not in str(r.url)


# --- search: only the provider's own response; typed refusals ----------------------------------------------------------------
SEARCH = {  # name -> (response body, expected symbols in order, expected asset_class per hit)
    "fred": ({"seriess": [{"id": "ZZS1", "title": "Zed one"}, {"id": "ZZS2", "title": "Zed two"}]}, ["ZZS1", "ZZS2"], ["macro", "macro"]),
    "alphavantage": (
        {"bestMatches": [
            {"1. symbol": "ZZA", "2. name": "Zed Alpha", "3. type": "Equity", "4. region": "Nowhere", "8. currency": "ZZD"},
            {"1. symbol": "ZZE", "2. name": "Zed Fund", "3. type": "ETF", "4. region": "Nowhere", "8. currency": "ZZD"}]},
        ["ZZA", "ZZE"], ["stock", "etf"],
    ),  # fmt: skip
    "tiingo": (
        [{"ticker": "zza", "name": "Zed Alpha", "assetType": "Stock", "isActive": True},
         {"ticker": "zze", "name": "Zed Fund", "assetType": "ETF", "isActive": True},
         {"ticker": "zzm", "name": "Zed MF", "assetType": "Mutual Fund", "isActive": True}],
        ["zza", "zze", "zzm"], ["stock", "etf", None],
    ),  # fmt: skip
    "polygon": (
        {"status": "OK", "results": [
            {"ticker": "ZZA", "name": "Zed Alpha", "market": "stocks", "primary_exchange": "XZZZ", "type": "CS", "currency_name": "zzd"},
            {"ticker": "ZZE", "name": "Zed Fund", "market": "stocks", "primary_exchange": "XZZZ", "type": "ETF", "currency_name": "zzd"},
            {"ticker": "X:ZZBUSD", "name": "Zed Coin", "market": "crypto", "currency_name": "zzd"}]},
        ["ZZA", "ZZE", "X:ZZBUSD"], ["stock", "etf", "crypto"],
    ),  # fmt: skip
    "twelvedata": (
        {"status": "ok", "data": [
            {"symbol": "ZZA", "instrument_name": "Zed Alpha", "exchange": "XZZ", "mic_code": "XZZZ", "exchange_timezone": "UTC",
             "instrument_type": "Common Stock", "country": "ZZ", "currency": "ZZD"},
            {"symbol": "ZZE", "instrument_name": "Zed Fund", "exchange": "XZZ", "mic_code": "XZZZ", "exchange_timezone": "UTC",
             "instrument_type": "ETF", "country": "ZZ", "currency": "ZZD"},
            {"symbol": "ZZB/ZZD", "instrument_name": "Zed Coin", "exchange": "Zed", "mic_code": "", "exchange_timezone": "UTC",
             "instrument_type": "Digital Currency", "country": "", "currency": "ZZD"}]},
        ["ZZA", "ZZE", "ZZB/ZZD"], ["stock", "etf", "crypto"],
    ),  # fmt: skip
    "finnhub": (
        {"count": 2, "result": [{"description": "Zed Alpha", "displaySymbol": "ZZA", "symbol": "ZZA", "type": "Common Stock"},
                                {"description": "Zed Fund", "displaySymbol": "ZZE", "symbol": "ZZE", "type": "ETP"}]},
        ["ZZA", "ZZE"], ["stock", "etf"],
    ),  # fmt: skip
    "eodhd": (
        [{"Code": "ZZA", "Exchange": "XZ", "Name": "Zed Alpha", "Type": "Common Stock", "Currency": "ZZD"},
         {"Code": "ZZE", "Exchange": "XZ", "Name": "Zed Fund", "Type": "ETF", "Currency": "ZZD"}],
        ["ZZA.XZ", "ZZE.XZ"], ["stock", "etf"],
    ),  # fmt: skip
    "fmp": (
        [{"symbol": "ZZA", "name": "Zed Alpha", "currency": "ZZD", "exchange": "XZ"}], ["ZZA"], [None]
    ),
    "alpaca": (
        [{"symbol": "ZZA", "name": "Zed Alpha", "class": "us_equity", "exchange": "XZZ"},
         {"symbol": "ZZB/USD", "name": "Zed Coin", "class": "crypto", "exchange": "CRYPTO"}],
        ["ZZA", "ZZB/USD"], ["stock", "crypto"],
    ),
}
SEARCHABLE = sorted(n for n, c in PROVIDERS.items() if c.CAPABILITIES["search"])


def test_search_capability_flags_match_the_search_table():
    assert set(SEARCH) == set(SEARCHABLE)
    assert not PROVIDERS["nasdaqdata"].CAPABILITIES["search"]


@pytest.mark.parametrize("name", SEARCHABLE)
def test_search_returns_only_what_the_provider_returned(name, monkeypatch):
    resp, symbols, classes = SEARCH[name]
    seen = []
    p = make(name, serving(resp, seen), monkeypatch)
    rows = p.search("zed")
    assert [r["symbol"] for r in rows] == symbols and [r["asset_class"] for r in rows] == classes
    for r in rows:
        assert set(r) == {"symbol", "name", "asset_class", "exchange", "currency"}
    assert len(seen) == 1 and (KEY not in str(seen[0].url) or name not in HEADER_KEYED)
    blob = json.dumps(resp)
    for r in rows:  # every non-empty value is copied from the response (symbol composition aside)
        for k in ("name", "currency"):
            assert r[k] is None or r[k] in blob
    # an empty provider answer yields an empty list: nothing is ever added from a local list
    empty = {"fred": {"seriess": []}, "alphavantage": {"bestMatches": []}, "tiingo": [], "polygon": {"status": "OK"},
             "twelvedata": {"status": "ok", "data": []}, "finnhub": {"count": 0, "result": []}, "eodhd": [], "fmp": [], "alpaca": []}  # fmt: skip
    assert make(name, serving(empty[name]), monkeypatch).search("zed") == []


@pytest.mark.parametrize("name", SEARCHABLE)
def test_search_result_has_provenance(name, monkeypatch):
    resp = SEARCH[name][0]
    rows, pv = make(name, serving(resp), monkeypatch).search_result("zed")
    assert pv.provider == name and pv.rows == len(rows) and len(pv.response_sha256) == 64 and "?" not in pv.endpoint
    assert KEY not in repr(pv) and pv.retrieved_at.endswith("+00:00")


def test_search_class_filter_uses_provider_reported_class(monkeypatch):
    for name in ("alphavantage", "tiingo", "polygon", "twelvedata", "finnhub"):
        rows = make(name, serving(SEARCH[name][0]), monkeypatch).search("zed", asset_class="etf")
        assert [r["symbol"] for r in rows] == [SEARCH[name][1][1]], name
    rows = make("polygon", serving(SEARCH["polygon"][0]), monkeypatch).search("zed", asset_class="crypto")
    assert [r["symbol"] for r in rows] == ["X:ZZBUSD"]
    seen = []
    rows = make("eodhd", serving(SEARCH["eodhd"][0], seen), monkeypatch).search("zed", asset_class="etf")
    assert _query(seen[0])["type"] == "etf" and all(r["asset_class"] == "etf" for r in rows)  # filtered server-side
    seen.clear()
    make("polygon", serving(SEARCH["polygon"][0], seen), monkeypatch).search("zed", asset_class="crypto")
    assert _query(seen[0])["market"] == "crypto"


def test_search_query_is_escaped_and_sent(monkeypatch):
    seen = []
    make("eodhd", serving([], seen), monkeypatch).search("a b/c?d=e")
    assert seen[0].url.raw_path.split(b"?")[0] == b"/api/search/a%20b%2Fc%3Fd%3De"
    seen.clear()
    make("alphavantage", serving({"bestMatches": []}, seen), monkeypatch).search("tesco")
    assert _query(seen[0])["function"] == "SYMBOL_SEARCH" and _query(seen[0])["keywords"] == "tesco"
    seen.clear()
    make("twelvedata", serving({"status": "ok", "data": []}, seen), monkeypatch).search("zed")
    assert seen[0].url.path == "/symbol_search" and _query(seen[0])["symbol"] == "zed"
    assert seen[0].headers["authorization"] == f"apikey {KEY}"


@pytest.mark.parametrize(
    ("name", "ac"),
    [("fred", "stock"), ("alphavantage", "crypto"), ("alphavantage", "fx"), ("tiingo", "crypto"), ("finnhub", "fx"),
     ("finnhub", "index"), ("eodhd", "fx"), ("eodhd", "commodity"), ("fmp", "stock"), ("polygon", "commodity")],
)  # fmt: skip
def test_search_unsupported_asset_class_raises_without_request(name, ac, monkeypatch):
    seen = []
    p = make(name, serving({}, seen), monkeypatch, key=None)
    with pytest.raises(UnsupportedRequestError):
        p.search("zed", asset_class=ac)
    assert not seen


def test_provider_without_search_raises_and_makes_no_request(monkeypatch):
    seen = []
    p = make("nasdaqdata", serving({}, seen), monkeypatch)
    with pytest.raises(UnsupportedRequestError) as ei:
        p.search("zed")
    assert not seen and "search" in str(ei.value)
    with pytest.raises(UnsupportedRequestError):
        p.search("zed", asset_class="macro")
    with pytest.raises(UnsupportedRequestError):
        make("fred", serving({}), monkeypatch).search("zed", asset_class="bond")


@pytest.mark.parametrize("name", SEARCHABLE)
def test_search_needs_a_key_and_a_query(name, monkeypatch):
    seen = []
    p = make(name, serving({}, seen), monkeypatch, key=None)
    with pytest.raises(MissingApiKeyError):
        p.search("zed")
    assert not seen
    q = make(name, serving({}, seen), monkeypatch)
    with pytest.raises(ProviderRequestError):
        q.search("   ")


@pytest.mark.parametrize("name", SEARCHABLE)
def test_search_schema_drift_and_http_errors(name, monkeypatch):
    for bad in ({"unexpected": 1}, "text", [{"nope": 1}]):
        with pytest.raises(ProviderSchemaError):
            make(name, serving(bad), monkeypatch).search("zed")
    with pytest.raises(ProviderRequestError) as ei:
        make(name, lambda r: httpx.Response(403, text="no"), monkeypatch).search("zed")
    assert ei.value.status == 403


def test_no_symbol_lists_in_the_package():
    """The package must hold no local symbol universe: no quoted ticker-like literal lists beyond protocol tokens."""
    import ast
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[1] / "axiom" / "data" / "providers"
    for f in root.glob("*.py"):
        for n in ast.walk(ast.parse(f.read_text())):
            if isinstance(n, (ast.List, ast.Tuple, ast.Set)) and len(n.elts) >= 8:
                strs = [e.value for e in n.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)]
                assert not (len(strs) >= 8 and all(re.fullmatch(r"[A-Z0-9.:/-]{1,12}", s) for s in strs)), (f.name, n.lineno)
