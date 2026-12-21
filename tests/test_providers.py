"""Provider adapters: parsing of hand-written RESPONSE-SHAPE fixtures via a mock transport. No network, no market content."""

from __future__ import annotations

import json
import logging

import pandas as pd
import pytest

from axiom.data.providers import (
    PROVIDERS,
    ProviderRateLimitError,
    ProviderRequestError,
    ProviderSchemaError,
)  # fmt: skip
from axiom.data.providers.base import httpx

KEY = "unit-test-key-value"  # fake, short, not a real token

# shape fixtures: values are arbitrary small integers used only to check parsing
SHAPES = {
    "fred": {"observations": [{"date": "2020-01-02", "value": "1"}, {"date": "2020-01-01", "value": "."}]},
    "alphavantage": {
        "Time Series (Daily)": {
            "2020-01-02": {"1. open": "1", "2. high": "2", "3. low": "0", "4. close": "1", "5. volume": "3"},
            "2020-01-01": {"1. open": "1", "2. high": "2", "3. low": "0", "4. close": "1", "5. volume": "3"},
        }
    },
    "tiingo": [
        {"date": "2020-01-02T00:00:00.000Z", "open": 1, "high": 2, "low": 0, "close": 1, "volume": 3, "adjClose": 1},
        {"date": "2020-01-01T00:00:00.000Z", "open": 1, "high": 2, "low": 0, "close": 1, "volume": None, "adjClose": 1},
    ],
    "polygon": {
        "status": "OK",
        "resultsCount": 2,
        "results": [
            {"t": 1577923200000, "o": 1, "h": 2, "l": 0, "c": 1, "v": 3},
            {"t": 1577836800000, "o": 1, "h": 2, "l": 0, "c": 1, "v": 3},
        ],
    },
    "twelvedata": {
        "status": "ok",
        "values": [
            {"datetime": "2020-01-02", "open": "1", "high": "2", "low": "0", "close": "1", "volume": "3"},
            {"datetime": "2020-01-01", "open": "1", "high": "2", "low": "0", "close": "1", "volume": "3"},
        ],
    },
    "finnhub": {
        "s": "ok",
        "t": [1577923200, 1577836800],
        "o": [1, 1],
        "h": [2, 2],
        "l": [0, 0],
        "c": [1, 1],
        "v": [3, 3],
    },
    "nasdaqdata": {"dataset": {"column_names": ["Date", "Value"], "data": [["2020-01-02", 1], ["2020-01-01", None]]}},
    "eodhd": [
        {"date": "2020-01-02", "open": 1, "high": 2, "low": 0, "close": 1, "adjusted_close": 1, "volume": 3},
        {"date": "2020-01-01", "open": 1, "high": 2, "low": 0, "close": 1, "adjusted_close": 1, "volume": 3},
    ],
    "fmp": [
        {"date": "2020-01-02", "open": 1, "high": 2, "low": 0, "close": 1, "volume": 3},
        {"date": "2020-01-01", "open": 1, "high": 2, "low": 0, "close": 1, "volume": 3},
    ],
    "alpaca": {
        "symbol": "ABC",
        "bars": [
            {"t": "2020-01-02T00:00:00Z", "o": 1, "h": 2, "l": 0, "c": 1, "v": 3},
            {"t": "2020-01-01T00:00:00Z", "o": 1, "h": 2, "l": 0, "c": 1, "v": 3},
        ],
    },
}
# provider -> (error-in-200 body, expected exception) for documented/assumed conventions
BODY_ERRORS = {
    "fred": ({"error_code": 400, "error_message": "bad"}, ProviderRequestError),
    "alphavantage": ({"Error Message": "bad"}, ProviderRequestError),
    "tiingo": ({"detail": "bad"}, ProviderRequestError),
    "polygon": ({"status": "ERROR", "error": "bad"}, ProviderRequestError),
    "twelvedata": ({"status": "error", "code": 429, "message": "slow"}, ProviderRateLimitError),
    "finnhub": ({"error": "bad"}, ProviderRequestError),
    "nasdaqdata": ({"quandl_error": {"code": "QELx01", "message": "slow"}}, ProviderRateLimitError),
    "fmp": ({"Error Message": "bad"}, ProviderRequestError),
    "alpaca": ({"message": "bad"}, ProviderRequestError),
}
SYMBOL = {"nasdaqdata": "DB/CODE"}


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


def ok(body):
    return lambda req: httpx.Response(200, content=json.dumps(body).encode())


def fetch(p, name):
    return p.fetch_series(SYMBOL.get(name, "ABC"), "2020-01-01", "2020-01-31")


def test_shapes_cover_all_providers():
    assert set(SHAPES) == set(PROVIDERS)


@pytest.mark.parametrize("name", sorted(PROVIDERS))
def test_parse_sorted_and_provenance(name, monkeypatch):
    res = fetch(make(name, ok(SHAPES[name]), monkeypatch), name)
    df = res.data
    assert list(df["date"]) == [pd.Timestamp("2020-01-01"), pd.Timestamp("2020-01-02")]
    assert df.drop(columns="date").shape[1] >= 1
    pv = res.provenance
    assert pv.provider == name and pv.rows == 2 and len(pv.response_sha256) == 64 and pv.retrieved_at.endswith("+00:00")
    assert "?" not in pv.endpoint and KEY not in repr(pv)


def test_missing_stays_nan(monkeypatch):
    df = fetch(make("fred", ok(SHAPES["fred"]), monkeypatch), "fred").data
    assert df["value"].isna().tolist() == [True, False]
    df = fetch(make("tiingo", ok(SHAPES["tiingo"]), monkeypatch), "tiingo").data
    assert df["volume"].isna().tolist() == [True, False]


def test_response_hash_is_of_raw_bytes(monkeypatch):
    import hashlib

    raw = json.dumps(SHAPES["fred"]).encode()
    p = make("fred", lambda r: httpx.Response(200, content=raw), monkeypatch)
    assert fetch(p, "fred").provenance.response_sha256 == hashlib.sha256(raw).hexdigest()


def test_key_placement(monkeypatch):
    seen = {}

    def h(req):
        seen["url"], seen["headers"] = str(req.url), dict(req.headers)
        return httpx.Response(200, content=json.dumps(SHAPES["tiingo"]).encode())

    fetch(make("tiingo", h, monkeypatch), "tiingo")
    assert KEY not in seen["url"] and seen["headers"]["authorization"] == f"Token {KEY}"
    res = fetch(
        make("fred", lambda r: seen.update(url=str(r.url)) or httpx.Response(200, json=SHAPES["fred"]), monkeypatch),
        "fred",
    )
    assert f"api_key={KEY}" in seen["url"] and "api_key" not in res.provenance.params


@pytest.mark.parametrize("name", sorted(BODY_ERRORS))
def test_error_in_200_body(name, monkeypatch):
    body, exc = BODY_ERRORS[name]
    with pytest.raises(exc):
        fetch(make(name, ok(body), monkeypatch), name)


def test_alphavantage_note_is_rate_limit(monkeypatch):
    with pytest.raises(ProviderRateLimitError):
        fetch(make("alphavantage", ok({"Note": "slow down"}), monkeypatch), "alphavantage")


@pytest.mark.parametrize("name", sorted(PROVIDERS))
def test_schema_drift_raises(name, monkeypatch):
    for bad in ({"unexpected": 1}, [{"nope": 1}], "text"):
        if name in ("eodhd", "fmp", "tiingo") and bad == {"unexpected": 1}:
            pass
        with pytest.raises(ProviderSchemaError):
            fetch(make(name, ok(bad), monkeypatch), name)


def test_non_numeric_value_is_schema_error(monkeypatch):
    bad = {"observations": [{"date": "2020-01-01", "value": "abc"}]}
    with pytest.raises(ProviderSchemaError):
        fetch(make("fred", ok(bad), monkeypatch), "fred")


def test_not_json_is_schema_error(monkeypatch):
    p = make("eodhd", lambda r: httpx.Response(200, content=b"date,open\n"), monkeypatch)
    with pytest.raises(ProviderSchemaError):
        fetch(p, "eodhd")


def test_http_429_and_500(monkeypatch):
    with pytest.raises(ProviderRateLimitError):
        fetch(make("fred", lambda r: httpx.Response(429, text="x"), monkeypatch), "fred")
    with pytest.raises(ProviderRequestError) as ei:
        fetch(make("fred", lambda r: httpx.Response(500, text="boom"), monkeypatch), "fred")
    assert ei.value.status == 500


def test_empty_windows_are_empty_not_error(monkeypatch):
    assert len(fetch(make("eodhd", ok([]), monkeypatch), "eodhd").data) == 0
    assert len(fetch(make("finnhub", ok({"s": "no_data"}), monkeypatch), "finnhub").data) == 0
    assert len(fetch(make("polygon", ok({"status": "OK", "resultsCount": 0}), monkeypatch), "polygon").data) == 0


def test_alphavantage_client_side_window(monkeypatch):
    p = make("alphavantage", ok(SHAPES["alphavantage"]), monkeypatch)
    df = p.fetch_series("ABC", "2020-01-02", "2020-01-31").data
    assert len(df) == 1


def test_log_has_no_key(monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)
    fetch(make("fred", ok(SHAPES["fred"]), monkeypatch), "fred")
    assert KEY not in caplog.text
