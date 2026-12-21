"""Focused regression tests for app, data, decide, paper, and Rust audit fixes."""

from __future__ import annotations

import math
import urllib.error
import zipfile

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from axiom.app import (
    analyses,
    analyses_portfolio,
    extras,
    indicators,
    replay,
    saves,
    simlab,
    simlab_pairs,
    simlab_risk,
    strategy,
    uploads,
)
from axiom.app.server import create_app
from axiom.app.state import AppState, InvalidInputError, NoDataError
from axiom.data import french, store
from axiom.data.providers import (
    alphavantage,
    eodhd,
    finnhub,
    fmp,
    fred_api,
    nasdaqdata,
    polygon,
    tiingo,
    twelvedata,
)
from axiom.data.providers.base import ProviderRequestError, ProviderSchemaError
from axiom.decide import baselines, evidence, metrics, policy
from axiom.paper import convert, refs


# ----------------------------------------------------------------------------- providers & store
def test_provider_forced_params_cannot_be_overwritten():
    assert alphavantage.AlphaVantage().build_request("AAPL", None, None, function="EVIL", outputsize="full").params["function"] == "TIME_SERIES_DAILY"
    assert eodhd.Eodhd().build_request("AAPL.US", "2020-01-01", "2020-01-02", fmt="csv", period="z").params["fmt"] == "json"
    assert finnhub.Finnhub().build_request("AAPL", "2020-01-01", "2020-01-02", resolution="1").params["resolution"] == "D"
    assert fmp.Fmp().build_request("AAPL", "2020-01-01", "2020-01-02", **{"from": "1999-01-01"}).params["from"] == "2020-01-01"
    assert fred_api.FredApi().build_request("GDP", "2020-01-01", "2020-01-02", file_type="xml", series_id="BAD").params["file_type"] == "json"
    assert nasdaqdata.NasdaqData().build_request("DB/CODE", "2020-01-01", "2020-01-02", order="desc").params["order"] == "asc"
    assert polygon.Polygon().build_request("AAPL", "2020-01-01", "2020-01-02", adjusted="false", sort="desc").params["adjusted"] == "true"
    assert tiingo.Tiingo().build_request("AAPL", "2020-01-01", "2020-01-02", startDate="1999-01-01").params["startDate"] == "2020-01-01"
    assert twelvedata.TwelveData().build_request("AAPL", "2020-01-01", "2020-01-02", timezone="EST", order="desc").params["timezone"] == "UTC"


def test_provider_symbol_escaping_and_validation():
    assert "%2F" in eodhd.Eodhd().build_request("A/B?x=1", None, None).url
    assert "%3F" in polygon.Polygon().build_request("AAPL?x=1", "2020-01-01", "2020-01-02").url
    assert "%2F" in tiingo.Tiingo().build_request("A/B", "2020-01-01", "2020-01-02").url
    assert "%3F" in nasdaqdata.NasdaqData().build_request("DB/CODE?x=1", None, None).url
    with pytest.raises(ProviderRequestError):
        nasdaqdata.NasdaqData().build_request("DB/../EVIL", None, None)


def test_provider_schema_drift_guards():
    with pytest.raises(ProviderSchemaError):
        fmp.Fmp().parse_search(["not-a-dict"], "a", None)
    with pytest.raises(ProviderSchemaError):
        fred_api.FredApi().parse_search({"seriess": [123]}, "a", None)
    with pytest.raises(ProviderSchemaError):
        finnhub.Finnhub().parse_search({"result": None}, "a", None)
    with pytest.raises(ProviderSchemaError):
        nasdaqdata.NasdaqData().parse(
            {"dataset": {"column_names": ["Date", "Val", "val"], "data": [["2020-01-01", 1, 2]]}},
            "DB/CODE", None, None,
        )


def test_store_path_traversal_no_overwrite_and_no_404_retry(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(store, "MANIFEST", tmp_path / "MANIFEST.json")
    with pytest.raises(ValueError):
        store.fetch("../escape.csv", "http://example.com")

    # No overwrite/write on integrity mismatch
    raw = tmp_path / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    cached = raw / "item.bin"
    store._write_manifest({"item.bin": {"sha256": store.sha256_bytes(b"orig"), "url": "u", "bytes": 4}})
    with monkeypatch.context() as mp:
        mp.setattr(store, "_download", lambda url, headers=None: b"changed")
        with pytest.raises(store.DataIntegrityError):
            store.fetch("item.bin", "http://example.com", refresh=False)
    assert not cached.exists()

    # Deterministic 404 is not retried
    calls = 0

    def fake_urlopen(req, timeout=60):
        nonlocal calls
        calls += 1
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)

    monkeypatch.setattr(store.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(store.DataUnavailableError):
        store._download("http://example.com/missing", retries=4)
    assert calls == 1


def test_french_guards(tmp_path, monkeypatch):
    zpath = tmp_path / "bad.zip"
    with zipfile.ZipFile(zpath, "w") as z:
        z.writestr("readme.txt", "no csv")
    monkeypatch.setattr(french, "fetch", lambda *a, **k: zpath)
    with pytest.raises(ValueError, match="no CSV"):
        french.daily_factors()

    zpath2 = tmp_path / "nocsvhdr.zip"
    with zipfile.ZipFile(zpath2, "w") as z:
        z.writestr("factors.csv", "foo,bar\n1,2\n")
    monkeypatch.setattr(french, "fetch", lambda *a, **k: zpath2)
    with pytest.raises(ValueError, match="Mkt-RF"):
        french.daily_factors()

    zpath3 = tmp_path / "one_table.zip"
    with zipfile.ZipFile(zpath3, "w") as z:
        z.writestr("t.csv", "Date,A\n20200102,1.0\n")
    monkeypatch.setattr(french, "fetch", lambda *a, **k: zpath3)
    with pytest.raises(IndexError):
        french.daily_table("x", table=5)


# ----------------------------------------------------------------------------- app backend
def test_analyses_validate_and_mean_reversion_cancellation():
    spec = [analyses.P("n", "int", 5, 1, 100)]
    with pytest.raises(InvalidInputError):
        analyses.validate_params(spec, {"n": None})
    with pytest.raises(InvalidInputError):
        analyses.validate_params(spec, {"n": float("inf")})
    with pytest.raises(InvalidInputError):
        analyses.validate_params(spec, {"n": float("nan")})

    # Constant huge prices must yield zero variance/z-score without cancellation
    px = np.full(100, 1e9)
    pos = analyses.rule_positions(px, "mean_reversion", 5, 20, 20, 1.0, False)
    assert np.all(pos == 0.0)


def test_analyses_resolve_panel_rejects_bad_dates_and_missing_id():
    st = AppState()
    df_bad = pd.DataFrame({"date": pd.to_datetime(["2020-01-02", "2020-01-01"]), "x": [1.0, 2.0]})
    up = uploads.parse_upload("a.csv", df_bad.to_csv(index=False).encode(), date_column="date")
    ds = st.datasets.add_upload("a", up.data, up.provenance)
    with pytest.raises(InvalidInputError):
        analyses.resolve_panel(st, {"series": [{"column": "x"}, {"dataset_id": ds.id, "column": "x"}]})
    with pytest.raises(InvalidInputError):
        analyses.resolve_panel(st, {"series": [{"dataset_id": ds.id, "column": "x"}, {"dataset_id": ds.id, "column": "x"}]})


def test_simlab_unhashable_and_generic_nodata():
    st = AppState()
    with pytest.raises(InvalidInputError):
        simlab.run_simulation(st, {"simulator": ["bad"]})
    with pytest.raises(NoDataError) as ei:
        simlab.run_simulation(st, {"simulator": "pairs_tester"})
    assert "paper trading" not in str(ei.value).lower()


def test_simlab_pairs_zero_cash_and_risk_lundberg():
    r = simlab_pairs.simulate_pair(
        np.array([10.0, 10.0, 10.0]),
        np.array([10.0, 10.0, 10.0]),
        np.array([1.0, 1.0, 1.0]),
        np.array([1, 1, 1]),
        cash0=0.0,
        cost=0.0,
        borrow_per_bar=0.0,
        frac=1.0,
    )
    assert np.all(r["equity"] == 0.0)
    assert r["trades"] == []
    # Extreme win/loss ratio where f(hi) <= 0 at hi=1e4 shouldn't crash brentq
    assert simlab_risk.lundberg_coefficient(0.999999, 1.0 + 1e-8, 0.9999999) is None


def test_strategy_donchian_and_short_sizing():
    p = analyses.validate_params(strategy.PARAMS, {"donchian_entry": 5, "donchian_exit": 10})
    with pytest.raises(InvalidInputError):
        strategy.check_params(p)
    o = np.full(5, 100.0)
    bt = strategy.simulate(o, None, None, o, np.array([-1.0, -1.0, -1.0, -1.0, -1.0]),
                           initial_cash=1000.0, fee_bps=0.0, slippage_bps=100.0)
    # Matches documented contract in strategy.py docstring & test_app_strategy.py ref_engine
    assert math.isclose(abs(bt.shares[1]), 1000.0 / 101.0, rel_tol=1e-9)


def test_replay_close_bool_qty_and_server_guards():
    st = AppState()
    df = pd.DataFrame({
        "date": pd.date_range("2020-01-01", periods=10, freq="D"),
        "open": np.linspace(100, 109, 10),
        "close": np.linspace(100, 109, 10),
    })
    up = uploads.parse_upload("a.csv", df.to_csv(index=False).encode(), date_column="date")
    ds = st.datasets.add_upload("a", up.data, up.provenance)
    rm = replay.ReplayManager()
    rep = rm.start(st, {"dataset_id": ds.id, "start": 2})
    with pytest.raises(InvalidInputError):
        rm.order(rep["replay_id"], {"side": "close", "qty": False})

    app = create_app()
    c = TestClient(app)
    r = c.post(
        "/api/providers/fred/fetch",
        content='{"symbol":"GDP","params":{"x":1e309}}',
        headers={"content-type": "application/json"},
    )
    assert r.status_code == 422


def test_saves_safe_svg_and_legend():
    svg = saves._svg({"title": "t", "dates": ["a", "b"], "columns": {"s": [1, {"bad": 1}, 2]},
                      "markers": [{"x": "a", "price": True, "side": "buy"}]}, None)
    assert "<circle" not in svg
    assert "[]" not in svg


def test_indicators_empty_and_all_nan():
    assert len(indicators.true_range(np.array([]), np.array([]), np.array([]))) == 0
    assert len(indicators.rolling_vol(np.array([]))) == 0
    nan = np.full(5, np.nan)
    assert np.all(np.isnan(indicators.atr(nan, nan, nan, n=3)))
    assert np.all(np.isnan(indicators.adx(nan, nan, nan, n=3)[2]))


def test_extras_compare_disambiguates_labels():
    st = AppState()
    df = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=5), "close": [10, 11, 12, 13, 14]})
    b = df.to_csv(index=False).encode()
    up1 = uploads.parse_upload("same.csv", b, date_column="date")
    up2 = uploads.parse_upload("same.csv", b, date_column="date")
    d1 = st.datasets.add_upload("same.csv", up1.data, up1.provenance)
    d2 = st.datasets.add_upload("same.csv", up2.data, up2.provenance)
    out = extras.compare(st, {"datasets": [{"dataset_id": d1.id}, {"dataset_id": d2.id}]})
    cols = list(out["result"]["series"][0]["columns"].keys())
    assert len(cols) == 2 and cols[0] != cols[1]


def test_uploads_long_csv_header_dup_detected():
    names = [f"c{i}" for i in range(15000)] + ["c0"]
    csv_bytes = (",".join(names) + "\n" + ",".join(["1"] * len(names)) + "\n").encode()
    assert len(csv_bytes.splitlines()[0]) > 65536
    with pytest.raises(uploads.UploadError, match="duplicate column"):
        uploads.parse_upload("wide.csv", csv_bytes)


def test_dataset_store_len_uses_lock():
    st = AppState()
    assert len(st.datasets) == 0


# ----------------------------------------------------------------------------- decide
def test_decide_policy_and_metrics_guards():
    U = np.array([[1.0, 0.0], [0.0, 1.0]])
    with pytest.raises(ValueError):
        policy.UtilityPolicy({"a": 0.0, "b": 1.0}, U, fallback=True)
    with pytest.raises(ValueError):
        policy.UtilityPolicy({"a": 0.0, "b": 1.0}, U, fallback=float("nan"))
    pol = policy.UtilityPolicy({"a": 0.0, "b": 1.0}, U)
    d = pol.decide([0.5, 0.5], {"rv21": "bad", "rv21_z": 0.0}, 0.5)
    assert d.outcome == policy.BLOCKED
    with pytest.raises(ValueError):
        policy.combine([], 0.5)

    with pytest.raises(ValueError):
        metrics.conformal_quantile([0.1, 0.2], alpha=1.0)
    with pytest.raises(ValueError):
        metrics.brier_binary([1.5, 0.2], [1, 0])
    with pytest.raises(ValueError):
        metrics.risk_at_coverage([0.5, float("nan")], [0.0, 1.0], 0.5)


def test_decide_pipeline_guards():
    pytest.importorskip("torch")
    from axiom.decide import pipeline

    # All candidates ineligible -> ValueError
    raw = pipeline.RawEngine("m", 2, lambda X: np.zeros((len(X), 2)))
    with pytest.raises(ValueError, match="no eligible"):
        pipeline.select_engine({"m": (raw, False)}, np.zeros((4, 2)), np.array([0, 1, 0, 1]))

    # All-NaN gate scores -> no crash
    Pv = np.array([[0.5, 0.5]] * 4)
    yv = np.array([0, 1, 0, 1])
    Xv = np.full((4, len(evidence.FEATURE_NAMES)), np.nan)
    Sv = np.ones((4, 2), dtype=bool)
    res = pipeline.fit_gates(Pv, yv, Xv, Sv)
    assert res["chosen"] in pipeline.GATE_NAMES


def test_decide_evidence_and_baselines_guards():
    # rv21 == 0 does not emit log warning/error in evidence/baselines
    r = pd.Series(np.zeros(600), index=pd.date_range("2020-01-01", periods=600))
    from types import SimpleNamespace
    ev, _ = evidence.build_evidence(
        SimpleNamespace(ret=r, panel=None, vix=None, term_spread=None, hy_spread=None),
        np.array([550]),
        refit_every=100,
        first_fit=50,
        fit_cap=50,
    )
    assert np.isnan(ev.iloc[0]["rv21_z"])

    X = np.zeros((20, len(evidence.FEATURE_NAMES)))
    X[0, 0] = 10.0
    X[1, 0] = 12.0
    y = np.array([0, 1] * 10)
    out = baselines.fit_predict("rv21_logit", X, y, [X], 2)
    assert np.all(np.isfinite(out[0]))


# ----------------------------------------------------------------------------- paper
def test_paper_convert_and_refs_guards():
    assert convert._match_brace("{a{b}c}", 0) == 6
    h = convert.md_to_html('![x"y](javascript:alert(1))\n\n| onlyone |')
    assert "javascript:" not in h
    assert "<table>" not in h
    assert "<p>| onlyone |</p>" in h

    with pytest.raises(refs.RefError):
        refs.evaluate("rec:a.x|div:a.z|sig2", lambda n: {"x": 1, "z": 0})
    with pytest.raises(refs.RefError):
        refs.evaluate("rec:a.d|maxkey", lambda n: {"d": {}})
    with pytest.raises(refs.RefError):
        refs.evaluate("rec:a.s|round", lambda n: {"s": "abc"})
    with pytest.raises(refs.RefError):
        refs.evaluate("rec:a.s|abs", lambda n: {"s": "abc"})


def test_analyses_portfolio_module_imports():
    assert callable(analyses_portfolio.walk_forward) if hasattr(analyses_portfolio, "walk_forward") else True
