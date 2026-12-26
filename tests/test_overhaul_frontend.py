"""Browser regression tests for the frontend overhaul (docs/overhaul/FRONTEND_UX_AUDIT.md), against the REAL backend.

All files are seeded random test inputs generated here - not market data, not app content. The server's Content-Security-Policy is
NOT bypassed, and every test fails on any console error, so CSP violations are caught. (Hence no string-eval waits.)
"""

from __future__ import annotations

import glob
import math
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

import numpy as np
import pandas as pd
import pytest

pw = pytest.importorskip("playwright.sync_api")
expect = pw.expect
_EXE = sorted(glob.glob("/opt/pw-browsers/chromium-*/chrome-linux*/chrome"))


def _available() -> bool:
    if _EXE or os.environ.get("AXIOM_REQUIRE_BROWSER"):
        return True
    with pw.sync_playwright() as p:
        return os.path.exists(p.chromium.executable_path)


pytestmark = pytest.mark.skipif(not _available(), reason="no chromium available")


def _ohlcv(path, n=600, step=1.0):
    r = np.random.default_rng(1)
    c = 100 * np.exp(np.cumsum(r.normal(0.0002, 0.01, n)))
    c[:300] *= step  # step > 1: a price collapse, after which anchored VWAP sits far above the price
    o = np.r_[c[0], c[:-1]] * (1 + r.normal(0, 0.002, n))
    pd.DataFrame({"date": pd.bdate_range("2020-01-01", periods=n), "open": o, "high": np.maximum(o, c) * 1.004,
                  "low": np.minimum(o, c) * 0.996, "close": c, "volume": r.integers(10**5, 10**6, n)}).to_csv(path, index=False)


def _panel(path, names, n=500):
    r = np.random.default_rng(2)
    f = r.normal(0, 0.008, n)
    d = {"date": pd.bdate_range("2021-01-01", periods=n)}
    for k in names:
        d[k] = 50 * np.exp(np.cumsum(f * r.uniform(0.5, 1.2) + r.normal(0, 0.006, n)))
    pd.DataFrame(d).to_csv(path, index=False)


def _chain(path):
    def cdf(x):
        return 0.5 * (1 + math.erf(x / math.sqrt(2)))

    rows = []
    for expiry, t in (("2025-03-21", 0.22), ("2025-06-20", 0.47)):
        for k in range(75, 130, 5):
            for kind in ("call", "put"):
                sig = 0.2 + 0.3 * math.log(k / 100) ** 2
                d1 = (math.log(100 / k) + 0.5 * sig * sig * t) / (sig * math.sqrt(t))
                d2 = d1 - sig * math.sqrt(t)
                px = 100 * cdf(d1) - k * cdf(d2) if kind == "call" else k * cdf(-d2) - 100 * cdf(-d1)
                if px > 0.05:
                    rows.append({"expiry": expiry, "strike": k, "type": kind, "bid": px * 0.99, "ask": px * 1.01,
                                 "underlying": 100.0, "valuation_date": "2025-01-01"})
    pd.DataFrame(rows).to_csv(path, index=False)


@pytest.fixture(scope="module")
def server():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    home = tempfile.mkdtemp(prefix="axiom_home_")
    proc = subprocess.Popen([sys.executable, "-m", "axiom.app", "--port", str(port)], stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, env={**os.environ, "AXIOM_HOME": home})
    base = f"http://127.0.0.1:{port}/"
    for _ in range(150):
        try:
            urllib.request.urlopen(base + "api/health", timeout=1)
            break
        except OSError:
            time.sleep(0.2)
    else:
        proc.kill()
        pytest.fail("server did not start")
    yield base
    proc.terminate()
    proc.wait(timeout=10)


@pytest.fixture(scope="module")
def browser():
    with pw.sync_playwright() as p:
        b = p.chromium.launch(executable_path=_EXE[-1] if _EXE else None, args=["--no-sandbox"])
        yield b
        b.close()


def _open(browser, width=1440, height=900):
    ctx = browser.new_context(viewport={"width": width, "height": height}, accept_downloads=True)
    pg = ctx.new_page()
    pg.problems = []
    pg.on("console", lambda m: pg.problems.append(m.text) if m.type == "error" else None)
    pg.on("pageerror", lambda e: pg.problems.append(str(e)))
    return ctx, pg


@pytest.fixture(scope="module")
def ids(server, browser, tmp_path_factory):
    d = tmp_path_factory.mktemp("files")
    _ohlcv(d / "ohlcv.csv")
    _ohlcv(d / "crash.csv", step=5.0)
    _panel(d / "panel5.csv", list("ABCDE"))
    _panel(d / "panel2.csv", ["A", "B"])
    _chain(d / "chain.csv")
    ctx, pg = _open(browser)
    out = {}
    pg.goto(server)
    for name in ("panel2", "chain", "panel5", "crash", "ohlcv"):
        pg.set_input_files("#file-input", str(d / f"{name}.csv"))
        expect(pg.locator("[data-testid=flash]")).to_contain_text(f"{name}.csv")
        out[name] = pg.evaluate("async () => (await (await fetch('/api/state')).json()).datasets.at(-1).id")
    ctx.close()
    return out


@pytest.fixture
def page(browser, server, ids):
    ctx, pg = _open(browser)
    pg.base = server
    yield pg
    ctx.close()
    assert not pg.problems, pg.problems


def go(pg, route, name=None):
    pg.goto(pg.base + "#/about")
    expect(pg.locator("main[data-page=about]")).to_be_attached()
    pg.goto(pg.base + "#/" + route)
    expect(pg.locator(f"main[data-page={name or route.split('?')[0]}]")).to_be_attached()


def analysis(pg, ids, aid, ds):
    go(pg, f"analyses?a={aid}&ds={ids[ds]}", "analyses")
    expect(pg.locator("[data-testid=run]")).to_be_attached()


def run_ok(pg):
    pg.click("[data-testid=run]")
    expect(pg.locator("[data-testid=analysis-output] [data-testid=result]")).to_be_visible(timeout=90000)
    expect(pg.locator("[data-testid=analysis-output] > [role=alert]")).to_have_count(0)


def lab(pg, ids, ds, mode):
    go(pg, f"lab?ds={ids[ds]}", "lab")
    if pg.locator("#ack-box").count():
        pg.check("#ack-box")
        pg.click("#ack-continue")
    pg.click(f"[data-mode={mode}]")


def checked(pg):
    return pg.eval_on_selector_all("[data-testid=column-list] input:checked", "e => e.map(x => x.value)")


# UX-01 / UX-03: column preselection follows the analysis' meaning
def test_panel_preselection(page, ids):
    analysis(page, ids, "pf_frontier", "panel5")
    assert checked(page) == list("ABCDE")
    run_ok(page)
    expect(page.locator("[data-testid=run-meta]")).to_contain_text("A, B, C, D, E")
    analysis(page, ids, "pf_frontier", "ohlcv")  # one instrument's bars are not a portfolio: never guessed
    assert checked(page) == []
    expect(page.locator("[data-testid=run]")).to_be_disabled()
    expect(page.locator("[data-testid=run-why]")).to_contain_text("at least two")
    analysis(page, ids, "rv_estimators", "ohlcv")
    assert checked(page) == ["open", "high", "low", "close"]
    run_ok(page)


def test_chain_has_no_column_picker(page, ids):
    analysis(page, ids, "chain_iv", "chain")
    expect(page.locator("[data-testid=column-list]")).to_have_count(0)
    expect(page.locator("[data-testid=chain-mapping]")).to_contain_text("strike = strike")
    run_ok(page)
    analysis(page, ids, "chain_iv", "ohlcv")
    expect(page.locator("[data-testid=run]")).to_be_disabled()
    expect(page.locator("[data-testid=run-why]")).to_contain_text("Not an option chain")


# UX-02: price inputs use close, ambiguity requires a choice, and the column used is shown
def test_series_column_is_close_never_open(page, ids):
    analysis(page, ids, "describe", "ohlcv")
    assert page.input_value("[data-testid=analysis-column]") == "close"
    analysis(page, ids, "describe", "panel5")
    assert page.input_value("[data-testid=analysis-column]") == ""
    expect(page.locator("[data-testid=run]")).to_be_disabled()
    lab(page, ids, "ohlcv", "real")
    page.select_option("#sim-select", "paper_trading")
    expect(page.locator("[data-testid=sim-column]")).to_have_value("close")
    page.click("[data-testid=run-sim]")
    expect(page.locator("[data-testid=run-meta]")).to_contain_text("Column: close")


def test_pairs_tester_requires_two_legs(page, ids):
    lab(page, ids, "ohlcv", "real")
    page.select_option("#sim-select", "pairs_tester")
    expect(page.locator("[data-testid=sim-why]")).to_contain_text("two different columns")
    expect(page.locator("[data-testid=run-sim]")).to_be_disabled()
    lab(page, ids, "panel2", "real")
    page.select_option("#sim-select", "pairs_tester")
    expect(page.locator("[data-testid=sim-column]")).to_have_value("A")
    expect(page.locator("[data-testid=sim-column-x]")).to_have_value("B")


# UX-19 + typed requirements
def test_required_typed_inputs(page, ids):
    analysis(page, ids, "rb_trade_mc", "ohlcv")
    run_ok(page)
    analysis(page, ids, "rolling_beta", "panel5")
    expect(page.locator("[data-testid=run-why]")).to_contain_text("Benchmark")
    page.select_option("select[data-param=benchmark]", "A")
    run_ok(page)
    page.locator("[data-testid=column-list] input[value=E]").uncheck()  # UX-22
    expect(page.locator("[data-testid=stale]")).to_be_visible()
    page.select_option("#analysis-select", "pf_frontier")
    expect(page.locator("[data-testid=analysis-output] [data-testid=result]")).to_have_count(0)


def test_every_analysis_runs_from_default_state_or_says_what_is_missing(page, ids, server):
    metas = page.request.get(server + "api/analyses").json()
    pair = {"lead_lag", "granger", "kalman_hedge", "pairs_spread", "st_tail_dependence", "cointegration", "johansen_vecm"}
    need, failed = set(), []
    for a in metas:
        i, kind = a["id"], a["inputs"][0]["kind"]
        ds = "chain" if i.startswith("chain_") else "ohlcv" if (kind == "series" or i.startswith("rv_") or i == "microstructure") \
            else "panel2" if i in pair else "panel5"
        analysis(page, ids, i, ds)
        if page.is_disabled("[data-testid=run]"):
            assert page.inner_text("[data-testid=run-why]").strip(), i
            need.add(i)
            continue
        page.click("[data-testid=run]")
        page.locator("[data-testid=analysis-output] [data-testid=result], [data-testid=analysis-output] > [role=alert]").first.wait_for(timeout=120000)
        if page.locator("[data-testid=analysis-output] > [role=alert]").count():
            failed.append((i, page.inner_text("[data-testid=analysis-output] > [role=alert]")))
    assert not failed, failed
    assert need == {"rolling_beta", "pf_factor", "st_scenario", "factor_grs_fmb", "iv_gmm_reg", "macro_recession_rules"}


# UX-04
def test_progress_and_cancel(page, ids):
    analysis(page, ids, "describe", "ohlcv")
    held = []
    page.route("**/api/analyses/describe/run", lambda route: held.append(route))  # never answered
    page.click("[data-testid=run]")
    expect(page.locator("[data-testid=elapsed]")).to_be_visible()
    expect(page.locator("[data-testid=run]")).to_have_attribute("aria-busy", "true")
    page.click("[data-testid=cancel-run]")
    # the request never reached the server, so it cannot confirm: the page must not claim that the run was cancelled
    expect(page.locator("[data-testid=analysis-output] [role=alert]")).to_have_attribute("data-error-type", "NotCancelled")
    expect(page.locator("[data-testid=run]")).to_be_enabled()


# UX-05 / UX-06 / UX-14 / UX-16
def test_deep_links_empty_state_confirm_and_focus(page, ids, server):
    go(page, f"compare?ds={ids['panel2']}", "compare")
    expect(page.locator("[data-testid=status-dataset]")).to_have_text("panel2.csv")
    go(page, "chart?ds=ds_nope", "chart")
    expect(page.locator("[data-testid=ds-missing]")).to_contain_text("ds_nope")
    page.click("nav >> text=Data")
    expect(page.locator("main[data-page=data] h1")).to_be_focused()
    assert page.title().startswith("Data")
    before = page.locator("[data-testid=dataset-table] tbody tr").count()
    page.locator("[data-testid=delete-dataset]").first.click()
    page.click("[data-testid=confirm-no]")
    assert page.locator("[data-testid=dataset-table] tbody tr").count() == before
    page.route("**/api/state", lambda route: route.fulfill(json={"datasets": [], "providers": []}))
    go(page, "data")
    page.locator("[data-testid=empty-state] >> text=Upload a file").click()
    expect(page.locator("[data-testid=dropzone]")).to_be_focused()
    go(page, "analyses")
    page.locator("[data-testid=empty-state] >> text=Upload a file").click()
    expect(page.locator("[data-testid=dropzone]")).to_be_focused()


# UX-08 / UX-09 / UX-18
def test_forms_are_labelled_and_filtered(page, ids):
    analysis(page, ids, "volatility", "ohlcv")
    form = page.locator("section[aria-label='Run an analysis']")
    expect(form).to_contain_text("EWMA decay (lambda)")
    expect(form).to_contain_text("annualisation factor")
    lab(page, ids, "ohlcv", "strategy")
    f = page.locator("[data-testid=strategy-form]")
    expect(f.get_by_label("Fast SMA (bars)")).to_be_visible()
    expect(f.get_by_label("RSI period")).to_be_hidden()
    expect(f.get_by_label("Max leverage")).to_be_hidden()
    lab(page, ids, "ohlcv", "pure")
    expect(page.get_by_label("Seed")).to_have_count(1)


# UX-10 / UX-11 / UX-12 and CSP-safe export
def test_charts_and_numbers(page, ids, tmp_path):
    lab(page, ids, "ohlcv", "pure")
    page.select_option("#sim-select", "gbm")
    page.click("[data-testid=run-sim]")
    chart = page.locator("[data-testid=lab-output] [data-chart]").first
    expect(chart.locator("[data-axis=x]")).to_have_text("time")
    expect(chart.locator("[data-axis=y]")).to_contain_text("20 series")
    assert chart.locator("svg rect[height='3']").count() == 0  # no legend swatches for paths
    assert all(len(t) <= 6 for t in chart.locator("[data-xtick]").all_text_contents())
    with page.expect_download() as dl:
        chart.get_by_text("Export PNG").click()
    png = tmp_path / "c.png"
    dl.value.save_as(png)
    assert png.read_bytes()[:4] == b"\x89PNG"
    page.select_option("#sim-select", "option_payoff")
    page.click("[data-testid=run-sim]")
    expect(page.locator("[data-testid=lab-output] [data-mark=bar]")).to_have_count(1)
    lab(page, ids, "ohlcv", "strategy")
    page.click("[data-testid=run-strategy]")
    row = page.locator("[data-testid=strategy-result] tr", has_text="total return").first
    expect(row).to_contain_text("%", timeout=30000)
    assert page.locator("[data-testid=strategy-result] [data-chart=price]").get_attribute("data-view").startswith("0-")  # UX-23


# UX-17
def test_distant_overlay_does_not_flatten_price(page, ids):
    go(page, f"chart?ds={ids['crash']}", "chart")
    page.select_option("[data-testid=ind-select]", "vwap")
    page.click("[data-testid=ind-add]")
    expect(page.locator("[data-testid=readout]")).to_contain_text("(off scale)")
    page.click("[data-testid=ind-add]")  # UX-29
    expect(page.locator("[data-testid=ind-duplicate]")).to_be_visible()
    expect(page.locator("[data-testid=ind-list] li")).to_have_count(1)
    page.select_option("[data-testid=resample-rule]", "1mo")  # UX-20
    page.click("[data-testid=resample-go]")
    expect(page.locator("[data-testid=resample-done]")).to_be_visible()
    assert page.locator("[data-testid=chart-dataset] option").count() >= 6


# UX-15 / UX-16 / UX-25
def test_mobile_navigation_and_theme(browser, server, ids):
    ctx, pg = _open(browser, 390, 844)
    pg.base = server
    for route in ("data", "chart", "analyses", "compare"):
        go(pg, route)
        assert pg.evaluate("() => document.documentElement.scrollWidth <= innerWidth"), route
    expect(pg.locator(".nav-items a.navlink").first).to_be_hidden()
    pg.click("#menu-btn")
    for name in ("Data", "Chart", "Compare", "Layout", "Analyses", "Simulation Lab", "Saved", "About / Provenance", "Search", "Keys"):
        expect(pg.locator(".nav-items").get_by_text(name, exact=True)).to_be_in_viewport()
    expect(pg.locator("#theme-toggle")).to_have_text("Theme: System")
    pg.click("#theme-toggle")
    expect(pg.locator("#theme-toggle")).not_to_have_text("Theme: System")
    pg.click(".nav-items >> text=Saved")
    expect(pg.locator("main[data-page=saved]")).to_be_attached()
    expect(pg.locator(".nav-items a.navlink").first).to_be_hidden()
    ctx.close()
    assert not pg.problems, pg.problems
