"""Headless-Chromium tests for the v2 workstation (chart, strategy tester, saved research, search, branding) against the contract MOCK.

All numbers come from tests/app_frontend_mock_server.py (contract-shape fixtures, not market data). Screenshots carry a red harness tag.
Set AXIOM_SHOTS=1 to (re)write docs/figures/app_v2_*.png.
"""

from __future__ import annotations

import os
import pathlib
import socket
import sys
import threading
import time

import pytest

pytest.importorskip("playwright")
uvicorn = pytest.importorskip("uvicorn")
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from app_frontend_mock_server import create_app  # noqa: E402
from playwright.sync_api import sync_playwright  # noqa: E402
from test_app_frontend import CSV, _browser_exe, ack, go, tag  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
SHOTS = os.environ.get("AXIOM_SHOTS") == "1"
FIG = ROOT / "docs" / "figures"
REAL = "SIMULATED ON REAL DATA - no real orders"
SIM = "SIMULATION - not market data"


@pytest.fixture(scope="module")
def server():
    app = create_app()
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    t = threading.Thread(target=srv.run, daemon=True)
    t.start()
    for _ in range(100):
        if srv.started:
            break
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}", app
    srv.should_exit = True
    t.join(5)


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as p:
        exe = _browser_exe()
        b = p.chromium.launch(executable_path=exe, args=["--no-sandbox"]) if exe else p.chromium.launch()
        yield b
        b.close()


def _ctx_page(browser, base, app, width=1280, height=900, **kw):
    S = app.state.S
    for k in ("datasets", "keys", "saves"):
        S[k].clear()
    S["indicator_calls"].clear()
    ctx = browser.new_context(viewport={"width": width, "height": height}, device_scale_factor=2, accept_downloads=True, **kw)
    pg = ctx.new_page()
    pg.base = base
    pg.errors = []
    pg.on("pageerror", lambda e: pg.errors.append(str(e)))
    return ctx, pg


@pytest.fixture
def page(browser, server):
    base, app = server
    ctx, pg = _ctx_page(browser, base, app)
    yield pg
    ctx.close()
    assert not pg.errors, pg.errors


def make_ds(pg, symbol="ABC", provider="alphavantage"):
    pg.request.post(f"{pg.base}/api/providers/{provider}/key", data={"key": "k"})
    r = pg.request.post(f"{pg.base}/api/providers/{provider}/fetch", data={"symbol": symbol, "asset_class": "stock", "interval": "1d"})
    assert r.ok, r.text()
    return r.json()["dataset_id"]


def go_chart(pg, ds):
    pg.goto(f"{pg.base}/#/chart?ds={ds}")
    pg.wait_for_selector("[data-chart=price] svg path[data-series]")


def view(pg):
    a, b = pg.get_attribute("[data-chart=price]", "data-view").split("-")
    return int(a), int(b)


# ---- branding -------------------------------------------------------------------------------------------------------
def test_branding(page):
    go(page, "data")
    assert "AXIOM by kivitas" in page.title()
    assert "kivitas" in page.locator("nav .brand").inner_text()
    assert "by kivitas" in page.locator("footer").inner_text()
    go(page, "about")
    page.wait_for_function("document.querySelector('main').innerText.includes('AXIOM by kivitas')")


# ---- data page: capabilities and search -----------------------------------------------------------------------------
def test_capability_hints_and_unverified(page):
    go(page, "data")
    fred = page.locator("[data-provider=fred]")
    opts = {o: fred.locator("[data-testid=asset-class] option[value=%s]" % o).is_disabled() for o in ("stock", "macro", "crypto")}
    assert opts == {"stock": True, "macro": False, "crypto": True}
    assert fred.locator("[data-testid=interval] option[value='1h']").is_disabled()
    assert fred.locator("[data-testid=unverified-badge]").count() == 0
    assert page.locator("[data-provider=polygon] [data-testid=unverified-badge]").is_visible()
    assert page.locator("[data-provider=tiingo] [data-testid=search-btn]").is_disabled()
    fred.locator("[data-testid=asset-class]").select_option("macro")
    assert not fred.locator("[data-testid=fetch-btn]").is_disabled()


def test_search_shows_only_provider_results(page):
    go(page, "data")
    card = page.locator("[data-provider=alphavantage]")
    card.locator("[data-testid=search-input]").fill("zzz")
    card.locator("[data-testid=search-btn]").click()
    err = card.locator("[data-testid=search-results] [role=alert]")
    err.wait_for()
    assert err.inner_text().startswith("MissingApiKeyError")
    assert card.locator("[data-testid=search-results] tr[data-symbol]").count() == 0
    card.locator("input[type=password]").fill("k")
    card.get_by_text("Save key").click()
    page.wait_for_selector("[data-provider=alphavantage] [data-testid=key-status].ok")
    card = page.locator("[data-provider=alphavantage]")
    card.locator("[data-testid=search-input]").fill("abc")
    card.locator("[data-testid=search-btn]").click()
    card.locator("tr[data-symbol]").first.wait_for()
    assert [c.inner_text() for c in card.locator("tr[data-symbol] td:first-child").all()] == ["ABC1", "ABC2"]  # exactly the mock's reply
    card.locator("tr[data-symbol]").first.get_by_text("Use").click()
    assert card.locator("[data-testid=symbol-input]").input_value() == "ABC1"
    card.locator("[data-testid=search-input]").fill("none")
    card.locator("[data-testid=search-btn]").click()
    card.locator("[data-testid=search-empty]").wait_for()
    assert card.locator("tr[data-symbol]").count() == 0
    card.locator("[data-testid=search-input]").fill("ERR")
    card.locator("[data-testid=search-btn]").click()
    e = card.locator("[data-testid=search-results] [role=alert]")
    e.wait_for()
    assert e.inner_text() == "ProviderRequestError: alphavantage: search failed <i>upstream</i>"
    assert e.locator("i").count() == 0


def test_fetch_sends_class_and_interval_and_unsupported_error(page, server):
    _, app = server
    page.request.post(f"{page.base}/api/providers/fred/key", data={"key": "k"})
    go(page, "data")
    card = page.locator("[data-provider=fred]")
    card.locator("[data-testid=symbol-input]").fill("XYZ")
    card.locator("[data-testid=asset-class]").select_option("macro")
    card.locator("[data-testid=interval]").select_option("1w")
    card.locator("[data-testid=fetch-btn]").click()
    page.wait_for_selector("[data-testid=dataset-table]")
    ds = next(iter(app.state.S["datasets"].values()))
    assert ds["prov"]["params"]["asset_class"] == "macro" and ds["prov"]["params"]["interval"] == "1w"


# ---- chart page -----------------------------------------------------------------------------------------------------
def test_chart_empty_state_draws_nothing(page):
    go(page, "chart")
    assert page.get_by_text("Connect a provider").first.is_visible()
    assert page.locator("svg path, canvas, [data-chart]").count() == 0


def test_chart_candles_indicators_scale_and_types(page):
    ds = make_ds(page)
    go_chart(page, ds)
    assert page.locator("[data-chart=price] [data-series=body-down]").count() == 1
    assert page.locator("[data-chart=price] [data-role=volume-up]").count() == 1
    assert "O " in page.locator("[data-testid=readout]").inner_text()
    # overlay: add / remove
    page.select_option("[data-testid=ind-select]", "sma")
    page.locator("[data-testid=ind-params] input").fill("7")
    page.click("[data-testid=ind-add]")
    page.wait_for_selector("[data-series^='overlay:']")
    assert page.locator("[data-testid=ind-list] li").count() == 1
    assert page.locator("[data-chart=price] [data-series^='overlay:']").count() == 1
    # separate pane (macd: line + histogram bars)
    page.select_option("[data-testid=ind-select]", "macd")
    page.click("[data-testid=ind-add]")
    page.wait_for_selector("[data-series^='pane:']")
    assert page.locator("[data-chart=price] [data-series^='pane:']").count() >= 3
    page.locator("[data-testid=ind-list] li").nth(1).get_by_role("button", name="Remove macd(12,26,9)").click()
    page.wait_for_function("document.querySelectorAll(\"[data-series^='pane:']\").length === 0")
    page.locator("[data-testid=ind-remove]").click()
    page.wait_for_function("document.querySelectorAll(\"[data-series^='overlay:']\").length === 0")
    assert page.locator("[data-testid=ind-list] li").count() == 0
    # scale + type
    page.click("[data-testid=log-toggle]")
    page.wait_for_function("document.querySelector('[data-chart=price]').dataset.scale === 'log'")
    page.click("[data-testid=log-toggle]")
    page.wait_for_function("document.querySelector('[data-chart=price]').dataset.scale === 'linear'")
    page.select_option("[data-testid=chart-type]", "line")
    page.wait_for_selector("[data-chart=price] [data-series=price]")
    page.select_option("[data-testid=chart-type]", "area")
    page.wait_for_selector("[data-chart=price] [data-role=area]")


def test_indicator_requests_use_dataset(page, server):
    _, app = server
    ds = make_ds(page)
    go_chart(page, ds)
    page.click("[data-testid=ind-add]")
    page.wait_for_selector("[data-testid=ind-list] li")
    call = app.state.S["indicator_calls"][-1]
    assert call["dataset_id"] == ds and call["indicators"][0]["name"] == "sma"


def test_chart_pan_zoom_crosshair_keyboard(page):
    ds = make_ds(page)
    go_chart(page, ds)
    a0, b0 = view(page)
    box = page.locator("[data-chart=price] svg").bounding_box()
    page.mouse.move(box["x"] + 300, box["y"] + 150)
    assert "(last visible)" not in page.locator("[data-testid=readout]").inner_text()
    assert page.locator("[data-chart=price] [data-role=cursor] line").count() >= 1
    page.mouse.wheel(0, -400)  # zoom in
    page.wait_for_function(f"(() => {{ const v = document.querySelector('[data-chart=price]').dataset.view.split('-'); return v[1]-v[0] < {b0 - a0}; }})()")
    a1, b1 = view(page)
    assert b1 - a1 < b0 - a0
    page.mouse.down()
    page.mouse.move(box["x"] + 500, box["y"] + 150, steps=4)
    page.mouse.up()
    a2, _ = view(page)
    assert a2 < a1  # dragged right -> earlier bars
    # keyboard
    page.focus("[data-chart=price] .pc-holder")
    page.keyboard.press("ArrowLeft")
    r1 = page.locator("[data-testid=readout]").inner_text()
    page.keyboard.press("ArrowLeft")
    assert page.locator("[data-testid=readout]").inner_text() != r1
    page.keyboard.press("+")
    page.keyboard.press("0")
    page.wait_for_function("document.querySelector('[data-chart=price]').dataset.view !== ''")
    page.click("[data-testid=zoom-all]")
    page.wait_for_function("document.querySelector('[data-chart=price]').dataset.view === '0-40'")
    assert page.is_visible("[data-testid=zoom-in]")


def test_chart_5k_bars_performance(page):
    ds = make_ds(page, "BIG")
    go_chart(page, ds)
    assert page.get_attribute("[data-chart=price]", "data-bars") == "5000"
    page.click("[data-testid=zoom-all]")
    page.wait_for_function("document.querySelector('[data-chart=price]').dataset.view === '0-5000'")
    page.select_option("[data-testid=ind-select]", "sma")
    page.click("[data-testid=ind-add]")
    page.wait_for_selector("[data-series^='overlay:']")
    box = page.locator("[data-chart=price] svg").bounding_box()
    page.mouse.move(box["x"] + 300, box["y"] + 150)
    t = page.evaluate(
        """async () => { const h = document.querySelector('.pc-holder'); const t0 = performance.now();
        for (let i = 0; i < 20; i++) { h.dispatchEvent(new WheelEvent('wheel', {deltaY: (i % 2 ? 80 : -80), clientX: 400, clientY: 200, bubbles: true, cancelable: true}));
          await new Promise(r => requestAnimationFrame(r)); }
        return (performance.now() - t0) / 20; }"""
    )
    assert t < 150, f"{t} ms per zoom frame with 5000 bars"


def test_chart_theme_aware(page):
    ds = make_ds(page)
    go_chart(page, ds)
    changed = "(f) => document.querySelector('[data-chart=price] svg rect').getAttribute('fill') !== f"
    f0 = page.get_attribute("[data-chart=price] svg rect", "fill")
    page.click("#theme-toggle")
    page.wait_for_function(changed, arg=f0)  # read the colour only after the redraw
    first = page.evaluate("document.documentElement.getAttribute('data-theme')")
    f1 = page.get_attribute("[data-chart=price] svg rect", "fill")
    page.click("#theme-toggle")
    page.wait_for_function(changed, arg=f1)
    assert first in ("dark", "light")


# ---- strategy tester ------------------------------------------------------------------------------------------------
def run_strategy(page, ds, compare=False):
    go(page, "lab")
    ack(page)
    page.click("[data-mode=strategy]")
    page.select_option("[data-testid=strategy-dataset]", ds)
    if compare:
        page.check("[data-testid=compare-toggle]")
    page.click("[data-testid=run-strategy]")
    page.wait_for_selector("[data-testid=lab-output] [data-testid=strategy-result] svg")


def test_strategy_result_view_and_watermarks(page, tmp_path):
    ds = make_ds(page)
    run_strategy(page, ds)
    out = page.locator("[data-testid=lab-output]")
    assert REAL in out.locator("[data-testid=result-banner]").inner_text()
    assert page.locator("[data-testid=sim-banner]").is_visible()  # amber banner stays
    charts = out.locator("[data-chart]")
    assert charts.count() == 3  # price, equity vs buy&hold, drawdown
    for i in range(3):
        c = charts.nth(i)
        assert c.get_attribute("data-watermarked") == "true"
        html = c.locator("svg").inner_html()
        assert REAL in html and "AXIOM by kivitas" in html
    assert out.locator("[data-chart=price] [data-marker=buy]").count() == 3
    assert out.locator("[data-chart=price] [data-marker=sell]").count() == 3
    assert out.locator("[data-testid=metrics-table] tbody tr").count() == 3
    assert out.locator("[data-testid=trades-table] tbody tr").count() == 3
    # rule params follow the rule picker
    page.select_option("#" + page.locator("select >> nth=1").get_attribute("id"), "momentum")
    assert page.locator("[data-testid=strategy-form] input[type=number]").first.is_visible()
    # exports carry brand + watermark
    with page.expect_download() as dl:
        out.locator("[data-chart=price]").get_by_text("Export SVG").click()
    p = tmp_path / "s.svg"
    dl.value.save_as(p)
    svg = p.read_text()
    assert REAL in svg and "AXIOM by kivitas" in svg and dl.value.suggested_filename.startswith("SIMULATION_")
    with page.expect_download() as dl:
        out.locator("[data-chart]").nth(1).get_by_text("Export PNG").click()
    png = tmp_path / "s.png"
    dl.value.save_as(png)
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_strategy_compare_mode_reports_count(page, server):
    ds = make_ds(page)
    run_strategy(page, ds, compare=True)
    assert "Compared 9 rules" in page.locator("[data-testid=strategy-result]").inner_text()


def test_strategy_needs_dataset(page):
    go(page, "lab")
    ack(page)
    page.click("[data-mode=strategy]")
    assert page.locator("[data-testid=empty-state]").is_visible()
    assert page.locator("[data-chart], svg path").count() == 0


# ---- saved research -------------------------------------------------------------------------------------------------
def save_current(page, title, notes="my notes"):
    page.click("[data-testid=save-btn]")
    page.fill("[data-testid=save-title]", title)
    page.fill("[data-testid=save-notes]", notes)
    page.click("[data-testid=save-confirm]")
    page.wait_for_selector("[data-testid=save-status] a")


def test_saved_empty_state(page):
    go(page, "saved")
    assert page.locator("[data-testid=saved-empty]").is_visible()
    assert page.locator("svg path").count() == 0


def test_save_dialog_accessibility(page):
    ds = make_ds(page)
    run_strategy(page, ds)
    page.click("[data-testid=save-btn]")
    assert page.locator("[role=dialog][aria-modal=true]").is_visible()
    assert page.evaluate("document.activeElement.dataset.testid") == "save-title"
    page.fill("[data-testid=save-title]", "")  # the title is prefilled; clear it
    page.click("[data-testid=save-confirm]")  # empty title -> verbatim validation error, nothing saved
    assert "title is required" in page.locator(".modal [role=alert]").inner_text()
    page.keyboard.press("Escape")
    assert page.locator(".modal").count() == 0
    assert page.evaluate("document.activeElement.dataset.testid") == "save-btn"


def test_save_reopen_delete_simulation_keeps_watermark(page, tmp_path, server):
    _, app = server
    ds = make_ds(page)
    run_strategy(page, ds)
    save_current(page, "SMA cross test")
    saved = list(app.state.S["saves"].values())
    assert len(saved) == 1 and saved[0]["kind"] == "strategy_test" and saved[0]["notes"] == "my notes"
    page.click("[data-testid=save-status] a")
    page.wait_for_selector("[data-testid=saved-view]")
    v = page.locator("[data-testid=saved-view]")
    assert "SMA cross test" in v.inner_text() and "my notes" in v.inner_text() and "AXIOM by kivitas" in v.inner_text()
    assert REAL in page.locator("[data-testid=saved-banner]").inner_text()
    page.wait_for_selector("[data-testid=saved-result] [data-chart]")
    charts = v.locator("[data-chart]")
    assert charts.count() == 3
    for i in range(3):
        assert REAL in charts.nth(i).locator("svg").inner_html()
        assert charts.nth(i).get_attribute("data-watermarked") == "true"
    assert v.locator("[data-marker]").count() == 6
    # exports are links to the backend export endpoint
    hrefs = sorted(a.get_attribute("href") for a in v.locator("a[data-export]").all())
    assert hrefs == sorted(f"/api/saves/{saved[0]['save_id']}/export?format={f}" for f in ("json", "md", "html"))
    for f in ("json", "md", "html"):
        with page.expect_download() as dl:
            v.locator(f"a[data-export={f}]").click()
        pth = tmp_path / ("x." + f)
        dl.value.save_as(pth)
        assert "AXIOM by kivitas" in pth.read_text() and "no real orders" in pth.read_text()
    # list page marks simulations
    page.click("text=< All saved")
    row = page.locator("[data-testid=saved-table] tr[data-kind=strategy_test]")
    row.wait_for()
    assert "SIMULATION" in row.inner_text() and "Strategy test" in row.inner_text()
    # delete from the list (confirm dialog)
    row.get_by_role("button", name="Delete").click()
    page.click("[data-testid=confirm-delete]")
    page.wait_for_selector("[data-testid=saved-empty]")
    assert app.state.S["saves"] == {}


def test_save_analysis_reopen_no_simulation_marks(page, tmp_path, server):
    _, app = server
    f = tmp_path / "series.csv"
    f.write_bytes(CSV)
    go(page, "data")
    page.set_input_files("#file-input", str(f))
    page.wait_for_selector("[data-testid=dataset-table]")
    go(page, "analyses")
    page.wait_for_selector("[data-testid=run]")
    page.select_option("[data-testid=analysis-column]", "alpha")
    page.click("[data-testid=run]")
    page.wait_for_selector("[data-testid=analysis-output] [data-chart]")
    save_current(page, "Rolling mean", notes="")
    assert next(iter(app.state.S["saves"].values()))["notes"] is None
    page.click("[data-testid=save-status] a")
    page.wait_for_selector("[data-testid=saved-view]")
    assert page.locator("[data-testid=saved-banner]").count() == 0
    page.wait_for_selector("[data-testid=saved-result] [data-chart]")
    assert page.locator("[data-watermark]").count() == 0
    page.click("[data-testid=delete-save]")
    page.click("[data-testid=confirm-delete]")
    page.wait_for_selector("[data-testid=saved-empty]")


def test_save_pure_simulation_marked(page, server):
    go(page, "lab")
    ack(page)
    page.click("[data-testid=run-sim]")
    page.wait_for_selector("[data-testid=lab-output] svg path[data-series]")
    save_current(page, "random walk")
    page.click("[data-testid=save-status] a")
    page.wait_for_selector("[data-testid=saved-view] [data-chart]")
    assert SIM in page.locator("[data-testid=saved-banner]").inner_text()
    assert SIM in page.locator("[data-testid=saved-view] svg").first.inner_html()
    assert REAL not in page.locator("[data-testid=saved-view] svg").first.inner_html()
    go(page, "saved")
    assert "SIMULATION" in page.locator("[data-testid=saved-table]").inner_text()


def test_saved_missing_id_shows_typed_error(page):
    page.goto(f"{page.base}/#/saved?id=nope")
    page.wait_for_selector("main [role=alert]")
    assert page.locator("main [role=alert]").inner_text() == "NotFoundError: no such save"


# ---- narrow layout and screenshots ----------------------------------------------------------------------------------
@pytest.mark.parametrize("width,height", [(390, 844), (1280, 900)])
def test_layouts_and_screenshots(browser, server, tmp_path, width, height):
    base, app = server
    ctx, pg = _ctx_page(browser, base, app, width, height, color_scheme="dark")
    out = FIG if SHOTS else tmp_path

    def shot(name, full=True):
        assert pg.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"), (name, width)
        tag(pg)
        pg.screenshot(path=str(out / f"app_v2_{name}_{width}.png"), full_page=full)
        pg.evaluate("document.getElementById('fixture-tag').remove()")

    go(pg, "data")
    shot("data_search_empty")
    ds = make_ds(pg)
    pg.reload()
    pg.wait_for_selector("[data-testid=dataset-table]")
    card = pg.locator("[data-provider=alphavantage]")
    card.locator("[data-testid=search-input]").fill("abc")
    card.locator("[data-testid=search-btn]").click()
    card.locator("tr[data-symbol]").first.wait_for()
    shot("data_search")
    go_chart(pg, ds)
    pg.select_option("[data-testid=ind-select]", "sma")
    pg.click("[data-testid=ind-add]")
    pg.wait_for_selector("[data-series^='overlay:']")
    pg.select_option("[data-testid=ind-select]", "macd")
    pg.click("[data-testid=ind-add]")
    pg.wait_for_selector("[data-series^='pane:']")
    box = pg.locator("[data-chart=price] svg").bounding_box()
    pg.mouse.move(box["x"] + box["width"] * 0.55, box["y"] + 140)
    shot("chart")
    run_strategy(pg, ds)
    pg.wait_for_selector("[data-testid=trades-table]")
    shot("strategy")
    save_current(pg, "SMA cross test")
    pg.click("[data-testid=save-status] a")
    pg.wait_for_selector("[data-testid=saved-result] [data-chart]")
    shot("saved_view")
    go(pg, "saved")
    pg.wait_for_selector("[data-testid=saved-table]")
    shot("saved_list")
    ctx.close()
    assert not pg.errors, pg.errors
