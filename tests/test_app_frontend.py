"""Headless-Chromium tests of the static frontend against the contract MOCK (tests/app_frontend_mock_server.py).

The mock returns contract-shape fixtures only; screenshots taken here carry a visible TEST FIXTURE tag and are never market data.
Set AXIOM_SHOTS=1 to (re)write docs/figures/app_*_mock_fixture_*.png.
"""

from __future__ import annotations

import glob
import os
import pathlib
import re
import socket
import sys
import threading
import time

import pytest

pytest.importorskip("playwright")
uvicorn = pytest.importorskip("uvicorn")
from playwright.sync_api import sync_playwright  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from app_frontend_mock_server import STATIC, create_app  # noqa: E402

SHOTS = os.environ.get("AXIOM_SHOTS") == "1"
FIG = ROOT / "docs" / "figures"
CSV = b"date,alpha,beta\n2021-01-01,1.5,10\n2021-01-02,2.5,\n2021-01-03,2.0,12\n2021-01-04,3.5,13\n2021-01-05,3.0,14\n2021-01-06,4.5,15\n"
MARK = "SIMULATION - not market data"
REAL = "SIMULATED ON REAL DATA - no real orders"
CHART_SEL = "[data-chart], canvas, svg path[data-series]"


def _browser_exe():
    for pat in ("/opt/pw-browsers/chromium_headless_shell-*/*/chrome-headless-shell", "/opt/pw-browsers/chromium-*/chrome-linux64/chrome"):
        hits = sorted(glob.glob(pat))
        if hits:
            return hits[-1]
    return None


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
        try:
            b = p.chromium.launch(executable_path=exe, args=["--no-sandbox"]) if exe else p.chromium.launch()
        except Exception as e:  # pragma: no cover
            pytest.skip(f"no chromium available: {e}")
        yield b
        b.close()


@pytest.fixture
def page(browser, server):
    base, app = server
    app.state.S["datasets"].clear()
    app.state.S["keys"].clear()
    app.state.S["received_keys"].clear()
    ctx = browser.new_context(viewport={"width": 1280, "height": 900}, device_scale_factor=2, accept_downloads=True)
    pg = ctx.new_page()
    pg.base = base
    pg.errors = []
    pg.on("pageerror", lambda e: pg.errors.append(str(e)))
    yield pg
    ctx.close()
    assert not pg.errors, pg.errors


def go(pg, route):
    pg.goto(f"{pg.base}/#/{route}")
    pg.wait_for_function("document.getElementById('main').dataset.page || document.querySelector('.modal')")
    # providers without a key start collapsed
    pg.evaluate("document.querySelectorAll('details[data-provider]').forEach((d) => { d.open = true; })")


def upload_csv(pg, tmp_path, name="series.csv"):
    f = tmp_path / name
    f.write_bytes(CSV)
    go(pg, "data")
    pg.set_input_files("#file-input", str(f))
    pg.wait_for_selector("[data-testid=dataset-table]")


def ack(pg):
    pg.check("#ack-box")
    pg.click("#ack-continue")
    pg.wait_for_selector("[data-testid=sim-banner]")


def tag(pg):
    pg.evaluate(
        """() => { const d = document.createElement('div'); d.id='fixture-tag';
        d.textContent = 'TEST FIXTURE - mock contract fixture, not market data';
        d.style.cssText = 'position:fixed;right:8px;bottom:8px;z-index:99;background:#c00;color:#fff;font:700 12px monospace;padding:4px 8px;border-radius:4px';
        document.body.append(d); }"""
    )


# ---- static policy checks on the frontend sources -------------------------------------------------------------------
def test_static_sources_have_no_data():
    files = [p for p in STATIC.rglob("*") if p.is_file()]
    assert {p.suffix for p in files} <= {".html", ".css", ".js"}
    for p in files:
        txt = p.read_text()
        assert not re.search(r"\[\s*-?\d+(\.\d+)?\s*(,\s*-?\d+(\.\d+)?\s*){4,}\]", txt), p
        assert "fixture" not in p.name.lower() and "sample" not in p.name.lower()
        assert "https://" not in txt and "http://" not in txt.replace("http://www.w3.org/2000/svg", ""), p
        assert "localStorage.setItem(\"axiom.key" not in txt
    for p in STATIC.rglob("*.js"):
        assert "innerHTML" not in p.read_text(), f"{p} must not use innerHTML"


# ---- empty state ----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("route", ["data", "analyses", "about"])
def test_empty_state_has_no_charts(page, route):
    go(page, route)
    assert page.locator(CHART_SEL).count() == 0
    assert page.locator("[data-chart]").count() == 0
    if route != "about":
        assert page.get_by_text("Connect a provider").first.is_visible()
        assert page.get_by_text("Upload a file").first.is_visible()
    assert page.locator("main table tbody tr").count() == 0


def test_empty_lab_after_ack_has_no_chart(page):
    go(page, "lab")
    ack(page)
    assert page.locator(CHART_SEL).count() == 0
    page.click("[data-mode=real]")
    assert page.locator("[data-testid=empty-state]").is_visible()
    assert page.locator(CHART_SEL).count() == 0


# ---- simulation lab modal / watermark -------------------------------------------------------------------------------
def test_modal_blocks_lab_until_ack(page):
    go(page, "lab")
    modal = page.locator(".modal")
    assert modal.is_visible() and "NOT real market data" in modal.inner_text()
    assert "not real market data" in modal.inner_text().lower() and "no real orders" in modal.inner_text()
    assert page.locator("[data-testid=sim-banner]").count() == 0  # lab not rendered
    assert page.locator("#shell[inert]").count() == 1
    assert page.is_disabled("#ack-continue")
    page.keyboard.press("Escape")
    assert modal.is_visible()
    page.check("#ack-box")
    assert not page.is_disabled("#ack-continue")
    page.click("#ack-continue")
    assert page.locator(".modal").count() == 0
    assert MARK in page.locator("[data-testid=sim-banner]").inner_text()
    # navigating away and back in the same session does not re-prompt; a fresh session does
    go(page, "about")
    go(page, "lab")
    page.wait_for_selector("[data-testid=sim-banner]")
    assert page.locator(".modal").count() == 0


def test_modal_shows_again_in_new_session(browser, server):
    base, _ = server
    ctx = browser.new_context()
    pg = ctx.new_page()
    pg.goto(f"{base}/#/lab")
    pg.wait_for_selector(".modal")
    ctx.close()


def test_pure_sim_watermark_and_exports(page, tmp_path):
    go(page, "lab")
    ack(page)
    page.click("[data-testid=run-sim]")
    page.wait_for_selector("[data-testid=lab-output] svg path[data-series]")
    charts = page.locator("[data-chart]")
    assert charts.count() >= 1
    for i in range(charts.count()):
        wm = charts.nth(i).locator("svg [data-watermark] text")
        assert wm.count() >= 2
        assert MARK in charts.nth(i).locator("svg").inner_html()
        assert charts.nth(i).get_attribute("data-watermarked") == "true"
    assert REAL not in page.locator("[data-testid=lab-output]").inner_html()
    assert "SIMULATION - not market data" in page.locator("[data-testid=result-banner]").inner_text()
    with page.expect_download() as dl:
        page.click("text=Export SVG")
    p = tmp_path / "x.svg"
    dl.value.save_as(p)
    svg = p.read_text()
    assert MARK in svg and "data-watermark" in svg and dl.value.suggested_filename.startswith("SIMULATION_")
    with page.expect_download() as dl:
        page.click("text=Export PNG")
    png = tmp_path / "x.png"
    dl.value.save_as(png)
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and png.stat().st_size > 2000
    assert page.locator("[data-testid=lab-output] details[data-testid=provenance]").count() == 1


def test_real_data_sim_has_both_watermarks(page, tmp_path):
    upload_csv(page, tmp_path)
    go(page, "lab")
    ack(page)
    page.click("[data-mode=real]")
    assert "series.csv" in page.locator("[data-testid=data-panel]").inner_text()
    page.select_option("[data-testid=sim-column]", "alpha")
    page.click("[data-testid=run-sim]")
    page.wait_for_selector("[data-testid=lab-output] svg path[data-series]")
    html = page.locator("[data-testid=lab-output] svg").first.inner_html()
    assert MARK in html and REAL in html
    assert "no real orders" in page.locator("[data-testid=result-banner]").inner_text()
    with page.expect_download() as dl:
        page.click("text=Export SVG")
    p = tmp_path / "r.svg"
    dl.value.save_as(p)
    assert REAL in p.read_text() and MARK in p.read_text()


# ---- keys -----------------------------------------------------------------------------------------------------------
def test_key_cleared_and_never_stored(page, server):
    _, app = server
    go(page, "data")
    card = page.locator("[data-provider=fred]")
    assert page.locator("[data-provider=fred] input[type=password]").count() == 1
    secret = "unit-test-key-9"
    card.locator("input[type=password]").fill(secret)
    card.get_by_text("Save key").click()
    page.wait_for_selector("[data-provider=fred] [data-testid=key-status].ok")
    assert app.state.S["received_keys"] == [secret]
    assert page.locator("[data-provider=fred] input[type=password]").count() == 0
    html = page.content()
    assert secret not in html
    assert secret not in page.evaluate("JSON.stringify([localStorage, sessionStorage, document.cookie, location.href])")
    assert page.evaluate("Object.keys(localStorage).join(',')") == ""
    # the server is told once; removing works
    card.get_by_text("Remove key").click()
    page.click("[data-testid=confirm-yes]")
    page.wait_for_selector("[data-provider=fred] input[type=password]")


def test_errors_shown_verbatim(page, tmp_path):
    go(page, "data")
    card = page.locator("[data-provider=tiingo]")
    card.locator("input[placeholder*='symbol']").fill("ABC")
    card.get_by_role("button", name="Fetch").click()
    err = card.locator("[role=alert]")
    err.wait_for()
    assert err.inner_text() == "MissingApiKeyError: TIINGO_API_KEY is not set; no request was made"
    card.locator("input[type=password]").fill("k1")
    card.get_by_text("Save key").click()
    page.wait_for_selector("[data-provider=tiingo] [data-testid=key-status].ok")
    card = page.locator("[data-provider=tiingo]")
    card.locator("input[placeholder*='symbol']").fill("FAIL")
    card.get_by_role("button", name="Fetch").click()
    err = card.locator("[role=alert]")
    err.wait_for()
    # markup in the message is displayed as text, not interpreted
    assert err.inner_text() == "ProviderRequestError: tiingo: HTTP 503 from upstream (timeout) <b>raw</b>"
    assert err.locator("b").count() == 0
    bad = tmp_path / "x.txt"
    bad.write_text("nope")
    page.set_input_files("#file-input", str(bad))
    e2 = page.locator("section[aria-label=Upload] [role=alert]")
    e2.wait_for()
    assert e2.inner_text() == "UploadError: unsupported file type: x.txt"
    assert page.locator("[data-testid=dataset-table]").count() == 0


def test_analysis_409_error_verbatim(page, server, tmp_path):
    _, app = server
    upload_csv(page, tmp_path)
    go(page, "analyses")
    page.wait_for_selector("[data-testid=run]")
    page.select_option("[data-testid=analysis-column]", "alpha")
    app.state.S["datasets"].clear()  # data vanishes server-side after page load
    page.click("[data-testid=run]")
    page.wait_for_selector("[data-testid=analysis-output] [role=alert]")
    assert page.locator("[data-testid=analysis-output] [role=alert]").inner_text() == "NoDataError: no datasets loaded"


# ---- end-to-end data / analysis flow --------------------------------------------------------------------------------
def test_upload_view_analyse(page, tmp_path):
    upload_csv(page, tmp_path)
    row = page.locator("[data-testid=dataset-table] tbody tr")
    assert row.count() == 1
    txt = row.inner_text()
    assert "series.csv" in txt and "sha " in txt and "transformation" in txt
    assert page.locator("[data-testid=flash]").inner_text().startswith("Uploaded series.csv")
    row.get_by_text("View raw").click()
    page.wait_for_selector("[data-testid=raw-table]")
    assert page.locator("[data-testid=raw-table] td.na").count() == 1  # the missing cell stays missing (NA)
    go(page, "analyses")
    page.wait_for_selector("[data-testid=run]")
    page.select_option("[data-testid=analysis-column]", "alpha")
    page.click("[data-testid=run]")
    page.wait_for_selector("[data-testid=analysis-output] [data-chart]")
    out = page.locator("[data-testid=analysis-output]")
    assert out.locator("table").count() == 1
    prov = out.locator("[data-testid=provenance]").inner_text()
    assert "series.csv" in prov and "code_version" in prov and "sha256" in prov and "window" in prov
    assert out.locator("[data-watermark]").count() == 0  # analyses are not simulations
    # hover tooltip shows values from the response
    out.locator("svg").first.hover()  # retries if the chart is redrawn while we reach for it
    assert out.locator(".chart-tip").is_visible()


def test_provider_fetch_shows_provenance_badge(page):
    go(page, "data")
    card = page.locator("[data-provider=fred]")
    card.locator("input[type=password]").fill("k2")
    card.get_by_text("Save key").click()
    page.wait_for_selector("[data-provider=fred] [data-testid=key-status].ok")
    card = page.locator("[data-provider=fred]")
    card.locator("input[placeholder*='symbol']").fill("ABC")
    card.get_by_role("button", name="Fetch").click()
    page.wait_for_selector("[data-testid=dataset-table]")
    t = page.locator("[data-testid=dataset-table]").inner_text()
    assert "fred" in t and "mock/series" in t and "sha " in t


# ---- keyboard / layout ----------------------------------------------------------------------------------------------
def test_keyboard_reaches_nav_and_toggle(page):
    go(page, "data")
    page.keyboard.press("Tab")
    assert page.evaluate("document.activeElement.classList.contains('navlink')")
    page.click("#theme-toggle")
    first = page.evaluate("document.documentElement.getAttribute('data-theme')")
    page.click("#theme-toggle")
    assert page.evaluate("document.documentElement.getAttribute('data-theme')") != first


@pytest.mark.parametrize("width,height", [(390, 844), (1280, 900)])
def test_layout_and_screenshots(browser, server, tmp_path, width, height):
    base, app = server
    app.state.S["datasets"].clear()
    app.state.S["keys"].clear()
    ctx = browser.new_context(viewport={"width": width, "height": height}, device_scale_factor=2, color_scheme="dark")
    pg = ctx.new_page()
    pg.base = base
    out = FIG if SHOTS else tmp_path
    if SHOTS:
        out.mkdir(exist_ok=True)

    def shot(name, full=True):
        # No horizontal page scroll at this width.
        assert pg.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"), (name, width)
        tag(pg)
        pg.screenshot(path=str(out / f"app_{name}_mock_fixture_{width}.png"), full_page=full)
        pg.evaluate("document.getElementById('fixture-tag').remove()")

    go(pg, "data")
    shot("data_empty")
    f = tmp_path / "series.csv"
    f.write_bytes(CSV)
    pg.set_input_files("#file-input", str(f))
    pg.wait_for_selector("[data-testid=dataset-table]")
    pg.locator("[data-testid=dataset-table]").get_by_text("View raw").click()
    pg.wait_for_selector("[data-testid=raw-table]")
    shot("data_loaded")
    go(pg, "analyses")
    pg.wait_for_selector("[data-testid=run]")
    pg.select_option("[data-testid=analysis-column]", "alpha")
    pg.click("[data-testid=run]")
    pg.wait_for_selector("[data-testid=analysis-output] [data-chart]")
    shot("analyses")
    go(pg, "lab")
    pg.wait_for_selector(".modal")
    shot("lab_modal", full=False)
    ack(pg)
    pg.click("[data-mode=real]")
    pg.select_option("[data-testid=sim-column]", "alpha")
    pg.click("[data-testid=run-sim]")
    pg.wait_for_selector("[data-testid=lab-output] svg path[data-series]")
    shot("lab_real_data")
    go(pg, "about")
    shot("about")
    pg.emulate_media(color_scheme="light")
    go(pg, "lab")
    pg.wait_for_selector("[data-testid=sim-banner]")
    pg.click("[data-mode=pure]")
    pg.click("[data-testid=run-sim]")
    pg.wait_for_selector("[data-testid=lab-output] svg path[data-series]")
    shot("lab_pure_light")
    ctx.close()
