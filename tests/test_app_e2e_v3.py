"""End-to-end (REAL backend + real static frontend, headless Chromium) for the v3 workstation features: drawing tools with persistence,
resample, compare, layout, replay + manual paper trading, watchlists, reports, command palette and status bar.

Every price series is a seeded-RNG TEST FILE generated inside this test and uploaded like a user would; it is not market data and is
never presented as such. AXIOM_SHOTS=1 writes docs/figures/app_v3_realserver_testfile_*.png (caption: uploaded RNG test file).
"""

from __future__ import annotations

import glob
import json
import os
import pathlib
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

import numpy as np
import pandas as pd
import pytest

playwright_sync = pytest.importorskip("playwright.sync_api")
_EXE = (sorted(glob.glob("/opt/pw-browsers/chromium_headless_shell-*/*/chrome-headless-shell"))
        or sorted(glob.glob("/opt/pw-browsers/chromium-*/chrome-linux*/chrome")))


def _chromium_available() -> bool:
    if _EXE:
        return True
    with playwright_sync.sync_playwright() as p:  # fall back to the browser installed by `playwright install`
        return os.path.exists(p.chromium.executable_path)


pytestmark = pytest.mark.skipif(not os.environ.get("AXIOM_REQUIRE_BROWSER") and not _chromium_available(),
                                reason="no chromium available")
ROOT = pathlib.Path(__file__).resolve().parents[1]
FIG = ROOT / "docs" / "figures"
SHOTS = os.environ.get("AXIOM_SHOTS") == "1"
# bypass_csp: wait_for_function needs eval. The CSP itself is enforced in test_overhaul_backend_browser.py.
REAL = "SIMULATED ON REAL DATA - no real orders"


def make_csv(path, n=420, seed=7, start="2022-01-03", freq="B"):
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.012, n)))
    o = np.r_[c[0], c[:-1]] * (1 + rng.normal(0, 0.002, n))
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.004, n)))
    lo = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.004, n)))
    df = pd.DataFrame({"date": pd.date_range(start, periods=n, freq=freq), "open": o, "high": h, "low": lo, "close": c,
                       "volume": rng.integers(100000, 1000000, n)})
    df.to_csv(path, index=False)
    return df


@pytest.fixture(scope="module")
def server():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    home = tempfile.mkdtemp(prefix="axiom_home_v3_")
    proc = subprocess.Popen([sys.executable, "-m", "axiom.app", "--port", str(port)], cwd=ROOT, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, env={**os.environ, "AXIOM_HOME": home})
    for _ in range(100):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=1)
            break
        except OSError:
            time.sleep(0.2)
    else:
        proc.kill()
        pytest.fail("server did not start")
    yield f"http://127.0.0.1:{port}/", home
    proc.terminate()
    proc.wait(timeout=10)


def shot(pg, name):
    if SHOTS:
        FIG.mkdir(exist_ok=True)
        pg.screenshot(path=str(FIG / f"app_v3_realserver_testfile_{name}.png"))


def run_flow(server, tmp_path, width, height):
    url, home = server
    fa = tmp_path / "rng_testfile_a.csv"
    fb = tmp_path / "rng_testfile_b.csv"
    df_a = make_csv(fa, seed=7)
    make_csv(fb, seed=9)
    tag = f"{width}"
    import hashlib

    def api(method, path):
        req = urllib.request.Request(url.rstrip("/") + path, method=method)
        return json.loads(urllib.request.urlopen(req, timeout=10).read() or b"null")

    for d in api("GET", "/api/state")["datasets"]:  # a clean slate for this run (the server is shared by both viewport runs)
        api("DELETE", "/api/datasets/" + d["id"])
    for w in api("GET", "/api/watchlists")["watchlists"]:
        api("DELETE", "/api/watchlists/" + w["id"])
    for f in (fa, fb):
        api("DELETE", "/api/annotations/" + hashlib.sha256(f.read_bytes()).hexdigest())
    for sv in api("GET", "/api/saves"):
        api("DELETE", "/api/saves/" + sv["save_id"])
    with playwright_sync.sync_playwright() as p:
        b = p.chromium.launch(executable_path=_EXE[-1] if _EXE else None, args=["--no-sandbox"])
        ctx = b.new_context(bypass_csp=True, viewport={"width": width, "height": height}, device_scale_factor=2, accept_downloads=True)
        pg = ctx.new_page()
        errors: list[str] = []
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.goto(url)
        pg.wait_for_selector("[data-testid=status-empty]")
        assert pg.locator("svg path").count() == 0
        for f in (fa, fb):
            pg.set_input_files("input[type=file]", str(f))
            pg.wait_for_selector("[data-testid=flash]")
            pg.wait_for_timeout(300)
        ids = pg.evaluate("fetch('/api/state').then(r=>r.json()).then(s=>s.datasets.map(d=>d.id))")
        assert len(ids) == 2
        # ---- status bar
        assert pg.inner_text("[data-testid=status-bars]") == "420"
        # ---- chart + drawings
        pg.goto(f"{url}#/chart?ds={ids[0]}")
        pg.wait_for_selector("[data-chart=price] svg path[data-series]")
        svg = pg.locator("[data-chart=price] .pc-holder svg")

        def box():
            svg.evaluate("n => n.scrollIntoView({block: 'center'})")
            return svg.bounding_box()

        def at(fx, fy):
            r = box()
            return r["x"] + r["width"] * fx, r["y"] + r["height"] * fy

        def drag(tool, a, c):
            pg.click(f"[data-testid=tool-{tool}]")
            pg.mouse.move(*at(*a))
            pg.mouse.down()
            pg.mouse.move(*at(*c), steps=6)
            pg.mouse.up()

        # the trendline starts 4 px away from bar 300's close: snap-to-OHLC must pull it onto an exact O/H/L/C value
        g = pg.evaluate("(() => { const c = document.querySelector('[data-chart=price]').__chart; const g = c.geom(); "
                        "return {x: g.X(300), y: g.Y(c.state.ohlc.close[300]), W: g.W, H: g.H}; })()")
        pg.click("[data-testid=tool-trend]")
        bb = box()
        sc = bb["width"] / g["W"]
        pg.mouse.move(bb["x"] + g["x"] * sc, bb["y"] + (g["y"] + 4) * sc)
        pg.mouse.down()
        pg.mouse.move(*at(0.45, 0.2), steps=6)
        pg.mouse.up()
        drag("fib", (0.5, 0.3), (0.7, 0.7))
        drag("measure", (0.75, 0.4), (0.95, 0.25))
        drag("rect", (0.08, 0.65), (0.2, 0.85))
        pg.click("[data-testid=tool-hline]")
        pg.mouse.click(*at(0.5, 0.5))
        pg.click("[data-testid=tool-vline]")
        pg.mouse.click(*at(0.6, 0.5))
        pg.click("[data-testid=tool-text]")
        pg.mouse.click(*at(0.3, 0.35))
        pg.fill("[data-testid=note-text]", "retest <b>zone</b>")
        pg.click("[data-testid=note-ok]")
        assert pg.get_attribute("[data-chart=price]", "data-annotations") == "7"
        assert pg.locator("[data-chart=price] [data-measure] text").first.text_content().startswith(("+", "-"))
        assert pg.locator("[data-chart=price] b").count() == 0  # note text is never parsed as markup
        # undo / redo / delete via the keyboard
        pg.locator("[data-chart=price] .pc-holder").focus()
        pg.keyboard.press("Control+z")
        assert pg.get_attribute("[data-chart=price]", "data-annotations") == "6"
        pg.keyboard.press("Control+Shift+z")
        assert pg.get_attribute("[data-chart=price]", "data-annotations") == "7"
        pg.wait_for_function("document.querySelector('[data-testid=draw-status]').textContent.includes('saved')")
        # persisted per sha256 in the local files under AXIOM_HOME
        files = list((pathlib.Path(home) / "annotations").glob("*.json"))
        assert len(files) == 1 and len(json.loads(files[0].read_text())["annotations"]) == 7
        # snap: a trendline's anchor price equals one of that bar's O/H/L/C
        anns = pg.evaluate("document.querySelector('[data-chart=price]').__draw.getAnnotations()")
        tr = next(a for a in anns if a["type"] == "trend")
        row = df_a[df_a["date"].dt.strftime("%Y-%m-%d") == tr["points"][0]["t"][:10]].iloc[0]
        assert tr["points"][0]["t"][:10] == df_a["date"].iloc[300].strftime("%Y-%m-%d")
        assert min(abs(tr["points"][0]["p"] - row[k]) for k in ("open", "high", "low", "close")) < 1e-9
        # select + delete by clicking the horizontal line
        pg.click("[data-testid=tool-select]")
        hl = next(a for a in anns if a["type"] == "hline")
        gx = pg.evaluate("document.querySelector('[data-chart=price]').__chart.geom().plot.x0")
        yy = pg.evaluate(f"document.querySelector('[data-chart=price]').__chart.geom().Y({hl['points'][0]['p']})")
        gw = pg.evaluate("document.querySelector('[data-chart=price]').__chart.geom().W")
        bb = box()
        sx = bb["width"] / gw
        pg.mouse.click(bb["x"] + (gx + 20) * sx, bb["y"] + yy * sx)
        assert pg.evaluate("document.querySelector('[data-chart=price]').__draw.selected()") == hl["id"]
        pg.keyboard.press("Delete")
        assert pg.get_attribute("[data-chart=price]", "data-annotations") == "6"
        pg.keyboard.press("Control+z")
        assert pg.get_attribute("[data-chart=price]", "data-annotations") == "7"
        pg.wait_for_function("document.querySelector('[data-testid=draw-status]').textContent.includes('7 drawing')")
        shot(pg, f"chart_drawings_{tag}")
        # export SVG contains the drawings; PNG export works
        with pg.expect_download() as dl:
            pg.click("text=Export SVG")
        svg_text = pathlib.Path(dl.value.path()).read_text()
        assert 'data-role="annotations"' in svg_text and "AXIOM by kivitas" in svg_text and "data-handle" not in svg_text
        # reload: drawings come back from the server
        pg.reload()
        pg.wait_for_selector("[data-chart=price] svg path[data-series]")
        pg.wait_for_function("document.querySelector('[data-chart=price]').dataset.annotations === '7'")
        # save the chart drawings to Saved
        pg.click("[data-testid=chart-save] [data-testid=save-btn]")
        pg.fill("[data-testid=save-title]", "Chart drawings test")
        pg.click("[data-testid=save-confirm]")
        pg.wait_for_selector("[data-testid=save-status]:has-text('Saved as')")
        # ---- resample (derived dataset) and refusal to upsample
        pg.select_option("[data-testid=resample-rule]", "1h")
        pg.click("[data-testid=resample-go]")
        pg.wait_for_selector("[role=alert]:has-text('cannot upsample')")
        pg.select_option("[data-testid=resample-rule]", "1w")
        pg.click("[data-testid=resample-go]")
        pg.wait_for_selector("[data-testid=resample-open]")
        pg.click("[data-testid=resample-open]")
        pg.wait_for_function("document.querySelector('[data-testid=status-dataset]').textContent.includes('[1w]')")
        pg.wait_for_selector("main .badge:has-text('derived')")
        # ---- compare
        pg.goto(f"{url}#/compare")
        pg.wait_for_selector("[data-testid=compare-rows]")
        picks = pg.locator("[data-testid=compare-pick]")
        for k in range(picks.count()):
            if picks.nth(k).is_checked():
                picks.nth(k).uncheck()
        picks.nth(0).check()
        picks.nth(1).check()
        pg.click("[data-testid=compare-run]")
        pg.wait_for_selector("[data-testid=compare-output] [data-chart=line]")
        assert pg.locator("[data-testid=compare-output] [data-chart=line]").count() == 3
        assert "beta" in pg.inner_text("[data-testid=compare-output]")
        shot(pg, f"compare_{tag}")
        # ---- layout
        pg.goto(f"{url}#/multi")
        pg.select_option("[data-testid=layout-select]", "2x2")
        pg.wait_for_function("document.querySelectorAll('[data-testid=pane] [data-chart=price] svg').length === 4")
        pg.check("[data-testid=sync-time]")
        shot(pg, f"layout_{tag}")
        # ---- replay + paper trading
        pg.goto(f"{url}#/chart?ds={ids[0]}")
        pg.wait_for_selector("[data-chart=price] svg path[data-series]")
        pg.click("[data-testid=replay-toggle]")
        pg.fill("[data-testid=replay-start]", "100")
        pg.click("[data-testid=replay-go]")
        pg.wait_for_selector("[data-testid=replay-stats]")
        assert REAL in pg.inner_text("[data-testid=replay-banner]")
        assert pg.get_attribute("[data-chart=price]", "data-bars") == "101"  # future bars are not on the page
        html_now = pg.content()
        assert repr(float(df_a["close"].iloc[250])) not in html_now
        pg.fill("[data-testid=replay-qty]", "10")
        pg.click("[data-testid=replay-buy]")
        pg.wait_for_selector("[data-testid=order-log] tbody tr[data-status=pending]")
        pg.click("[data-testid=replay-step]")
        pg.wait_for_selector("[data-testid=order-log] tbody tr[data-status=filled]")
        row = pg.locator("[data-testid=order-log] tbody tr").first
        price = float(row.locator("td").nth(6).inner_text())
        assert price == pytest.approx(float(df_a["open"].iloc[101]) * 1.0001, rel=1e-4)  # next bar's open + slippage
        pg.click("[data-testid=replay-step10]")
        pg.wait_for_function("document.querySelector('[data-testid=replay-panel]').dataset.cursor === '111'")
        pg.click("[data-testid=replay-play]")
        pg.select_option("[data-testid=replay-speed]", "25")
        pg.wait_for_function("+document.querySelector('[data-testid=replay-panel]').dataset.cursor > 120")
        pg.click("[data-testid=replay-play]")
        pg.click("[data-testid=replay-flat]")
        pg.click("[data-testid=replay-step]")
        pg.wait_for_selector("[data-testid=order-log] tbody tr:nth-child(2)[data-status=filled]")
        assert pg.get_attribute("[data-chart=price]", "data-watermarked") == "true"
        shot(pg, f"replay_{tag}")
        pg.click("[data-testid=replay-score]")
        pg.wait_for_selector("[data-testid=replay-score-out] [data-testid=metrics-table]", timeout=20000)
        assert REAL in pg.inner_text("[data-testid=replay-score-out]")
        pg.click("[data-testid=replay-score-out] [data-testid=save-btn]")
        pg.fill("[data-testid=save-title]", "Replay session test")
        pg.click("[data-testid=save-confirm]")
        pg.wait_for_selector("[data-testid=save-status]:has-text('Saved as')")
        shot(pg, f"replay_score_{tag}")
        pg.click("[data-testid=replay-exit]")
        pg.wait_for_selector("[data-testid=replay-panel]", state="detached")
        # ---- watchlists
        pg.goto(f"{url}#/data")
        pg.wait_for_selector("[data-testid=wl-name]")
        pg.fill("[data-testid=wl-name]", "Core list")
        pg.click("[data-testid=wl-create]")
        pg.wait_for_selector("[data-testid=watchlist]")
        pg.select_option("[data-testid=watchlist] [data-testid=wl-provider]", "fred")
        pg.fill("[data-testid=watchlist] [data-testid=wl-symbol]", "DGS10")
        pg.select_option("[data-testid=watchlist] [data-testid=wl-class]", "macro")
        pg.click("[data-testid=wl-add]")
        pg.wait_for_selector("[data-testid=wl-item]")
        pg.click("[data-testid=wl-item]")
        pg.wait_for_function("document.querySelector('[data-provider=fred] [data-testid=symbol-input]').value === 'DGS10'")
        assert pg.locator("[data-provider=fred] [data-testid=asset-class]").input_value() == "macro"
        assert len(list((pathlib.Path(home) / "watchlists").glob("*.json"))) == 1
        shot(pg, f"data_watchlist_{tag}")
        # ---- reports
        pg.goto(f"{url}#/saved")
        pg.wait_for_selector("[data-testid=saved-table]")
        for c in pg.locator("[data-testid=pick-save]").all():
            c.check()
        pg.fill("[data-testid=report-title]", "Combined test report")
        pg.click("[data-testid=report-build]")
        pg.wait_for_selector("[data-testid=report-view]")
        assert pg.locator("[data-testid=report-section]").count() == 2
        assert pg.locator("[data-testid=report-section][data-sim=true] [data-testid=section-banner]").count() == 1
        assert "AXIOM by kivitas" in pg.text_content("[data-testid=report-header]")
        shot(pg, f"report_{tag}")
        with pg.expect_download() as dl:
            pg.click("[data-export=html]")
        t = pathlib.Path(dl.value.path()).read_text()
        assert "Table of contents" in t and t.count(REAL) >= 2
        pg.goto(f"{url}#/saved")
        pg.wait_for_selector("[data-testid=reports-table]")
        pg.click("[data-testid=report-row-delete]")
        pg.click("[data-testid=confirm-delete-report]")
        pg.wait_for_selector("[data-testid=reports-empty]")
        # ---- command palette + shortcuts + nav
        pg.keyboard.press("Control+k")
        pg.wait_for_selector("[data-testid=palette-input]")
        pg.keyboard.type("compare")
        assert pg.locator("[data-testid=palette-item]").first.inner_text().upper().startswith("PAGE")
        pg.keyboard.press("Enter")
        pg.wait_for_function("location.hash === '#/compare'")
        pg.keyboard.press("Control+k")
        pg.wait_for_selector("[data-testid=palette-input]")
        pg.keyboard.type("rng_testfile_b")
        pg.keyboard.press("Enter")
        pg.wait_for_function("location.hash.startsWith('#/chart?ds=')")
        pg.keyboard.press("Control+k")
        pg.wait_for_selector("[data-testid=palette-input]")
        shot(pg, f"palette_{tag}")
        pg.keyboard.press("Escape")
        pg.locator("body").click(position={"x": 5, "y": 5})
        pg.keyboard.press("Shift+?")
        pg.wait_for_selector("[data-testid=shortcuts]")
        shot(pg, f"shortcuts_{tag}")
        pg.keyboard.press("Escape")
        assert pg.locator("[data-testid=shortcuts]").count() == 0
        assert not errors, errors
        b.close()


def test_v3_features_end_to_end_desktop(server, tmp_path):
    run_flow(server, tmp_path, 1280, 1000)


def test_v3_features_end_to_end_phone(server, tmp_path):
    # a second run on the same server: ids differ, drawings of the identical file (same sha256) come back
    run_flow(server, tmp_path, 390, 844)
