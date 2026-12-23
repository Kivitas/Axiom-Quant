"""End-to-end: REAL backend + real static frontend in headless Chromium (no mock server).

The uploaded CSV is a test input generated from a seeded RNG inside this test; it is not app content.
Covers the contract gaps found when the separately built frontend and backend were first joined (provenance list shape,
series shape {x, columns}, column choice in real-data simulation).
"""

from __future__ import annotations

import glob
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

playwright_sync = pytest.importorskip("playwright.sync_api")
_EXE = glob.glob("/opt/pw-browsers/chromium-*/chrome-linux*/chrome")


def _chromium_available() -> bool:
    if _EXE:
        return True
    with playwright_sync.sync_playwright() as p:  # fall back to the browser installed by `playwright install`
        return os.path.exists(p.chromium.executable_path)


pytestmark = pytest.mark.skipif(not os.environ.get("AXIOM_REQUIRE_BROWSER") and not _chromium_available(),
                                reason="no chromium available")


@pytest.fixture(scope="module")
def server():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    home = tempfile.mkdtemp(prefix="axiom_home_")  # saves go to a throwaway directory, never the user's ~/.axiom
    proc = subprocess.Popen([sys.executable, "-m", "axiom.app", "--port", str(port)], stdout=subprocess.DEVNULL,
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
    yield f"http://127.0.0.1:{port}/"
    proc.terminate()
    proc.wait(timeout=10)


def test_upload_analysis_and_lab_end_to_end(server, tmp_path):
    rng = np.random.default_rng(1)
    n = 800
    px = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    csv = tmp_path / "user_upload.csv"
    pd.DataFrame({"date": pd.bdate_range("2020-01-01", periods=n), "px": px}).to_csv(csv, index=False)
    with playwright_sync.sync_playwright() as p:
        b = p.chromium.launch(executable_path=_EXE[0] if _EXE else None, args=["--no-sandbox"])
        pg = b.new_page(viewport={"width": 1280, "height": 1000})
        errors: list[str] = []
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.goto(server)
        pg.wait_for_timeout(500)
        assert pg.locator("main svg path, main canvas").count() == 0, "empty state must draw nothing"
        pg.set_input_files("input[type=file]", str(csv))
        pg.wait_for_timeout(1500)
        assert "3 transformation" in pg.inner_text("main")
        pg.click("nav >> text=Analyses")
        pg.select_option("#analysis-select", label="Volatility: EWMA and GARCH(1,1)")
        pg.click("[data-testid=run]")
        pg.wait_for_timeout(4000)
        assert pg.locator("main svg path").count() >= 2
        assert "no values in response" not in pg.inner_text("main")
        pg.click("nav >> text=Simulation Lab")
        pg.check("input[type=checkbox]")
        pg.click("text=Continue")
        pg.click("button:has-text('Run simulation')")
        pg.wait_for_timeout(2500)
        assert pg.locator("main svg text:has-text('SIMULATION - not market data')").count() >= 1
        pg.click("text=Simulation on real data")
        pg.select_option("select >> nth=0", label="Paper trading on your data")
        pg.click("button:has-text('Run simulation on this data')")
        pg.wait_for_timeout(3500)
        assert "no real orders" in pg.inner_text("main")
        assert pg.locator("main svg text:has-text('no real orders')").count() >= 1
        assert not errors
        b.close()


def test_chart_indicators_strategy_save_end_to_end(server, tmp_path):
    """Real backend + real frontend: OHLC upload -> candle chart + indicators -> strategy tester -> save -> Saved page."""
    rng = np.random.default_rng(7)
    n = 600
    c = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, n)))
    o = np.r_[c[0], c[:-1]] * (1 + rng.normal(0, 0.002, n))
    h = np.maximum(o, c) * (1 + abs(rng.normal(0, 0.004, n)))
    lo = np.minimum(o, c) * (1 - abs(rng.normal(0, 0.004, n)))
    csv = tmp_path / "ohlc_upload.csv"
    pd.DataFrame({"date": pd.bdate_range("2021-01-01", periods=n), "open": o, "high": h, "low": lo, "close": c,
                  "volume": rng.integers(100000, 1000000, n)}).to_csv(csv, index=False)
    with playwright_sync.sync_playwright() as p:
        b = p.chromium.launch(executable_path=_EXE[0] if _EXE else None, args=["--no-sandbox"])
        pg = b.new_page(viewport={"width": 1280, "height": 1100})
        errors: list[str] = []
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.goto(server)
        pg.wait_for_timeout(500)
        assert "kivitas" in pg.inner_text("nav")
        pg.set_input_files("input[type=file]", str(csv))
        pg.wait_for_timeout(1500)
        ds = pg.evaluate("fetch('/api/state').then(r=>r.json()).then(s=>s.datasets.at(-1).id)")
        pg.goto(f"{server}#/chart?ds={ds}")
        pg.wait_for_timeout(1500)
        for name in ("sma", "macd", "bollinger"):
            pg.select_option("[data-testid=ind-select]", name)
            pg.click("[data-testid=ind-add]")
            pg.wait_for_timeout(1000)
        assert pg.locator("[data-testid=ind-list] li").count() == 3
        assert pg.locator("[role=alert]").count() == 0
        pg.click("nav >> text=Simulation Lab")
        pg.wait_for_selector("#ack-box", timeout=5000)  # the not-real-data modal must block the lab first
        pg.check("#ack-box")
        pg.click("#ack-continue")
        pg.click("[data-mode=strategy]")
        pg.select_option("[data-testid=strategy-dataset]", ds)
        pg.click("[data-testid=run-strategy]")
        pg.wait_for_selector("[data-testid=strategy-result] svg", timeout=20000)
        assert "no real orders" in pg.inner_text("[data-testid=lab-output]")
        pg.click("[data-testid=save-btn]")
        pg.fill("[data-testid=save-title]", "SMA test")
        pg.click("[data-testid=save-confirm]")
        pg.wait_for_selector("[data-testid=save-status]:has-text('Saved as')")
        pg.goto(f"{server}#/saved")
        pg.wait_for_timeout(800)
        assert "SIMULATION" in pg.inner_text("main")
        assert not errors
        b.close()
