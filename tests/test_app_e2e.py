"""End-to-end: REAL backend + real static frontend in headless Chromium (no mock server).

The uploaded CSV is a test input generated from a seeded RNG inside this test; it is not app content.
Covers the contract gaps found when the separately built frontend and backend were first joined (provenance list shape,
series shape {x, columns}, column choice in real-data simulation).
"""

from __future__ import annotations

import glob
import socket
import subprocess
import sys
import time
import urllib.request

import numpy as np
import pandas as pd
import pytest

playwright_sync = pytest.importorskip("playwright.sync_api")
_EXE = glob.glob("/opt/pw-browsers/chromium-*/chrome-linux*/chrome")
pytestmark = pytest.mark.skipif(not _EXE, reason="no chromium available")


@pytest.fixture(scope="module")
def server():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc = subprocess.Popen([sys.executable, "-m", "axiom.app", "--port", str(port)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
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
        b = p.chromium.launch(executable_path=_EXE[0], args=["--no-sandbox"])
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
