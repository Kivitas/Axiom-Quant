"""The real UI under the real security headers: no Content-Security-Policy violation on any page, upload included."""

from __future__ import annotations

import glob
import os
import socket
import threading
import time

import pytest

playwright_sync = pytest.importorskip("playwright.sync_api")
uvicorn = pytest.importorskip("uvicorn")

from axiom.app.server import create_app  # noqa: E402

_EXE = sorted(glob.glob("/opt/pw-browsers/chromium-*/chrome-linux*/chrome"))
PAGES = ("#/data", "#/chart", "#/compare", "#/multi", "#/analyses", "#/lab", "#/saved", "#/about")


def test_ui_has_no_csp_violations(tmp_path, monkeypatch):
    monkeypatch.setenv("AXIOM_HOME", str(tmp_path / "home"))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(create_app(), host="127.0.0.1", port=port, log_level="error"))
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    while not srv.started:
        time.sleep(0.05)
    csv = tmp_path / "t.csv"
    csv.write_text("date,close\n" + "".join(f"2022-{1 + i // 28:02d}-{1 + i % 28:02d},{100 + i % 7}\n" for i in range(200)))
    violations: list[str] = []
    try:
        with playwright_sync.sync_playwright() as p:
            exe = _EXE[0] if _EXE else None
            if not exe and not os.path.exists(p.chromium.executable_path) and not os.environ.get("AXIOM_REQUIRE_BROWSER"):
                pytest.skip("no chromium available")
            b = p.chromium.launch(executable_path=exe, args=["--no-sandbox"])
            pg = b.new_page()
            pg.on("console", lambda m: violations.append(m.text) if "Content Security Policy" in m.text else None)
            base = f"http://127.0.0.1:{port}/"
            pg.goto(base + "#/data")
            pg.wait_for_selector("input[type=file]", state="attached")
            pg.set_input_files("input[type=file]", str(csv))
            pg.wait_for_timeout(1000)
            for button in pg.query_selector_all('button:has-text("Upload")'):
                if button.is_visible() and button.is_enabled():
                    button.click()
                    break
            for h in PAGES:
                pg.evaluate("h => { location.hash = h }", h)
                pg.wait_for_timeout(700)
            b.close()
    finally:
        srv.should_exit = True
        th.join(timeout=10)
    assert not violations, violations[:5]
