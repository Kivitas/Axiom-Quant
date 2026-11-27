"""Headless-Chromium tests for the v3 workstation features against the contract MOCK (tests/app_frontend_mock_server.py).

All numbers are contract-shape fixtures, not market data; screenshots carry the red harness tag. AXIOM_SHOTS=1 writes
docs/figures/app_v3_*.png (1280 and 390 wide, device scale factor 2). The real server is covered by tests/test_app_e2e_v3.py.
"""

from __future__ import annotations

import os
import pathlib
import sys

import pytest

pytest.importorskip("playwright")
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from test_app_frontend import tag  # noqa: E402
from test_app_frontend_v2 import _ctx_page, browser, go_chart, make_ds, server  # noqa: E402, F401

ROOT = pathlib.Path(__file__).resolve().parents[1]
SHOTS = os.environ.get("AXIOM_SHOTS") == "1"
FIG = ROOT / "docs" / "figures"
REAL = "SIMULATED ON REAL DATA - no real orders"


@pytest.fixture(params=[(1280, 900), (390, 844)], ids=["1280", "390"])
def page(browser, server, request):  # noqa: F811
    base, app = server
    w, h = request.param
    ctx, pg = _ctx_page(browser, base, app, width=w, height=h)
    S = app.state.S
    for k in ("annotations", "watchlists", "reports"):
        S[k].clear()
    pg.width = w
    yield pg
    ctx.close()
    assert not pg.errors, pg.errors


def shot(pg, name):
    if SHOTS:
        tag(pg)
        FIG.mkdir(exist_ok=True)
        pg.screenshot(path=str(FIG / f"app_v3_{name}_{pg.width}.png"))
        pg.evaluate("document.getElementById('fixture-tag')?.remove()")


def test_empty_state_status_and_no_charts(page):
    page.goto(page.base + "/#/compare")
    page.wait_for_selector("[data-testid=empty-state]")
    page.goto(page.base + "/#/multi")
    page.wait_for_selector("[data-testid=empty-state]")
    assert page.locator("[data-chart], svg path").count() == 0
    assert page.inner_text("[data-testid=status-empty]") == "No dataset loaded"


def test_drawing_tools_persist_and_export(page, server):  # noqa: F811
    _, app = server
    ds = make_ds(page)
    go_chart(page, ds)
    page.locator("[data-chart=price] .pc-holder").scroll_into_view_if_needed()
    svg = page.locator("[data-chart=price] .pc-holder svg")

    def pt(fx, fy):
        page.evaluate("document.querySelector('[data-chart=price] svg').scrollIntoView({block:'center'})")
        r = svg.bounding_box()
        return r["x"] + r["width"] * fx, r["y"] + r["height"] * fy

    page.click("[data-testid=tool-trend]")
    page.mouse.move(*pt(0.2, 0.6))
    page.mouse.down()
    page.mouse.move(*pt(0.7, 0.3), steps=5)
    page.mouse.up()
    page.click("[data-testid=tool-hline]")
    page.mouse.click(*pt(0.5, 0.5))
    page.click("[data-testid=tool-text]")
    page.mouse.click(*pt(0.4, 0.3))
    page.fill("[data-testid=note-text]", "<img src=x onerror=alert(1)>")
    page.click("[data-testid=note-ok]")
    assert page.get_attribute("[data-chart=price]", "data-annotations") == "3"
    assert page.locator("[data-chart=price] img").count() == 0
    page.wait_for_function("document.querySelector('[data-testid=draw-status]').textContent.includes('saved')")
    saved = next(iter(app.state.S["annotations"].values()))
    assert [a["type"] for a in saved] == ["trend", "hline", "text"]
    shot(page, "chart_drawings")
    page.reload()
    page.wait_for_function("document.querySelector('[data-chart=price]')?.dataset.annotations === '3'")


def test_replay_hides_future_bars_and_scores(page):
    ds = make_ds(page)
    go_chart(page, ds)
    page.click("[data-testid=replay-toggle]")
    page.fill("[data-testid=replay-start]", "10")
    page.click("[data-testid=replay-go]")
    page.wait_for_selector("[data-testid=replay-stats]")
    assert page.get_attribute("[data-chart=price]", "data-bars") == "11"
    assert REAL in page.inner_text("[data-testid=replay-banner]")
    page.click("[data-testid=replay-buy]")
    page.click("[data-testid=replay-step]")
    page.wait_for_selector("[data-testid=order-log] tr[data-status=filled]")
    page.wait_for_function("document.querySelector('[data-chart=price]').dataset.bars === '12'")
    page.click("[data-testid=replay-step10]")
    page.wait_for_function("document.querySelector('[data-testid=replay-panel]').dataset.cursor === '21'")
    shot(page, "replay")
    page.click("[data-testid=replay-score]")
    page.wait_for_selector("[data-testid=replay-score-out] [data-testid=metrics-table]")
    assert REAL in page.inner_text("[data-testid=replay-score-out]")
    page.click("[data-testid=replay-exit]")
    page.wait_for_selector("[data-testid=replay-panel]", state="detached")


def test_compare_layout_watchlist_report_palette(page):
    a, b = make_ds(page, "AAA"), make_ds(page, "BBB")
    assert a != b
    page.goto(page.base + "/#/compare")
    page.wait_for_selector("[data-testid=compare-run]")
    page.click("[data-testid=compare-run]")
    page.wait_for_selector("[data-testid=compare-output] [data-chart=line]")
    assert page.locator("[data-testid=compare-output] [data-chart=line]").count() == 3
    shot(page, "compare")
    page.goto(page.base + "/#/multi")
    page.select_option("[data-testid=layout-select]", "2x1")
    page.wait_for_function("document.querySelectorAll('[data-testid=pane] [data-chart=price] svg').length === 2")
    page.goto(page.base + "/#/data")
    page.fill("[data-testid=wl-name]", "Mine")
    page.click("[data-testid=wl-create]")
    page.wait_for_selector("[data-testid=watchlist]")
    page.fill("[data-testid=wl-symbol]", "XYZ")
    page.select_option("[data-testid=wl-provider]", "alphavantage")
    page.click("[data-testid=wl-add]")
    page.click("[data-testid=wl-item]")
    page.wait_for_function("document.querySelector('[data-provider=alphavantage] [data-testid=symbol-input]').value === 'XYZ'")
    # a saved analysis and simulation -> report
    for kind, title in (("analysis", "An <b>A</b>"), ("strategy_test", "Sim S")):
        page.request.post(f"{page.base}/api/saves", data={"kind": kind, "title": title, "request": {}, "response": {
            "result": {"tables": [], "series": [], "text": ["t"]}, "watermark": "SIMULATION - not market data" if kind != "analysis" else None}})
    page.goto(page.base + "/#/saved")
    page.wait_for_selector("[data-testid=saved-table]")
    for c in page.locator("[data-testid=pick-save]").all():
        c.check()
    page.fill("[data-testid=report-title]", "R1")
    page.click("[data-testid=report-build]")
    page.wait_for_selector("[data-testid=report-view]")
    assert page.locator("[data-testid=toc-link]").count() == 2
    assert page.locator("[data-testid=section-banner]").count() == 1
    shot(page, "report")
    page.keyboard.press("Control+k")
    page.wait_for_selector("[data-testid=palette-input]")
    page.keyboard.type("data")
    shot(page, "palette")
    page.keyboard.press("Escape")
    assert page.locator("[data-testid=palette-input]").count() == 0
