"""Browser checks for the product/UX critique (docs/overhaul/FINAL_CRITIQUE/PRODUCT_UX_CRITIQUE.md). Test data only."""

from __future__ import annotations

import glob
import os
import socket
import threading
import time

import pytest

sync_api = pytest.importorskip("playwright.sync_api")
uvicorn = pytest.importorskip("uvicorn")
expect = sync_api.expect

from axiom.app.server import create_app  # noqa: E402

_EXE = sorted(glob.glob("/opt/pw-browsers/chromium-*/chrome-linux*/chrome"))


def _csv(path, cols="open,high,low,close,adj_close,volume", n=200):
    lines = ["date," + cols]
    for i in range(n):
        day = f"2022-{1 + i // 28:02d}-{1 + i % 28:02d}"
        base = 100 + (i * 7) % 13 + i * 0.05
        row = {"open": base, "high": base + 2, "low": base - 2, "close": base + 1, "adj_close": (base + 1) / 2, "volume": 1000 + i}
        lines.append(day + "," + ",".join(f"{row[c]}" for c in cols.split(",")))
    path.write_text("\n".join(lines) + "\n")
    return str(path)


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ux")
    old = os.environ.get("AXIOM_HOME")
    os.environ["AXIOM_HOME"] = str(tmp / "home")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(create_app(), host="127.0.0.1", port=port, log_level="error"))
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    while not srv.started:
        time.sleep(0.05)
    with sync_api.sync_playwright() as p:
        exe = _EXE[0] if _EXE else None
        if not exe and not os.path.exists(p.chromium.executable_path) and not os.environ.get("AXIOM_REQUIRE_BROWSER"):
            pytest.skip("no chromium available")
        browser = p.chromium.launch(executable_path=exe, args=["--no-sandbox"])
        page = browser.new_page()
        errors: list[str] = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        yield page, f"http://127.0.0.1:{port}/", tmp, errors
        browser.close()
    srv.should_exit = True
    th.join(timeout=10)
    if old is None:
        os.environ.pop("AXIOM_HOME", None)
    else:
        os.environ["AXIOM_HOME"] = old


def go(app, route):
    page, base, _, _ = app
    if not page.url.startswith(base):
        page.goto(base + "#/" + route)
    else:
        page.evaluate("h => { location.hash = h }", "#/" + route)
    page.wait_for_selector(f"main[data-page={route.split('?')[0]}]")


def upload(app, path):
    page = app[0]
    go(app, "data")
    page.set_input_files("[data-testid=file-input]", path)
    flash = page.locator("[data-testid=flash]")
    expect(flash).to_contain_text(os.path.basename(path))
    return flash


@pytest.fixture(scope="module")
def loaded(app):
    """Upload order matters: the unusable file goes first, so nothing may default to it."""
    page, _, tmp, _ = app
    (tmp / "bad.csv").write_text("foo,bar\nx,y\nz,w\n")
    (tmp / "odd.csv").write_text('date,price\n2022-01-01,"1,234.5"\n2022-01-02,abc\n2022-01-03,"1,240"\n')
    flash = upload(app, str(tmp / "bad.csv"))
    expect(flash).to_contain_text("no numeric column")
    expect(flash).to_contain_text("there is nothing to chart")
    flash = upload(app, str(tmp / "odd.csv"))
    expect(flash).to_contain_text("row 2 'abc'")  # the offending cell is named
    a = _csv(tmp / "adj.csv")
    flash = upload(app, a)
    expect(flash).to_contain_text("not adjusted for splits")
    assert page.evaluate("document.activeElement.dataset.testid") == "flash"  # CU-11
    upload(app, _csv(tmp / "two.csv", "close", 150))
    flash = upload(app, a)
    expect(page.locator("[data-testid=duplicate-upload]")).to_contain_text("identical file")
    ids = page.eval_on_selector_all("[data-testid=dataset-table] tr[data-dataset]",
                                    "rs => rs.map(r => [r.querySelector('strong').textContent, r.dataset.dataset])")
    return {name: did for name, did in ids}


def test_date_order_control_is_sent_and_refusal_is_clear(app, loaded):
    page, _, tmp, _ = app
    bodies: list[bytes] = []

    def refuse(route):
        bodies.append(route.request.post_data_buffer)
        route.fulfill(status=422, content_type="application/json",
                      body='{"error":{"type":"UploadError","message":"column \'date\' is ambiguous; set date_order"}}')

    page.route("**/api/uploads", refuse)
    try:
        go(app, "data")
        page.set_input_files("[data-testid=file-input]", str(tmp / "two.csv"))
        expect(page.locator("[data-testid=date-order-hint]")).to_be_visible()
        expect(page.get_by_role("alert")).to_contain_text("ambiguous")
        assert b'name="date_order"' not in bodies[-1]
        page.select_option("[data-testid=date-order]", "dmy")
        page.click("[data-testid=retry-upload]")
        page.wait_for_timeout(300)
        assert b'name="date_order"' in bodies[-1] and b"dmy" in bodies[-1]
    finally:
        page.unroute("**/api/uploads")


def test_unusable_datasets_are_not_blank_or_preselected(app, loaded):
    page = app[0]
    go(app, f"chart?ds={loaded['bad.csv']}")
    expect(page.locator("[data-testid=chart-empty]")).to_contain_text("no numeric column")
    assert page.locator("[data-testid=chart-host] svg").count() == 0
    expect(page.locator("[data-testid=replay-toggle]")).to_be_disabled()
    go(app, "compare")
    checked = page.eval_on_selector_all("[data-testid=compare-pick]:checked", "n => n.map(x => x.value)")
    assert len(checked) == 2 and loaded["bad.csv"] not in checked and loaded["odd.csv"] not in checked
    expect(page.locator(f"[data-testid=compare-pick][value='{loaded['bad.csv']}']")).to_be_disabled()
    expect(page.locator("[data-testid=compare-run]")).to_be_enabled()
    go(app, "multi")
    assert page.locator("[data-testid=pane-dataset]").input_value() not in (loaded["bad.csv"], loaded["odd.csv"])
    go(app, f"analyses?ds={loaded['odd.csv']}")
    expect(page.locator("[data-testid=run-why]")).to_contain_text("no numeric column")


def test_compare_can_be_saved_and_saved_view_has_no_null(app, loaded):
    page = app[0]
    go(app, "compare")
    page.click("[data-testid=compare-run]")
    page.click("[data-testid=compare-output] [data-testid=save-btn]")
    assert "compare" in page.input_value("[data-testid=save-title]")  # CU-24
    page.click("[data-testid=save-confirm]")
    page.click("[data-testid=save-status] a")
    view = page.locator("[data-testid=saved-view]")
    expect(view).to_be_visible()
    assert "null" not in view.inner_text().split()
    expect(page.locator("[data-testid=status-dataset]")).to_have_count(0)  # CU-15


def test_strategy_tester_column_and_adjusted_note(app, loaded):
    page = app[0]
    go(app, "lab")
    if page.locator("#ack-box").count():
        page.check("#ack-box")
        page.click("#ack-continue")
    page.click("[data-mode=strategy]")
    page.select_option("[data-testid=strategy-dataset]", loaded["adj.csv"])
    expect(page.locator("[data-testid=strategy-column]")).to_have_value("close")
    expect(page.locator("[data-testid=strategy-form] [data-testid=adj-note]")).to_contain_text("adj_close")
    page.select_option("[data-testid=strategy-column]", "adj_close")
    page.click("[data-testid=run-strategy]")
    expect(page.locator("[data-testid=run-meta]")).to_contain_text("adj_close")
    page.select_option("[data-testid=strategy-dataset]", loaded["odd.csv"])
    expect(page.locator("[data-testid=run-strategy]")).to_be_disabled()
    expect(page.locator("[data-testid=strategy-why]")).to_contain_text("no numeric column")
    page.click("[data-mode=pure]")
    page.select_option("#sim-select", "gbm")
    assert page.locator("[data-param=input_kind]").count() == 0  # CU-18


def test_replay_counts_from_one_and_asks_before_discarding(app, loaded):
    page = app[0]
    go(app, f"chart?ds={loaded['adj.csv']}")
    assert page.eval_on_selector("[data-testid=resample-rule] option[value='1h']", "o => o.disabled")  # CU-17
    page.click("[data-testid=replay-toggle]")
    page.fill("[data-testid=replay-start]", "100")
    page.click("[data-testid=replay-go]")
    expect(page.locator("[data-testid=replay-info]")).to_contain_text("Bar 101 of 200")
    page.click("[data-testid=replay-buy]")
    expect(page.locator("[data-testid=order-log] tbody tr")).to_have_count(1)
    asked: list[str] = []
    page.once("dialog", lambda d: (asked.append(d.message), d.dismiss()))
    page.click("a[data-route=data]")
    page.wait_for_timeout(300)
    assert asked and "discarded" in asked[0] and "#/chart" in page.url
    expect(page.locator("[data-testid=order-log] tbody tr")).to_have_count(1)
    page.once("dialog", lambda d: d.accept())
    page.click("a[data-route=data]")
    page.wait_for_selector("main[data-page=data]")


def test_unknown_route_mobile_list_and_no_page_errors(app, loaded):
    page, base, _, errors = app
    go(app, "data")
    page.evaluate("location.hash = '#/nonsense'")
    expect(page.locator("[data-testid=route-missing]")).to_contain_text("#/nonsense")
    page.set_viewport_size({"width": 390, "height": 844})
    go(app, "data")
    assert page.eval_on_selector("[data-testid=dataset-table]", "t => getComputedStyle(t.parentElement).maxHeight") == "none"
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1")
    page.set_viewport_size({"width": 1280, "height": 800})
    assert not errors, errors
