"""Browser tests of the v0.3 front end: cancel, run again, upload options, analysis catalogue, model warnings, axis labels.

The app is the real one. Where a case needs an answer that is hard to provoke (a refused cancel, a changed result) or a server that
lacks the v0.3 fields, the response is intercepted with ``page.route``. All rows are made up here: test data, not market data. The
Content-Security-Policy is not bypassed and any uncaught page error fails the test.
"""

from __future__ import annotations

import glob
import os
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.request

import pytest

sync_api = pytest.importorskip("playwright.sync_api")
uvicorn = pytest.importorskip("uvicorn")
expect = sync_api.expect

from axiom.app.server import create_app  # noqa: E402

_EXE = sorted(glob.glob("/opt/pw-browsers/chromium-*/chrome-linux*/chrome"))


def _csv(path, cols, n=300):
    lines = ["date," + ",".join(cols)]
    for i in range(n):
        base = 100 + (i * 7) % 13 + (i * i) % 5 + i * 0.05
        row = {"open": base, "high": base + 2, "low": base - 2, "close": base + 1, "A": base, "B": base * 2 + i % 3}
        lines.append(f"{2020 + i // 336}-{1 + i // 28 % 12:02d}-{1 + i % 28:02d}," + ",".join(str(row[c]) for c in cols))
    path.write_text("\n".join(lines) + "\n")
    return str(path)


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    old = os.environ.get("AXIOM_HOME")
    os.environ["AXIOM_HOME"] = str(tmp_path_factory.mktemp("home"))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(create_app(), host="127.0.0.1", port=port, log_level="error"))
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    while not srv.started:
        time.sleep(0.02)
    yield f"http://127.0.0.1:{port}/"
    srv.should_exit = True
    th.join(timeout=10)
    if old is None:
        os.environ.pop("AXIOM_HOME", None)
    else:
        os.environ["AXIOM_HOME"] = old


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as p:
        exe = _EXE[-1] if _EXE else None
        if not exe and not os.path.exists(p.chromium.executable_path) and not os.environ.get("AXIOM_REQUIRE_BROWSER"):
            pytest.skip("no chromium available")
        b = p.chromium.launch(executable_path=exe, args=["--no-sandbox"])
        yield b
        b.close()


@pytest.fixture(scope="module")
def ids(base, browser, tmp_path_factory):
    d = tmp_path_factory.mktemp("files")
    ctx = browser.new_context()
    out = {}
    for name, cols in (("panel", ["A", "B"]), ("ohlc", ["open", "high", "low", "close"])):
        with open(_csv(d / f"{name}.csv", cols), "rb") as f:
            r = ctx.request.post(base + "api/uploads", multipart={"file": {"name": f"{name}.csv", "mimeType": "text/csv", "buffer": f.read()}})
        assert r.ok, r.text()
        out[name] = r.json()["dataset_id"]
    ctx.close()
    return out


@pytest.fixture
def page(browser, base, ids):
    ctx = browser.new_context(viewport={"width": 1440, "height": 900})
    pg = ctx.new_page()
    pg.base = base
    errors: list[str] = []
    pg.on("pageerror", lambda e: errors.append(str(e)))
    yield pg
    ctx.close()
    assert not errors, errors


def go(pg, route):
    pg.goto(pg.base + "#/about")
    expect(pg.locator("main[data-page=about]")).to_be_attached()
    pg.goto(pg.base + "#/" + route)
    expect(pg.locator(f"main[data-page={route.split('?')[0]}]")).to_be_attached()


# ---- axis labels ----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("values", [
    [19143031.05, 19143031.12, 19143031.31], [1000000.0, 1050000.0, 1100000.0], [100.0000001, 100.0000002, 100.0000003],
    [2e-9, 3e-9, 5e-9], [123456.781, 123456.784, 123456.789], [-1.0, 0.0, 2.0]])
def test_y_labels_are_distinct_and_not_clipped(page, values):
    go(page, "about")
    got = page.evaluate("""async (v) => {
      const out = [];
      const c = await import('/js/chart.js'), p = await import('/js/pchart.js');
      for (const width of [700, 330]) for (const kind of ['line', 'price']) {
        const host = document.createElement('div'); host.style.width = width + 'px'; document.querySelector('main').append(host);
        const dates = ['2020-01-01', '2020-01-02', '2020-01-03'];
        if (kind === 'line') c.drawLineChart(host, { title: 't', dates, columns: { x: v } });
        else p.createPriceChart(host, { title: 't', dates, values: v, type: 'line' });
        const svg = host.querySelector('svg').getBoundingClientRect();
        const t = [...host.querySelectorAll('[data-ytick]')];
        out.push({ kind, width, labels: t.map((n) => n.textContent),
          inside: t.every((n) => { const r = n.getBoundingClientRect(); return r.left >= svg.left - 0.5 && r.right <= svg.right + 0.5; }) });
        host.remove();
      }
      return out;
    }""", values)
    for g in got:
        assert len(g["labels"]) >= 2 and len(set(g["labels"])) == len(g["labels"]), g
        assert g["inside"], g


# ---- cancel ---------------------------------------------------------------------------------------------------------
RUN = "**/api/analyses/describe/run"
JOBS = "**/api/jobs/*"


def start_held_run(pg, ids):
    """Press Run on an analysis whose request is held open. -> the held routes (their headers carry the job id)."""
    held: list = []
    pg.route(RUN, lambda r: held.append(r))
    go(pg, f"analyses?a=describe&ds={ids['ohlc']}")
    pg.click("[data-testid=run]")
    expect(pg.locator("[data-testid=cancel-run]")).to_be_visible()
    return held


def test_cancel_is_reported_only_after_the_server_confirms(page, ids):
    held = start_held_run(page, ids)
    asked: list = []
    page.route(JOBS, lambda r: asked.append(r))
    page.click("[data-testid=cancel-run]")
    expect(page.locator("[data-testid=cancel-run]")).to_have_text("Cancelling...")
    page.wait_for_timeout(300)
    assert page.locator("[data-testid=analysis-output] [role=alert]").count() == 0  # nothing claimed yet
    job = held[0].request.headers["x-axiom-job"]
    assert re.fullmatch(r"[A-Za-z0-9_-]{8,64}", job)
    assert asked[0].request.method == "DELETE" and asked[0].request.url.endswith("/api/jobs/" + job)
    asked[0].fulfill(json={"job": job, "cancelled": True})
    expect(page.locator("[data-testid=progress]")).to_contain_text("The server is stopping")
    held[0].fulfill(status=409, json={"error": {"type": "Cancelled", "message": "run cancelled"}})
    expect(page.locator("[data-testid=analysis-output] [role=alert]")).to_have_text("Cancelled: run cancelled")
    expect(page.locator("[data-testid=run]")).to_be_focused()
    expect(page.locator("#announce")).to_contain_text("cancelled")
    page.click("[data-testid=run]")  # a new run gets a new id
    page.wait_for_timeout(200)
    assert held[1].request.headers["x-axiom-job"] != job


@pytest.mark.parametrize("answer", ["refused", "missing", "dead"])
def test_a_cancel_the_server_does_not_confirm_is_not_called_cancelled(page, ids, answer):
    start_held_run(page, ids)
    n: list = []

    def reply(r):
        n.append(1)
        if answer == "refused":
            r.fulfill(json={"job": "x", "cancelled": False})
        elif answer == "missing":
            r.fulfill(status=404, json={"error": {"type": "NotFound", "message": "no route"}})
        else:
            r.abort()

    page.route(JOBS, reply)
    page.click("[data-testid=cancel-run]")
    alert = page.locator("[data-testid=analysis-output] [role=alert]")
    expect(alert).to_contain_text("NotCancelled: ")
    expect(alert).to_contain_text("may still be computing")
    assert alert.get_attribute("data-error-type") == "NotCancelled"
    assert len(n) == (4 if answer == "refused" else 1)  # an unknown job is asked for again: the run may not be registered yet
    expect(page.locator("[data-testid=run]")).to_be_enabled()


def test_a_result_that_arrives_while_cancelling_is_shown(page, ids):
    held = start_held_run(page, ids)
    page.route(JOBS, lambda r: r.fulfill(json={"job": "x", "cancelled": False}))
    page.click("[data-testid=cancel-run]")
    held[0].fulfill(json={"result": {"tables": [], "series": [], "text": ["done"]}, "provenance": []})
    expect(page.locator("[data-testid=analysis-output] [data-testid=result]")).to_have_text("done")
    page.wait_for_timeout(700)
    expect(page.locator("[data-testid=analysis-output] [data-testid=result]")).to_have_text("done")


def test_timeout_is_explained_and_every_run_sends_a_job_id(page, ids):
    seen = {}

    def slow(r):
        seen[r.request.url.split("/api/")[1]] = r.request.headers.get("x-axiom-job")
        r.fulfill(status=504, json={"error": {"type": "ComputeTimeout", "message": "stopped after 120 s"}})

    for pat in (RUN, "**/api/research/bundle", "**/api/simlab/run"):
        page.route(pat, slow)
    go(page, f"analyses?a=describe&ds={ids['ohlc']}")
    page.click("[data-testid=run]")
    expect(page.locator("[data-testid=analysis-output] [role=alert]")).to_have_text("ComputeTimeout: stopped after 120 s")
    expect(page.locator("[data-testid=error-hint]")).to_contain_text("Use fewer rows")
    page.click("[data-testid=run-bundle]")
    page.wait_for_timeout(300)
    page.evaluate("sessionStorage.setItem('axiom.lab.ack', '1')")
    go(page, "lab")
    page.click("[data-testid=run-sim]")
    expect(page.locator("[data-testid=lab-output] [role=alert]")).to_contain_text("ComputeTimeout")
    page.click("[data-mode=strategy]")
    page.click("[data-testid=run-strategy]")
    expect(page.locator("[data-testid=lab-output] [data-testid=error-hint]")).to_contain_text("Use fewer rows")
    assert set(seen) == {"analyses/describe/run", "research/bundle", "simlab/run"} and all(seen.values())


# ---- analysis catalogue ---------------------------------------------------------------------------------------------
def meta(i, title, kind="series", rows=1, params=(), **kw):
    return {"id": i, "title": title, "description": "", "inputs": [{"name": "x", "kind": kind, "min_rows": rows}], "params": list(params), **kw}


V3 = [meta("zeta", "Zeta", category="Second", shape="series", params=[{"name": "lam", "type": "float", "default": 0.9, "label": "Decay weight", "description": "memory"}]),
      meta("bars", "Bars", "panel", category="First", shape="ohlc"), meta("opts", "Options", "panel", category="First", shape="chain"),
      meta("many", "Many", "panel", category="Second", shape="panel"), meta("long", "Long", rows=100000, category="Second", shape="series")]


def test_catalogue_follows_the_server_and_marks_what_cannot_run(page, ids):
    page.route("**/api/analyses", lambda r: r.fulfill(json=V3))
    go(page, f"analyses?ds={ids['panel']}")
    page.wait_for_selector("[data-testid=run]")
    groups = "els => els.map(e => e.label)"
    assert page.eval_on_selector_all("#analysis-select optgroup", groups) == ["Second (3)", "First (2)"]  # server's names and order
    text = {o.get_attribute("value"): o.text_content() for o in page.locator("#analysis-select option").all()}
    assert text == {"zeta": "Zeta", "many": "Many", "bars": "✕ Bars (needs OHLC bars)", "opts": "✕ Options (needs an option chain)",
                    "long": "✕ Long (needs 100000 rows)"}
    expect(page.locator("[data-testid=catalogue-status]")).to_contain_text("3 of 5 cannot run")
    page.select_option("#analysis-select", "bars")  # still selectable, so the full reason can be read
    expect(page.locator("[data-testid=run-why]")).to_contain_text("Needs open, high, low and close columns")
    expect(page.locator("[data-testid=run]")).to_be_disabled()
    page.check("[data-testid=only-runnable]")
    assert page.eval_on_selector_all("#analysis-select option", "els => els.map(e => e.value)") == ["zeta", "many"]
    assert page.input_value("#analysis-select") == "zeta"
    page.uncheck("[data-testid=only-runnable]")
    page.select_option("[data-testid=analysis-dataset]", ids["ohlc"])
    expect(page.locator("#analysis-select option[value=bars]")).to_have_text("Bars")
    page.select_option("#analysis-select", "bars")
    assert page.eval_on_selector_all("[data-testid=column-list] input:checked", "e => e.map(x => x.value)") == ["open", "high", "low", "close"]


def test_parameter_label_and_raw_name(page, ids):
    page.route("**/api/analyses", lambda r: r.fulfill(json=V3))
    go(page, f"analyses?ds={ids['ohlc']}")
    box = page.get_by_label("Decay weight")
    expect(box).to_have_value("0.9")
    expect(box).to_have_accessible_description(re.compile(r"memory\s*Parameter name: lam\."))
    assert page.locator(".field[data-param=lam]").get_attribute("title").startswith("lam")


def test_server_without_the_new_fields(page, ids):
    old = [{k: v for k, v in a.items() if k not in ("category", "shape")} for a in V3]
    old[0]["params"] = [{"name": "zz_top", "type": "int", "default": 1}]
    page.route("**/api/analyses", lambda r: r.fulfill(json=old))
    go(page, f"analyses?ds={ids['ohlc']}")
    page.wait_for_selector("[data-testid=run]")
    assert page.eval_on_selector_all("#analysis-select optgroup", "els => els.map(e => e.label)") == ["Other (5)"]
    expect(page.get_by_label("Zz top")).to_have_value("1")
    page.select_option("#analysis-select", "many")
    expect(page.locator("[data-testid=column-list]")).to_be_visible()


# ---- model warnings -------------------------------------------------------------------------------------------------
def test_model_warnings_are_above_the_result(page, ids):
    res = {"text": ["Plain note.", "WARNING: fewer than 30 trades (4); noisy."], "series": [], "tables": [
        {"title": "Fit", "columns": ["name", "value"], "rows": [["converged", False], ["parameters at bounds", "alpha, beta"], ["AIC", 1.5]]},
        {"title": "Back-test", "columns": ["name", "value"], "rows": [["non-converged rolling fits", 3]]},
        {"title": "Expiries", "columns": ["expiry", "rmse", "converged"], "rows": [["2025-01", 0.1, True], ["2025-02", 0.2, False]]}]}
    page.route(RUN, lambda r: r.fulfill(json={"result": res, "provenance": []}))
    go(page, f"analyses?a=describe&ds={ids['ohlc']}")
    page.click("[data-testid=run]")
    box = page.locator("[data-testid=result] > :first-child")
    expect(box).to_have_attribute("data-testid", "model-warnings")
    items = box.locator("li").all_inner_texts()
    assert len(items) == 5
    assert "Fit: the model fit did not converge" in items[0] and "alpha, beta" in items[1] and "3 non-converged" in items[2]
    assert "1 of 2 fits did not converge (2025-02)" in items[3] and items[4] == "fewer than 30 trades (4); noisy."
    assert page.locator("[data-testid=result]").inner_text().count("fewer than 30 trades") == 1
    expect(page.locator("#announce")).to_contain_text("5 warning(s)")


def test_a_clean_fit_has_no_warning(page, ids):
    go(page, f"analyses?a=regimes&ds={ids['ohlc']}")
    ok = {"tables": [{"title": "Fit", "columns": ["name", "value"], "rows": [["converged", True], ["parameters at bounds", "none"], ["non-converged rolling fits", 0]]}]}
    page.route("**/api/analyses/regimes/run", lambda r: r.fulfill(json={"result": ok, "provenance": []}))
    page.click("[data-testid=run]")
    expect(page.locator("[data-testid=result]")).to_be_visible()
    assert page.locator("[data-testid=model-warnings]").count() == 0


# ---- run again ------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def saved(base, browser, ids):
    ctx = browser.new_context()
    req = {"analysis": "describe", "dataset_id": ids["ohlc"], "column": "close", "params": {}}
    r = ctx.request.post(base + "api/analyses/describe/run", data={k: req[k] for k in ("dataset_id", "column", "params")})
    assert r.ok, r.text()
    s = ctx.request.post(base + "api/saves", data={"kind": "analysis", "title": "Kept", "request": req, "response": r.json()})
    assert s.ok, s.text()
    out = s.json()["save_id"], r.json()
    ctx.close()
    return out


def rerun_with(pg, saved, comparison, bodies=None):
    sid, resp = saved

    def reply(r):
        if bodies is not None:
            bodies.append((r.request.post_data_json, r.request.headers.get("x-axiom-job")))
        r.fulfill(json={"response": resp, "comparison": comparison})

    pg.route("**/api/saves/*/rerun", reply)
    go(pg, f"saved?id={sid}")
    pg.click("[data-testid=rerun]")
    expect(pg.locator("[data-testid=comparison]")).to_be_visible()
    return pg.inner_text("[data-testid=rerun-verdict]"), pg.inner_text("[data-testid=comparison]")


def test_rerun_identical(page, saved):
    bodies: list = []
    v, text = rerun_with(page, saved, {"dataset_match": True, "code_match": True, "identical": True, "differences": [], "n_differences": 0}, bodies)
    assert v == "Reproduced"
    assert "hash matches" in text and "Identical" in text
    assert bodies[0][0] == {} and bodies[0][1]
    expect(page.locator("[data-testid=rerun-verdict]")).to_be_focused()
    page.locator("[data-testid=rerun-result] > summary").click()
    expect(page.locator("[data-testid=rerun-result] [data-testid=result]")).to_be_visible()


def test_rerun_says_what_was_not_compared(page, saved):
    v, text = rerun_with(page, saved, {"dataset_match": True, "code_match": True, "identical": True, "differences": [], "n_differences": 0,
                                       "n_not_compared": 2, "not_compared": ["a", "b"], "notes": ["a note"]})
    assert v == "Reproduced" and "2 raw item(s) not compared" in text and "a note" in text and "could not be compared" in text


# The same steps against the server's own answers: nothing is intercepted.
def test_rerun_with_the_real_server(page, saved, ids):
    go(page, f"saved?id={saved[0]}")
    page.click("[data-testid=rerun]")
    expect(page.locator("[data-testid=rerun-verdict]")).to_have_text("Reproduced", timeout=30000)
    page.select_option("[data-testid=rerun-dataset]", ids["panel"])
    page.click("[data-testid=rerun]")
    expect(page.locator("[data-testid=rerun-output] [role=alert]")).to_contain_text("close")  # that file has no such column
    assert page.locator("[data-testid=comparison]").count() == 0


def test_real_catalogue_and_european_csv(page, ids, tmp_path):
    go(page, f"analyses?ds={ids['panel']}")
    page.wait_for_selector("[data-testid=run]")
    groups = page.eval_on_selector_all("#analysis-select optgroup", "els => els.map(e => e.label)")
    assert len(groups) > 3 and not any(g.startswith("Other") for g in groups)
    expect(page.locator("#analysis-select option[value=rv_cone]")).to_have_text(re.compile(r"needs OHLC bars"))
    expect(page.locator("#analysis-select option[value=chain_iv]")).to_have_text(re.compile(r"needs an option chain"))
    f = tmp_path / "eu.csv"
    f.write_text("date;close\n2024-01-02;1.234,56\n2024-01-01;1.250,10\n")
    go(page, "data")
    page.set_input_files("[data-testid=file-input]", str(f))
    expect(page.locator("[data-testid=delimiter-hint]")).to_be_visible()
    page.select_option("[data-testid=delimiter]", "semicolon")
    page.select_option("[data-testid=decimal]", "comma")
    page.check("[data-testid=sort-by-date]")
    page.click("[data-testid=retry-upload]")
    expect(page.locator("[data-testid=flash]")).to_contain_text("eu.csv")
    ds = page.evaluate("async () => (await (await fetch('/api/state')).json()).datasets.at(-1).id")
    try:
        s = page.request.get(page.base + f"api/datasets/{ds}").json()["series"]
        assert s["columns"]["close"] == [1250.10, 1234.56]
    finally:
        page.request.delete(page.base + "api/datasets/" + ds)


def test_rerun_different_numbers(page, saved):
    v, text = rerun_with(page, saved, {"dataset_match": True, "code_match": False, "identical": False, "n_differences": 120,
                                       "differences": [{"path": "result.tables[0]", "saved": 1.0000000000001, "now": 1.0000000000002}] * 100})
    assert v.startswith("Not reproduced")
    assert "120 values differ" in text and "code version also differs" in text
    assert "1.0000000000001" in text and "1.0000000000002" in text and "first 50 of 120" in text


def test_rerun_with_unchecked_data_says_so(page, saved):
    sid, resp = saved
    page.route("**/api/saves/*/rerun", lambda r: r.fulfill(json={"response": resp, "comparison": {
        "dataset_match": False, "dataset_checked": False, "code_match": True, "identical": True, "differences": [], "n_differences": 0}}))
    go(page, f"saved?id={sid}")
    page.click("[data-testid=rerun]")
    expect(page.locator("[data-testid=rerun-verdict]")).to_have_text("Data not checked: this is not counted as a reproduction")
    expect(page.locator("[data-testid=comparison]")).to_contain_text("Not checked (the save has no table hash)")
    assert "different data" not in page.inner_text("[data-testid=comparison]").lower()


@pytest.mark.parametrize("identical", [True, False])
def test_rerun_on_other_data_is_never_a_reproduction(page, saved, ids, identical):
    bodies: list = []
    sid, resp = saved
    page.route("**/api/saves/*/rerun", lambda r: (bodies.append(r.request.post_data_json), r.fulfill(json={"response": resp, "comparison": {
        "dataset_match": False, "code_match": True, "identical": identical, "differences": [], "n_differences": 0 if identical else 3}})))
    go(page, f"saved?id={sid}")
    page.select_option("[data-testid=rerun-dataset]", ids["panel"])
    page.click("[data-testid=rerun]")
    expect(page.locator("[data-testid=rerun-verdict]")).to_have_text("Run on different data: this is not a reproduction")
    assert bodies == [{"dataset_id": ids["panel"]}]
    assert not re.search(r"\breproduced\b", page.inner_text("[data-testid=comparison]"), re.I)
    expect(page.locator("[data-testid=comparison]")).to_contain_text("Different (hash does not match the save)")


def test_rerun_missing_dataset_and_old_server(page, saved):
    status = [(409, "DatasetMissing"), (404, "NotFound")]
    page.route("**/api/saves/*/rerun", lambda r: (lambda s: r.fulfill(status=s[0], json={"error": {"type": s[1], "message": "m"}}))(status.pop(0)))
    go(page, f"saved?id={saved[0]}")
    page.click("[data-testid=rerun]")
    expect(page.locator("[data-testid=rerun-missing]")).to_contain_text("not a reproduction")
    page.click("[data-testid=rerun]")
    expect(page.locator("[data-testid=rerun-output]")).to_contain_text("may not support")
    assert page.locator("[data-testid=comparison]").count() == 0


# ---- data page ------------------------------------------------------------------------------------------------------
def test_upload_options_are_sent_only_when_set_and_refusals_point_at_them(page, tmp_path):
    f = tmp_path / "eu.csv"
    f.write_text("date;close\n2024-01-02;1.234,56\n")
    bodies: list[bytes] = []

    def refuse(r):
        bodies.append(r.request.post_data_buffer)
        opt = "delimiter" if len(bodies) == 1 else "decimal"
        r.fulfill(status=422, json={"error": {"type": "UploadError", "message": f"cannot tell how to read this file; set {opt}"}})

    page.route("**/api/uploads", refuse)
    go(page, "data")
    page.set_input_files("[data-testid=file-input]", str(f))
    expect(page.locator("[data-testid=delimiter-hint]")).to_be_visible()
    expect(page.get_by_label("Column separator (CSV)")).to_be_focused()
    assert not re.search(rb'name="(delimiter|decimal|sort_by_date|date_order)"', bodies[0])
    page.select_option("[data-testid=delimiter]", "semicolon")
    page.click("[data-testid=retry-upload]")
    expect(page.locator("[data-testid=decimal-hint]")).to_be_visible()
    page.select_option("[data-testid=decimal]", "comma")
    page.check("[data-testid=sort-by-date]")
    page.click("[data-testid=retry-upload]")
    page.wait_for_timeout(300)
    sent = dict(re.findall(rb'name="(\w+)"\r\n\r\n([^\r]*)', bodies[2]))
    assert sent == {b"delimiter": b"semicolon", b"decimal": b"comma", b"sort_by_date": b"true"}


def test_data_first_and_unconfigured_providers_collapsed(page, ids):
    go(page, "data")
    y = {k: page.locator(s).first.bounding_box()["y"] for k, s in {"table": "[data-testid=dataset-table]", "upload": "[data-testid=dropzone]", "prov": "[data-provider]"}.items()}
    assert y["table"] < y["upload"] < y["prov"]
    cards = page.locator("details[data-provider]")
    assert cards.count() >= 5 and page.locator("details[data-provider][open]").count() == 0
    name = "fred"
    card = page.locator(f"details[data-provider={name}]")
    expect(card.locator("[data-testid=key-status]")).to_be_visible()
    expect(card.locator("[data-testid=key-input]")).to_be_hidden()
    card.locator("summary").first.focus()
    page.keyboard.press("Enter")
    expect(card.locator("[data-testid=key-input]")).to_be_visible()
    try:
        card.locator("[data-testid=key-input]").fill("not-a-real-key-0000")
        card.get_by_role("button", name="Save key").click()
        card = page.locator(f"details[data-provider={name}]")
        expect(card.locator("[data-testid=key-status]")).to_have_text("key present")
        expect(card).to_have_attribute("open", "")
        card.locator("[data-testid=remove-key]").click()
        page.click("[data-testid=confirm-no]")
        expect(card.locator("[data-testid=key-status]")).to_have_text("key present")
        card.locator("[data-testid=remove-key]").click()
        page.click("[data-testid=confirm-yes]")
        expect(card.locator("[data-testid=key-status]")).to_have_text("no key")
    finally:
        page.request.delete(page.base + f"api/providers/{name}/key")


def test_phone_width_has_no_overflow(browser, base, ids, saved):
    ctx = browser.new_context(viewport={"width": 390, "height": 844})
    pg = ctx.new_page()
    pg.base = base
    pg.route("**/api/saves/*/rerun", lambda r: r.fulfill(json={"response": saved[1], "comparison": {
        "dataset_match": True, "code_match": False, "identical": False, "n_differences": 1,
        "differences": [{"path": "result.tables[0].rows[3][1]", "saved": 0.123456789012345, "now": 0.123456789012346}]}}))
    fits = "document.documentElement.scrollWidth <= innerWidth"
    for route in ("data", f"analyses?ds={ids['panel']}", f"saved?id={saved[0]}"):
        go(pg, route)
        assert pg.evaluate(fits), route
    pg.click("[data-testid=rerun]")
    expect(pg.locator("[data-testid=comparison]")).to_be_visible()
    assert pg.evaluate(fits)
    ctx.close()


def test_cancel_stops_a_real_worker_and_the_next_run_works(browser, tmp_path):
    """The shipped command (worker processes), nothing intercepted: a long run is cancelled, then a short one succeeds."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = f"http://127.0.0.1:{port}/"
    proc = subprocess.Popen([sys.executable, "-m", "axiom.app", "--port", str(port)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            env={**os.environ, "AXIOM_HOME": str(tmp_path / "home")})
    ctx = browser.new_context()
    try:
        for _ in range(300):
            try:
                urllib.request.urlopen(url + "api/health", timeout=1)
                break
            except OSError:
                time.sleep(0.1)
        pg = ctx.new_page()
        pg.base = url
        go(pg, "data")
        pg.set_input_files("[data-testid=file-input]", _csv(tmp_path / "p.csv", ["A", "B"], 1500))
        expect(pg.locator("[data-testid=flash]")).to_contain_text("p.csv")
        pg.evaluate("sessionStorage.setItem('axiom.lab.ack', '1')")
        go(pg, "lab")
        pg.click("[data-mode=real]")
        pg.select_option("#sim-select", "pairs_tester")
        pg.click("[data-testid=run-sim]")
        jobs = "async () => (await (await fetch('/api/jobs')).json()).jobs.map((j) => j.status)"
        for _ in range(200):
            if "running" in pg.evaluate(jobs):
                break
            pg.wait_for_timeout(100)
        else:
            pytest.fail(f"the run never started: {pg.evaluate(jobs)}")
        pg.click("[data-testid=cancel-run]")
        expect(pg.locator("[data-testid=lab-output] [role=alert]")).to_have_attribute("data-error-type", "Cancelled", timeout=15000)
        assert pg.evaluate(jobs) == []
        pg.select_option("#sim-select", "paper_trading")
        pg.select_option("[data-testid=sim-column]", "A")
        pg.click("[data-testid=run-sim]")
        expect(pg.locator("[data-testid=lab-output] [data-testid=result]")).to_be_visible(timeout=60000)
    finally:
        ctx.close()
        proc.terminate()
        proc.wait(timeout=20)
