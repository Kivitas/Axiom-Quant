"""Cancellable worker processes, re-running saved research, CSV dialects and the analysis catalogue (docs/APP_API.md)."""

from __future__ import annotations

import asyncio
import json
import os
import pickle
import re
import signal
import socket
import subprocess
import sys
import threading
import time

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")
import httpx  # noqa: E402
import uvicorn  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from axiom.app import analyses, catalog, jobs, limits, rerun, simlab  # noqa: E402
from axiom.app.server import create_app  # noqa: E402
from axiom.app.uploads import UploadError, parse_upload  # noqa: E402

BASE = "http://127.0.0.1"
KILL, KILLED = (signal.SIGKILL, "-9") if hasattr(signal, "SIGKILL") else (signal.SIGTERM, "15")  # Windows ends the process at once


def bars(n: int = 400, seed: int = 0, extra: int = 0) -> bytes:
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.standard_t(5, n) * 0.01))
    spread = 1 + np.abs(rng.normal(0, 0.005, n))
    df = pd.DataFrame({"date": pd.bdate_range("2015-01-01", periods=n), "open": close * (1 + rng.normal(0, 0.001, n)), "close": close})
    df["high"] = df[["open", "close"]].max(axis=1) * spread
    df["low"] = df[["open", "close"]].min(axis=1) / spread
    for k in range(extra):
        df[f"a{k}"] = close * np.exp(np.cumsum(rng.normal(0, 0.004, n)))
    return df.to_csv(index=False).encode()


def upload(c, content: bytes, name: str = "x.csv", **form) -> str:
    r = c.post("/api/uploads", files={"file": (name, content)}, data=form)
    assert r.status_code == 200, r.text
    return r.json()["dataset_id"]


def etype(r) -> str:
    return r.json()["error"]["type"]


def gone(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] == "Z"
    except FileNotFoundError:
        return True


def until(cond, timeout: float = 15.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.02)
    return bool(cond())


# ------------------------------------------------------------------------------------------------ worker processes
class Live:
    """The isolated app behind a real server, so that disconnects and concurrent requests are real."""

    def __init__(self) -> None:
        self.app = create_app(isolate=True)
        self.runner = self.app.state.jobs
        self.server = uvicorn.Server(uvicorn.Config(self.app, host="127.0.0.1", port=0, log_level="error"))
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.thread.start()
        assert until(lambda: self.server.started)
        self.port = self.server.servers[0].sockets[0].getsockname()[1]
        self.c = httpx.Client(base_url=f"{BASE}:{self.port}", timeout=60)
        self.slow_id = upload(self.c, bars(3300))
        self.small = upload(self.c, bars(300, extra=3))

    def slow(self, job: str) -> tuple[threading.Thread, list]:
        """A run of many seconds, in the background, once it is really computing."""
        out: list = []
        body = {"dataset_id": self.slow_id, "column": "close", "params": {"n_regimes": 3}}

        def go() -> None:
            out.append(httpx.post(f"{BASE}:{self.port}/api/analyses/regimes/run", json=body, headers={"X-Axiom-Job": job}, timeout=60))

        t = threading.Thread(target=go)
        t.start()
        assert until(lambda: self.status(job) == "running")
        assert until(lambda: any(w.startup_s for w in self.runner.pool.workers()))
        time.sleep(0.2)
        return t, out

    def status(self, job: str) -> str | None:
        return next((j["status"] for j in self.c.get("/api/jobs").json()["jobs"] if j["job"] == job), None)

    def works(self) -> None:
        """The next run succeeds and every slot is free afterwards."""
        r = self.c.post("/api/analyses/describe/run", json={"dataset_id": self.small, "column": "close"})
        assert r.status_code == 200, r.text
        assert self.c.get("/api/jobs").json() == {"jobs": []}
        got = [limits.SLOTS.acquire(blocking=False) for _ in range(3)]
        for ok in got:
            if ok:
                limits.SLOTS.release()
        assert got == [True] * 3


@pytest.fixture(scope="module")
def live():
    srv = Live()
    yield srv
    pids = [w.pid for w in srv.runner.pool.workers()]
    srv.server.should_exit = True
    srv.thread.join(20)
    assert pids and until(lambda: all(gone(p) for p in pids)), "a worker outlived the app"


def test_cancel_kills_the_worker_and_the_next_run_works(live):
    t, out = live.slow("cancel-me-1")
    pids = [w.pid for w in live.runner.pool._busy]
    assert len(pids) == 1
    dup = live.c.post("/api/simlab/run", json={"simulator": "kelly_sim"}, headers={"X-Axiom-Job": "cancel-me-1"})
    assert dup.status_code == 409 and etype(dup) == "InvalidInput"
    info = live.c.get("/api/jobs").json()["jobs"]
    assert [(j["job"], j["what"]) for j in info] == [("cancel-me-1", "analysis regimes")] and info[0]["elapsed_s"] >= 0
    r = live.c.delete("/api/jobs/cancel-me-1", headers={"Origin": "http://evil.example"})
    assert r.status_code == 403 and live.status("cancel-me-1") == "running"
    r = live.c.delete("/api/jobs/cancel-me-1", headers={"Host": "evil.example"})
    assert r.status_code == 400
    began = time.monotonic()
    assert live.c.delete("/api/jobs/cancel-me-1").json() == {"job": "cancel-me-1", "cancelled": True}
    t.join(10)
    assert time.monotonic() - began < 5
    assert out[0].status_code == 409 and etype(out[0]) == "Cancelled"
    assert until(lambda: gone(pids[0]))
    assert live.c.delete("/api/jobs/cancel-me-1").json()["cancelled"] is False  # finished
    live.works()


def test_time_limit(live, monkeypatch):
    monkeypatch.setattr(live.runner, "timeout_s", 0.4)
    t, out = live.slow("too-slow-1")
    t.join(10)
    assert out[0].status_code == 504 and etype(out[0]) == "ComputeTimeout" and "0.4 s" in out[0].text
    monkeypatch.undo()
    live.works()


def test_worker_crash_is_a_typed_error(live):
    t, out = live.slow("crash-me-1")
    (w,) = live.runner.pool._busy
    os.kill(w.pid, KILL)  # what the kernel's out-of-memory killer does
    t.join(10)
    assert out[0].status_code == 500 and etype(out[0]) == "WorkerCrashed" and KILLED in out[0].text
    live.works()


def test_idle_worker_that_died_is_replaced(live):
    live.works()
    for w in live.runner.pool.workers():
        os.kill(w.pid, KILL)
        assert until(lambda pid=w.pid: gone(pid))
    live.works()


def test_client_disconnect_stops_the_run(live):
    body = json.dumps({"dataset_id": live.slow_id, "column": "close", "params": {"n_regimes": 3}}).encode()
    s = socket.create_connection(("127.0.0.1", live.port))
    s.sendall(b"POST /api/analyses/regimes/run HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
              b"X-Axiom-Job: hung-up-1\r\nContent-Length: %d\r\n\r\n%s" % (len(body), body))
    assert until(lambda: live.status("hung-up-1") == "running" and live.runner.pool._busy)
    (w,) = live.runner.pool._busy
    s.close()
    assert until(lambda: live.status("hung-up-1") is None, 5) and until(lambda: gone(w.pid))
    live.works()


def test_cancel_while_queued(live, monkeypatch):
    monkeypatch.setattr(limits, "SLOTS", threading.BoundedSemaphore(1))
    assert limits.SLOTS.acquire(blocking=False)
    out: list = []
    t = threading.Thread(target=lambda: out.append(httpx.post(
        f"{BASE}:{live.port}/api/simlab/run", json={"simulator": "kelly_sim"}, headers={"X-Axiom-Job": "queued-1"}, timeout=60)))
    t.start()
    assert until(lambda: live.status("queued-1") == "queued")
    assert live.c.delete("/api/jobs/queued-1").json()["cancelled"] is True
    t.join(5)
    assert out[0].status_code == 409 and etype(out[0]) == "Cancelled"
    limits.SLOTS.release()
    assert limits._waiting == 0
    monkeypatch.undo()
    live.works()


def test_concurrent_runs_and_cancels_leave_nothing_behind(live):
    """Cancels at random moments, including just before and after the answer: each run answers 200 or Cancelled."""
    def one(k: int, out: list) -> None:
        with httpx.Client(base_url=f"{BASE}:{live.port}", timeout=60) as c:
            job = f"storm-{k:04d}"
            res: list = []
            body = {"dataset_id": live.small, "column": "close"}
            t = threading.Thread(target=lambda: res.append(httpx.post(
                f"{BASE}:{live.port}/api/analyses/describe/run", json=body, headers={"X-Axiom-Job": job}, timeout=60)))
            t.start()
            time.sleep(0.03 * (k % 6))
            said = c.delete(f"/api/jobs/{job}").json()["cancelled"] if k % 3 else False
            t.join()
            out.append((said, res[0].status_code))

    out: list = []
    threads = [threading.Thread(target=one, args=(k, out)) for k in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(out) == 12 and all(code == (409 if said else 200) for said, code in out), out
    live.works()
    assert until(lambda: len(live.runner.pool.workers()) <= jobs.MAX_IDLE)


SPREAD = [
    ("describe", {}), ("volatility", {}), ("hurst", {"params": {"n_shuffles": 20}}), ("drawdowns", {}), ("var_es", {}),
    ("cointegration", {"panel": ["close", "a0"], "params": {"n_sim": 200}}), ("pf_hrp", {"panel": ["close", "a0", "a1"]}),
    ("rv_cone", {"panel": ["open", "high", "low", "close"]}), ("rb_bootstrap", {"params": {"n_boot": 200}}),
    ("describe", {"column": "nope"}), ("describe", {"params": {"nope": 1}}), ("evt", {}), ("pf_hrp", {"panel": ["close"]}),
]
SIMS = [
    {"simulator": "gbm", "seed": 3, "params": {"n_paths": 20}}, {"simulator": "gbm", "column": "close", "ds": True},
    {"simulator": "strategy_tester", "ds": True, "params": {"rule": "ema_cross", "compare_rules": ["momentum"]}},
    {"simulator": "manual_replay", "ds": True, "params": {"orders": "50:buy:10;80:close", "start_bar": 40}},
    {"simulator": "strategy_tester"}, {"simulator": "nope"},
]


def test_isolated_results_equal_in_process_results(live):
    content = bars(420, seed=4, extra=2)
    plain = TestClient(create_app(), base_url=BASE)
    ids = {id(c): upload(c, content) for c in (plain, live.c)}
    calls = [("/api/research/bundle", {"ds": True, "preset": "quick"}), ("/api/analyses/describe/run", {"dataset_id": "ds_none"}),
             ("/api/analyses/describe/run", {})]
    for aid, spec in SPREAD:
        body = {"ds": True, "params": spec.get("params", {})}
        body |= {"columns": spec["panel"]} if "panel" in spec else {"column": spec.get("column", "close")}
        calls.append((f"/api/analyses/{aid}/run", body))
    calls += [("/api/simlab/run", s) for s in SIMS]
    seen = set()
    for path, body in calls:
        got = []
        for c in (plain, live.c):
            b = {**body, "dataset_id": ids[id(c)]} if body.get("ds") else dict(body)
            b.pop("ds", None)
            got.append(c.post(path, json=b))
        assert got[0].status_code == got[1].status_code, (path, body, got[1].text)
        cmp = rerun._Comparison()
        cmp.walk("", got[0].json(), got[1].json())
        assert cmp.count == 0 and all("session" in p for p in cmp.not_compared), (path, body, cmp.differences)
        seen.add(got[0].status_code)
    assert seen >= {200, 404, 422}
    # with nothing loaded both say so
    empty = create_app(isolate=True)
    empty.state.jobs.pool = live.runner.pool
    r = [TestClient(a, base_url=BASE).post("/api/analyses/describe/run", json={}) for a in (create_app(), empty)]
    assert r[0].json() == r[1].json() and etype(r[1]) == "NoDataError"


def test_unexpected_error_is_generic_and_redacted(live, monkeypatch, caplog):
    secret = "sk-very-secret-123"
    live.app.state.axiom.keys.set("fred", secret)
    monkeypatch.setattr(jobs.Worker, "call", lambda self, msg: ("failed", ("OddError", f"trace {secret}"), [("axiom.app", 30, f"w {secret}")]))
    r = live.c.post("/api/analyses/describe/run", json={"dataset_id": live.small, "column": "close"})
    assert r.status_code == 500 and etype(r) == "InternalError" and r.json()["error"]["message"].startswith("OddError while")
    assert "trace ***" in caplog.text and "w ***" in caplog.text and secret not in caplog.text + r.text
    monkeypatch.setattr(jobs.Worker, "call", lambda self, msg: ("typed", ("SystemExit", "x"), []))  # not on the list
    assert etype(live.c.post("/api/analyses/describe/run", json={"dataset_id": live.small, "column": "close"})) == "InternalError"
    live.app.state.axiom.keys.clear("fred")


def test_worker_is_told_only_what_the_run_needs(monkeypatch):
    app = create_app()
    state = app.state.axiom
    c = TestClient(app, base_url=BASE)
    a, b = upload(c, bars(50), "a.csv"), upload(c, bars(50, seed=9), "other-file.csv")
    state.keys.set("alpaca", "PRIVATE-KEY-1")
    state.keys.set_secret("alpaca", "PRIVATE-SECRET-2")
    task = jobs.Task("analysis", "describe", {"dataset_id": a, "column": "close"})
    msg = jobs.message_for(state, task, 5.0)
    assert set(msg) == {"kind", "name", "body", "datasets", "loaded", "limit_s"} and [d.id for d in msg["datasets"]] == [a]
    wire = pickle.dumps(msg)
    assert b"PRIVATE" not in wire and b"other-file" not in wire and b.encode() not in wire
    both = jobs.Task("analysis", "granger", {"series": [{"dataset_id": a, "column": "close"}, {"dataset_id": b, "column": "close"}]})
    assert {d.id for d in jobs.message_for(state, both, 5.0)["datasets"]} == {a, b}
    monkeypatch.setattr(os, "environ", {"FRED_API_KEY": "k", "APCA-API-SECRET-KEY": "s", "PATH": "p"})
    jobs._forget_secrets()
    assert dict(os.environ) == {"PATH": "p"}


UNGUARDED = """
import os, sys, time
print("side effect", flush=True)
from axiom.app import jobs
w = jobs.Worker(); w.wait_ready()
print(w.pid, flush=True)
if len(sys.argv) > 1:
    w._conn.send({"kind": "simulation", "name": "", "body": {"simulator": "ising",
                  "params": {"L": 64, "n_therm": 3000, "n_meas": 3000, "algo": "metropolis"}}, "datasets": [], "loaded": 0, "limit_s": 60})
time.sleep(60)
"""


@pytest.mark.skipif(sys.platform != "linux", reason="reads /proc")
def test_worker_ignores_main_and_dies_with_its_parent(tmp_path):
    script = tmp_path / "unguarded.py"  # no `if __name__ == "__main__"`: a plain spawn would run it again
    script.write_text(UNGUARDED)
    p = subprocess.Popen([sys.executable, str(script), "busy"], stdout=subprocess.PIPE, text=True)
    try:
        assert p.stdout.readline().strip() == "side effect"
        pid = int(p.stdout.readline())  # the next line is the pid, not a second "side effect"
        time.sleep(0.3)
        assert not gone(pid)
    finally:
        p.kill()
        p.wait()
    assert until(lambda: gone(pid), 2)  # in the middle of a computation of several seconds


@pytest.mark.skipif(sys.platform != "linux", reason="reads /proc")
def test_the_real_server_uses_workers_and_stops_them():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    p = subprocess.Popen([sys.executable, "-m", "axiom.app", "--port", str(port), "--log-level", "error"], stderr=subprocess.PIPE, text=True)
    try:
        c = httpx.Client(base_url=f"{BASE}:{port}", timeout=60)

        def up() -> bool:
            try:
                return c.get("/api/health").status_code == 200
            except httpx.TransportError:
                return False

        assert until(up, 30)
        assert c.post("/api/simlab/run", json={"simulator": "kelly_sim"}).status_code == 200
        with open(f"/proc/{p.pid}/task/{p.pid}/children") as f:
            children = [int(x) for x in f.read().split()]
        assert children
        p.send_signal(signal.SIGINT)
        err = p.communicate(timeout=20)[1]
    finally:
        p.kill()
    assert until(lambda: all(gone(x) for x in children)), children
    assert "Traceback" not in err, err


# ------------------------------------------------------------------------------------------------ in-process mode
def test_in_process_running_job_cannot_be_cancelled(monkeypatch):
    app = create_app()
    assert app.state.jobs.pool is None
    began, release = threading.Event(), threading.Event()

    def slow(state, task):
        began.set()
        release.wait(10)
        return b"{}"

    monkeypatch.setattr(jobs, "compute", slow)

    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=BASE) as c:
            run = asyncio.create_task(c.post("/api/simlab/run", json={}, headers={"X-Axiom-Job": "in-process"}))
            while not began.is_set():
                await asyncio.sleep(0.01)
            r = await c.delete("/api/jobs/in-process")
            release.set()
            return r.json(), (await run).status_code

    assert asyncio.run(go()) == ({"job": "in-process", "cancelled": False}, 200)


@pytest.mark.parametrize("bad", ["short", "x" * 65, "has space", "semi;colon", "dots.not.ok"])
def test_job_ids_are_checked(bad):
    c = TestClient(create_app(), base_url=BASE)
    r = c.post("/api/simlab/run", json={"simulator": "kelly_sim"}, headers={"X-Axiom-Job": bad})
    assert r.status_code == 422 and etype(r) == "InvalidInput"
    assert c.delete(f"/api/jobs/{bad}").status_code == 422
    assert c.delete("/api/jobs/never-seen").json() == {"job": "never-seen", "cancelled": False}


def test_time_limit_setting(monkeypatch):
    monkeypatch.setenv("AXIOM_COMPUTE_TIMEOUT_S", "7.5")
    assert create_app().state.jobs.timeout_s == 7.5
    for bad in ("0", "-1", "nan", "soon"):
        monkeypatch.setenv("AXIOM_COMPUTE_TIMEOUT_S", bad)
        with pytest.raises(ValueError, match="AXIOM_COMPUTE_TIMEOUT_S"):
            create_app()
    monkeypatch.delenv("AXIOM_COMPUTE_TIMEOUT_S")
    assert create_app().state.jobs.timeout_s == 120


# ------------------------------------------------------------------------------------------------ re-running a save
@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("AXIOM_HOME", str(tmp_path))
    return tmp_path


def save(c, kind: str, path: str, request: dict, body: dict) -> str:
    r = c.post(path, json=body)
    assert r.status_code == 200, r.text
    s = c.post("/api/saves", json={"kind": kind, "title": "t", "request": request, "response": r.json()})
    assert s.status_code == 200, s.text
    return s.json()["save_id"]


def test_rerun_reproduces_every_kind_after_a_restart(home):
    c = TestClient(create_app(), base_url=BASE)
    did, two = upload(c, bars(300, extra=1)), upload(c, bars(300, seed=2), "two.csv")
    items = []
    b = {"dataset_id": did, "column": "close", "params": {}}
    items.append(save(c, "analysis", "/api/analyses/describe/run", {"analysis": "describe", **b}, b))
    b = {"dataset_id": did, "preset": "quick"}
    items.append(save(c, "research_bundle", "/api/research/bundle", b, b))
    b = {"simulator": "gbm", "seed": 5, "params": {"n_paths": 5}}
    items.append(save(c, "simulation", "/api/simlab/run", b, b))
    b = {"simulator": "strategy_tester", "dataset_id": did, "params": {"rule": "momentum"}}
    items.append(save(c, "strategy_test", "/api/simlab/run", {**b, "annotations": []}, b))
    b = {"series": [{"dataset_id": did, "column": "close"}, {"dataset_id": two, "column": "close"}], "params": {}}
    items.append(save(c, "analysis", "/api/analyses/lead_lag/run", {"analysis": "lead_lag", **b}, b))
    b = {"datasets": [{"dataset_id": did, "column": "close"}, {"dataset_id": two, "column": "close"}]}
    items.append(save(c, "analysis", "/api/compare", {"analysis": "compare", **b}, b))

    fresh = TestClient(create_app(), base_url=BASE)
    r = fresh.post(f"/api/saves/{items[0]}/rerun")
    assert r.status_code == 409 and etype(r) == "DatasetMissing" and "x.csv" in r.text
    assert fresh.post(f"/api/saves/{items[2]}/rerun", json={}).json()["comparison"]["identical"] is True  # needs no data
    new = upload(fresh, bars(300, extra=1)), upload(fresh, bars(300, seed=2), "two.csv")
    assert did not in new
    for sid in items:
        r = fresh.post(f"/api/saves/{sid}/rerun")
        assert r.status_code == 200, r.text
        cmp = r.json()["comparison"]
        assert cmp["identical"] and cmp["dataset_match"] and cmp["code_match"] and cmp["n_differences"] == 0, cmp
    # the strategy tester plots the raw price series, which a save never keeps: that is said, not counted as equal
    cmp = fresh.post(f"/api/saves/{items[3]}/rerun").json()["comparison"]
    assert any(p.startswith("result.series[") for p in cmp["not_compared"])


@pytest.mark.parametrize("isolated", [False, True])
def test_trials_are_counted_in_the_app_not_in_a_worker(isolated, live, home):
    c = live.c if isolated else TestClient(create_app(), base_url=BASE)
    did = upload(c, bars(300, seed=31))
    answers = []
    for fast in (10, 12, 12):
        b = {"simulator": "strategy_tester", "dataset_id": did, "params": {"sma_fast": fast}}
        answers.append(c.post("/api/simlab/run", json=b).json())
        assert "trial_records" not in json.dumps(answers[-1])
    count = [next(t for t in a["result"]["tables"] if t.get("session"))["rows"][0][1] for a in answers]
    assert count == [1, 2, 2]
    s = c.post("/api/saves", json={"kind": "strategy_test", "title": "t", "request": {**b, "params": {"sma_fast": 10}}, "response": answers[0]})
    cmp = c.post(f"/api/saves/{s.json()['save_id']}/rerun").json()["comparison"]
    assert cmp["identical"] and any("session" in p for p in cmp["not_compared"])  # 1 then, 2 now: not a difference of the run


def test_rerun_on_other_data_says_so(home):
    c = TestClient(create_app(), base_url=BASE)
    did = upload(c, bars(300))
    b = {"dataset_id": did, "column": "close"}
    sid = save(c, "analysis", "/api/analyses/describe/run", {"analysis": "describe", **b}, b)
    other = upload(c, bars(300, seed=8), "other.csv")
    r = c.post(f"/api/saves/{sid}/rerun", json={"dataset_id": other}).json()["comparison"]
    assert r["dataset_match"] is False and r["identical"] is False and any("not a reproduction" in n for n in r["notes"])
    assert len(r["differences"]) == rerun.MAX_DIFFERENCES < r["n_differences"]
    assert set(r["differences"][0]) == {"path", "saved", "now"}
    assert c.post(f"/api/saves/{sid}/rerun", json={"dataset_id": did}).json()["comparison"]["dataset_match"] is True
    assert c.post(f"/api/saves/{sid}/rerun", json={"dataset_id": "ds_gone"}).status_code == 404
    assert c.post(f"/api/saves/{sid}/rerun", json={"nope": 1}).status_code == 422
    assert c.post("/api/saves/sv_none/rerun").status_code == 404


def test_rerun_same_file_read_differently_is_not_a_match(home):
    """The raw hash is equal, the table is not: found, but never called the same data."""
    raw = "date,close\n" + "".join(f"{1 + i % 12:02d}/{1 + i % 11:02d}/20{10 + i // 12},{100 + i % 7}\n" for i in range(60))
    first, second = (TestClient(create_app(), base_url=BASE) for _ in range(2))
    did = upload(first, raw.encode(), date_order="dmy", sort_by_date="true")
    b = {"dataset_id": did, "column": "close"}
    sid = save(first, "analysis", "/api/analyses/drawdowns/run", {"analysis": "drawdowns", **b}, b)
    upload(second, raw.encode(), date_order="mdy", sort_by_date="true")
    r = second.post(f"/api/saves/{sid}/rerun")
    assert r.status_code == 200 and r.json()["comparison"]["dataset_match"] is False


def test_rerun_refuses_what_it_cannot_run_and_tells_other_code(home):
    c = TestClient(create_app(), base_url=BASE)
    s = c.post("/api/saves", json={"kind": "analysis", "title": "drawings", "request": {}, "response": {}}).json()["save_id"]
    r = c.post(f"/api/saves/{s}/rerun")
    assert r.status_code == 422 and etype(r) == "InvalidInput"
    b = {"simulator": "kelly_sim", "seed": 1}
    sid = save(c, "simulation", "/api/simlab/run", b, b)
    p = home / "saves" / f"{sid}.json"
    d = json.loads(p.read_text())
    d["code_version"] = "axiom-0.0.1"
    d["response"]["result"]["tables"][0]["title"] = "older title"
    p.write_text(json.dumps(d))
    cmp = c.post(f"/api/saves/{sid}/rerun").json()["comparison"]
    assert cmp["code_match"] is False and cmp["n_differences"] == 1 and cmp["identical"] is False
    assert cmp["differences"][0]["path"] == "result.tables[0].title" and cmp["differences"][0]["saved"] == "older title"


def test_comparison_rules():
    def diffs(a, b):
        c = rerun._Comparison()
        c.walk("", a, b)
        return [d["path"] for d in c.differences], c.not_compared

    assert diffs({"x": [1.0, None, 3]}, {"x": [1.0 + 1e-12, None, 3.0]}) == ([], [])
    assert diffs({"x": [1.0, None]}, {"x": [1.0 + 1e-8, 0.0]})[0] == ["x[0]", "x[1]"]
    assert diffs({"x": 0.0}, {"x": 1e-15})[0] == ["x"]  # relative only: nothing small is waved through
    assert diffs({"x": True}, {"x": 1})[0] == ["x"]
    assert diffs({"x": [1, 2]}, {"x": [1]})[0] == ["x.length"]
    assert diffs({"a": 1}, {"b": 1})[0] == ["a", "b"]
    assert diffs({"t": "ds_0123456789ab too short", "computed_at": 1}, {"t": "ds_ba9876543210 too short"}) == ([], [])
    assert diffs({"x": {"omitted": "raw data (not saved by default)", "length": 3}}, {"x": [1, 2, 3]}) == ([], ["x"])
    assert diffs({"x": {"omitted": "raw data (not saved by default)", "length": 3}}, {"x": [1, 2]})[0] == ["x.length"]


def test_rerun_goes_through_the_job_path(home, monkeypatch):
    c = TestClient(create_app(), base_url=BASE)
    b = {"simulator": "kelly_sim", "seed": 1}
    sid = save(c, "simulation", "/api/simlab/run", b, b)
    monkeypatch.setattr(limits, "SLOTS", threading.BoundedSemaphore(1))
    monkeypatch.setattr(limits, "SLOT_WAIT_S", 0.01)
    assert limits.SLOTS.acquire(blocking=False)
    assert c.post(f"/api/saves/{sid}/rerun").status_code == 503
    limits.SLOTS.release()
    assert c.post(f"/api/saves/{sid}/rerun", headers={"X-Axiom-Job": "bad id"}).status_code == 422


# ------------------------------------------------------------------------------------------------ CSV dialects
EU = {"delimiter": "semicolon", "decimal": "comma"}


def parse(text: str, **kw):
    return parse_upload("f.csv", text.encode(), auto_date=True, **kw)


def test_european_csv_is_exact():
    u = parse("Date;close;volume;n;name\n31.12.2024;1.234,56;1.234.567;7;a\n02.01.2025;-0,1;;8;b 1,5\n", **EU)
    assert u.data["close"].tolist() == [1234.56, -0.1] and u.data["volume"].iloc[0] == 1234567 and np.isnan(u.data["volume"].iloc[1])
    assert u.data["n"].dtype == np.int64 and u.data["name"].tolist() == ["a", "b 1,5"]
    assert u.data["Date"].tolist() == [pd.Timestamp("2024-12-31"), pd.Timestamp("2025-01-02")]
    steps = " | ".join(u.provenance.transformations)
    assert "delimiter=semicolon, decimal=comma" in steps and "'close': removed thousands points" in steps


def test_european_round_trip_matches_the_plain_file():
    rng = np.random.default_rng(1)
    v = np.round(rng.lognormal(6, 3, 500), 4)
    v[::50] = np.nan

    def eu(x: float) -> str:
        return "" if np.isnan(x) else f"{x:,.4f}".translate(str.maketrans(",.", ".,"))

    got = parse("v;w\n" + "".join(f"{eu(x)};x\n" for x in v), **EU).data["v"].to_numpy()
    assert np.array_equal(got, v, equal_nan=True)


@pytest.mark.parametrize("bad", ["1.5", "0.123", "1.23,4", "1,234.56", "1234.567,8", "12.34.567,8", "1,234,567", "01.234"])
def test_invalid_grouping_is_refused(bad):
    with pytest.raises(UploadError, match="decimal"):
        parse(f"date;v\n2024-01-01;{bad}\n2024-01-02;2,5\n2024-01-03;2,5\n", **EU)


def test_omitted_options_are_named_in_the_refusal():
    eu = "date;v\n2024-01-01;1.234,5\n"
    with pytest.raises(UploadError, match="semicolon-separated.*delimiter.*decimal"):
        parse(eu)
    with pytest.raises(UploadError, match="decimal set to 'comma'"):
        parse(eu, delimiter="semicolon")
    with pytest.raises(UploadError, match="'1.234'.*decimal"):  # could be 1234 or 1.234: 1000 times apart
        parse("date;v\n2024-01-01;1.234\n", delimiter="semicolon")
    assert parse("date;v\n2024-01-01;1.234\n", delimiter="semicolon", decimal="point").data["v"].tolist() == [1.234]
    assert parse("date;v\n2024-01-01;1.2345\n", delimiter="semicolon").data["v"].tolist() == [1.2345]
    u = parse("date;v\n2024-01-01;1.234\n", **EU)
    assert u.data["v"].tolist() == [1234] and "read as 1234" in u.warnings[0]
    with pytest.raises(UploadError, match="tab-separated"):
        parse("date\tv\n2024-01-01\t1.5\n")
    with pytest.raises(UploadError, match="comma-separated"):
        parse("date,v\n2024-01-01,1.5\n", delimiter="semicolon")
    for kw in ({"delimiter": ";"}, {"decimal": ","}):
        with pytest.raises(UploadError, match="must be one of"):
            parse("a\n1\n", **kw)
    with pytest.raises(UploadError, match="CSV files only"):
        parse_upload("f.xlsx", b"x", decimal="comma")


def test_decimal_comma_in_a_comma_separated_file():
    assert parse('date,v\n2024-01-01,"1.234,5"\n2024-01-02,2\n', decimal="comma").data["v"].tolist() == [1234.5, 2]
    for rows in ("2024-01-01,1,5\n", '2024-01-01,"1,5"\n2024-01-02,1,5\n'):
        with pytest.raises(UploadError, match="quotes"):
            parse("date,v\n" + rows, decimal="comma")
    with pytest.raises(UploadError, match="no quoted number"):
        parse("date,v\n2024-01-01,1.5\n", decimal="comma")
    with pytest.raises(UploadError, match="fields"):  # a=1, b=5 or a=1,5 and b missing
        parse('date,a,b\n2024-01-01,"1,5",2\n2024-01-02,1,5,\n', decimal="comma")


@pytest.mark.parametrize("name,ch", [("semicolon", ";"), ("tab", "\t"), ("pipe", "|")])
def test_other_delimiters_keep_the_safety_checks(name, ch):
    f = {"delimiter": name}
    text = "date,v\n03/04/2024,1.5\n04/04/2024,2.5\n".replace(",", ch)
    with pytest.raises(UploadError, match="date_order"):
        parse(text, **f)
    assert parse(text, date_order="dmy", **f).data["date"].iloc[0] == pd.Timestamp("2024-04-03")
    assert parse(f"date{ch}v\n2024-01-01{ch}1.5{ch}\n", **f).data["v"].tolist() == [1.5]
    with pytest.raises(UploadError, match="more fields"):
        parse(f"date{ch}v\n2024-01-01{ch}1.5{ch}9\n", **f)
    with pytest.raises(UploadError, match="duplicate"):
        parse(f"v{ch}v\n1{ch}2\n", **f)
    with pytest.raises(UploadError, match="limit is 1000"):
        parse(ch.join(f"c{i}" for i in range(1001)) + "\n", **f)
    tv = parse("time,open,high,low,close,Volume\n1700000000,1.5,2.5,1,2,5\n".replace(",", ch), **f)
    assert list(tv.data)[:2] == ["date", "open"] and tv.data["date"].iloc[0].year == 2023


def test_long_cells_do_not_slow_the_number_check():
    cell = "1," * 60_000 + "x"
    began = time.monotonic()
    u = parse(f"a;b\n{cell};1,5\n", **EU)
    assert u.data["b"].tolist() == [1.5] and time.monotonic() - began < 5


def test_dialect_through_the_api():
    c = TestClient(create_app(), base_url=BASE)
    r = c.post("/api/uploads", files={"file": ("e.csv", b"date;v\n2024-01-01;1.234,5\n")}, data=EU)
    assert r.status_code == 200 and r.json()["preview_rows"][0]["v"] == 1234.5
    assert any("decimal=comma" in t for t in r.json()["provenance"][0]["transformations"])
    r = c.post("/api/uploads", files={"file": ("e.csv", b"date;v\n2024-01-01;1.234,5\n")}, data={"delimiter": "", "decimal": ""})
    assert r.status_code == 422 and etype(r) == "UploadError" and "delimiter" in r.text


# ------------------------------------------------------------------------------------------------ catalogue
def test_every_analysis_has_a_catalogue_entry():
    missing = [a.id for a in analyses.ANALYSES.values()
               if a.id not in catalog.CATALOG and a.fn.__module__ != "axiom.app.analyses_validation"]
    assert not missing, f"add these to axiom/app/catalog.py: {missing}"
    assert not set(catalog.CATALOG) - set(analyses.ANALYSES)
    assert len({c for c, _ in catalog.CATALOG.values()} | {catalog.DEFAULT_CATEGORY}) <= 8
    for aid, (_, shape) in catalog.CATALOG.items():
        assert shape in ("series", "panel", "ohlc", "chain")
        assert (shape == "series") == (analyses.ANALYSES[aid].kind == "series"), aid
    assert catalog.lookup("new_one", "panel") == ("Validation", "panel")


def test_shapes_match_what_the_analyses_accept():
    """A plain panel is refused, by name of the missing fields, exactly where the catalogue asks for more."""
    c = TestClient(create_app(), base_url=BASE)
    did = upload(c, bars(300, extra=3))
    for aid, (_, shape) in catalog.CATALOG.items():
        if shape in ("ohlc", "chain"):
            r = c.post(f"/api/analyses/{aid}/run", json={"dataset_id": did, "columns": ["a0", "a1"]})
            assert r.status_code == 422 and re.search(r"open, high, low, close|chain is missing", r.text), (aid, r.text)


def test_parameters_have_labels():
    c = TestClient(create_app(), base_url=BASE)
    lists = {"analysis": c.get("/api/analyses").json(), "simulator": c.get("/api/simlab/simulators").json()}
    for item in [*lists["analysis"], *lists["simulator"]]:
        assert all(p["label"] and "_" not in p["label"] for p in item["params"]), item["id"]
        assert len({p["label"] for p in item["params"]}) == len(item["params"]), (item["id"], [p["label"] for p in item["params"]])
    assert all(a["category"] and a["shape"] for a in lists["analysis"])
    used = {(i.id, p["name"]) for i in [*analyses.ANALYSES.values(), *simlab.SIMULATORS.values()] for p in i.meta()["params"]}
    assert set(catalog.OWN_LABELS) <= used
    assert catalog.label("brand_new_setting") == "Brand new setting"
