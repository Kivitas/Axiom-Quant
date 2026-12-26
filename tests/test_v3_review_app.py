"""Regressions for the v0.3 review of the app layer: CSV dialects, re-running a save, cancelling and worker processes."""

from __future__ import annotations

import asyncio
import json
import threading
import time

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from axiom.app import jobs, limits, rerun  # noqa: E402
from axiom.app.server import create_app  # noqa: E402
from axiom.app.uploads import UploadError, parse_upload  # noqa: E402

BASE = "http://127.0.0.1"


def parse(text: str, **kw):
    return parse_upload("f.csv", text.encode(), auto_date=True, **kw)


# ------------------------------------------------------------------------------------------------ 1. wrong delimiter
@pytest.mark.parametrize("name,ch", [("semicolon", ";"), ("tab", "\t"), ("pipe", "|")])
@pytest.mark.parametrize("header", ["close, adj", "Kurs, EUR", "close, adj, x"])
@pytest.mark.parametrize("chosen", [None, "comma", "wrong"])
def test_comma_in_a_header_does_not_hide_the_delimiter(name, ch, header, chosen):
    text = f"Datum{ch}{header}\n2024-01-02{ch}101,5\n2024-01-03{ch}102,7\n"
    if chosen == "wrong":
        chosen = "tab" if name != "tab" else "semicolon"
    with pytest.raises(UploadError, match=f"delimiter.*{name}|{name}.*delimiter"):
        parse(text, delimiter=chosen)


@pytest.mark.parametrize("name,ch", [("semicolon", ";"), ("tab", "\t"), ("pipe", "|")])
def test_the_right_delimiter_loads_a_header_with_a_comma(name, ch):
    text = f"date{ch}close, adj\n2024-01-02{ch}101,5\n2024-01-03{ch}102,7\n"
    assert parse(text, delimiter=name, decimal="comma").data["close, adj"].tolist() == [101.5, 102.7]
    assert parse(text.replace("101,5", "101.5").replace("102,7", "102.7"), delimiter=name,
                 decimal="point").data["close, adj"].tolist() == [101.5, 102.7]
    with pytest.raises(UploadError, match="decimal set to 'comma'"):  # the delimiter is right: ask about the numbers only
        parse(text, delimiter=name)


@pytest.mark.parametrize("ch", [";", "|", "\t"])
@pytest.mark.parametrize("delimiter", [None, "comma"])
def test_comma_files_with_quoted_other_delimiters_load(ch, delimiter):
    text = f'date,"a{ch}b",note\n2024-01-02,1.5,"x{ch}y"\n2024-01-03,2.5,"p{ch}""q"""\n'
    u = parse(text, delimiter=delimiter)
    assert u.data[f"a{ch}b"].tolist() == [1.5, 2.5] and u.data["note"].tolist() == [f"x{ch}y", f'p{ch}"q"']
    assert parse(f'"date","a{ch}b"\n"2024-01-02","1{ch}5"\n', delimiter=delimiter).data.shape == (1, 2)


# ------------------------------------------------------------------------------------------------ 6, 7. numbers
@pytest.mark.parametrize("inf", ["inf", "-inf", "Infinity"])
def test_infinity_does_not_change_how_points_are_read(inf):
    def column(*values, **kw):
        return parse("v;w\n" + "".join(f"{v};a\n" for v in values), delimiter="semicolon", **kw)

    u = column("1.234", inf, "2.345", decimal="comma")
    assert u.data["v"].tolist() == [1234, float(inf), 2345] and "read as 1234" in u.warnings[0]
    assert column("1.234", inf, inf, decimal="comma").data["v"].iloc[0] == 1234
    for values in (("1.234", inf, "2.345"), ("1.234", inf, inf)):
        with pytest.raises(UploadError, match="decimal set to 'comma'"):
            column(*values)


def test_decimal_point_settles_a_thousands_comma():
    text = 'date,v\n2024-01-02,"1,234"\n2024-01-03,"-2,345"\n'
    u = parse(text, decimal="point")
    assert u.data["v"].tolist() == [1234, -2345] and not any("'v'" in w for w in u.warnings)
    assert any("thousands separators" in s and "decimal is 'point'" in s for s in u.provenance.transformations)
    kept = parse(text)
    assert kept.data["v"].tolist() == ["1,234", "-2,345"] and any("thousands or a decimal" in w for w in kept.warnings)
    for bad in ("0,123", "1,23", "12,34,567"):  # not thousands grouping: stays text
        assert parse(f'date,v\n2024-01-02,"{bad}"\n2024-01-03,"1,234"\n', decimal="point").data["v"].iloc[0] == bad


# ------------------------------------------------------------------------------------------------ 2, 8. re-running
@pytest.mark.parametrize("name", sorted(rerun._IGNORED))
def test_a_column_named_like_metadata_is_compared(name):
    for wrap in (lambda v: {"result": {"series": [{"columns": {name: v}}]}},
                 lambda v: {"sections": [{"result": {"series": [{"columns": {name: v}}]}}]},
                 lambda v: {"beta": {name: v[0]}}):
        c = rerun._Comparison()
        c.walk("", wrap([1.0, 2.0]), wrap([9.0, 2.0]))
        assert c.count == 1 and c.n_not_compared == 0, wrap([0])
    c = rerun._Comparison()
    c.walk("", {name: 1, "sections": [{name: 1}]}, {name: 2, "sections": [{name: 2}]})
    assert c.count == 0  # the structural places are still ignored


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("AXIOM_HOME", str(tmp_path))
    return tmp_path


def table(column: str) -> bytes:
    rows = "".join(f"{1 + i % 12:02d}/{1 + i % 11:02d}/20{10 + i // 12},{100 + i % 7 + i / 100}\n" for i in range(60))
    return f"date,{column}\n{rows}".encode()


def saved(c, column: str, **form) -> tuple[str, str]:
    """Upload, run ``describe`` on ``column`` and save it: (dataset id, save id)."""
    did = c.post("/api/uploads", files={"file": ("x.csv", table(column))}, data=form).json()["dataset_id"]
    body = {"dataset_id": did, "column": column}
    r = c.post("/api/analyses/describe/run", json=body)
    assert r.status_code == 200, r.text
    s = c.post("/api/saves", json={"kind": "analysis", "title": "t", "request": {"analysis": "describe", **body}, "response": r.json()})
    assert s.status_code == 200, s.text
    return did, s.json()["save_id"]


def edit(home, save_id: str, change) -> None:
    p = home / "saves" / f"{save_id}.json"
    d = json.loads(p.read_text())
    change(d)
    p.write_text(json.dumps(d))


def test_rerun_of_a_column_called_provenance(home):
    c = TestClient(create_app(), base_url=BASE)
    _, sid = saved(c, "provenance", date_order="dmy", sort_by_date="true")

    def change(d):
        d["response"]["result"]["series"][0]["columns"]["provenance"][0] += 1

    edit(home, sid, change)
    cmp = c.post(f"/api/saves/{sid}/rerun").json()["comparison"]
    assert cmp["identical"] is False and cmp["n_differences"] == 1 and cmp["n_not_compared"] == 0, cmp


@pytest.mark.parametrize("given", [False, True])
def test_a_save_without_a_table_hash_never_claims_the_same_data(home, given):
    first, second = (TestClient(create_app(), base_url=BASE) for _ in range(2))
    _, sid = saved(first, "close", date_order="dmy", sort_by_date="true")
    edit(home, sid, lambda d: [p.pop("table_sha256", None) for p in d["provenance"]])
    other = second.post("/api/uploads", files={"file": ("x.csv", table("close"))},
                        data={"date_order": "mdy", "sort_by_date": "true"}).json()["dataset_id"]
    r = second.post(f"/api/saves/{sid}/rerun", json={"dataset_id": other} if given else {})
    cmp = r.json()["comparison"]
    assert r.status_code == 200 and cmp["dataset_match"] is False and cmp["dataset_checked"] is False
    assert any("could not be checked" in n for n in cmp["notes"]) and not any("is not the table" in n for n in cmp["notes"])


# ------------------------------------------------------------------------------------------------ 3, 5. jobs
def run_and_cancel(monkeypatch, failure: Exception) -> tuple[bool, int, str]:
    """In-process: the run is cancelled while queued for a slot, and the wait then fails with ``failure``."""
    app = create_app()
    said: list[bool] = []

    class Slot:
        async def __aenter__(self):
            said.append(app.state.jobs.cancel("cancel-while-failing"))
            raise failure

        async def __aexit__(self, *exc):
            return False

    monkeypatch.setattr(limits, "slot", lambda check: Slot())
    c = TestClient(app, base_url=BASE, raise_server_exceptions=False)
    r = c.post("/api/simlab/run", json={"simulator": "kelly_sim"}, headers={"X-Axiom-Job": "cancel-while-failing"})
    return said[0], r.status_code, r.json()["error"]["type"]


@pytest.mark.parametrize("failure", [limits.BusyError("busy"), RuntimeError("boom")])
def test_a_cancel_that_says_true_beats_a_failure(monkeypatch, failure):
    assert run_and_cancel(monkeypatch, failure) == (True, 409, "Cancelled")


class FakeWorker:
    startup_s = 1.0

    def __init__(self, outcome=None) -> None:
        self.outcome = outcome
        self.released = threading.Event()

    def wait_ready(self) -> None:
        if self.outcome is None:  # never ready
            self.released.wait(10)
            raise jobs.WorkerCrashedError("killed")

    def call(self, msg):
        return self.outcome()

    def kill(self) -> None:
        self.released.set()


class FakePool:
    def __init__(self, worker) -> None:
        self.worker = worker

    def take(self):
        return self.worker

    def give(self, w) -> None:
        pass


class Request:
    headers = {jobs.JOB_HEADER: "race-job-1"}

    async def receive(self):
        await asyncio.sleep(60)


def isolated(worker, during=None):
    """Run a simulation through the isolated path with a stand-in worker; returns (what stop said, the error)."""
    async def go():
        runner = jobs.JobRunner(create_app().state.axiom)
        runner.pool = FakePool(worker)
        said: list[bool] = []
        if during:
            during(worker, lambda: said.append(runner.cancel("race-job-1")))
        try:
            await runner.run(Request(), jobs.Task("simulation", "", {"simulator": "kelly_sim"}))
        except Exception as exc:
            return said, exc
        return said, None

    return asyncio.run(go())


@pytest.mark.parametrize("status,value", [("typed", ("InvalidInputError", "bad")), ("failed", ("ValueError", "trace"))])
def test_cancel_that_arrives_as_the_computation_fails(status, value):
    """The answer is there but not yet delivered when the cancel comes: ``True`` must still mean ``Cancelled``."""
    def during(worker, cancel):
        loop = asyncio.get_running_loop()

        def outcome():
            done = threading.Event()
            loop.call_soon_threadsafe(lambda: (cancel(), done.set()))
            done.wait(5)
            return status, value, []

        worker.outcome = outcome

    said, exc = isolated(FakeWorker(lambda: None), during)
    assert said == [True] and isinstance(exc, jobs.CancelledJobError), (said, exc)


def test_start_timeout_has_its_own_message(monkeypatch):
    monkeypatch.setattr(jobs, "START_TIMEOUT_S", 0.05)
    worker = FakeWorker()
    worker.startup_s = None
    _, exc = isolated(worker)
    assert isinstance(exc, jobs.ComputeTimeoutError)
    assert "start" in str(exc) and "0.05 s" in str(exc) and "AXIOM_COMPUTE_TIMEOUT_S" not in str(exc), str(exc)


# ------------------------------------------------------------------------------------------------ 4. closing
def test_close_waits_for_the_threads_that_close_dead_workers(monkeypatch):
    """A ``Process.close`` still running at exit races multiprocessing's own join ("process object is closed")."""
    closed = threading.Event()

    class Dead:
        def alive(self):
            return False

        def kill(self):
            pass

        def close(self):
            time.sleep(0.3)
            closed.set()

    pool = jobs.WorkerPool()
    pool._closed = True  # no replacement process
    w = Dead()
    pool._busy.add(w)
    pool.give(w)
    pool.close()
    assert closed.is_set()


def test_stop_while_busy_leaves_no_thread_closing(monkeypatch):
    """Real processes: a worker is killed and given back while the pool closes."""
    pool = jobs.WorkerPool()
    pool.start()
    w = pool.take()
    w.wait_ready()
    w.kill()
    pool.give(w)
    pool.close()
    assert not pool.workers() and w._closed and all(not t.is_alive() for t in pool._closing)


def test_a_leading_zero_is_never_read_as_grouped_thousands():
    df = parse_upload("x.csv", b'date,v\n2024-01-02,"1,234.5"\n2024-01-03,"0,123"\n').data
    assert list(df["v"]) == ["1,234.5", "0,123"]
