"""Named, cancellable computations: analyses, research bundles, simulations and dataset comparisons.

Isolated mode (``python -m axiom.app``): each run is sent to a warm worker process (``spawn``) over that worker's own pipe,
one run at a time. Cancelling, the time limit and a client that disconnects all kill the worker; the slot is given back once
the process is gone and a replacement is started. A worker receives the request body, the run's name and the datasets the
body refers to, and nothing else: never the key store. It also deletes key-like environment variables when it starts.

In-process mode (``create_app()`` default): runs happen in a thread, which cannot be stopped, so only a queued run can be
cancelled and there is no time limit.
"""

from __future__ import annotations

import asyncio
import logging
import multiprocessing
import os
import re
import signal
import sys
import threading
import time
import types
import uuid
from dataclasses import dataclass
from multiprocessing.connection import Connection
from multiprocessing.connection import wait as wait_handles
from typing import Any, Callable

from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import Response

from axiom.app import analyses, bundle, extras, kernel, limits, simlab, strategy
from axiom.app.routes.common import ApiError, json_reply
from axiom.app.security import format_redacted, redact
from axiom.app.state import (
    AppState,
    DatasetNotFoundError,
    DatasetStore,
    InsufficientDataError,
    InvalidInputError,
    NoDataError,
    StoredDataset,
    UnavailableError,
)

log = logging.getLogger("axiom.app.jobs")

JOB_HEADER = "x-axiom-job"
JOB_ID = re.compile(r"[A-Za-z0-9_-]{8,64}")
START_TIMEOUT_S = 60.0  # importing the numerical stack takes a few seconds; not counted in the compute limit
MAX_IDLE = 3  # as many as there are compute slots
CLOSE_JOIN_S = 15.0  # how long closing the pool waits for workers already being closed
_SECRET_NAME = re.compile(r"(?i)(key|token|secret|password)")
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,79}")
# the only exceptions a worker can raise in the parent; everything else is the generic, redacted internal error
_TYPED = {c.__name__: c for c in (InvalidInputError, InsufficientDataError, UnavailableError, NoDataError, DatasetNotFoundError,
                                  limits.TooLargeError)}


class CancelledJobError(RuntimeError):
    """The run was cancelled (or its client went away)."""


class ComputeTimeoutError(RuntimeError):
    """The run passed the time limit and was stopped."""


class WorkerCrashedError(RuntimeError):
    """The worker process ended without an answer (out of memory, a crash in native code)."""


class RemoteFailure(RuntimeError):
    """Base of the unexpected errors re-created from a worker: they carry the type name only."""


# ------------------------------------------------------------------------------------------------ the computation
@dataclass(frozen=True)
class Task:
    kind: str  # "analysis" | "bundle" | "simulation" | "compare"
    name: str  # analysis id; "" for the other kinds
    body: dict[str, Any]

    @property
    def what(self) -> str:
        if self.kind == "simulation":
            sim = self.body.get("simulator")
            return f"simulation {sim}" if isinstance(sim, str) and sim in simlab.SIMULATORS else "simulation"
        return f"analysis {self.name}" if self.kind == "analysis" else "research bundle" if self.kind == "bundle" else self.kind


def compute(state: AppState, task: Task) -> bytes:
    """The JSON body of the answer. The same code runs in a thread and in a worker process."""
    if task.kind == "analysis":
        out = analyses.run_analysis(state, task.name, task.body)
    elif task.kind == "bundle":
        out = bundle.run_bundle(state, task.body)
    elif task.kind == "simulation":
        out = kernel.guarded("simulation", state, simlab.run_simulation, state, task.body)
    elif task.kind == "compare":
        out = kernel.guarded("compare", state, extras.compare, state, task.body)
    else:
        raise AssertionError(task.kind)
    return bytes(json_reply(200, out).body)


def referenced_datasets(state: AppState, body: Any) -> list[StoredDataset]:
    """The loaded datasets whose id appears anywhere in ``body``."""
    loaded = {d.id: d for d in state.datasets.list()}
    found: dict[str, StoredDataset] = {}
    todo = [body]
    while todo:
        o = todo.pop()
        if isinstance(o, str) and o in loaded:
            found[o] = loaded[o]
        elif isinstance(o, dict):
            todo.extend(o.values())
        elif isinstance(o, list):
            todo.extend(o)
    return list(found.values())


def message_for(state: AppState, task: Task, limit_s: float) -> dict[str, Any]:
    """Everything a worker is told about a run."""
    return {"kind": task.kind, "name": task.name, "body": task.body, "datasets": referenced_datasets(state, task.body),
            "loaded": len(state.datasets), "limit_s": limit_s}


# ------------------------------------------------------------------------------------------------ worker process
class _SentDatasets(DatasetStore):
    """The datasets sent with one run; ``len`` is the number loaded in the app, so 'no data' means the same as there."""

    def __init__(self, items: list[StoredDataset], loaded: int) -> None:
        super().__init__()
        self._items = {d.id: d for d in items}
        self._loaded = loaded

    def __len__(self) -> int:
        return self._loaded


class _Records(logging.Handler):
    """Keeps warnings and errors so that the parent can log them with its own redaction."""

    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.items: list[tuple[str, int, str]] = []

    def emit(self, record: logging.LogRecord) -> None:
        if len(self.items) < 50:
            self.items.append((record.name, record.levelno, record.getMessage()[:20_000]))


def _execute(msg: dict[str, Any]) -> tuple[str, Any]:
    state = AppState()
    state.datasets = _SentDatasets(msg["datasets"], msg["loaded"])
    # leave room for the last section: a bundle that uses up its budget must still answer before the time limit
    bundle.TIME_BUDGET_S = min(_BUNDLE_BUDGET_S, 0.75 * msg["limit_s"])
    try:
        return "ok", compute(state, Task(msg["kind"], msg["name"], msg["body"]))
    except Exception as exc:
        typed = next((c.__name__ for c in type(exc).__mro__ if _TYPED.get(c.__name__) is c), None)
        if typed:
            return "typed", (typed, str(exc.args[0]) if exc.args else "")
        return "failed", (type(exc).__name__, format_redacted(exc, str))


_BUNDLE_BUDGET_S = bundle.TIME_BUDGET_S


def _exit_with_parent() -> None:
    parent = multiprocessing.parent_process()
    if parent is not None:
        parent.join()
        os._exit(1)  # also ends a computation that nobody is waiting for


def _forget_secrets() -> None:
    """Drop provider keys inherited through the environment; no computation needs one."""
    for name in [n for n in os.environ if _SECRET_NAME.search(n)]:
        del os.environ[name]


def _worker_main(conn: Connection) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C reaches the whole terminal group; the parent decides
    _forget_secrets()
    threading.Thread(target=_exit_with_parent, daemon=True).start()
    records = _Records()
    logger = logging.getLogger("axiom")
    logger.addHandler(records)
    logger.propagate = False
    conn.send("ready")
    while True:
        try:
            msg = conn.recv()
            if msg == "ping":
                conn.send("ready")
                continue
        except (EOFError, OSError):
            return
        records.items = []
        outcome = _execute(msg)
        del msg
        try:
            conn.send((*outcome, records.items))
        except OSError:  # the parent is gone
            return


# ------------------------------------------------------------------------------------------------ worker, seen from the parent
_PROCESS_LOCK = threading.Lock()  # start, poll and kill never overlap, so a signal cannot reach a pid that was reused


class Worker:
    """One process and its pipe. Only the thread inside ``_talk`` touches the pipe; ``kill`` may be called from anywhere."""

    def __init__(self) -> None:
        ctx = multiprocessing.get_context("spawn")
        self._conn, child = ctx.Pipe(duplex=True)
        self._proc = ctx.Process(target=_worker_main, args=(child,), name="axiom-worker", daemon=True)
        self._use = threading.Lock()
        self._closed = False
        self.dead = False
        self.exitcode: int | None = None
        self.started = time.monotonic()
        self.startup_s: float | None = None
        with _PROCESS_LOCK:
            # spawn re-imports the parent's __main__ script in the child, which would run an unguarded script again.
            # A worker needs nothing from it, so it is shown an empty module while the child is started.
            main = sys.modules["__main__"]
            sys.modules["__main__"] = types.ModuleType("__main__")
            try:
                self._proc.start()
            finally:
                sys.modules["__main__"] = main
        child.close()
        self.pid = self._proc.pid

    def _poll(self) -> bool:
        """True while the process runs."""
        with _PROCESS_LOCK:
            if self.exitcode is None and not self._closed:
                self.exitcode = self._proc.exitcode
            return self.exitcode is None and not self._closed

    def alive(self) -> bool:
        return not self.dead and self._poll()

    def kill(self) -> None:
        self.dead = True
        with _PROCESS_LOCK:
            if self.exitcode is None and not self._closed:
                self._proc.kill()

    def _wait_exit(self, timeout: float = 10.0) -> None:
        end = time.monotonic() + timeout
        wait_handles([self._proc.sentinel], timeout)
        while self._poll() and time.monotonic() < end:
            time.sleep(0.002)

    def _talk(self, fn: Callable[[], Any]) -> Any:
        with self._use:
            try:
                if self._closed:
                    raise EOFError
                return fn()
            except (EOFError, OSError):
                self.dead = True
                if not self._closed:
                    self._wait_exit(2.0)  # let it finish dying by itself, so that the exit code is its own
                    self.kill()
                    self._wait_exit()
                raise WorkerCrashedError(
                    f"the process running this computation ended unexpectedly (exit code {self.exitcode}); it may have run out "
                    "of memory. The app is still running: try a smaller input.") from None
            except BaseException:  # the pipe may hold half a message
                self.kill()
                raise

    def wait_ready(self) -> None:
        """Until a new worker has started, or an idle one has shown that it is still there."""
        def wait() -> None:
            if self.startup_s is None:
                self._conn.recv()
                self.startup_s = time.monotonic() - self.started
            else:
                self._conn.send("ping")
                self._conn.recv()

        self._talk(wait)

    def call(self, msg: dict[str, Any]) -> tuple[str, Any, list[tuple[str, int, str]]]:
        def exchange() -> Any:
            self._conn.send(msg)
            return self._conn.recv()

        return self._talk(exchange)

    def close(self) -> None:
        """Stop the process and release its handles (waits for the thread using the pipe, which ``kill`` unblocks)."""
        self.kill()
        with self._use:
            if self._closed:
                return
            self._wait_exit()
            with _PROCESS_LOCK:
                self._closed = True
                self._conn.close()
                if self.exitcode is not None:
                    self._proc.close()


def _start_thread(fn: Callable[[], Any]) -> None:
    threading.Thread(target=fn, daemon=True).start()


class WorkerPool:
    """Idle workers, the most recently used first (its caches are warm). One is kept ready; more start on demand."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._idle: list[Worker] = []
        self._busy: set[Worker] = set()
        self._closing: set[threading.Thread] = set()
        self._closed = False

    def workers(self) -> list[Worker]:
        with self._lock:
            return [*self._idle, *self._busy]

    def start(self) -> None:
        with self._lock:
            self._closed = False
            if not self._idle:
                self._idle.append(Worker())

    def take(self) -> Worker:
        with self._lock:
            if self._closed:
                raise limits.BusyError("the app is shutting down")
            while self._idle:
                w = self._idle.pop()
                if w.alive():
                    break
                self._discard(w)
            else:
                w = Worker()
            self._busy.add(w)
            return w

    def _discard(self, w: Worker) -> None:
        """Close ``w`` in the background and remember the thread; the caller holds the lock."""
        t = threading.Thread(target=w.close, daemon=True)
        t.start()
        self._closing = {x for x in self._closing if x.is_alive()} | {t}

    def give(self, w: Worker) -> None:
        with self._lock:
            self._busy.discard(w)
            if w.alive() and not self._closed and len(self._idle) < MAX_IDLE:
                self._idle.append(w)
                return
            self._discard(w)
            if not self._closed and not self._idle:
                try:
                    self._idle.append(Worker())
                except OSError as exc:
                    log.error("could not start a replacement worker: %s", exc)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            workers = [*self._idle, *self._busy]
            self._idle.clear()
        for w in workers:
            w.kill()
        for w in workers:
            w.close()
        with self._lock:
            closing = list(self._closing)
        # multiprocessing joins its children at exit and fails on one that is being closed at that moment
        end = time.monotonic() + CLOSE_JOIN_S
        for t in closing:
            t.join(max(0.0, end - time.monotonic()))


# ------------------------------------------------------------------------------------------------ jobs
class Job:
    """One request's run. ``stop`` may come from another event loop or thread."""

    def __init__(self, job_id: str, what: str) -> None:
        self.id, self.what = job_id, what
        self.status = "queued"
        self.created = time.monotonic()
        self.stopped = asyncio.Event()
        self._loop = asyncio.get_running_loop()
        self._lock = threading.Lock()
        self._stop = False
        self._can_stop = True

    def info(self) -> dict[str, Any]:
        return {"job": self.id, "what": self.what, "elapsed_s": round(time.monotonic() - self.created, 1), "status": self.status}

    def stop(self) -> bool:
        """True if the run will answer ``Cancelled``."""
        with self._lock:
            if self._can_stop and not self._stop:
                self._stop = True
                try:
                    self._loop.call_soon_threadsafe(self.stopped.set)
                except RuntimeError:  # its event loop is gone, and the request with it
                    return False
            return self._stop

    def check(self) -> None:
        if self._stop:
            raise CancelledJobError("the computation was cancelled")

    def seal(self) -> None:
        """No ``stop`` works from here on; raises if one already did, so that its ``True`` holds however the run ended."""
        with self._lock:
            self._can_stop = False
            self.check()

    def advance(self, status: str, can_stop: bool) -> None:
        """Move on, unless the run was stopped first; from then on ``stop`` works only if ``can_stop``."""
        with self._lock:
            self.check()
            self.status, self._can_stop = status, can_stop


def valid_job_id(job_id: str) -> str:
    if not JOB_ID.fullmatch(job_id):
        raise InvalidInputError("a job id has 8 to 64 characters from A-Z, a-z, 0-9, '_' and '-'")
    return job_id


def _in_thread(fn: Callable[[], Any]) -> asyncio.Future:
    """``fn`` in a daemon thread, so that a run cannot keep the interpreter from exiting."""
    loop = asyncio.get_running_loop()
    fut = loop.create_future()

    def settle(result: Any, exc: BaseException | None) -> None:
        if not fut.cancelled():
            fut.set_exception(exc) if exc is not None else fut.set_result(result)

    def run() -> None:
        try:
            out = (fn(), None)
        except BaseException as exc:
            out = (None, exc)
        try:
            loop.call_soon_threadsafe(settle, *out)
        except RuntimeError:  # the event loop is closed: nobody is waiting
            pass

    fut.add_done_callback(lambda f: f.cancelled() or f.exception())  # an abandoned result is not worth a warning
    _start_thread(run)
    return fut


async def _wait_disconnect(request: Request, job: Job) -> None:
    while (await request.receive())["type"] != "http.disconnect":
        pass
    job.stop()


class JobRunner:
    def __init__(self, state: AppState, isolate: bool = False) -> None:
        self.state = state
        self.pool = WorkerPool() if isolate else None
        self.timeout_s = limits.compute_timeout_s()
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            return [j.info() for j in self._jobs.values()]

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(valid_job_id(job_id))
        return job is not None and job.stop()

    def _register(self, request: Request, what: str) -> Job:
        given = request.headers.get(JOB_HEADER)
        job = Job(valid_job_id(given) if given is not None else f"job_{uuid.uuid4().hex}", what)
        with self._lock:
            if job.id in self._jobs:
                raise ApiError(409, "InvalidInput", "this X-Axiom-Job id is in use by a run that has not finished")
            self._jobs[job.id] = job
        return job

    async def reply(self, request: Request, task: Task) -> Response:
        return Response(await self.run(request, task), media_type="application/json", headers={"Cache-Control": "no-store"})

    async def run(self, request: Request, task: Task, what: str = "") -> bytes:
        """Queue for a slot, compute, and return the JSON body. ``request`` must already have been read to its end."""
        job = self._register(request, what or task.what)
        watch = asyncio.ensure_future(_wait_disconnect(request, job)) if self.pool else None
        try:
            async with limits.slot(check=job.check):
                job.advance("running", can_stop=self.pool is not None)
                if self.pool is None:
                    out = await run_in_threadpool(compute, self.state, task)
                else:
                    out = await self._isolated(self.pool, job, task)
                job.advance("finished", can_stop=False)
                if task.kind == "simulation":  # the session's trial count lives here, not in a worker
                    out = await run_in_threadpool(strategy.add_session_trials, self.state, out)
                return out
        except asyncio.CancelledError:  # the server is stopping and gave up waiting: answer instead of a traceback
            if self.pool is None:
                raise
            raise CancelledJobError("the computation was cancelled because the app is stopping") from None
        except Exception:
            job.seal()  # a run that failed as it was cancelled answers Cancelled, not its own error
            raise
        finally:
            if watch is not None:
                watch.cancel()
            with self._lock:
                del self._jobs[job.id]

    async def _ready_worker(self, pool: WorkerPool, job: Job) -> Worker:
        while True:
            try:
                worker = pool.take()
            except OSError as exc:
                raise WorkerCrashedError(f"no process could be started for this computation ({type(exc).__name__})") from None
            was_idle = worker.startup_s is not None
            try:
                await self._race(job, worker, worker.wait_ready, START_TIMEOUT_S,
                                 f"no process for this computation was ready within {START_TIMEOUT_S:g} s, so it was not started. "
                                 "The machine may be overloaded: try again.")
                return worker
            except BaseException as exc:
                pool.give(worker)
                if not (was_idle and isinstance(exc, WorkerCrashedError)):  # one that died while idle has lost nothing
                    raise

    async def _isolated(self, pool: WorkerPool, job: Job, task: Task) -> bytes:
        worker = await self._ready_worker(pool, job)
        try:
            msg = message_for(self.state, task, self.timeout_s)
            status, value, records = await self._race(
                job, worker, lambda: worker.call(msg), self.timeout_s,
                f"the computation was stopped after {self.timeout_s:g} s (the limit; AXIOM_COMPUTE_TIMEOUT_S). "
                "Use a shorter sample or smaller settings.")
        finally:
            pool.give(worker)
        scrub = self.state.keys.scrub
        for name, level, text in records:
            logging.getLogger(name).log(level, "%s", redact(text, scrub))
        if status == "ok":
            return value
        name, text = value
        if status == "typed" and name in _TYPED:
            raise _TYPED[name](text)
        log.error("a worker failed on %s\n%s", job.what, redact(text, scrub))
        name = name if _IDENTIFIER.fullmatch(name) else "RemoteFailure"
        raise type(name, (RemoteFailure,), {})("the computation failed in its worker process (logged above)")

    async def _race(self, job: Job, worker: Worker, fn: Callable[[], Any], limit_s: float, too_long: str) -> Any:
        """``fn`` against the time limit and ``job.stop``; whichever ends it early kills the worker first. ``too_long`` is
        the message if it was the limit."""
        fut = _in_thread(fn)
        stop = asyncio.ensure_future(job.stopped.wait())
        try:
            await asyncio.wait({fut, stop}, timeout=limit_s, return_when=asyncio.FIRST_COMPLETED)
            if fut.done():
                return fut.result()
            worker.kill()
            await asyncio.wait({fut})  # returns once the process is gone
            job.check()
            raise ComputeTimeoutError(too_long)
        finally:
            stop.cancel()
            if not fut.done():  # this request itself was cancelled
                worker.kill()
