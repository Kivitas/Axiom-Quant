"""Compute budget: per-analysis row caps and a bound on concurrent heavy jobs. Inputs are refused, never truncated.

Row caps were set from single-core timings on random data so that one request stays in the order of 10 s:
regimes (2 regimes) 10 000 rows 6-11 s over three seeds, (3 regimes) 3 333 rows ~15 s; dcc_garch 10 000 rows 6 s with
5 columns, 12 s with 8; cdar_portfolio 20 000 > 30 s. hurst needs no cap of its own (100 000 rows ~1 s, ~5 s with 500
shuffles; it analyses at most the last 20 000).
"""

from __future__ import annotations

import asyncio
import contextlib
import math
import os
import threading
import time
from typing import Any, AsyncIterator, Callable

from starlette.concurrency import run_in_threadpool

from axiom.app.state import InvalidInputError

DEFAULT_MAX_ROWS = 100_000
MAX_PANEL_COLUMNS = 200
MAX_PANEL_CELLS = 1_000_000
_CHAINS = ("chain_iv", "chain_parity", "chain_greeks", "chain_svi", "chain_localvol")
_ITERATIVE = ("cointegration", "johansen_vecm", "st_tail_dependence", "entropy", "rb_bootstrap", "rb_kelly", "rb_walkforward",
              "change_points")
MAX_ROWS = {
    **dict.fromkeys(_ITERATIVE, 50_000),
    **dict.fromkeys(("ou_fit", "pairs_spread", *_CHAINS), 20_000),
    "cdar_portfolio": 10_000,
    "regimes": 10_000,
    "dcc_garch": 10_000,
}
MAX_COLUMNS = {"dcc_garch": 8}
REGIMES_BUDGET = 10_000 * 3 * 2  # rows x restarts x regimes (3 regimes count double: several times slower)

MAX_INDICATOR_CELLS = 2_000_000  # rows x output columns of one indicator request
# rolling GARCH VaR refits: each costs about 40 ms plus 20 ms per 1000 rows of window, so this keeps a run near 10-15 s
GARCH_BUDGET = 600_000  # refits x (2000 + window)

SLOTS = threading.BoundedSemaphore(3)
UPLOAD_SLOTS = threading.BoundedSemaphore(2)  # parsing one file can take several times its size in memory
SLOT_WAIT_S = 30.0
MAX_WAITING = 16  # requests queued for a slot beyond this are refused at once
_waiting = 0
COMPUTE_TIMEOUT_S = 120.0  # one computation in a worker process (axiom/app/jobs.py); see compute_timeout_s


class TooLargeError(InvalidInputError):
    """The input is larger than this computation accepts."""


class BusyError(RuntimeError):
    pass


def check_size(analysis_id: str, rows: int, columns: int, params: dict[str, Any], panel: bool) -> None:
    cap = MAX_ROWS.get(analysis_id, DEFAULT_MAX_ROWS)
    why = ""
    if analysis_id == "regimes":
        k = int(params.get("n_regimes") or 2)
        per_row = max(int(params.get("n_starts") or 3), 3) * k * (2 if k > 2 else 1)
        cap = min(cap, REGIMES_BUDGET // per_row)
        why = " with these n_starts / n_regimes"
    if analysis_id == "var_es" and params.get("method") in ("garch_n", "fhs"):
        window, step = int(params.get("window") or 250), int(params.get("step") or 21)
        refits = -(-max(rows - 1 - window, 0) // step)
        allowed = GARCH_BUDGET // (2000 + window)
        if refits > allowed:
            need = -(-(rows - 1 - window) // allowed)
            how = f"raise step to at least {need}" if need <= 252 else "use a shorter sample (no allowed step is large enough)"
            raise TooLargeError(f"var_es with method {params['method']} would refit GARCH {refits} times; the limit is {allowed}. "
                                f"Nothing was truncated: {how}, or use method 'hist' or 'normal'.")
    if panel:
        max_cols = MAX_COLUMNS.get(analysis_id, MAX_PANEL_COLUMNS)
        if columns > max_cols:
            raise TooLargeError(f"{analysis_id} accepts at most {max_cols} columns; {columns} were selected")
        cap = min(cap, MAX_PANEL_CELLS // max(columns, 1))
    if rows > cap:
        raise TooLargeError(f"{analysis_id} accepts at most {cap} rows{why}; the input has {rows}. Nothing was truncated: "
                            "resample to coarser bars or upload a shorter sample.")


def check_indicator_cells(cells: int) -> None:
    if cells > MAX_INDICATOR_CELLS:
        raise TooLargeError(f"indicators would return more than {MAX_INDICATOR_CELLS} values (rows x output columns). Nothing was "
                            "truncated: ask for fewer indicators at once, or resample to coarser bars.")


@contextlib.asynccontextmanager
async def slot(upload: bool = False, check: Callable[[], None] | None = None) -> AsyncIterator[None]:
    """Hold a compute (or upload) slot. The wait happens on the event loop, so queued requests hold no thread and cheap
    requests stay responsive; the queue itself is bounded. ``check`` runs while waiting and may raise to give the place up."""
    global _waiting
    sem = UPLOAD_SLOTS if upload else SLOTS
    busy = BusyError("other computations are still running; try again in a moment")
    if not sem.acquire(blocking=False):
        if _waiting >= MAX_WAITING:
            raise busy
        _waiting += 1
        try:
            deadline = time.monotonic() + SLOT_WAIT_S
            while not sem.acquire(blocking=False):
                if check is not None:
                    check()
                if time.monotonic() >= deadline:
                    raise busy
                await asyncio.sleep(0.05)
        finally:
            _waiting -= 1
    try:
        yield
    finally:
        sem.release()


async def run_bounded(fn: Callable, *args: Any, upload: bool = False) -> Any:
    """Run ``fn`` in a worker thread once a slot is free."""
    async with slot(upload):
        return await run_in_threadpool(fn, *args)


def compute_timeout_s() -> float:
    """Seconds one isolated computation may take (``AXIOM_COMPUTE_TIMEOUT_S``)."""
    raw = os.environ.get("AXIOM_COMPUTE_TIMEOUT_S", "").strip()
    if not raw:
        return COMPUTE_TIMEOUT_S
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"AXIOM_COMPUTE_TIMEOUT_S must be a positive number of seconds, not {raw!r}")
    return value
