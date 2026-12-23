"""Compute budget: per-analysis row caps and a bound on concurrent heavy jobs. Inputs are refused, never truncated.

Row caps were set from single-core timings on random data so that one request stays in the order of 10 s:
regimes 5 000 rows ~16 s; dcc_garch 1 000 rows ~7 s; hurst 20 000 ~15 s; cdar_portfolio 20 000 > 30 s.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from typing import Any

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
    **dict.fromkeys(("hurst", "cdar_portfolio"), 10_000),
    "regimes": 5_000,
    "dcc_garch": 3_000,
}
MAX_COLUMNS = {"dcc_garch": 8}
REGIMES_BUDGET = 5_000 * 3 * 2  # rows x restarts x regimes

SLOTS = threading.BoundedSemaphore(3)
SLOT_WAIT_S = 30.0


class TooLargeError(InvalidInputError):
    """The input is larger than this computation accepts."""


class BusyError(RuntimeError):
    pass


def check_size(analysis_id: str, rows: int, columns: int, params: dict[str, Any], panel: bool) -> None:
    cap = MAX_ROWS.get(analysis_id, DEFAULT_MAX_ROWS)
    why = ""
    if analysis_id == "regimes":
        per_row = max(int(params.get("n_starts") or 3), 3) * int(params.get("n_regimes") or 2)
        cap = min(cap, REGIMES_BUDGET // per_row)
        why = " with these n_starts / n_regimes"
    if panel:
        max_cols = MAX_COLUMNS.get(analysis_id, MAX_PANEL_COLUMNS)
        if columns > max_cols:
            raise TooLargeError(f"{analysis_id} accepts at most {max_cols} columns; {columns} were selected")
        cap = min(cap, MAX_PANEL_CELLS // max(columns, 1))
    if rows > cap:
        raise TooLargeError(f"{analysis_id} accepts at most {cap} rows{why}; the input has {rows}. Nothing was truncated: "
                            "resample to coarser bars or upload a shorter sample.")


@contextmanager
def slot():
    sem = SLOTS
    if not sem.acquire(timeout=SLOT_WAIT_S):
        raise BusyError("other computations are still running; try again in a moment")
    try:
        yield
    finally:
        sem.release()
