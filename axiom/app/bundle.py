"""One-click stock research tearsheet / bundle runner.

Runs a curated set of existing analyses on a user-loaded dataset via ``analyses.run_analysis`` (zero
duplicated math, strict provenance chaining, per-section error/skip isolation).
"""

from __future__ import annotations

import datetime as dt
import logging
import time
import uuid
from typing import Any

from axiom.app import analyses
from axiom.app.limits import TooLargeError
from axiom.app.security import format_redacted
from axiom.app.state import (
    AppState,
    InsufficientDataError,
    InvalidInputError,
    NoDataError,
    UnavailableError,
)

log = logging.getLogger("axiom.app.bundle")
TIME_BUDGET_S = 120.0

PRESETS: dict[str, list[tuple[str, dict[str, Any]]]] = {
    "quick": [
        ("describe", {}),
        ("volatility", {}),
        ("var_es", {}),
        ("drawdowns", {}),
        ("coherent_risk_cdar", {}),
    ],
    "risk_focus": [
        ("describe", {}),
        ("volatility", {}),
        ("var_es", {}),
        ("evt", {}),
        ("coherent_risk_cdar", {}),
        ("drawdowns", {}),
        ("tail_diagnostics", {}),
        ("har_rv", {}),
    ],
    "full_stock": [
        ("describe", {}),
        ("volatility", {}),
        ("regimes", {"n_starts": 1}),
        ("var_es", {}),
        ("evt", {}),
        ("coherent_risk_cdar", {}),
        ("drawdowns", {}),
        ("hurst", {}),
        ("tail_diagnostics", {}),
        ("seasonality", {}),
        ("acf_arch", {}),
        ("har_rv", {}),
        ("paper_backtest", {"rule": "momentum"}),
        ("rv_estimators", {}),
    ],
}


def _pick_column(ds_data, requested: str | None) -> str:
    columns = [str(c) for c in ds_data.columns]
    if requested is not None:
        if requested not in columns:
            raise InvalidInputError(f"column {requested!r} not found in dataset; available: {columns}")
        return requested
    low = {c.lower(): c for c in columns}
    for cand in ("close", "adj_close", "value", "price"):
        if cand in low:
            return low[cand]
    import pandas as pd

    for c in columns:
        if c.lower() not in ("date", "time", "timestamp") and pd.api.types.is_numeric_dtype(ds_data[c]) and not pd.api.types.is_bool_dtype(ds_data[c]):
            return c
    raise InvalidInputError("dataset contains no numeric column to analyze")


def _has_ohlc(columns: list[str]) -> bool:
    low = {c.lower() for c in columns}
    return {"open", "high", "low", "close"}.issubset(low)


def run_bundle(state: AppState, body: dict[str, Any]) -> dict[str, Any]:
    if len(state.datasets) == 0:
        raise NoDataError("no dataset loaded; connect a provider with your own API key or upload a file first")
    ds_id = body.get("dataset_id")
    if not isinstance(ds_id, str) or not ds_id:
        raise InvalidInputError("dataset_id is required")
    ds = state.datasets.get(ds_id)
    cols = [str(c) for c in ds.data.columns]
    col = _pick_column(ds.data, body.get("column"))
    preset = body.get("preset") or "full_stock"
    if not isinstance(preset, str):
        raise InvalidInputError("preset must be a string")
    if preset not in PRESETS:
        raise InvalidInputError(f"unknown preset {preset!r}; choose one of {sorted(PRESETS)}")
    overrides = body.get("params") or {}
    if not isinstance(overrides, dict):
        raise InvalidInputError("params must be an object")

    sections: list[dict[str, Any]] = []
    ok_n = skip_n = err_n = 0
    ohlc_ok = _has_ohlc(cols)

    deadline = time.monotonic() + TIME_BUDGET_S
    for aid, default_params in PRESETS[preset]:
        meta = analyses.ANALYSES.get(aid)
        if meta is None:
            continue
        title = meta.title
        raw_ov = overrides.get(aid)
        if raw_ov is not None and not isinstance(raw_ov, dict):
            raise InvalidInputError(f"params[{aid!r}] must be an object")
        ov = raw_ov or {}
        if time.monotonic() > deadline:
            skip_n += 1
            sections.append({"id": aid, "title": title, "status": "skipped",
                             "reason": f"the bundle's time budget of {TIME_BUDGET_S:g} s was used up; run it on its own"})
            continue
        if aid == "rv_estimators":
            if not ohlc_ok:
                skip_n += 1
                sections.append({
                    "id": aid,
                    "title": title,
                    "status": "skipped",
                    "reason": "requires open, high, low, close columns",
                })
                continue
            low = {c.lower(): c for c in cols}
            sec_body = {
                "dataset_id": ds_id,
                "columns": [low["open"], low["high"], low["low"], low["close"]],
                "params": {**default_params, **ov},
            }
        else:
            sec_body = {
                "dataset_id": ds_id,
                "column": col,
                "params": {**default_params, **ov},
            }
        try:
            out = analyses.run_analysis(state, aid, sec_body)
            ok_n += 1
            sections.append({
                "id": aid,
                "title": title,
                "status": "ok",
                "result": out.get("result"),
                "provenance": out.get("provenance"),
            })
        except (InsufficientDataError, UnavailableError, TooLargeError) as exc:
            skip_n += 1
            sections.append({"id": aid, "title": title, "status": "skipped", "reason": str(exc)})
        except InvalidInputError as exc:
            err_n += 1
            sections.append({"id": aid, "title": title, "status": "error", "reason": str(exc)})
        except Exception as exc:  # one section must not take down the bundle
            err_n += 1
            log.error("bundle section %s failed\n%s", aid, format_redacted(exc, state.keys.scrub))
            sections.append({"id": aid, "title": title, "status": "error",
                             "reason": f"{type(exc).__name__} while computing this section"})

    prov = [analyses.dataset_provenance(ds), {
        "kind": "research_bundle",
        "preset": preset,
        "column": col,
        "dataset_ids": [ds.id],
        "dataset_sha256": [ds.provenance["sha256"]],
        "table_sha256": [ds.table_sha256],
        "sections_run": [s["id"] for s in sections if s["status"] == "ok"],
        "code_version": analyses.CODE_VERSION,
        "computed_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }]
    return {
        "bundle_id": "bnd_" + uuid.uuid4().hex[:12],
        "preset": preset,
        "dataset_id": ds.id,
        "label": ds.label,
        "column": col,
        "sections": sections,
        "summary": {"ok": ok_n, "skipped": skip_n, "error": err_n},
        "provenance": prov,
    }
