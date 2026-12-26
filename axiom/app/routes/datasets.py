"""Uploads, dataset views, resampling, comparison and indicators computed on a stored dataset."""

from __future__ import annotations

import datetime as dt
from typing import Any

from fastapi import APIRouter, File, Form, Query, UploadFile

from axiom.app import extras, indicators, kernel, limits, saves
from axiom.app.routes.common import BODY, ApiError, dataset_prov, json_reply
from axiom.app.serialization import preview_rows, to_series
from axiom.app.state import AppState
from axiom.app.uploads import MAX_BYTES, UploadError, column_types, parse_upload

FILE = File(...)
FORM_SHEET = Form(None)
FORM_DATE_COLUMN = Form(None)  # one object per field: FastAPI stores the field name on it
FORM_DATE_ORDER = Form(None)
FORM_DELIMITER = Form(None)
FORM_DECIMAL = Form(None)
FORM_FALSE = Form(False)
Q_LIMIT = Query(1000, ge=1, le=100000)
Q_OFFSET = Query(0, ge=0)
MAX_INDICATORS = 20


def router(state: AppState) -> APIRouter:
    r = APIRouter()

    # ---- indicators ----
    @r.post("/api/indicators")
    async def run_indicators(body: dict[str, Any] = BODY):
        return await limits.run_bounded(kernel.guarded, "indicators", state, _indicators, body)

    def _indicators(body: dict[str, Any]):
        items = body.get("indicators")
        if not isinstance(items, list) or not 1 <= len(items) <= MAX_INDICATORS:
            raise ApiError(422, "InvalidInput", f"indicators must be a list of 1 to {MAX_INDICATORS} items {{name, params}}")
        res = indicators.load_bars(state, body)
        limits.check_indicator_cells(len(res.frame) * len(items))
        cells = 0
        cols = {k: res.frame[k].to_numpy(float) for k in res.frame.columns}
        dates = res.frame.index.to_numpy() if res.has_dates else None
        labels = indicators.x_labels(res.frame.index)
        series, used = [], []
        for it in items:
            if not isinstance(it, dict) or not isinstance(it.get("name"), str):
                raise ApiError(422, "InvalidInput", "each indicator must be an object with a name")
            out, p, spec = indicators.compute(it["name"], cols, dates, it.get("params"))
            cells += len(res.frame) * len(out)
            limits.check_indicator_cells(cells)
            series.append({"title": f"{spec.label}({', '.join(str(v) for v in p.values())})", "panel": spec.panel,
                           "columns": out, "x": labels, "dates": labels})
            used.append({"name": spec.id, "params": p})
        ds = res.datasets[0]
        prov = dataset_prov(ds) + [{
            "kind": "indicators", "indicators": used, "column": res.names[0], "dataset_ids": [ds.id],
            "dataset_sha256": [ds.provenance["sha256"]], "table_sha256": [ds.table_sha256], "code_version": kernel.CODE_VERSION,
            "computed_at": dt.datetime.now(dt.timezone.utc).isoformat(), "notes": res.notes,
            "note": "computed only from the dataset above; warm-up and missing values are null"}]
        return json_reply(200, {"series": series, "provenance": prov})

    # ---- uploads / datasets ----
    @r.post("/api/uploads")
    async def upload(file: UploadFile = FILE, sheet: str | None = FORM_SHEET, date_column: str | None = FORM_DATE_COLUMN,
                     sort_by_date: bool = FORM_FALSE, date_order: str | None = FORM_DATE_ORDER,
                     delimiter: str | None = FORM_DELIMITER, decimal: str | None = FORM_DECIMAL):
        return await limits.run_bounded(_upload, file, sheet, date_column, sort_by_date, date_order, delimiter, decimal, upload=True)

    def _upload(file: UploadFile, sheet: str | None, date_column: str | None, sort_by_date: bool, date_order: str | None,
                delimiter: str | None, decimal: str | None):
        content = file.file.read(MAX_BYTES + 1)
        name = file.filename or "upload"
        if saves.SAVE_MARKER.encode() in content:
            raise UploadError("this file is AXIOM saved research (a simulation or analysis export), never data: it cannot be loaded as a dataset")
        sh: str | int | None = None
        if sheet not in (None, ""):
            sh = int(sheet) if len(sheet) <= 4 and sheet.isascii() and sheet.isdigit() else sheet
        dc = date_column if date_column not in (None, "") else None
        up = parse_upload(name, content, date_column=dc, sheet=sh, sort_by_date=sort_by_date, date_order=date_order or None,
                          auto_date=True, delimiter=delimiter or None, decimal=decimal or None)
        ds = state.datasets.add_upload(up.provenance.filename, up.data, up.provenance)
        return json_reply(200, {"dataset_id": ds.id, "label": ds.label, "columns": [str(c) for c in ds.data.columns],
                           "rows": int(ds.data.shape[0]), "preview_rows": preview_rows(ds.data), "provenance": dataset_prov(ds),
                           "column_types": column_types(ds.data), "warnings": list(up.warnings)})

    @r.get("/api/datasets/{dataset_id}")
    def get_dataset(dataset_id: str, limit: int = Q_LIMIT, offset: int = Q_OFFSET):
        ds = state.datasets.get(dataset_id)
        return json_reply(200, {"series": to_series(ds.data, offset, limit), "total_rows": int(ds.data.shape[0]), "offset": offset,
                           "limit": limit, "dataset": {k: v for k, v in ds.summary().items() if k != "provenance"},
                           "provenance": dataset_prov(ds)})

    @r.delete("/api/datasets/{dataset_id}")
    def delete_dataset(dataset_id: str):
        state.datasets.delete(dataset_id)
        return json_reply(200, {"deleted": dataset_id})

    # ---- resample (derived dataset) and compare ----
    @r.post("/api/resample")
    async def resample(body: dict[str, Any] = BODY):
        return await limits.run_bounded(lambda: json_reply(200, kernel.guarded("resample", state, extras.resample_dataset, state, body)))

    @r.post("/api/compare")
    async def compare(body: dict[str, Any] = BODY):
        return await limits.run_bounded(lambda: json_reply(200, kernel.guarded("compare", state, extras.compare, state, body)))

    return r
