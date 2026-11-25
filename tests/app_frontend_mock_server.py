"""Tiny contract-conforming MOCK of docs/APP_API.md, used ONLY by tests/test_app_frontend.py.

Everything it returns is a contract-shape fixture generated on the fly (deterministic formulas) - it is NOT market data.
It lives under tests/ and is never imported by the app. State is empty by default, exactly like the real server.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import io
import math
import pathlib

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

STATIC = pathlib.Path(__file__).resolve().parents[1] / "axiom" / "app" / "static"
WATERMARK = "SIMULATION - not market data"
PROVIDERS = ["fred", "alphavantage", "tiingo", "polygon"]


def _err(status: int, typ: str, msg: str) -> JSONResponse:
    return JSONResponse({"error": {"type": typ, "message": msg}}, status_code=status)


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def create_app() -> FastAPI:
    app = FastAPI()
    S: dict = {"datasets": {}, "keys": {}, "seq": 0, "received_keys": []}
    app.state.S = S

    def ds_summary(d):
        return {"id": d["id"], "label": d["label"], "kind": d["prov"]["kind"], "rows": len(d["dates"]),
                "cols": len(d["columns"]), "provenance": d["prov"]}

    def new_id():
        S["seq"] += 1
        return f"ds{S['seq']}"

    @app.get("/api/health")
    def health():
        return {"ok": True, "version": "mock-contract"}

    @app.get("/api/state")
    def state():
        return {"datasets": [ds_summary(d) for d in S["datasets"].values()],
                "providers": [{"name": n, "env_var": n.upper() + "_API_KEY", "key_present": n in S["keys"], "status": "ready" if n in S["keys"] else "needs key"} for n in PROVIDERS]}

    @app.post("/api/providers/{name}/key")
    async def set_key(name: str, request: Request):
        body = await request.json()
        S["received_keys"].append(body.get("key"))
        if name not in PROVIDERS:
            return _err(404, "UnknownProviderError", f"unknown provider {name}")
        S["keys"][name] = True
        return {"key_present": True}

    @app.delete("/api/providers/{name}/key")
    def del_key(name: str):
        S["keys"].pop(name, None)
        return {"key_present": False}

    @app.post("/api/providers/{name}/fetch")
    async def fetch(name: str, request: Request):
        body = await request.json()
        if name not in S["keys"]:
            return _err(401, "MissingApiKeyError", f"{name.upper()}_API_KEY is not set; no request was made")
        if body.get("symbol") == "FAIL":
            return _err(502, "ProviderRequestError", f"{name}: HTTP 503 from upstream (timeout) <b>raw</b>")
        n = 40
        d0 = dt.date(2020, 1, 1)
        dates = [(d0 + dt.timedelta(days=i)).isoformat() for i in range(n)]
        cols = {"close": [round(100 + 5 * math.sin(i / 5) + i * 0.1, 4) for i in range(n)],
                "volume": [None if i % 9 == 4 else float(1000 + i) for i in range(n)]}
        raw = (name + body["symbol"]).encode()
        prov = {"kind": "provider", "provider": name, "endpoint": "mock/series", "params": body,
                "retrieved_at": _now(), "sha256": hashlib.sha256(raw).hexdigest(), "rows": n}
        did = new_id()
        S["datasets"][did] = {"id": did, "label": f"{name}:{body['symbol']}", "dates": dates, "columns": cols, "prov": prov}
        return {"dataset_id": did, "preview_rows": [{"date": dates[i], **{k: v[i] for k, v in cols.items()}} for i in range(min(20, n))], "provenance": prov}

    @app.post("/api/uploads")
    async def upload(file: UploadFile = File(...), sheet: str | None = Form(None)):  # noqa: B008
        raw = await file.read()
        if not file.filename.lower().endswith(".csv"):
            return _err(415, "UploadError", f"unsupported file type: {file.filename}")
        rows = list(csv.reader(io.StringIO(raw.decode())))
        if len(rows) < 2:
            return _err(422, "UploadError", "file has no data rows")
        head, body = rows[0], rows[1:]
        dates = [r[0] for r in body]
        cols = {h: [float(r[i]) if r[i] != "" else None for r in body] for i, h in enumerate(head) if i > 0}
        prov = {"kind": "upload", "filename": file.filename, "sha256": hashlib.sha256(raw).hexdigest(), "uploaded_at": _now(),
                "rows": len(body), "cols": len(head), "transformations": ["first column used as index"]}
        did = new_id()
        S["datasets"][did] = {"id": did, "label": file.filename, "dates": dates, "columns": cols, "prov": prov}
        return {"dataset_id": did, "preview_rows": [], "provenance": prov}

    @app.get("/api/datasets/{did}")
    def get_ds(did: str, limit: int = 100, offset: int = 0):
        d = S["datasets"].get(did)
        if not d:
            return _err(404, "NotFoundError", f"no dataset {did}")
        sl = slice(offset, offset + limit)
        return {"series": {"dates": d["dates"][sl], "columns": {k: v[sl] for k, v in d["columns"].items()}}, "provenance": [d["prov"]]}

    @app.delete("/api/datasets/{did}")
    def del_ds(did: str):
        S["datasets"].pop(did, None)
        return {"deleted": did}

    @app.get("/api/analyses")
    def analyses():
        return [{"id": "rolling_mean", "title": "Rolling mean", "description": "Rolling mean of one column.",
                 "inputs": [{"name": "x", "kind": "series", "min_rows": 3}],
                 "params": [{"name": "window", "type": "int", "default": 3, "min": 2, "max": 20}]},
                {"id": "summary", "title": "Summary statistics", "description": "Moments of selected columns.",
                 "inputs": [{"name": "panel", "kind": "panel", "min_rows": 2}], "params": []}]

    @app.post("/api/analyses/{aid}/run")
    async def run(aid: str, request: Request):
        body = await request.json()
        d = S["datasets"].get(body.get("dataset_id"))
        if not S["datasets"]:
            return _err(409, "NoDataError", "no datasets loaded")
        if not d:
            return _err(404, "NotFoundError", "no such dataset")
        col = body.get("column") or (body.get("columns") or [None])[0]
        vals = d["columns"][col]
        w = int((body.get("params") or {}).get("window", 3))
        roll = [None if i < w - 1 or any(v is None for v in vals[i - w + 1:i + 1]) else sum(vals[i - w + 1:i + 1]) / w for i in range(len(vals))]
        present = [v for v in vals if v is not None]
        return {"result": {"tables": [{"title": "Summary", "columns": ["column", "n", "mean"], "rows": [[col, len(present), sum(present) / len(present)]]}],
                           "series": [{"title": f"{col} and rolling mean", "dates": d["dates"], "columns": {col: vals, "rolling": roll}}],
                           "text": ["Mock contract response."]},
                "provenance": [d["prov"], {"kind": "analysis", "code_version": "mock-0", "analysis": aid, "params": body.get("params")}]}

    @app.get("/api/simlab/simulators")
    def sims():
        return [{"id": "rw", "title": "Random walk", "needs_dataset": False,
                 "params": [{"name": "steps", "type": "int", "default": 60, "min": 5, "max": 500}, {"name": "vol", "type": "float", "default": 0.5, "min": 0, "max": 5}]},
                {"id": "paper", "title": "Paper trading", "needs_dataset": True,
                 "params": [{"name": "threshold", "type": "float", "default": 0.0, "min": -5, "max": 5}]}]

    @app.post("/api/simlab/run")
    async def simrun(request: Request):
        body = await request.json()
        real = body.get("dataset_id")
        p = body.get("params") or {}
        if real:
            d = S["datasets"].get(real)
            if not d:
                return _err(404, "NotFoundError", "no such dataset")
            dates = d["dates"]
            cols = {"equity": [100 + i * 0.3 + (body["seed"] % 7) for i in range(len(dates))]}
        else:
            n = int(p.get("steps", 60))
            dates = [(dt.date(2000, 1, 1) + dt.timedelta(days=i)).isoformat() for i in range(n)]
            cols = {"path": [math.sin(i / 7 + body["seed"]) * float(p.get("vol", 1)) for i in range(n)]}
        prov = {"kind": "simulation", "simulator": body["simulator"], "params": p, "seed": body["seed"], "watermark": WATERMARK,
                "on_real_data": {"dataset_ids": [real]} if real else False}
        return {"result": {"tables": [], "series": [{"title": "Simulated path", "dates": dates, "columns": cols}], "text": []},
                "provenance": [prov], "watermark": WATERMARK,
                "banner": "simulated trading on real data - no real orders" if real else WATERMARK}

    app.mount("/", StaticFiles(directory=str(STATIC), html=True), name="static")
    return app
