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
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles

STATIC = pathlib.Path(__file__).resolve().parents[1] / "axiom" / "app" / "static"
WATERMARK = "SIMULATION - not market data"
PROVIDERS = ["fred", "alphavantage", "tiingo", "polygon"]
REAL_WM = "SIMULATED ON REAL DATA - no real orders"
CAPS = {  # contract-shape capability fixture
    "fred": {"asset_classes": ["macro", "index"], "intervals": ["1d", "1w", "1mo"], "search": True, "verified": "docs"},
    "alphavantage": {"asset_classes": ["stock", "etf", "fx", "crypto", "commodity"], "intervals": ["1d", "1h", "15m", "5m", "1m", "1w", "1mo"], "search": True, "verified": "docs"},
    "tiingo": {"asset_classes": ["stock", "etf", "crypto", "fx"], "intervals": ["1d", "1h", "1w", "1mo"], "search": False, "verified": "docs"},
    "polygon": {"asset_classes": ["stock", "etf", "index", "crypto", "fx"], "intervals": ["1d", "1h", "15m", "5m", "1m"], "search": True, "verified": "unverified"},
}
RULES = ["buy_hold", "sma_cross", "ema_cross", "rsi_reversion", "bollinger_reversion", "macd_cross", "donchian_breakout", "momentum", "vol_target"]


def _err(status: int, typ: str, msg: str) -> JSONResponse:
    return JSONResponse({"error": {"type": typ, "message": msg}}, status_code=status)


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def create_app() -> FastAPI:
    app = FastAPI()
    S: dict = {"datasets": {}, "keys": {}, "seq": 0, "received_keys": [], "saves": {}, "sseq": 0, "indicator_calls": []}
    app.state.S = S

    def ds_summary(d):
        return {"id": d["id"], "label": d["label"], "kind": d["prov"]["kind"], "rows": len(d["dates"]),
                "cols": len(d["columns"]), "provenance": d["prov"]}

    def new_id():
        S["seq"] += 1
        return f"ds{S['seq']}"

    @app.get("/api/health")
    def health():
        return {"ok": True, "version": "mock-contract", "app": "AXIOM", "developer": "kivitas"}

    @app.get("/api/state")
    def state():
        return {"datasets": [ds_summary(d) for d in S["datasets"].values()],
                "providers": [{"name": n, "env_var": n.upper() + "_API_KEY", "key_present": n in S["keys"], "status": "ready" if n in S["keys"] else "needs key"} for n in PROVIDERS]}

    @app.get("/api/providers/capabilities")
    def caps():
        return {"providers": CAPS}

    @app.get("/api/providers/{name}/search")
    def search(name: str, q: str = "", asset_class: str | None = None):
        if name not in S["keys"]:
            return _err(401, "MissingApiKeyError", f"{name.upper()}_API_KEY is not set; no request was made")
        if q == "ERR":
            return _err(502, "ProviderRequestError", f"{name}: search failed <i>upstream</i>")
        if q == "none":
            res = []
        else:
            res = [{"symbol": f"{q.upper()}{k}", "name": f"Mock instrument {k} for {q}", "asset_class": asset_class or "stock", "exchange": "MOCKX", "currency": "USD"} for k in (1, 2)]
        return {"results": res, "provenance": [{"kind": "provider", "provider": name, "endpoint": "mock/search", "params": {"q": q}, "retrieved_at": _now(), "sha256": hashlib.sha256(q.encode()).hexdigest(), "rows": len(res)}]}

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
        cap = CAPS[name]
        ac, iv = body.get("asset_class"), body.get("interval")
        if (ac and ac not in cap["asset_classes"]) or (iv and iv not in cap["intervals"]):
            return _err(422, "UnsupportedRequestError", f"{name} does not support asset_class={ac} interval={iv}")
        n = 5000 if body.get("symbol") == "BIG" else 40
        d0 = dt.date(2000, 1, 3) if n > 100 else dt.date(2020, 1, 1)
        dates = [(d0 + dt.timedelta(days=i)).isoformat() for i in range(n)]
        close = [round(100 + 5 * math.sin(i / 5) + i * (0.1 if n < 100 else 0.01) + (i % 7) * 0.2, 4) for i in range(n)]
        opn = [close[0]] + close[:-1]
        cols = {"open": opn, "high": [round(max(o, c) + 1.2, 4) for o, c in zip(opn, close)],
                "low": [round(min(o, c) - 1.1, 4) for o, c in zip(opn, close)], "close": close,
                "volume": [None if i % 9 == 4 else float(1000 + (i * 37) % 500) for i in range(n)]}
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

    @app.post("/api/indicators")
    async def indicators(request: Request):
        body = await request.json()
        S["indicator_calls"].append(body)
        d = S["datasets"].get(body.get("dataset_id"))
        if not S["datasets"]:
            return _err(409, "NoDataError", "no datasets loaded")
        if not d:
            return _err(404, "NotFoundError", "no such dataset")
        close = d["columns"].get("close") or list(d["columns"].values())[0]
        out = []
        for spec in body.get("indicators", []):
            nm, pr = spec["name"], spec.get("params") or {}
            w = int(pr.get("window", 5)) or 1
            if nm == "vwap" and "volume" not in d["columns"]:
                return _err(422, "UnsupportedRequestError", "vwap needs a volume column")
            roll = [None if i < w - 1 else sum(close[i - w + 1:i + 1]) / w for i in range(len(close))]
            if nm in ("sma", "ema", "wma", "vwap"):
                out.append({"title": f"{nm.upper()}({w})", "panel": "price", "columns": {nm: roll}, "x": d["dates"]})
            elif nm in ("bollinger", "donchian"):
                cols = {"mid": roll, "upper": [None if v is None else v + 2 for v in roll], "lower": [None if v is None else v - 2 for v in roll]}
                out.append({"title": f"{nm.upper()}({w})", "panel": "price", "columns": cols, "x": d["dates"]})
            elif nm == "macd":
                m = [None if v is None else close[i] - v for i, v in enumerate(roll)]
                out.append({"title": "MACD", "panel": "separate", "columns": {"macd": m, "signal": [None if v is None else v * 0.8 for v in m], "hist": [None if v is None else v * 0.2 for v in m]}, "x": d["dates"]})
            else:
                out.append({"title": f"{nm.upper()}({w})", "panel": "separate", "columns": {nm: [None if v is None else (close[i] - v) for i, v in enumerate(roll)]}, "x": d["dates"]})
        return {"series": out, "provenance": [d["prov"]]}

    def _save_or_404(sid):
        return S["saves"].get(sid)

    @app.post("/api/saves")
    async def save_post(request: Request):
        b = await request.json()
        if b.get("kind") not in ("analysis", "simulation", "strategy_test") or not b.get("title"):
            return _err(422, "ValidationError", "kind and title are required")
        S["sseq"] += 1
        sid = f"sv{S['sseq']}"
        resp = b.get("response") or {}
        rec = {"save_id": sid, "kind": b["kind"], "title": b["title"], "notes": b.get("notes"), "saved_at": _now(), "request": b.get("request"), "response": resp,
               "watermark": resp.get("watermark") if b["kind"] != "analysis" else None, "code_version": "mock-0"}
        S["saves"][sid] = rec
        return {"save_id": sid, "saved_at": rec["saved_at"]}

    @app.get("/api/saves")
    def save_list():
        return [{k: r[k] for k in ("save_id", "kind", "title", "saved_at", "watermark")} for r in S["saves"].values()]

    @app.get("/api/saves/{sid}/export")
    def save_export(sid: str, format: str = "json"):
        r = _save_or_404(sid)
        if not r:
            return _err(404, "NotFoundError", "no such save")
        head = "AXIOM by kivitas"
        sim = r["watermark"] or ""
        if format == "json":
            import json
            return Response(json.dumps({"header": head, **r}), media_type="application/json", headers={"Content-Disposition": f'attachment; filename="{sid}.json"'})
        text = f"{head}\n{sim}\n{r['title']}\n{r['notes'] or ''}\n"
        if format == "md":
            return Response("# " + head + "\n\n" + (f"**{sim}**\n\n" if sim else "") + f"## {r['title']}\n\n{r['notes'] or ''}\n", media_type="text/markdown", headers={"Content-Disposition": f'attachment; filename="{sid}.md"'})
        return Response(f"<!doctype html><title>{head}</title><h1>{head}</h1><p>{sim}</p><h2>{r['title']}</h2>" + text.replace("\n", "<br>"), media_type="text/html", headers={"Content-Disposition": f'attachment; filename="{sid}.html"'})

    @app.get("/api/saves/{sid}")
    def save_get(sid: str):
        r = _save_or_404(sid)
        return r if r else _err(404, "NotFoundError", "no such save")

    @app.delete("/api/saves/{sid}")
    def save_del(sid: str):
        if sid not in S["saves"]:
            return _err(404, "NotFoundError", "no such save")
        S["saves"].pop(sid)
        return {"deleted": sid}

    @app.get("/api/simlab/simulators")
    def sims():
        return [{"id": "rw", "title": "Random walk", "needs_dataset": False,
                 "params": [{"name": "steps", "type": "int", "default": 60, "min": 5, "max": 500}, {"name": "vol", "type": "float", "default": 0.5, "min": 0, "max": 5}]},
                {"id": "strategy_tester", "title": "Strategy tester", "needs_dataset": True, "params": [
                    {"name": "rule", "type": "str", "default": "sma_cross", "choices": RULES},
                    {"name": "fast", "type": "int", "default": 5, "min": 2, "max": 100, "rules": ["sma_cross", "ema_cross"]},
                    {"name": "slow", "type": "int", "default": 12, "min": 3, "max": 300, "rules": ["sma_cross", "ema_cross"]},
                    {"name": "window", "type": "int", "default": 14, "min": 2, "max": 200, "rules": ["rsi_reversion", "bollinger_reversion", "donchian_breakout", "momentum"]},
                    {"name": "initial_cash", "type": "float", "default": 10000, "min": 1},
                    {"name": "fee_bps", "type": "float", "default": 1, "min": 0}, {"name": "slippage_bps", "type": "float", "default": 1, "min": 0},
                    {"name": "position_fraction", "type": "float", "default": 1, "min": 0, "max": 1},
                    {"name": "stop_loss_pct", "type": "float", "default": None, "min": 0}, {"name": "take_profit_pct", "type": "float", "default": None, "min": 0},
                    {"name": "allow_short", "type": "bool", "default": False}]},
                {"id": "paper", "title": "Paper trading", "needs_dataset": True,
                 "params": [{"name": "threshold", "type": "float", "default": 0.0, "min": -5, "max": 5}]}]

    @app.post("/api/simlab/run")
    async def simrun(request: Request):
        body = await request.json()
        real = body.get("dataset_id")
        p = body.get("params") or {}
        if body.get("simulator") == "strategy_tester":
            d = S["datasets"].get(real)
            if not d:
                return _err(404, "NotFoundError", "no such dataset")
            n = len(d["dates"])
            dts = d["dates"]
            cl = d["columns"].get("close") or list(d["columns"].values())[0]
            ent = [i for i in (6, 20, 31) if i < n - 2]
            ext = [i + 7 for i in ent if i + 7 < n]
            eq, bh, dd, peak = [], [], [], 0
            for i in range(n):
                e = 10000 * (1 + 0.002 * i + (0.03 if i % 11 == 3 else 0)) * (1 - 0.01 * (i % 5 == 0))
                eq.append(round(e, 2))
                bh.append(round(10000 * cl[i] / cl[0], 2))
                peak = max(peak, e)
                dd.append(round((e - peak) / peak, 4))
            mk = [{"x": dts[i + 1], "side": "buy", "price": cl[i + 1]} for i in ent] + [{"x": dts[i], "side": "sell", "price": cl[i]} for i in ext]
            tables = [{"title": "Metrics vs buy-and-hold", "columns": ["metric", "strategy", "buy_hold"], "rows": [["total_return", 0.12, 0.1], ["max_drawdown", min(dd), -0.2], ["trades", len(ent), 1]]},
                      {"title": "Trades", "columns": ["entry", "exit", "side", "pnl"], "rows": [[dts[a + 1], dts[b], "long", 12.5] for a, b in zip(ent, ext)]}]
            text = [f"Compared {len(p['compare_rules'])} rules; the best of several tries is biased upward (multiple testing)."] if p.get("compare_rules") else []
            series = [{"title": "Price", "x": dts, "columns": {k: d["columns"][k] for k in d["columns"]}},
                      {"title": "Equity vs buy-and-hold", "x": dts, "columns": {"strategy": eq, "buy_hold": bh}},
                      {"title": "Drawdown", "x": dts, "columns": {"drawdown": dd}}]
            prov = {"kind": "simulation", "simulator": "strategy_tester", "params": p, "seed": body.get("seed", 0), "watermark": REAL_WM, "on_real_data": {"dataset_ids": [real]}}
            return {"result": {"tables": tables, "series": series, "markers": mk, "text": text}, "provenance": [prov, d["prov"]], "watermark": REAL_WM, "banner": REAL_WM}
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
