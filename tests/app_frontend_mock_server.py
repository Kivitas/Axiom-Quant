"""Tiny contract-conforming MOCK of docs/APP_API.md, used ONLY by tests/test_app_frontend.py.

Everything it returns is a contract-shape fixture generated on the fly (deterministic formulas) - it is NOT market data.
It lives under tests/ and is never imported by the app. State is empty by default, exactly like the real server.

v3 additions (annotations, watchlists, resample, compare, replay sessions, reports): storage is in memory here; the replay engine and the
manual_replay scorer are the app's own PURE functions (axiom.app.replay), applied to the mock's fixture bars, so the order/fill rules
the UI shows are the real ones. The real server is exercised by tests/test_app_extras.py and tests/test_app_e2e_v3.py.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import io
import math
import pathlib
import types

import numpy as np
import pandas as pd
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
    S: dict = {"datasets": {}, "keys": {}, "seq": 0, "received_keys": [], "saves": {}, "sseq": 0, "indicator_calls": [],
               "annotations": {}, "watchlists": {}, "wseq": 0, "reports": {}, "rseq": 0, "replay_calls": []}
    app.state.S = S

    def ds_summary(d):
        return {"id": d["id"], "label": d["label"], "kind": d["prov"]["kind"], "rows": len(d["dates"]),
                "cols": len(d["columns"]), "first_bar": d["dates"][0] if d["dates"] else None,
                "last_bar": d["dates"][-1] if d["dates"] else None, "provenance": d["prov"]}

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
                {"id": "manual_replay", "title": "Manual replay session (scored)", "needs_dataset": True, "params": [
                    {"name": "orders", "type": "str", "default": ""}, {"name": "start_bar", "type": "int", "default": 30, "min": 1, "max": 10000000},
                    {"name": "end_bar", "type": "int", "default": -1, "min": -1, "max": 10000000},
                    {"name": "initial_cash", "type": "float", "default": 10000.0, "min": 1}, {"name": "fee_bps", "type": "float", "default": 1.0, "min": 0},
                    {"name": "slippage_bps", "type": "float", "default": 1.0, "min": 0}, {"name": "allow_short", "type": "bool", "default": False},
                    {"name": "periods_per_year", "type": "int", "default": 252, "min": 1}]},
                {"id": "paper", "title": "Paper trading", "needs_dataset": True,
                 "params": [{"name": "threshold", "type": "float", "default": 0.0, "min": -5, "max": 5}]}]

    @app.post("/api/simlab/run")
    async def simrun(request: Request):
        body = await request.json()
        real = body.get("dataset_id")
        p = body.get("params") or {}
        if body.get("simulator") == "manual_replay":
            from axiom.app import replay as R

            d = S["datasets"].get(real)
            if not d:
                return _err(404, "NotFoundError", "no such dataset")
            try:
                params = {"orders": "", "start_bar": 30, "end_bar": -1, "initial_cash": 10000.0, "fee_bps": 1.0, "slippage_bps": 1.0,
                          "allow_short": False, "periods_per_year": 252, **p}
                res = _mock_resolved(d)
                from axiom.app.analyses import clean

                out = clean(R.s_manual_replay(params, 0, res))
            except Exception as exc:  # the app's own typed InvalidInputError, shown verbatim by the UI
                return _err(422, "InvalidInput", str(exc))
            prov = {"kind": "simulation", "simulator": "manual_replay", "params": params, "seed": 0, "watermark": WATERMARK, "on_real_data": {"dataset_ids": [real]}}
            out["watermark"] = WATERMARK
            out["watermark_secondary"] = REAL_WM
            return {"result": out, "provenance": [prov, d["prov"]], "watermark": WATERMARK, "banner": "simulated trading on real data - no real orders"}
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

    # ---- v3: helpers ----
    def _mock_resolved(d):
        from axiom.app.analyses import Resolved

        frame = pd.DataFrame({k: pd.array(v, dtype="Float64").to_numpy(dtype=float, na_value=np.nan) for k, v in d["columns"].items()},
                             index=pd.DatetimeIndex(pd.to_datetime(d["dates"])))
        ns = types.SimpleNamespace(id=d["id"], label=d["label"], kind=d["prov"]["kind"], provenance=d["prov"], table_sha256="0" * 64)
        return Resolved(["close"], frame, [ns], [], True)

    # ---- annotations ----
    @app.get("/api/annotations/{sha}")
    def ann_get(sha: str):
        a = S["annotations"].get(sha, [])
        return {"sha256": sha, "annotations": a, "updated_at": None}

    @app.put("/api/annotations/{sha}")
    async def ann_put(sha: str, request: Request):
        b = await request.json()
        if len(sha) != 64 or not isinstance(b.get("annotations"), list):
            return _err(422, "InvalidInput", "annotations must be a list and sha256 64 hex characters")
        S["annotations"][sha] = b["annotations"]
        return {"sha256": sha, "annotations": b["annotations"], "updated_at": _now()}

    @app.delete("/api/annotations/{sha}")
    def ann_del(sha: str):
        return {"deleted": sha, "existed": S["annotations"].pop(sha, None) is not None}

    # ---- watchlists ----
    @app.get("/api/watchlists")
    def wl_list():
        return {"watchlists": list(S["watchlists"].values())}

    @app.post("/api/watchlists")
    async def wl_create(request: Request):
        b = await request.json()
        if not b.get("name"):
            return _err(422, "InvalidInput", "name is required")
        S["wseq"] += 1
        wid = f"wl_{S['wseq']}"
        S["watchlists"][wid] = {"id": wid, "name": b["name"], "items": b.get("items", []), "created_at": _now(), "updated_at": _now()}
        return S["watchlists"][wid]

    @app.put("/api/watchlists/{wid}")
    async def wl_put(wid: str, request: Request):
        b = await request.json()
        w = S["watchlists"].get(wid)
        if not w:
            return _err(404, "NotFound", "no such watchlist")
        for it in b.get("items", w["items"]):
            if set(it) - {"provider", "symbol", "asset_class"}:
                return _err(422, "InvalidInput", "a watchlist holds provider, symbol and asset_class only")
        w.update({k: b[k] for k in ("name", "items") if k in b})
        return w

    @app.delete("/api/watchlists/{wid}")
    def wl_del(wid: str):
        if S["watchlists"].pop(wid, None) is None:
            return _err(404, "NotFound", "no such watchlist")
        return {"deleted": wid}

    # ---- resample / compare ----
    @app.post("/api/resample")
    async def resample(request: Request):
        b = await request.json()
        d = S["datasets"].get(b.get("dataset_id"))
        if not d:
            return _err(404, "DatasetNotFound", "no such dataset")
        rule = b.get("rule")
        if rule not in ("1w", "1mo"):
            return _err(422, "InvalidInput", f"cannot upsample: {rule} is not coarser than this dataset's bars")
        df = pd.DataFrame({k: v for k, v in d["columns"].items()}, index=pd.to_datetime(d["dates"]))
        agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
        out = df.resample("W-MON" if rule == "1w" else "MS", closed="left", label="left").agg(agg).dropna(how="all")
        S["seq"] += 1
        did = f"ds{S['seq']}"
        prov = {"kind": "derived", "parent": {"dataset_id": d["id"], "sha256": d["prov"]["sha256"]}, "transformation": {"type": "resample", "rule": rule},
                "transformations": [f"resampled to {rule}"], "sha256": hashlib.sha256((d["id"] + rule).encode()).hexdigest(), "rows": len(out)}
        S["datasets"][did] = {"id": did, "label": f"{d['label']} [{rule}]", "dates": [t.date().isoformat() for t in out.index],
                              "columns": {k: [None if pd.isna(x) else float(x) for x in out[k]] for k in out.columns}, "prov": prov}
        return {"dataset_id": did, "label": S["datasets"][did]["label"], "rows": len(out), "preview_rows": [], "provenance": [prov]}

    @app.post("/api/compare")
    async def compare(request: Request):
        b = await request.json()
        items = b.get("datasets") or []
        if not 2 <= len(items) <= 5:
            return _err(422, "InvalidInput", "datasets must be a list of 2 to 5 items")
        ds = []
        for it in items:
            d = S["datasets"].get(it.get("dataset_id"))
            if not d:
                return _err(404, "DatasetNotFound", "no such dataset")
            ds.append(d)
        common = sorted(set.intersection(*[set(d["dates"]) for d in ds]))
        if len(common) < 3:
            return _err(422, "InsufficientDataError", "fewer than 3 common timestamps")
        vals = [np.array([d["columns"]["close"][d["dates"].index(t)] for t in common], float) for d in ds]
        names = [d["label"] for d in ds]
        pct = {n: list(100 * v / v[0]) for n, v in zip(names, vals)}
        ratio = {f"{names[0]} / {n}": list(vals[0] / v) for n, v in zip(names[1:], vals[1:])}
        spread, rows = {}, []
        for n, v in zip(names[1:], vals[1:]):
            beta = float(np.cov(vals[0], v, ddof=0)[0, 1] / np.var(v))
            spread[f"{names[0]} - {beta:.4g} x {n}"] = list(vals[0] - beta * v)
            rows.append([f"{names[0]} vs {n}", beta, float(vals[0].mean() - beta * v.mean()), 0.5, 0.0, 1.0, len(common)])
        res = {"tables": [{"title": "OLS hedge ratio (A on B, with intercept)", "columns": ["pair", "beta", "alpha (not in spread)", "R squared", "spread mean", "spread std", "n"], "rows": rows}],
               "series": [{"title": f"Percent change, rebased to 100 at {common[0]}", "dates": common, "columns": pct},
                          {"title": f"Ratio (first / other) from {common[0]}", "dates": common, "columns": ratio},
                          {"title": "Spread: A - beta x B (OLS beta)", "dates": common, "columns": spread}], "text": [f"{len(common)} common timestamps."]}
        return {"result": res, "labels": names, "beta": {r[0]: r[1] for r in rows}, "provenance": [d["prov"] for d in ds]}

    # ---- replay sessions ----
    from axiom.app import replay as R

    rm = R.ReplayManager()
    app.state.rm = rm

    @app.post("/api/replay/sessions")
    async def rp_start(request: Request):
        b = await request.json()
        S["replay_calls"].append(("start", b))
        d = S["datasets"].get(b.get("dataset_id"))
        if not d:
            return _err(404, "DatasetNotFound", "no such dataset")
        res = _mock_resolved(d)
        n = len(res.frame)
        start = b.get("start", min(n - 2, 30))
        if not isinstance(start, int) or not 1 <= start <= n - 2:
            return _err(422, "InvalidInput", f"start must be an integer bar number between 1 and {n - 2}")
        try:
            costs = R._costs(b)
        except Exception as exc:
            return _err(422, "InvalidInput", str(exc))
        sess = R.ReplaySession("rs_" + str(len(rm._s) + 1), res, start, costs)
        rm._s[sess.id] = sess
        return rm._reply(sess, with_bars=True)

    @app.post("/api/replay/sessions/{rid}/step")
    async def rp_step(rid: str, request: Request):
        b = await request.json()
        S["replay_calls"].append(("step", b))
        try:
            return rm.step(rid, b)
        except Exception as exc:
            return _err(422, "InvalidInput", str(exc))

    @app.post("/api/replay/sessions/{rid}/orders")
    async def rp_order(rid: str, request: Request):
        b = await request.json()
        try:
            return rm.order(rid, b)
        except Exception as exc:
            return _err(422, "InvalidInput", str(exc))

    @app.delete("/api/replay/sessions/{rid}")
    def rp_del(rid: str):
        rm.delete(rid)
        return {"deleted": rid}

    # ---- reports ----
    @app.post("/api/reports")
    async def rep_create(request: Request):
        b = await request.json()
        ids = b.get("save_ids") or []
        if not b.get("title") or not ids:
            return _err(422, "InvalidInput", "title and save_ids are required")
        secs = []
        for i, sid in enumerate(ids):
            sv = S["saves"].get(sid)
            if not sv:
                return _err(404, "SaveNotFound", f"no saved research with id {sid!r}")
            resp = sv.get("response") or {}
            sim = sv["kind"] != "analysis"
            secs.append({"index": i + 1, "save_id": sid, "kind": sv["kind"], "title": sv["title"], "notes": sv.get("notes") or "", "saved_at": sv["saved_at"],
                         "code_version": "mock-0", "request": sv.get("request") or {}, "result": resp.get("result") or {}, "provenance": resp.get("provenance") or [],
                         "notices": [], "simulation": sim, "watermark": WATERMARK if sim else None, "watermark_secondary": REAL_WM if sim else None,
                         "banner": resp.get("banner")})
        S["rseq"] += 1
        rid = f"rp_{S['rseq']}"
        sims = [x["index"] for x in secs if x["simulation"]]
        S["reports"][rid] = {"report_id": rid, "header": "AXIOM by kivitas", "title": b["title"], "notes": b.get("notes") or "", "created_at": _now(),
                             "sections": secs, "notices": [], "contains_simulation": bool(sims), "simulation_sections": sims}
        return {"report_id": rid, "created_at": S["reports"][rid]["created_at"], "sections": len(secs)}

    @app.get("/api/reports")
    def rep_list():
        return [{"report_id": r["report_id"], "title": r["title"], "created_at": r["created_at"], "sections": len(r["sections"]),
                 "contains_simulation": r["contains_simulation"]} for r in S["reports"].values()]

    @app.get("/api/reports/{rid}/export")
    def rep_export(rid: str, format: str = "html"):
        r = S["reports"].get(rid)
        if not r:
            return _err(404, "NotFound", "no such report")
        return Response(f"<h1>AXIOM by kivitas</h1><h2>{r['title']}</h2>", media_type="text/html", headers={"Content-Disposition": f'attachment; filename="{rid}.{format}"'})

    @app.get("/api/reports/{rid}")
    def rep_get(rid: str):
        r = S["reports"].get(rid)
        return r if r else _err(404, "NotFound", "no such report")

    @app.delete("/api/reports/{rid}")
    def rep_del(rid: str):
        if S["reports"].pop(rid, None) is None:
            return _err(404, "NotFound", "no such report")
        return {"deleted": rid}

    app.mount("/", StaticFiles(directory=str(STATIC), html=True), name="static")
    return app
