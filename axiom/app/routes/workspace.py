"""Local files of the user's own work: saved research, chart annotations, watchlists and reports."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Query, Request
from starlette.concurrency import run_in_threadpool

from axiom.app import extras, limits, rerun, saves
from axiom.app.jobs import JobRunner
from axiom.app.routes.common import BODY, OPTIONAL_BODY, ApiError, download, json_reply
from axiom.app.state import AppState


def router(state: AppState, runner: JobRunner) -> APIRouter:
    r = APIRouter()

    # ---- saved research (local files) ----
    @r.post("/api/saves")
    async def create_save(body: dict[str, Any] = BODY):
        return await limits.run_bounded(lambda: json_reply(200, saves.create(state, body)))

    @r.get("/api/saves")
    def list_saves():
        return json_reply(200, saves.list_saves())

    @r.get("/api/saves/{save_id}/export")
    def export_save(save_id: str, format: str = Query("json")):  # noqa: A002
        data, mime, fname = saves.export(save_id, format)
        return download(data, mime, fname)

    @r.post("/api/saves/{save_id}/rerun")
    async def rerun_save(save_id: str, request: Request, body: dict[str, Any] = OPTIONAL_BODY):
        plan = await run_in_threadpool(rerun.plan, state, save_id, body)
        raw = await runner.run(request, plan.task, f"rerun of {plan.task.what}")
        return await run_in_threadpool(lambda: json_reply(200, rerun.finish(plan, raw)))

    @r.get("/api/saves/{save_id}")
    def get_save(save_id: str):
        return json_reply(200, saves.load(save_id))

    @r.delete("/api/saves/{save_id}")
    def delete_save(save_id: str):
        saves.delete(save_id)
        return json_reply(200, {"deleted": save_id})

    # ---- annotations (drawings), per dataset sha256, local files ----
    @r.get("/api/annotations/{sha}")
    def get_annotations(sha: str):
        return json_reply(200, extras.get_annotations(sha))

    @r.put("/api/annotations/{sha}")
    def put_annotations(sha: str, body: dict[str, Any] = BODY):
        extra = sorted(set(body) - {"annotations"})
        if extra:
            raise ApiError(422, "InvalidInput", f"unknown field(s): {', '.join(extra)}")
        return json_reply(200, extras.put_annotations(sha, body.get("annotations")))

    @r.delete("/api/annotations/{sha}")
    def delete_annotations(sha: str):
        return json_reply(200, extras.delete_annotations(sha))

    # ---- watchlists (provider + symbol + asset class only; no market data) ----
    @r.get("/api/watchlists")
    def list_watchlists():
        return json_reply(200, {"watchlists": extras.list_watchlists()})

    @r.post("/api/watchlists")
    def create_watchlist(body: dict[str, Any] = BODY):
        return json_reply(200, extras.create_watchlist(body))

    @r.put("/api/watchlists/{wid}")
    def update_watchlist(wid: str, body: dict[str, Any] = BODY):
        return json_reply(200, extras.update_watchlist(wid, body))

    @r.delete("/api/watchlists/{wid}")
    def delete_watchlist(wid: str):
        return json_reply(200, extras.delete_watchlist(wid))

    # ---- reports (several saved items -> one document) ----
    @r.post("/api/reports")
    def create_report(body: dict[str, Any] = BODY):
        return json_reply(200, extras.create_report(body))

    @r.get("/api/reports")
    def list_reports():
        return json_reply(200, extras.list_reports())

    @r.get("/api/reports/{rid}/export")
    def export_report(rid: str, format: str = Query("html")):  # noqa: A002
        data, mime, fname = extras.export_report(rid, format)
        return download(data, mime, fname)

    @r.get("/api/reports/{rid}")
    def get_report(rid: str):
        return json_reply(200, extras.load_report(rid))

    @r.delete("/api/reports/{rid}")
    def delete_report(rid: str):
        return json_reply(200, extras.delete_report(rid))

    return r
