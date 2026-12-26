"""Analysis catalogue, single runs and the research bundle."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request

from axiom.app import analyses
from axiom.app.jobs import JobRunner, Task
from axiom.app.routes.common import BODY, ApiError, json_reply
from axiom.app.state import AppState


def router(state: AppState, runner: JobRunner) -> APIRouter:
    r = APIRouter()

    # ---- analyses ----
    @r.get("/api/analyses")
    def list_analyses():
        return json_reply(200, analyses.list_meta())

    @r.post("/api/analyses/{analysis_id}/run")
    async def run_analysis(analysis_id: str, request: Request, body: dict[str, Any] = BODY):
        if analysis_id not in analyses.ANALYSES:
            raise ApiError(404, "UnknownAnalysis", f"unknown analysis {analysis_id!r}; available: {sorted(analyses.ANALYSES)}")
        return await runner.reply(request, Task("analysis", analysis_id, body))

    @r.post("/api/research/bundle")
    async def run_research_bundle(request: Request, body: dict[str, Any] = BODY):
        return await runner.reply(request, Task("bundle", "", body))

    return r
