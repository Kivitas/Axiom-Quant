"""Analysis catalogue, single runs and the research bundle."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from axiom.app import analyses, bundle, limits
from axiom.app.routes.common import BODY, ApiError, json_reply
from axiom.app.state import AppState


def router(state: AppState) -> APIRouter:
    r = APIRouter()

    # ---- analyses ----
    @r.get("/api/analyses")
    def list_analyses():
        return json_reply(200, analyses.list_meta())

    @r.post("/api/analyses/{analysis_id}/run")
    async def run_analysis(analysis_id: str, body: dict[str, Any] = BODY):
        if analysis_id not in analyses.ANALYSES:
            raise ApiError(404, "UnknownAnalysis", f"unknown analysis {analysis_id!r}; available: {sorted(analyses.ANALYSES)}")
        return await limits.run_bounded(lambda: json_reply(200, analyses.run_analysis(state, analysis_id, body)))

    @r.post("/api/research/bundle")
    async def run_research_bundle(body: dict[str, Any] = BODY):
        return await limits.run_bounded(lambda: json_reply(200, bundle.run_bundle(state, body)))

    return r
