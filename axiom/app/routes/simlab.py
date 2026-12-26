"""Simulation Lab (separate area; never touches the dataset store)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request

from axiom.app import simlab
from axiom.app.jobs import JobRunner, Task
from axiom.app.routes.common import BODY, json_reply
from axiom.app.state import AppState


def router(state: AppState, runner: JobRunner) -> APIRouter:
    r = APIRouter()

    # ---- simulation lab (separate area; never touches the dataset store) ----
    @r.get("/api/simlab/simulators")
    def list_sims():
        return json_reply(200, simlab.list_meta())

    @r.post("/api/simlab/run")
    async def run_sim(request: Request, body: dict[str, Any] = BODY):
        return await runner.reply(request, Task("simulation", "", body))

    return r
