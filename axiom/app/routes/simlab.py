"""Simulation Lab (separate area; never touches the dataset store)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from axiom.app import kernel, limits, simlab
from axiom.app.routes.common import BODY, json_reply
from axiom.app.state import AppState


def router(state: AppState) -> APIRouter:
    r = APIRouter()

    # ---- simulation lab (separate area; never touches the dataset store) ----
    @r.get("/api/simlab/simulators")
    def list_sims():
        return json_reply(200, simlab.list_meta())

    @r.post("/api/simlab/run")
    async def run_sim(body: dict[str, Any] = BODY):
        return await limits.run_bounded(lambda: json_reply(200, kernel.guarded("simulation", state, simlab.run_simulation, state, body)))

    return r
