"""Manual bar replay (the client only ever receives bars up to the session cursor)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from axiom.app import kernel, limits, replay
from axiom.app.routes.common import BODY, json_reply
from axiom.app.state import AppState


def router(state: AppState, rm: replay.ReplayManager) -> APIRouter:
    r = APIRouter()

    # ---- bar replay (the client only ever receives bars up to the session cursor) ----

    @r.post("/api/replay/sessions")
    async def replay_start(body: dict[str, Any] = BODY):
        return await limits.run_bounded(lambda: json_reply(200, kernel.guarded("replay", state, rm.start, state, body)))

    @r.post("/api/replay/sessions/{rid}/step")
    def replay_step(rid: str, body: dict[str, Any] = BODY):
        return json_reply(200, kernel.guarded("replay", state, rm.step, rid, body))

    @r.post("/api/replay/sessions/{rid}/orders")
    def replay_order(rid: str, body: dict[str, Any] = BODY):
        return json_reply(200, kernel.guarded("replay", state, rm.order, rid, body))

    @r.get("/api/replay/sessions/{rid}")
    def replay_get(rid: str):
        s = rm.get(rid)
        with s.lock:
            return json_reply(200, rm._reply(s, with_bars=False))

    @r.delete("/api/replay/sessions/{rid}")
    def replay_delete(rid: str):
        rm.delete(rid)
        return json_reply(200, {"deleted": rid})

    return r
