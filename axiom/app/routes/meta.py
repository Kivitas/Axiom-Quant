"""Health and session state."""

from __future__ import annotations

from fastapi import APIRouter

import axiom
from axiom.app import branding, kernel
from axiom.app.routes.common import json_reply
from axiom.app.state import AppState


def router(state: AppState) -> APIRouter:
    r = APIRouter()

    # ---- meta ----
    @r.get("/api/health")
    async def health():  # async: answers even when every worker thread is busy
        return json_reply(200, {"ok": True, "version": axiom.__version__, "code_version": kernel.CODE_VERSION,
                           "app": branding.APP_NAME, "developer": branding.DEVELOPER})

    @r.get("/api/state")
    def get_state():
        return json_reply(200, {"datasets": [d.summary() for d in state.datasets.list()], "providers": state.provider_listing()})

    return r
