"""Runs in progress: list them, cancel one."""

from __future__ import annotations

from fastapi import APIRouter

from axiom.app.jobs import JobRunner
from axiom.app.routes.common import json_reply


def router(runner: JobRunner) -> APIRouter:
    r = APIRouter()

    # async: both answer even when every worker thread is busy
    @r.get("/api/jobs")
    async def list_jobs():
        return json_reply(200, {"jobs": runner.list()})

    @r.delete("/api/jobs/{job_id}")
    async def cancel_job(job_id: str):
        return json_reply(200, {"job": job_id, "cancelled": runner.cancel(job_id)})

    return r
