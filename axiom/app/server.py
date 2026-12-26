"""AXIOM app HTTP server (contract: docs/APP_API.md). ``create_app()`` returns a FastAPI app with its own empty state.

Policy (docs/APP_DATA_POLICY.md): the server holds no data of its own. Datasets enter only through ``/api/providers/{name}/fetch``
(user's own key) or ``/api/uploads``. Errors are returned as ``{"error": {"type", "message"}}`` and shown verbatim by the UI;
nothing is substituted for a failed call. Provider keys stay in process memory and are never echoed, logged or put in a message.
"""

from __future__ import annotations

import contextlib
import pathlib
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

import axiom
from axiom.app import jobs, replay, security
from axiom.app.errors import register_error_handlers
from axiom.app.routes import analyses, datasets, meta, providers, simlab, webhooks, workspace
from axiom.app.routes import jobs as job_routes
from axiom.app.routes import replay as replay_routes
from axiom.app.state import AppState, ProviderFactory

STATIC_DIR = pathlib.Path(__file__).resolve().parent / "static"


# ------------------------------------------------------------------------------------------------ app factory
class _Static(StaticFiles):
    """A path the file system cannot hold is not found. Starlette recognises only ENAMETOOLONG, Windows reports other codes."""

    def lookup_path(self, path: str):
        try:
            return super().lookup_path(path)
        except PermissionError:
            raise
        except OSError:
            return "", None


def create_app(provider_factory: ProviderFactory | None = None, static_dir: pathlib.Path | None = None,
               allowed_hosts: list[str] | None = None, webhook_hosts: list[str] | None = None,
               isolate: bool = False) -> FastAPI:
    """Create a fresh app with empty state. ``provider_factory(name, cls)`` lets tests inject a mock HTTP transport.

    Loopback names are always accepted as ``Host``; ``allowed_hosts`` / ``AXIOM_ALLOWED_HOSTS`` add names with full access
    and ``webhook_hosts`` / ``AXIOM_WEBHOOK_HOSTS`` add names that may only post TradingView alerts.

    ``isolate=True`` runs analyses, bundles and simulations in worker processes that can be cancelled and time out
    (axiom/app/jobs.py); the workers stop with the app's lifespan, or at the latest with this process.
    """
    state = AppState(provider_factory)
    runner = jobs.JobRunner(state, isolate)

    @contextlib.asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if runner.pool is not None:
            runner.pool.start()
        try:
            yield
        finally:
            if runner.pool is not None:
                await run_in_threadpool(runner.pool.close)

    app = FastAPI(title="AXIOM app", version=axiom.__version__, docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.state.jobs = runner
    app.state.axiom = state
    app.add_middleware(security.RemoteGZip)  # added first, so it runs inside the security checks
    app.add_middleware(
        security.SecurityMiddleware,
        allowed_hosts=[*(allowed_hosts or []), *security.env_hosts("AXIOM_ALLOWED_HOSTS")],
        webhook_hosts=[*(webhook_hosts or []), *security.env_hosts("AXIOM_WEBHOOK_HOSTS")],
        scrub=state.keys.scrub,
    )

    register_error_handlers(app, state)
    rm = replay.ReplayManager()
    app.state.replay = rm
    for module in (meta, providers, webhooks, datasets):
        app.include_router(module.router(state))
    for run_module in (analyses, simlab, workspace):
        app.include_router(run_module.router(state, runner))
    app.include_router(job_routes.router(runner))
    app.include_router(replay_routes.router(state, rm))

    sd = static_dir or STATIC_DIR
    if (sd / "index.html").is_file():
        app.mount("/", _Static(directory=str(sd), html=True), name="static")
    return app
