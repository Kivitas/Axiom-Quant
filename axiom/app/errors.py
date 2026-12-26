"""Exception handlers: every failure becomes ``{"error": {"type", "message"}}`` with keys scrubbed out of the message."""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from axiom.app import extras, jobs, limits, rerun, saves
from axiom.app.routes.common import ApiError, json_reply
from axiom.app.state import (
    AppState,
    DatasetLimitError,
    DatasetNotFoundError,
    InsufficientDataError,
    InvalidInputError,
    NoDataError,
    UnavailableError,
)
from axiom.app.uploads import UploadError
from axiom.data.providers import MissingApiKeyError, ProviderError, ProviderRateLimitError


def register_error_handlers(app: FastAPI, state: AppState) -> None:
    # ---- errors ----
    def err(status: int, type_: str, message: str) -> JSONResponse:
        return json_reply(status, {"error": {"type": type_, "message": state.keys.scrub(str(message))}})

    @app.exception_handler(RequestValidationError)
    async def _validation(request: Request, exc: RequestValidationError):
        # never echo the offending input (it may be a key): name only the fields
        bad = sorted({".".join(str(x) for x in e.get("loc", ()) if x != "body") or "body" for e in exc.errors()})
        return err(422, "InvalidInput", f"invalid or missing request field(s): {', '.join(bad)}")

    @app.exception_handler(StarletteHTTPException)
    async def _http(request: Request, exc: StarletteHTTPException):
        return err(exc.status_code, "NotFound" if exc.status_code == 404 else "HTTPError", str(exc.detail))

    @app.exception_handler(ApiError)
    async def _own(request: Request, exc: ApiError):
        return err(exc.status, exc.type_, exc.message)

    @app.exception_handler(NoDataError)
    async def _nodata(request: Request, exc: NoDataError):
        return err(409, "NoDataError", str(exc))

    @app.exception_handler(DatasetNotFoundError)
    async def _dsnf(request: Request, exc: DatasetNotFoundError):
        return err(404, "DatasetNotFound", exc.args[0] if exc.args else "dataset not found")

    @app.exception_handler(InvalidInputError)
    async def _inv(request: Request, exc: InvalidInputError):
        return err(422, "InvalidInput", str(exc))

    @app.exception_handler(InsufficientDataError)
    async def _insuf(request: Request, exc: InsufficientDataError):
        return err(422, "InsufficientDataError", str(exc))

    @app.exception_handler(UnavailableError)
    async def _unav(request: Request, exc: UnavailableError):
        return err(501, "Unavailable", str(exc))

    @app.exception_handler(UploadError)
    async def _upl(request: Request, exc: UploadError):
        return err(422, "UploadError", str(exc))

    @app.exception_handler(ProviderError)
    async def _prov(request: Request, exc: ProviderError):
        unsupported = any(c.__name__ == "UnsupportedRequestError" for c in type(exc).__mro__)
        status = (401 if isinstance(exc, MissingApiKeyError) else 429 if isinstance(exc, ProviderRateLimitError)
                  else 422 if unsupported else 502)
        return err(status, type(exc).__name__, str(exc))

    @app.exception_handler(saves.SaveNotFoundError)
    async def _snf(request: Request, exc: saves.SaveNotFoundError):
        return err(404, "SaveNotFound", exc.args[0] if exc.args else "save not found")

    @app.exception_handler(saves.SaveTooLargeError)
    async def _stl(request: Request, exc: saves.SaveTooLargeError):
        return err(413, "SaveTooLarge", str(exc))

    @app.exception_handler(extras.NotFoundError)
    async def _xnf(request: Request, exc: extras.NotFoundError):
        return err(404, "NotFound", f"not found: {exc.args[0] if exc.args else ''}")

    @app.exception_handler(limits.TooLargeError)
    async def _big(request: Request, exc: limits.TooLargeError):
        return err(422, "DataTooLarge", str(exc))

    @app.exception_handler(limits.BusyError)
    async def _busy(request: Request, exc: limits.BusyError):
        return err(503, "Busy", str(exc))

    @app.exception_handler(jobs.CancelledJobError)
    async def _cancelled(request: Request, exc: jobs.CancelledJobError):
        return err(409, "Cancelled", str(exc))

    @app.exception_handler(jobs.ComputeTimeoutError)
    async def _timeout(request: Request, exc: jobs.ComputeTimeoutError):
        return err(504, "ComputeTimeout", str(exc))

    @app.exception_handler(jobs.WorkerCrashedError)
    async def _crashed(request: Request, exc: jobs.WorkerCrashedError):
        return err(500, "WorkerCrashed", str(exc))

    @app.exception_handler(rerun.DatasetMissingError)
    async def _dsmissing(request: Request, exc: rerun.DatasetMissingError):
        return err(409, "DatasetMissing", str(exc))

    @app.exception_handler(DatasetLimitError)
    async def _dslimit(request: Request, exc: DatasetLimitError):
        return err(409, "DatasetLimit", str(exc))

    # anything else is handled (and logged, redacted) by security.SecurityMiddleware
