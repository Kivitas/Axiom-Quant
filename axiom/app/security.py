"""HTTP hardening for the local app: Host allow-list, cross-origin write refusal, security headers, body-size limits and
a last-resort error handler that logs redacted tracebacks. Pure ASGI, so nothing is buffered beyond the stated limits.

The app has no authentication: these checks stop web pages (DNS rebinding, cross-site requests), not other local users.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import traceback
import uuid
from typing import Any, Callable, Iterable

from starlette.middleware.gzip import GZipMiddleware

log = logging.getLogger("axiom.app")

LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "[::1]")
WEBHOOK_PATH = "/api/webhooks/tradingview"
_UNSAFE = ("POST", "PUT", "PATCH", "DELETE")

BODY_TIMEOUT_S = 60.0  # the whole body; loopback uploads at the size limit take well under this
MAX_JSON_BYTES = 2 * 1024 * 1024
MAX_SAVE_BODY_BYTES = 25 * 1024 * 1024
MAX_UPLOAD_BODY_BYTES = 51 * 1024 * 1024  # the file limit (uploads.MAX_BYTES) plus multipart framing

# style-src needs no 'unsafe-inline': the front end sets styles through the CSSOM only (checked in a browser).
CSP = ("default-src 'self'; img-src 'self' data: blob:; object-src 'none'; base-uri 'none'; form-action 'self'; "
       "frame-ancestors 'none'")
SECURITY_HEADERS = (
    ("content-security-policy", CSP),
    ("x-content-type-options", "nosniff"),
    ("x-frame-options", "DENY"),
    ("referrer-policy", "no-referrer"),
    ("cross-origin-resource-policy", "same-origin"),
)

_SECRET_KV = re.compile(r"(?i)\b([\w-]*(?:key|token|secret|password|authorization)[\w-]*)([\"']?\s*[=:]\s*[\"']?)[^&\s\"',)]+")
_SCHEME = re.compile(r"(?i)\b(?:(bearer|basic)(\s+)(?=[A-Za-z0-9._~+/=-]{8})|(token)(\s+)(?=[A-Za-z._~+/=-]{0,200}\d|"
                     r"[A-Za-z0-9._~+/=-]{16}))(?=[A-Za-z0-9._~+/=-]{8})[A-Za-z0-9._~+/=-]+")
# headers a tunnel or reverse proxy adds; with a loopback Host they mean the request did not come from this computer
_FORWARDED = frozenset({b"forwarded", b"x-forwarded-for", b"x-forwarded-host", b"x-forwarded-proto", b"via", b"x-real-ip", b"cf-connecting-ip",
                        b"true-client-ip"})


def env_hosts(var: str) -> list[str]:
    return [h.strip() for h in os.environ.get(var, "").split(",") if h.strip()]


def host_name(host_header: str) -> str:
    """``Host`` header without the port, lower-cased (IPv6 literals keep their brackets)."""
    h = host_header.strip().lower()
    if h.startswith("["):
        end = h.find("]")
        rest = h[end + 1 :]
        return h[: end + 1] if end > 0 and (rest == "" or re.fullmatch(r":\d{1,5}", rest)) else ""
    name, sep, port = h.partition(":")
    return name if not sep or port.isdigit() else ""


def redact(text: str, scrub: Callable[[str], str]) -> str:
    for var, val in os.environ.items():
        if len(val) >= 8 and re.search(r"(?i)(key|token|secret|password)", var):
            text = text.replace(val, "***")
    text = _SCHEME.sub(lambda m: f"{m[1] or m[3]}{m[2] or m[4]}***", scrub(text))
    return _SECRET_KV.sub(r"\1\2***", text)


def format_redacted(exc: BaseException, scrub: Callable[[str], str]) -> str:
    """Traceback frames (file, line, function, source line) and a truncated, redacted message. No local values."""
    frames = "".join(traceback.format_tb(exc.__traceback__))
    return redact(f"Traceback (most recent call last):\n{frames}{type(exc).__name__}: {str(exc)[:200]}", scrub)


def _header(scope: dict[str, Any], name: bytes) -> str:
    for k, v in scope["headers"]:
        if k == name:
            return v.decode("latin-1")
    return ""


async def _send_error(send: Callable, status: int, type_: str, message: str, **extra: str) -> None:
    body = json.dumps({"error": {"type": type_, "message": message, **extra}}).encode("utf-8")
    headers = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode()),
               (b"cache-control", b"no-store"), *[(k.encode(), v.encode()) for k, v in SECURITY_HEADERS]]
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": body})


class RemoteGZip:
    """gzip (level 1) for large responses to non-loopback host names only: on loopback it costs CPU and saves nothing.
    Response side only; request bodies and their limits are untouched.  Install it INSIDE ``SecurityMiddleware``."""

    def __init__(self, app: Callable, minimum_size: int = 100_000) -> None:
        self.app = app
        self.gzip = GZipMiddleware(app, minimum_size=minimum_size, compresslevel=1)

    async def __call__(self, scope: dict[str, Any], receive: Callable, send: Callable) -> None:
        remote = scope["type"] == "http" and host_name(_header(scope, b"host")) not in LOOPBACK_HOSTS
        await (self.gzip if remote else self.app)(scope, receive, send)


class SecurityMiddleware:
    """``allowed_hosts``: extra host names with full access. ``webhook_hosts``: host names that may ONLY post TradingView
    alerts (use this for a tunnel, so that the rest of the API is not reachable through it)."""

    def __init__(self, app: Callable, allowed_hosts: Iterable[str] = (), webhook_hosts: Iterable[str] = (),
                 scrub: Callable[[str], str] = lambda s: s) -> None:
        self.app = app
        self.scrub = scrub
        self.allowed = {host_name(h) for h in (*LOOPBACK_HOSTS, *allowed_hosts)} - {""}
        self.webhook = {host_name(h) for h in webhook_hosts} - {""}

    def _refusal(self, scope: dict[str, Any]) -> tuple[int, str, str] | None:
        method, path = scope["method"], scope["path"]
        raw_host = _header(scope, b"host")
        name = host_name(raw_host)
        is_webhook = method == "POST" and path == WEBHOOK_PATH
        # Starlette's in-process TestClient reports the server name "testserver"; a real server reports its socket address.
        in_process = name == "testserver" and (scope.get("server") or ("",))[0] == "testserver"
        if not (name in self.allowed or in_process or (is_webhook and name in self.webhook)):
            return 400, "BadHost", ("this Host is not allowed; open the app as http://127.0.0.1:<port>, or add the name "
                                    "with --allowed-host / AXIOM_ALLOWED_HOSTS")
        loopback = name in LOOPBACK_HOSTS or in_process
        if (loopback and not is_webhook and os.environ.get("AXIOM_ALLOW_FORWARDED", "") != "1"
                and any(k in _FORWARDED for k, _ in scope["headers"])):
            return 403, "Forwarded", ("this request was forwarded by a proxy or tunnel; the app has no login, so only the "
                                      "webhook path may be reached that way (--webhook-host). If the proxy is private to you, "
                                      "set AXIOM_ALLOW_FORWARDED=1")
        if method not in _UNSAFE or is_webhook:  # the webhook authenticates with its own token header
            return None
        if any(sum(k == h for k, _ in scope["headers"]) > 1 for h in (b"origin", b"sec-fetch-site")):
            return 403, "CrossOrigin", "duplicate Origin or Sec-Fetch-Site headers"
        origin = _header(scope, b"origin")
        site = _header(scope, b"sec-fetch-site").lower()
        same = origin.lower() in (f"http://{raw_host.lower()}", f"https://{raw_host.lower()}")
        if (origin and not same) or site in ("cross-site", "same-site"):
            return 403, "CrossOrigin", "cross-origin requests may not change anything here"
        return None

    async def __call__(self, scope: dict[str, Any], receive: Callable, send: Callable) -> None:
        if scope["type"] != "http":
            if scope["type"] == "lifespan":
                await self.app(scope, receive, send)
            return  # no websockets
        refusal = self._refusal(scope)
        if refusal:
            await _send_error(send, *refusal)
            return
        path = scope["path"]
        limit = (MAX_UPLOAD_BODY_BYTES if path == "/api/uploads" else
                 MAX_SAVE_BODY_BYTES if path == "/api/saves" else MAX_JSON_BYTES)
        too_large = (413, "PayloadTooLarge", f"request body exceeds the limit of {limit // 1024 // 1024} MB for {path[:80]}")
        declared = _header(scope, b"content-length")
        if declared.isdigit() and int(declared) > limit:
            await _send_error(send, *too_large)
            return

        seen = 0
        over = False
        started = False

        body_done = False
        deadline: float | None = None

        async def limited_receive():
            nonlocal seen, over, body_done, deadline, too_large
            if over:
                return {"type": "http.disconnect"}
            if body_done:
                return await receive()  # only a disconnect can follow; a long computation may wait for it
            loop = asyncio.get_running_loop()
            deadline = deadline or loop.time() + BODY_TIMEOUT_S
            try:
                message = await asyncio.wait_for(receive(), max(deadline - loop.time(), 0))
            except asyncio.TimeoutError:
                over = True
                too_large = (408, "RequestTimeout", f"the request body did not arrive within {BODY_TIMEOUT_S:g} s")
                return {"type": "http.disconnect"}
            if message["type"] == "http.request":
                body_done = not message.get("more_body", False)
                seen += len(message.get("body", b""))
                if seen > limit:
                    over = True
                    return {"type": "http.disconnect"}
            return message

        async def guarded_send(message):
            nonlocal started
            if over and not started:
                return  # replaced by the 413 below
            if message["type"] == "http.response.start":
                started = True
                headers = list(message.get("headers", []))
                have = {k.lower() for k, _ in headers}
                headers += [(k.encode(), v.encode()) for k, v in SECURITY_HEADERS if k.encode() not in have]
                message = {**message, "headers": headers}
            await send(message)

        try:
            await self.app(scope, limited_receive, guarded_send)
        except Exception as exc:  # caught here so the server never logs the unredacted traceback
            if not over:
                error_id = "err_" + uuid.uuid4().hex[:12]
                log.error("unhandled %s [%s] on %s %s\n%s", type(exc).__name__, error_id, scope["method"],
                          redact(path[:200], self.scrub), format_redacted(exc, self.scrub))
                if not started:
                    await _send_error(send, 500, "InternalError", f"{type(exc).__name__} while handling the request", id=error_id)
                return
        if over and not started:
            await _send_error(send, *too_large)
