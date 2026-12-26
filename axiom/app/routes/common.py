"""Request checks and the JSON reply shared by every route module and by the error handlers."""

from __future__ import annotations

import re
from typing import Any

from fastapi import Body, Depends
from fastapi.responses import JSONResponse, Response

from axiom.app.kernel import clean, dataset_provenance
from axiom.app.state import InvalidInputError, StoredDataset

MAX_JSON_DEPTH = 40
KEY_OK = re.compile(r"^[\x21-\x7e]{1,512}$")  # printable, no whitespace/control characters


class ApiError(Exception):
    def __init__(self, status: int, type_: str, message: str):
        super().__init__(message)
        self.status, self.type_, self.message = status, type_, message


def json_reply(status: int, payload: Any) -> JSONResponse:
    return JSONResponse(clean(payload), status_code=status, headers={"Cache-Control": "no-store"})


def download(data: bytes | str, mime: str, fname: str) -> Response:
    """An exported document as an inert attachment (no scripts, no sniffing, never cached)."""
    return Response(data, media_type=mime, headers={
        "Content-Disposition": f'attachment; filename="{fname}"', "Cache-Control": "no-store",
        "X-Content-Type-Options": "nosniff", "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'"})


def dataset_prov(ds: StoredDataset) -> list[dict[str, Any]]:
    return [dataset_provenance(ds)]


def check_json(obj: Any) -> None:
    """Refuse what later code cannot handle: deep nesting, text that is not valid Unicode, absurd integers."""
    stack = [(obj, 0)]
    while stack:
        v, depth = stack.pop()
        if depth > MAX_JSON_DEPTH:
            raise InvalidInputError(f"the request is nested more than {MAX_JSON_DEPTH} levels deep")
        if isinstance(v, str):
            try:
                v.encode("utf-8")
            except UnicodeEncodeError:
                raise InvalidInputError("the request contains text that is not valid Unicode (lone surrogate)") from None
        elif isinstance(v, int) and not -(2**63) <= v < 2**63:
            raise InvalidInputError("the request contains an integer outside the 64-bit range")
        elif isinstance(v, dict):
            stack.extend((x, depth + 1) for kv in v.items() for x in kv)
        elif isinstance(v, list):
            stack.extend((x, depth + 1) for x in v)


def _checked_body(body: dict[str, Any] = Body(...)) -> dict[str, Any]:  # noqa: B008
    check_json(body)
    return body


def _checked_optional_body(body: dict[str, Any] | None = Body(None)) -> dict[str, Any]:  # noqa: B008
    check_json(body)
    return body or {}


BODY = Depends(_checked_body)
OPTIONAL_BODY = Depends(_checked_optional_body)
