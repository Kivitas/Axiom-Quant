"""Polygon.io (now served under massive.com) aggregate bars, ``/v2/aggs/ticker/{t}/range/1/day/{from}/{to}``.

Key in the ``apiKey`` query parameter. UNVERIFIED (the docs page 301-redirects to massive.com and was not read): path,
auth, fields ``results[{t (ms epoch), o, h, l, c, v}]``, ``status``/``resultsCount``, and error-in-body convention
(``status`` of ``ERROR``/``NOT_AUTHORIZED`` with ``error``/``message``). Rate limits and terms UNVERIFIED.
"""

from __future__ import annotations

from .base import (
    Provider,
    ProviderRequestError,
    RequestSpec,
    _iso,
    finish_frame,
    need,
    need_list,
)  # fmt: skip


class Polygon(Provider):
    name = "polygon"
    env_var = "POLYGON_API_KEY"

    def build_request(self, symbol, start, end, **params):
        p = {"adjusted": "true", "sort": "asc", "limit": 50000}
        p.update(params)
        return RequestSpec(
            f"https://api.polygon.io/v2/aggs/ticker/{symbol}/range/1/day/{_iso(start)}/{_iso(end)}",
            p,
            key_param="apiKey",
        )

    def check_body(self, payload):
        if isinstance(payload, dict) and str(payload.get("status", "")).upper() in ("ERROR", "NOT_AUTHORIZED"):
            raise ProviderRequestError(f"polygon: {payload.get('error') or payload.get('message')}"[:200], 200)

    def parse(self, payload, symbol, start, end):
        if need(payload, "resultsCount", "polygon response") == 0 and "results" not in payload:
            return finish_frame([], {c: [] for c in ("open", "high", "low", "close", "volume")}, "polygon", "ms")
        rows = need_list(need(payload, "results", "polygon response"), "polygon results")
        m = {"open": "o", "high": "h", "low": "l", "close": "c", "volume": "v"}
        cols = {c: [need(r, s, "polygon bar") for r in rows] for c, s in m.items()}
        return finish_frame([need(r, "t", "polygon bar") for r in rows], cols, "polygon bars", "ms")
