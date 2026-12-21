"""FRED API (api.stlouisfed.org), key in the ``api_key`` query parameter. Macro series only (``asset_class='macro'``).

Endpoint, params and observation shape VERIFIED from fred.stlouisfed.org/docs/api/fred/series_observations.html:
``/fred/series/observations`` with ``series_id``, ``api_key``, ``file_type=json``, ``observation_start/end``; response key
``observations`` of ``{date, value, realtime_*}`` with string values. Search VERIFIED from .../series_search.html:
``/fred/series/search`` with ``search_text``, ``api_key``, ``file_type``, ``limit`` and response ``seriess[{id, title, frequency,
units, ...}]`` (it reports no exchange or currency: those stay None). Interval ``1d`` means "the series' native frequency":
FRED does not resample here, so the frequency of the returned dates is whatever the series has (see search ``frequency``).
UNVERIFIED: "." as missing marker (the page does not say; handled as NaN), the error format (assumed
``{error_code, error_message}`` with HTTP 4xx), terms and rate limits. There are no OHLCV or intraday series.
"""

from __future__ import annotations

from .base import (
    Provider,
    ProviderRequestError,
    ProviderSchemaError,
    RequestSpec,
    _iso,
    caps,
    need,
    need_list,
    rows_to_frame,
    search_row,
)  # fmt: skip


class FredApi(Provider):
    name = "fred"
    env_var = "FRED_API_KEY"
    SUPPORT = {"macro": ["1d"]}
    CAPABILITIES = caps(SUPPORT, search=True, verified="docs")

    def build_request(self, symbol, start, end, asset_class="macro", interval="1d", **params):
        p = dict(params)
        p.update({"series_id": symbol, "file_type": "json", "observation_start": _iso(start), "observation_end": _iso(end)})
        return RequestSpec("https://api.stlouisfed.org/fred/series/observations", p, key_param="api_key")

    def check_body(self, payload):
        if isinstance(payload, dict) and "error_code" in payload:
            raise ProviderRequestError(f"fred: {payload.get('error_message', 'error')}", payload.get("error_code"))

    def parse(self, payload, symbol, start, end, asset_class="macro", interval="1d"):
        rows = need_list(need(payload, "observations", "fred response"), "fred observations")
        return rows_to_frame(rows, "date", {"value": "value"}, "fred observations")

    def build_search(self, q, asset_class):
        if asset_class not in (None, "macro"):
            raise self.unsupported(f"search for asset_class {asset_class!r} (FRED holds macro series only)")
        return RequestSpec(
            "https://api.stlouisfed.org/fred/series/search", {"search_text": q, "file_type": "json", "limit": 50},
            key_param="api_key",
        )

    def parse_search(self, payload, q, asset_class):
        rows = need_list(need(payload, "seriess", "fred search response"), "fred seriess")
        out = []
        for r in rows:
            if not isinstance(r, dict):
                raise ProviderSchemaError("schema drift: expected object in fred search response")
            out.append(search_row(r.get("id"), r.get("title"), "macro", None, None, "fred search"))
        return out
