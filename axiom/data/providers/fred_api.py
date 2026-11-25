"""FRED API (api.stlouisfed.org), key in the ``api_key`` query parameter.

Endpoint, params and observation shape VERIFIED from fred.stlouisfed.org/docs/api/fred/series_observations.html:
``/fred/series/observations`` with ``series_id``, ``api_key``, ``file_type=json``, ``observation_start/end``; response key
``observations`` of ``{date, value, realtime_*}`` with string values. UNVERIFIED: "." as missing marker (the page does not
say; handled as NaN) and error format (assumed ``{error_code, error_message}`` with HTTP 4xx). Terms/rate limits UNVERIFIED.
"""

from __future__ import annotations

from .base import Provider, ProviderRequestError, RequestSpec, _iso, need, need_list, rows_to_frame


class FredApi(Provider):
    name = "fred"
    env_var = "FRED_API_KEY"

    def build_request(self, symbol, start, end, **params):
        p = {"series_id": symbol, "file_type": "json", "observation_start": _iso(start), "observation_end": _iso(end)}
        p.update(params)
        return RequestSpec("https://api.stlouisfed.org/fred/series/observations", p, key_param="api_key")

    def check_body(self, payload):
        if isinstance(payload, dict) and "error_code" in payload:
            raise ProviderRequestError(f"fred: {payload.get('error_message', 'error')}", payload.get("error_code"))

    def parse(self, payload, symbol, start, end):
        rows = need_list(need(payload, "observations", "fred response"), "fred observations")
        return rows_to_frame(rows, "date", {"value": "value"}, "fred observations")
