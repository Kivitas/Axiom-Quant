"""Nasdaq Data Link (ex-Quandl) dataset API ``GET https://data.nasdaq.com/api/v3/datasets/{DB}/{CODE}.json``, key in ``api_key``.

``symbol`` is ``DB/CODE``. UNVERIFIED (docs 301-redirected to a marketing page; not read): endpoint, params
``start_date/end_date/order``, response ``{dataset:{column_names:[...], data:[[...]]}}`` (first column is the date) and the
error body ``{"quandl_error": {"code", "message"}}``. Terms and limits UNVERIFIED. Output: ``date`` plus each remaining
column lower-cased with spaces as underscores.
"""

from __future__ import annotations

from .base import (
    Provider,
    ProviderRateLimitError,
    ProviderRequestError,
    ProviderSchemaError,
    RequestSpec,
    _iso,
    finish_frame,
    need,
    need_list,
)


class NasdaqData(Provider):
    name = "nasdaqdata"
    env_var = "NASDAQ_DATA_LINK_API_KEY"

    def build_request(self, symbol, start, end, **params):
        p = {"start_date": _iso(start), "end_date": _iso(end), "order": "asc"}
        p.update(params)
        return RequestSpec(f"https://data.nasdaq.com/api/v3/datasets/{symbol}.json", p, key_param="api_key")

    def check_body(self, payload):
        if isinstance(payload, dict) and "quandl_error" in payload:
            e = payload["quandl_error"] if isinstance(payload["quandl_error"], dict) else {}
            code = str(e.get("code", ""))
            cls = ProviderRateLimitError if code == "QELx01" else ProviderRequestError
            raise cls(f"nasdaqdata: {code} {e.get('message', '')}"[:200], 200)

    def parse(self, payload, symbol, start, end):
        ds = need(payload, "dataset", "nasdaqdata response")
        names = need_list(need(ds, "column_names", "nasdaqdata dataset"), "column_names")
        data = need_list(need(ds, "data", "nasdaqdata dataset"), "data")
        if not names or any(not isinstance(r, list) or len(r) != len(names) for r in data):
            raise ProviderSchemaError("schema drift: rows do not match column_names")
        cols = {str(n).lower().replace(" ", "_"): [r[i] for r in data] for i, n in enumerate(names) if i > 0}
        return finish_frame([r[0] for r in data], cols, "nasdaqdata rows")
