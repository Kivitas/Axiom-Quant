"""Financial Modeling Prep, daily bars ``GET https://financialmodelingprep.com/stable/historical-price-eod/full``, key in ``apikey``.

ALL UNVERIFIED: the official docs (site.financialmodelingprep.com/developer/docs) answer HTTP 403 to automated fetches, so
nothing here was read from them. Unconfirmed: the endpoint and params ``symbol/from/to``, the response (list of ``{date, open,
high, low, close, volume, ...}``), the error-in-body convention ``{"Error Message": ...}``, whether this endpoint serves index
(``^GSPC``), crypto (``BTCUSD``), FX (``EURUSD``) and commodity (``GCUSD``) symbols (offered here on that assumption, a refusal
by the provider surfaces as ProviderRequestError), and the search endpoint ``/stable/search-symbol?query=`` with hits
``{symbol, name, currency, exchange}``. Only ``1d`` is offered: FMP's intraday ``/stable/historical-chart/<n>min`` exists (seen
in search-engine snippets of the docs) but the time zone of its timestamps is unconfirmed and no UTC conversion is guessed, so
intraday raises UnsupportedRequestError. FMP hits carry no asset class, so a search with an ``asset_class`` filter is refused.
"""

from __future__ import annotations

from .base import (
    Provider,
    ProviderRateLimitError,
    ProviderRequestError,
    ProviderSchemaError,
    RequestSpec,
    _iso,
    caps,
    need_list,
    rows_to_frame,
    search_row,
)  # fmt: skip

_MAP = {"open": "open", "high": "high", "low": "low", "close": "close", "volume": "volume"}


class Fmp(Provider):
    name = "fmp"
    env_var = "FMP_API_KEY"
    SUPPORT = {c: ["1d"] for c in ("stock", "etf", "index", "crypto", "fx", "commodity")}
    CAPABILITIES = caps(SUPPORT, search=True, verified="unverified")

    def build_request(self, symbol, start, end, asset_class="stock", interval="1d", **params):
        p = dict(params)
        p.update({"symbol": symbol, "from": _iso(start), "to": _iso(end)})
        return RequestSpec("https://financialmodelingprep.com/stable/historical-price-eod/full", p, key_param="apikey")

    def check_body(self, payload):
        if isinstance(payload, dict):
            if "Error Message" in payload:
                raise ProviderRequestError(f"fmp: {payload['Error Message']}"[:200], 200)
            for k in ("Note", "Information"):
                if k in payload:
                    raise ProviderRateLimitError(f"fmp: {payload[k]}"[:200], 200)

    def parse(self, payload, symbol, start, end, asset_class="stock", interval="1d"):
        opt = {} if asset_class in ("stock", "etf") else {"volume": "volume"}
        m = {k: v for k, v in _MAP.items() if k not in opt}
        return rows_to_frame(need_list(payload, "fmp response"), "date", m, "fmp rows", opt=opt)

    def build_search(self, q, asset_class):
        if asset_class is not None:
            raise self.unsupported("search filtered by asset_class (FMP search hits do not report a class)")
        return RequestSpec(
            "https://financialmodelingprep.com/stable/search-symbol", {"query": q, "limit": 50}, key_param="apikey"
        )

    def parse_search(self, payload, q, asset_class):
        out = []
        for r in need_list(payload, "fmp search response"):
            if not isinstance(r, dict):
                raise ProviderSchemaError("schema drift: expected object in fmp search response")
            out.append(search_row(r.get("symbol"), r.get("name"), None, r.get("exchange"),
                                  r.get("currency"), "fmp search"))  # fmt: skip
        return out
