"""Providers section for the report: supported adapters, auth style, verification status. No data, no live calls."""

from __future__ import annotations

import pathlib

from axiom.data.providers import CAPABILITIES, PROVIDERS

# endpoint / auth / status text mirrors the module docstrings (single source: each adapter file).
_AUTH = {
    "fred": ("`api.stlouisfed.org/fred/series/observations`, `/series/search`", "query `api_key`", "endpoint, shape, search VERIFIED; errors, '.' marker UNVERIFIED"),
    "alphavantage": ("`www.alphavantage.co/query` (TIME_SERIES_*, FX_*, CRYPTO_INTRADAY, DIGITAL_CURRENCY_*, commodity functions, SYMBOL_SEARCH)", "query `apikey`", "request params VERIFIED; every response key, time zone, error-in-200 UNVERIFIED"),
    "tiingo": ("`api.tiingo.com` `/tiingo/daily`, `/iex`, `/tiingo/fx`, `/tiingo/crypto`, `/tiingo/utilities/search`", "header `Authorization: Token`", "paths, auth, fields VERIFIED; resampleFreq spellings, crypto priceData shape, errors UNVERIFIED"),
    "polygon": ("`api.massive.com/v2/aggs/ticker/{t}/range/{n}/{span}/..`, `/v3/reference/tickers` (Polygon is now Massive)", "header `Authorization: Bearer`", "paths, params, fields, auth VERIFIED; error body, limits UNVERIFIED"),
    "twelvedata": ("`api.twelvedata.com/time_series`, `/symbol_search`", "header `Authorization: apikey`", "VERIFIED from the official OpenAPI document; commodity coverage of time_series unconfirmed"),
    "finnhub": ("`finnhub.io/api/v1/{stock,crypto,forex}/candle`, `/search`", "header `X-Finnhub-Token`", "endpoints, params, fields VERIFIED (OpenAPI); plan availability, error body UNVERIFIED"),
    "nasdaqdata": ("`data.nasdaq.com/api/v3/datasets/{DB}/{CODE}.json`", "query `api_key`", "UNVERIFIED (docs not readable); no search"),
    "eodhd": ("`eodhd.com/api/eod/{SYMBOL}`, `/api/intraday/{SYMBOL}`, `/api/search/{q}`", "query `api_token`", "endpoints, params, fields, errors VERIFIED; call caps UNVERIFIED"),
    "fmp": ("`financialmodelingprep.com/stable/historical-price-eod/full`, `/stable/search-symbol`", "query `apikey`", "UNVERIFIED (docs fetch returned 403); daily only"),
}  # fmt: skip


def build(fig_dir: pathlib.Path | None = None) -> list[str]:
    out = [
        "## Data provider adapters (user-supplied keys)",
        "",
        "Adapters in `axiom/data/providers/` fetch only with the user's own API key (environment variable or OS keyring), "
        "raise typed errors (missing key, HTTP failure, rate limit, schema drift) and never fall back to another source, "
        "cache or stand-in. Each fetch records provider, endpoint (no key), parameters (no key), UTC retrieval time, response "
        "SHA-256 and row count.",
        "",
        "| Provider | Env var | Endpoint | Auth | Verification against provider docs |",
        "|---|---|---|---|---|",
    ]
    for name, cls in PROVIDERS.items():
        ep, auth, ver = _AUTH[name]
        out.append(f"| {name} | `{cls.env_var}` | {ep} | {auth} | {ver} |")
    out += [
        "",
        "Multi-asset capabilities (read from each adapter's `CAPABILITIES`; a provider/asset class/interval it does not "
        "serve raises `UnsupportedRequestError`, never a substitute; symbol search calls only the provider's own endpoint):",
        "",
        "| Provider | Asset classes | Intervals | Search | `verified` |",
        "|---|---|---|---|---|",
    ]
    for name, caps in CAPABILITIES.items():
        out.append(
            f"| {name} | {', '.join(caps['asset_classes'])} | {', '.join(caps['intervals'])} | "
            f"{'yes' if caps['search'] else 'no'} | {caps['verified']} |"
        )
    out += [
        "",
        "Rate limits and terms of service for every provider are **UNVERIFIED** here (not confirmed from the provider's own "
        "pages); the user must respect their plan's terms. Adapters do no retrying or throttling.",
        "",
        "**No live calls were made.** No API keys are available in this environment, so every adapter was tested only against "
        "hand-written response-shape fixtures (parsing, not market content) through a mock HTTP transport. Real-response "
        "behaviour, including the error-in-200-body conventions marked UNVERIFIED, is untested.",
        "",
    ]
    return out
