"""Providers section for the report: supported adapters, auth style, verification status. No data, no live calls."""

from __future__ import annotations

import pathlib

from axiom.data.providers import PROVIDERS

# endpoint / auth / status text mirrors the module docstrings (single source: each adapter file).
_AUTH = {
    "fred": ("`api.stlouisfed.org/fred/series/observations`", "query `api_key`", "endpoint+shape VERIFIED; errors, '.' marker UNVERIFIED"),
    "alphavantage": ("`www.alphavantage.co/query` (TIME_SERIES_DAILY)", "query `apikey`", "params VERIFIED; response keys, error-in-200 UNVERIFIED"),
    "tiingo": ("`api.tiingo.com/tiingo/daily/{t}/prices`", "header `Authorization: Token`", "endpoint+fields VERIFIED; auth header UNVERIFIED"),
    "polygon": ("`api.polygon.io/v2/aggs/ticker/{t}/range/1/day/..`", "query `apiKey`", "UNVERIFIED (docs moved to massive.com, not read)"),
    "twelvedata": ("`api.twelvedata.com/time_series`", "header `Authorization: apikey`", "UNVERIFIED"),
    "finnhub": ("`finnhub.io/api/v1/stock/candle`", "header `X-Finnhub-Token`", "UNVERIFIED (free-plan availability unknown)"),
    "nasdaqdata": ("`data.nasdaq.com/api/v3/datasets/{DB}/{CODE}.json`", "query `api_key`", "UNVERIFIED"),
    "eodhd": ("`eodhd.com/api/eod/{SYMBOL}`", "query `api_token`", "endpoint+fields+errors VERIFIED; call caps UNVERIFIED"),
    "fmp": ("`financialmodelingprep.com/stable/historical-price-eod/full`", "query `apikey`", "UNVERIFIED (docs fetch returned 403)"),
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
        "Rate limits and terms of service for every provider are **UNVERIFIED** here (not confirmed from the provider's own "
        "pages); the user must respect their plan's terms. Adapters do no retrying or throttling.",
        "",
        "**No live calls were made.** No API keys are available in this environment, so every adapter was tested only against "
        "hand-written response-shape fixtures (parsing, not market content) through a mock HTTP transport. Real-response "
        "behaviour, including the error-in-200-body conventions marked UNVERIFIED, is untested.",
        "",
    ]
    return out
