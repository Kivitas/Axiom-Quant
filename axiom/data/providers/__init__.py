"""User-keyed data provider adapters. See base.py and docs/APP_DATA_POLICY.md."""

from .alpaca import Alpaca
from .alphavantage import AlphaVantage
from .base import (
    MissingApiKeyError,
    Provider,
    ProviderError,
    ProviderProvenance,
    ProviderRateLimitError,
    ProviderRequestError,
    ProviderResult,
    ProviderSchemaError,
    UnsupportedRequestError,
)  # fmt: skip
from .eodhd import Eodhd
from .finnhub import Finnhub
from .fmp import Fmp
from .fred_api import FredApi
from .nasdaqdata import NasdaqData
from .polygon import Polygon
from .tiingo import Tiingo
from .twelvedata import TwelveData

PROVIDERS: dict[str, type[Provider]] = {
    c.name: c
    for c in (
        FredApi,
        Alpaca,
        AlphaVantage,
        Tiingo,
        Polygon,
        TwelveData,
        Finnhub,
        NasdaqData,
        Eodhd,
        Fmp,
    )
}

CAPABILITIES: dict[str, dict] = {name: cls.CAPABILITIES for name, cls in PROVIDERS.items()}

# Separate metadata dictionary (keeps CAPABILITIES keys strictly {asset_classes, intervals, search, verified}).
PROVIDER_META: dict[str, dict] = {
    "fred": {
        "auth_fields": ["key"],
        "key_env_secondary": None,
        "ticker_hint": "FRED series ID (e.g. DGS10)",
        "rate_limit_note": "Free key; check FRED API limits",
        "requires_dates": False,
        "supports_full_history_param": False,
        "docs_url": "https://fred.stlouisfed.org/docs/api/fred/",
        "notes": "Macro time series (value column only).",
    },
    "alpaca": {
        "auth_fields": ["key", "secret"],
        "key_env_secondary": "ALPACA_SECRET_KEY",
        "ticker_hint": "US ticker (e.g. AAPL) or BTC/USD for crypto",
        "rate_limit_note": "Free Basic: 200 calls/min, IEX real-time / 15-min delayed SIP",
        "requires_dates": False,
        "supports_full_history_param": False,
        "docs_url": "https://docs.alpaca.markets/us/docs/historical-api",
        "notes": "Requires both API Key ID and Secret Key (paper or live).",
    },
    "alphavantage": {
        "auth_fields": ["key"],
        "key_env_secondary": None,
        "ticker_hint": "AAPL, EUR/USD, BTC/USD, or WTI",
        "rate_limit_note": "Free tier: 25 calls/day (compact ~100 bars)",
        "requires_dates": False,
        "supports_full_history_param": True,
        "docs_url": "https://www.alphavantage.co/documentation/",
        "notes": "Pass params.outputsize='full' on paid plans; TIME_SERIES_DAILY_ADJUSTED is premium.",
    },
    "tiingo": {
        "auth_fields": ["key"],
        "key_env_secondary": None,
        "ticker_hint": "AAPL, eurusd, or btcusd",
        "rate_limit_note": "Free tier available; check Tiingo rate limits",
        "requires_dates": False,
        "supports_full_history_param": False,
        "docs_url": "https://www.tiingo.com/documentation/general/overview",
        "notes": "Daily equities include adj_close.",
    },
    "polygon": {
        "auth_fields": ["key"],
        "key_env_secondary": None,
        "ticker_hint": "AAPL, X:BTCUSD, C:EURUSD, or I:SPX",
        "rate_limit_note": "Massive Basic (free): 5 calls/min, 2 yrs history",
        "requires_dates": True,
        "supports_full_history_param": False,
        "docs_url": "https://massive.com/docs/rest/stocks/aggregates/custom-bars",
        "notes": "Polygon rebranded to Massive (api.massive.com). Start and end dates are required.",
    },
    "twelvedata": {
        "auth_fields": ["key"],
        "key_env_secondary": None,
        "ticker_hint": "AAPL, EUR/USD, or BTC/USD",
        "rate_limit_note": "Free tier available; max 5000 rows per request",
        "requires_dates": False,
        "supports_full_history_param": False,
        "docs_url": "https://twelvedata.com/docs",
        "notes": "Broad global equity, FX, crypto, and commodity coverage.",
    },
    "finnhub": {
        "auth_fields": ["key"],
        "key_env_secondary": None,
        "ticker_hint": "AAPL or exchange-prefixed crypto/FX",
        "rate_limit_note": "Free tier available; check Finnhub candle entitlements",
        "requires_dates": True,
        "supports_full_history_param": False,
        "docs_url": "https://finnhub.io/docs/api",
        "notes": "Start and end dates are required.",
    },
    "nasdaqdata": {
        "auth_fields": ["key"],
        "key_env_secondary": None,
        "ticker_hint": "DB/CODE (e.g. FRED/GDP)",
        "rate_limit_note": "Check Nasdaq Data Link plan limits",
        "requires_dates": False,
        "supports_full_history_param": False,
        "docs_url": "https://docs.data.nasdaq.com/",
        "notes": "Macro tables only; no search endpoint.",
    },
    "eodhd": {
        "auth_fields": ["key"],
        "key_env_secondary": None,
        "ticker_hint": "CODE.EXCHANGE (e.g. AAPL.US)",
        "rate_limit_note": "Free tier limited; check EODHD exchange rules",
        "requires_dates": False,
        "supports_full_history_param": False,
        "docs_url": "https://eodhd.com/financial-apis/",
        "notes": "Daily bars include adj_close.",
    },
    "fmp": {
        "auth_fields": ["key"],
        "key_env_secondary": None,
        "ticker_hint": "AAPL (daily only)",
        "rate_limit_note": "Free Basic: 250 calls/day, 500 MB/30d",
        "requires_dates": False,
        "supports_full_history_param": False,
        "docs_url": "https://site.financialmodelingprep.com/developer/docs",
        "notes": "Uses /stable/ endpoints; search cannot filter by asset_class.",
    },
}

__all__ = [
    "CAPABILITIES",
    "PROVIDER_META",
    "UnsupportedRequestError",
    "PROVIDERS",
    "Provider",
    "ProviderError",
    "MissingApiKeyError",
    "ProviderRequestError",
    "ProviderRateLimitError",
    "ProviderSchemaError",
    "ProviderProvenance",
    "ProviderResult",
]
