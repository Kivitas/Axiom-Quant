"""User-keyed data provider adapters. See base.py and docs/APP_DATA_POLICY.md."""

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
    c.name: c for c in (FredApi, AlphaVantage, Tiingo, Polygon, TwelveData, Finnhub, NasdaqData, Eodhd, Fmp)
}

__all__ = [
    "PROVIDERS", "Provider", "ProviderError", "MissingApiKeyError", "ProviderRequestError", "ProviderRateLimitError",
    "ProviderSchemaError", "ProviderProvenance", "ProviderResult",
]  # fmt: skip
