"""Provider adapter base: user-supplied API key, typed errors, provenance, no fallback.

Policy (docs/APP_DATA_POLICY.md rule 3): the key comes only from the environment or the OS keyring (if ``keyring`` is
importable), is never stored on the object, never logged, and is redacted from every exception message. A missing key or a
failed request raises a typed error; there is no fallback source, cache or stand-in. All HTTP goes through an injectable
``httpx.Client`` so tests can use ``httpx.MockTransport``.

Common schema returned by ``fetch_series``: a DataFrame with a ``date`` column (datetime64, ascending, the only transformation
applied besides numeric parsing) and either ``value`` or ``open/high/low/close[/volume/...]``. Missing values stay NaN.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import os
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

try:  # the sandbox ships httpx under the distribution name httpx2
    import httpx
except ModuleNotFoundError:  # pragma: no cover
    import httpx2 as httpx

log = logging.getLogger("axiom.providers")

_SECRET_QS = re.compile(r"(?i)\b(api_?key|api_?token|token|key|apikey)=[^&\s\"']+")


class _RedactFilter(logging.Filter):
    """The HTTP library logs full request URLs (query string included) at INFO; scrub key-like parameters."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = _SECRET_QS.sub(r"\1=***", record.getMessage())
        record.args = None
        return True


for _name in ("httpx", "httpx2", "httpcore"):
    logging.getLogger(_name).addFilter(_RedactFilter())


class ProviderError(Exception):
    """Base class; messages are always redacted."""


class MissingApiKeyError(ProviderError):
    pass


class ProviderRequestError(ProviderError):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class ProviderRateLimitError(ProviderRequestError):
    pass


class ProviderSchemaError(ProviderError):
    pass


@dataclass(frozen=True)
class ProviderProvenance:
    provider: str
    endpoint: str  # URL without query string, never contains the key
    params: dict[str, Any]  # request parameters without the key
    retrieved_at: str  # UTC ISO-8601
    response_sha256: str
    rows: int


@dataclass(frozen=True)
class ProviderResult:
    data: pd.DataFrame
    provenance: ProviderProvenance


@dataclass
class RequestSpec:
    url: str
    params: dict[str, Any] = field(default_factory=dict)  # non-secret parameters
    key_param: str | None = None  # name of query parameter carrying the key, or None
    key_header: str | None = None  # name of header carrying the key, or None
    key_prefix: str = ""  # e.g. "Token " for ``Authorization: Token <key>``


def _iso(d: Any) -> str | None:
    if d is None:
        return None
    return pd.Timestamp(d).strftime("%Y-%m-%d")


def num(values: Any, field_name: str) -> pd.Series:
    """Strict numeric parse. None/''/'.' -> NaN (missing stays missing); anything else non-numeric -> schema error."""
    out = []
    for v in values:
        if v is None or (isinstance(v, str) and v.strip() in ("", ".")):
            out.append(float("nan"))
        elif isinstance(v, bool):
            raise ProviderSchemaError(f"field {field_name!r}: boolean where a number was expected")
        else:
            try:
                out.append(float(v))
            except (TypeError, ValueError):
                raise ProviderSchemaError(f"field {field_name!r}: non-numeric value {str(v)[:20]!r}") from None
    return pd.Series(out, dtype="float64")


def need(obj: Any, key: str, where: str) -> Any:
    if not isinstance(obj, dict) or key not in obj:
        raise ProviderSchemaError(f"schema drift: missing {key!r} in {where}")
    return obj[key]


def need_list(obj: Any, where: str) -> list:
    if not isinstance(obj, list):
        raise ProviderSchemaError(f"schema drift: expected a list in {where}")
    return obj


def rows_to_frame(rows: list, date_key: str, mapping: dict[str, str], where: str) -> pd.DataFrame:
    """Build the common frame from a list of dict rows. ``mapping``: canonical column -> source key (all required)."""
    dates, cols = [], {c: [] for c in mapping}
    for r in rows:
        if not isinstance(r, dict):
            raise ProviderSchemaError(f"schema drift: non-object row in {where}")
        dates.append(need(r, date_key, where))
        for c, src in mapping.items():
            cols[c].append(need(r, src, where))
    return finish_frame(dates, cols, where)


def finish_frame(dates: list, cols: dict[str, list], where: str, unit: str | None = None) -> pd.DataFrame:
    try:
        d = pd.to_datetime(pd.Series(dates, dtype="object" if unit is None else None), unit=unit, utc=unit is not None)
        if unit is not None:
            d = d.dt.tz_localize(None).dt.normalize()
        else:
            d = pd.to_datetime(d.astype(str).str.slice(0, 10), format="%Y-%m-%d")
    except (ValueError, TypeError):
        raise ProviderSchemaError(f"schema drift: unparseable dates in {where}") from None
    df = pd.DataFrame({"date": d})
    for c, v in cols.items():
        df[c] = num(v, c)
    return df.sort_values("date", kind="stable").reset_index(drop=True)


def clip(df: pd.DataFrame, start: Any, end: Any) -> pd.DataFrame:
    if start is not None:
        df = df[df["date"] >= pd.Timestamp(start)]
    if end is not None:
        df = df[df["date"] <= pd.Timestamp(end)]
    return df.reset_index(drop=True)


class Provider(ABC):
    name: str = ""
    env_var: str = ""
    terms_note: str = "UNVERIFIED: consult the provider's terms of service and rate limits."

    def __init__(self, client: "httpx.Client | None" = None, timeout: float = 30.0):
        self._client = client
        self._timeout = timeout

    def __repr__(self) -> str:
        return f"<{type(self).__name__} name={self.name!r} env_var={self.env_var!r}>"

    # --- key handling -------------------------------------------------------------------------------------------
    def _resolve_key(self) -> str:
        key = os.environ.get(self.env_var, "").strip()
        if not key:
            try:
                import keyring  # optional

                key = (keyring.get_password("axiom", self.env_var) or "").strip()
            except Exception:  # keyring absent or no backend: treated as no key
                key = ""
        if not key:
            raise MissingApiKeyError(
                f"{self.name}: no API key found. Set the {self.env_var} environment variable or store it in the OS "
                f"keyring (service 'axiom', name '{self.env_var}'). No fallback data source is used."
            )
        return key

    @staticmethod
    def _redact(text: str, key: str) -> str:
        return text.replace(key, "***") if key else text

    # --- adapter hooks ------------------------------------------------------------------------------------------
    @abstractmethod
    def build_request(self, symbol: str, start: Any, end: Any, **params: Any) -> RequestSpec: ...

    def check_body(self, payload: Any) -> None:
        """Raise a typed error for the provider's error-in-200-body convention (default: none)."""
        return None

    @abstractmethod
    def parse(self, payload: Any, symbol: str, start: Any, end: Any) -> pd.DataFrame: ...

    # --- fetch --------------------------------------------------------------------------------------------------
    def fetch_series(self, symbol: str, start: Any = None, end: Any = None, **params: Any) -> ProviderResult:
        key = self._resolve_key()
        spec = self.build_request(symbol, start, end, **params)
        query = dict(spec.params)
        headers: dict[str, str] = {}
        if spec.key_param:
            query[spec.key_param] = key
        if spec.key_header:
            headers[spec.key_header] = spec.key_prefix + key
        safe_params = {k: v for k, v in spec.params.items() if v is not None}
        query = {k: v for k, v in query.items() if v is not None}
        log.info("%s request %s %s", self.name, spec.url, safe_params)
        own = self._client is None
        client = self._client or httpx.Client(timeout=self._timeout)
        try:
            resp = client.get(spec.url, params=query, headers=headers)
        except Exception as exc:  # network error, timeout: message may embed the URL with the key
            raise ProviderRequestError(
                f"{self.name}: request failed ({type(exc).__name__}): {self._redact(str(exc), key)[:200]}"
            ) from None
        finally:
            if own:
                client.close()
        raw = resp.content
        if resp.status_code == 429:
            raise ProviderRateLimitError(f"{self.name}: rate limit exceeded (HTTP 429)", 429)
        if resp.status_code >= 400:
            body = self._redact(resp.text, key)[:200]
            raise ProviderRequestError(f"{self.name}: HTTP {resp.status_code}: {body}", resp.status_code)
        try:
            payload = json.loads(raw)
        except ValueError:
            raise ProviderSchemaError(f"{self.name}: response is not valid JSON") from None
        try:
            self.check_body(payload)
            df = self.parse(payload, symbol, start, end)
        except ProviderError as exc:
            msg = self._redact(str(exc), key)
            raise type(exc)(*([msg, exc.status] if isinstance(exc, ProviderRequestError) else [msg])) from None
        prov = ProviderProvenance(
            provider=self.name,
            endpoint=spec.url,
            params=safe_params,
            retrieved_at=dt.datetime.now(dt.timezone.utc).isoformat(),
            response_sha256=hashlib.sha256(raw).hexdigest(),
            rows=len(df),
        )
        return ProviderResult(df, prov)
