"""Provider adapter base: user-supplied API key, typed errors, provenance, no fallback.

Policy (docs/APP_DATA_POLICY.md rule 3): the key comes only from the environment or the OS keyring (if ``keyring`` is
importable), is never stored on the object, never logged, and is redacted from every exception message. A missing key or a
failed request raises a typed error; there is no fallback source, cache or stand-in. All HTTP goes through an injectable
``httpx.Client`` so tests can use ``httpx.MockTransport``.

Common schema returned by ``fetch_series``: a DataFrame with a ``date`` column (datetime64, ascending, tz-naive; daily and
coarser bars carry the calendar date, intraday bars the bar-open instant in UTC; the only transformation applied besides numeric
parsing) and either ``value`` (macro/commodity series) or ``open/high/low/close/volume`` (+ extras such as ``adj_close``).
Missing values stay NaN, including ``volume`` for instruments (FX, indices) whose provider does not report it.

Multi-asset: ``fetch_series(symbol, start, end, *, asset_class, interval, **params)`` and ``search(q, asset_class)``. Each adapter
declares ``SUPPORT`` (asset class -> intervals it really serves) and ``CAPABILITIES``; any other combination raises
``UnsupportedRequestError`` before any request is made (never a silent substitute). ``search`` calls only the provider's own
search endpoint (no local symbol list exists anywhere in this package).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import os
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

try:  # the sandbox ships httpx under the distribution name httpx2
    import httpx
except ModuleNotFoundError:  # pragma: no cover
    import httpx2 as httpx

log = logging.getLogger("axiom.providers")

_SECRET_QS = re.compile(r"(?i)\b(api_?key|api_?token|api_?secret|apca-api-secret-key|secret|password|token|key|apikey)=[^&\s\"']+")


MAX_RESPONSE_BYTES = 50 * 1024 * 1024
MAX_RETRIES = 1  # extra attempts after a network error or HTTP 502/503/504
RETRY_BACKOFF_S = 0.5
RETRY_STATUS = (502, 503, 504)
TOTAL_DEADLINE_S = 60.0  # no new attempt, and no more body, after this long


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


class UnsupportedRequestError(ProviderError):
    """The provider (or the provider/asset_class/interval combination) is not supported. Never substituted by another source."""


ASSET_CLASSES = ("stock", "etf", "index", "crypto", "fx", "commodity", "macro")
INTERVALS = ("1m", "5m", "15m", "30m", "1h", "4h", "1d", "1w", "1mo")
_STANDARD = ("1m", "5m", "15m", "30m", "1h", "4h")  # documented as intraday


def is_intraday(interval: str) -> bool:
    return interval in _STANDARD


def caps(support: dict[str, list[str]], search: bool, verified: str) -> dict[str, Any]:
    """Build the CAPABILITIES dict from the SUPPORT matrix (asset class -> intervals)."""
    used = {i for v in support.values() for i in v}
    return {
        "asset_classes": [c for c in ASSET_CLASSES if c in support],
        "intervals": [i for i in INTERVALS if i in used],
        "search": search,
        "verified": verified,
    }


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
    secret_param: str | None = None  # optional query param carrying secondary secret
    secret_header: str | None = None  # optional header carrying secondary secret (e.g. APCA-API-SECRET-KEY)
    secret_prefix: str = ""


def _iso(d: Any) -> str | None:
    if d is None:
        return None
    return pd.Timestamp(d).strftime("%Y-%m-%d")


def unix_s(d: Any, end: bool = False) -> int:
    """UTC unix seconds for a date (``end=True``: the last second of that day when ``d`` has no time component)."""
    t = pd.Timestamp(d)
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    off = 86399 if end and t == t.normalize() else 0
    return int(t.timestamp()) + off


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


def rows_to_frame(
    rows: list, date_key: str, mapping: dict[str, str], where: str, opt: dict[str, str] | None = None,
    intraday: bool = False, unit: str | None = None,
) -> pd.DataFrame:  # fmt: skip
    """Build the common frame from dict rows. ``mapping``: canonical column -> required source key; ``opt``: canonical column ->
    source key that may be absent for the instrument (becomes NaN)."""
    dates, cols = [], {c: [] for c in [*mapping, *(opt or {})]}
    for r in rows:
        if not isinstance(r, dict):
            raise ProviderSchemaError(f"schema drift: non-object row in {where}")
        dates.append(need(r, date_key, where))
        for c, src in mapping.items():
            cols[c].append(need(r, src, where))
        for c, src in (opt or {}).items():
            cols[c].append(r.get(src))
    return finish_frame(dates, cols, where, unit, intraday)


def finish_frame(
    dates: list, cols: dict[str, list], where: str, unit: str | None = None, intraday: bool = False
) -> pd.DataFrame:  # fmt: skip
    try:
        if intraday:  # instants: epoch (``unit``) or ISO strings / tz-aware timestamps; naive strings are taken as UTC
            d = pd.to_datetime(pd.Series(dates, dtype=None if unit else "object"), unit=unit, utc=True).dt.tz_localize(None)
        elif unit is not None:
            d = pd.to_datetime(pd.Series(dates), unit=unit, utc=True).dt.tz_localize(None).dt.normalize()
        else:
            d = pd.to_datetime(pd.Series(dates, dtype="object").astype(str).str.slice(0, 10), format="%Y-%m-%d")
    except (ValueError, TypeError, OverflowError):
        raise ProviderSchemaError(f"schema drift: unparseable dates in {where}") from None
    df = pd.DataFrame({"date": d})
    for c, v in cols.items():
        df[c] = num(v, c)
    return df.sort_values("date", kind="stable").reset_index(drop=True)


def to_utc(stamps: list, tz: str, where: str) -> list:
    """Naive local timestamp strings in IANA zone ``tz`` -> tz-aware UTC timestamps (schema error if the zone is unknown)."""
    try:
        s = pd.Series(pd.to_datetime(pd.Series(stamps, dtype="object")))
        out = s.dt.tz_localize(tz, ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")
        if out.isna().any():  # ambiguous/non-existent local times are never guessed
            raise ValueError("ambiguous local time")
        return list(out)
    except Exception:  # unknown zone name, unparseable stamps
        raise ProviderSchemaError(f"schema drift: cannot interpret timestamps/time zone in {where}") from None


def clip(df: pd.DataFrame, start: Any, end: Any, intraday: bool = False) -> pd.DataFrame:
    if start is not None:
        df = df[df["date"] >= pd.Timestamp(start)]
    if end is not None:
        e = pd.Timestamp(end)
        if intraday and e == e.normalize():  # a date-only end includes that whole UTC day
            df = df[df["date"] < e + pd.Timedelta(days=1)]
        else:
            df = df[df["date"] <= e]
    return df.reset_index(drop=True)


def search_row(symbol: Any, name: Any, asset_class: str | None, exchange: Any, currency: Any, where: str) -> dict[str, Any]:
    """One normalised search hit; every value is copied from the provider's response (None when it does not report it)."""
    if not isinstance(symbol, str) or not symbol:
        raise ProviderSchemaError(f"schema drift: search hit without a symbol in {where}")

    def txt(v: Any) -> str | None:
        return None if v is None else str(v)

    return {
        "symbol": symbol, "name": txt(name), "asset_class": asset_class, "exchange": txt(exchange), "currency": txt(currency),
    }  # fmt: skip


def keep_class(rows: list[dict], asset_class: str | None) -> list[dict]:
    """Client-side filter on the asset class the provider itself reported (hits it did not classify are dropped)."""
    return rows if asset_class is None else [r for r in rows if r["asset_class"] == asset_class]


class Provider(ABC):
    name: str = ""
    env_var: str = ""
    env_var_secondary: str | None = None
    terms_note: str = "UNVERIFIED: consult the provider's terms of service and rate limits."
    SUPPORT: dict[str, list[str]] = {}  # asset class -> intervals this adapter really serves (everything else is refused)
    CAPABILITIES: dict[str, Any] = {"asset_classes": [], "intervals": [], "search": False, "verified": "unverified"}

    def __init__(self, client: "httpx.Client | None" = None, timeout: float = 30.0):
        self._client = client
        self._timeout = timeout
        self._session_key: str | None = None
        self._session_secret: str | None = None

    def use_credentials(self, key: str | None = None, secret: str | None = None) -> None:
        """Use these instead of the environment / keyring for this instance. Never logged or included in ``repr``."""
        if key:
            self._session_key = key
        if secret:
            self._session_secret = secret

    def __repr__(self) -> str:
        return f"<{type(self).__name__} name={self.name!r} env_var={self.env_var!r}>"

    # --- key handling -------------------------------------------------------------------------------------------
    def _lookup_env_keyring(self, var_name: str) -> str:
        val = os.environ.get(var_name, "").strip()
        if not val:
            try:
                import keyring  # optional

                val = (keyring.get_password("axiom", var_name) or "").strip()
            except Exception:  # keyring absent or no backend: treated as no key
                val = ""
        return val

    def _resolve_key(self) -> str:
        if self._session_key:
            return self._session_key
        key = self._lookup_env_keyring(self.env_var)
        if not key:
            raise MissingApiKeyError(
                f"{self.name}: no API key found. Set the {self.env_var} environment variable or store it in the OS "
                f"keyring (service 'axiom', name '{self.env_var}'). No fallback data source is used."
            )
        return key

    def _resolve_secret(self) -> str | None:
        if not self.env_var_secondary:
            return None
        if self._session_secret:
            return self._session_secret
        sec = self._lookup_env_keyring(self.env_var_secondary)
        if not sec:
            raise MissingApiKeyError(
                f"{self.name}: secondary secret missing. Set both {self.env_var} and {self.env_var_secondary} "
                f"environment variables (or store them in OS keyring service 'axiom'). No fallback data source is used."
            )
        return sec

    @staticmethod
    def _redact(text: str, *secrets: str | None) -> str:
        import json
        from urllib.parse import quote

        out = text
        vals = sorted({s for s in secrets if s and len(s) >= 4}, key=len, reverse=True)
        for s in vals:
            for v in sorted({s, quote(s, safe=""), json.dumps(s)[1:-1]}, key=len, reverse=True):
                if v and v in out:
                    out = out.replace(v, "***")
        return out

    # --- support matrix -----------------------------------------------------------------------------------------
    def unsupported(self, what: str) -> UnsupportedRequestError:
        return UnsupportedRequestError(f"{self.name}: {what} is not supported by this adapter (no substitute is used)")

    def check_support(self, asset_class: str, interval: str) -> None:
        if asset_class not in ASSET_CLASSES:
            raise self.unsupported(f"asset_class {str(asset_class)[:20]!r}")
        if interval not in INTERVALS:
            raise self.unsupported(f"interval {str(interval)[:20]!r}")
        if asset_class not in self.SUPPORT:
            raise self.unsupported(f"asset_class {asset_class!r} (supported: {', '.join(self.SUPPORT)})")
        if interval not in self.SUPPORT[asset_class]:
            raise self.unsupported(
                f"interval {interval!r} for asset_class {asset_class!r} (supported: {', '.join(self.SUPPORT[asset_class])})"
            )

    # --- adapter hooks ------------------------------------------------------------------------------------------
    @abstractmethod
    def build_request(
        self, symbol: str, start: Any, end: Any, asset_class: str = "stock", interval: str = "1d", **params: Any
    ) -> RequestSpec: ...  # fmt: skip

    def check_body(self, payload: Any) -> None:
        """Raise a typed error for the provider's error-in-200-body convention (default: none)."""
        return None

    @abstractmethod
    def parse(
        self, payload: Any, symbol: str, start: Any, end: Any, asset_class: str = "stock", interval: str = "1d"
    ) -> pd.DataFrame: ...  # fmt: skip

    def build_search(self, q: str, asset_class: str | None) -> RequestSpec:
        raise self.unsupported("symbol search (the provider has no search endpoint wired in this adapter)")

    def parse_search(self, payload: Any, q: str, asset_class: str | None) -> list[dict[str, Any]]:
        raise self.unsupported("symbol search")

    def build_test_request(self) -> RequestSpec | None:
        """Optional lightweight authenticated request used by ``test_key()``."""
        return None

    # --- transport ----------------------------------------------------------------------------------------------
    def _get(
        self, spec: RequestSpec, key: str, handler: Any, secret: str | None = None
    ) -> tuple[Any, bytes, dict[str, Any]]:
        """GET ``spec`` with the key (and optional secret) applied, map failures to typed redacted errors."""
        query = dict(spec.params)
        headers: dict[str, str] = {}
        if spec.key_param:
            query[spec.key_param] = key
        if spec.key_header:
            headers[spec.key_header] = spec.key_prefix + key
        if secret is not None:
            if spec.secret_param:
                query[spec.secret_param] = secret
            if spec.secret_header:
                headers[spec.secret_header] = spec.secret_prefix + secret
        safe_params = {k: v for k, v in spec.params.items() if v is not None}
        query = {k: v for k, v in query.items() if v is not None}
        log.info("%s request %s %s", self.name, spec.url, safe_params)
        own = self._client is None
        client = self._client or httpx.Client(timeout=self._timeout)
        try:
            resp, raw = self._request(client, spec.url, query, headers)
        except ProviderError:
            raise
        except Exception as exc:  # network error, timeout: message may embed the URL with the key
            raise ProviderRequestError(
                f"{self.name}: request failed ({type(exc).__name__}): {self._redact(str(exc), key, secret)[:200]}"
            ) from None
        finally:
            if own:
                client.close()
        if resp.status_code == 429:
            raise ProviderRateLimitError(f"{self.name}: rate limit exceeded (HTTP 429)", 429)
        if resp.status_code >= 400:
            body = self._redact(raw.decode("utf-8", errors="replace"), key, secret)[:200]
            raise ProviderRequestError(f"{self.name}: HTTP {resp.status_code}: {body}", resp.status_code)
        try:
            payload = json.loads(raw)
        except (ValueError, RecursionError):
            raise ProviderSchemaError(f"{self.name}: response is not valid JSON") from None
        try:
            self.check_body(payload)
            out = handler(payload)
        except ProviderError as exc:
            msg = self._redact(str(exc), key, secret)
            raise type(exc)(*([msg, exc.status] if isinstance(exc, ProviderRequestError) else [msg])) from None
        except (TypeError, KeyError, ValueError, IndexError, AttributeError, OverflowError, RecursionError) as exc:
            raise ProviderSchemaError(f"{self.name}: schema drift: unexpected response shape ({type(exc).__name__})") from None
        return out, raw, safe_params

    def _request(self, client: Any, url: str, query: dict, headers: dict) -> tuple[Any, bytes]:
        """One GET, streamed with a size cap; a bounded retry for transient failures (idempotent requests only)."""
        deadline = time.monotonic() + TOTAL_DEADLINE_S
        for attempt in range(MAX_RETRIES + 1):
            last = attempt == MAX_RETRIES or time.monotonic() > deadline
            try:
                with client.stream("GET", url, params=query, headers=headers) as resp:
                    if resp.status_code not in RETRY_STATUS or last:
                        chunks, size = [], 0
                        for chunk in resp.iter_bytes():
                            size += len(chunk)
                            if size > MAX_RESPONSE_BYTES:
                                raise ProviderRequestError(f"{self.name}: response is larger than {MAX_RESPONSE_BYTES} "
                                                           "bytes; narrow the window", resp.status_code)
                            if time.monotonic() > deadline:
                                raise ProviderRequestError(f"{self.name}: response took longer than {TOTAL_DEADLINE_S:g} s")
                            chunks.append(chunk)
                        return resp, b"".join(chunks)
            except httpx.TransportError:
                if last:
                    raise
            time.sleep(RETRY_BACKOFF_S * (attempt + 1))
        raise AssertionError("unreachable")  # pragma: no cover

    def _provenance(self, spec: RequestSpec, params: dict[str, Any], raw: bytes, rows: int) -> ProviderProvenance:
        return ProviderProvenance(
            provider=self.name,
            endpoint=spec.url,
            params=params,
            retrieved_at=dt.datetime.now(dt.timezone.utc).isoformat(),
            response_sha256=hashlib.sha256(raw).hexdigest(),
            rows=rows,
        )

    # --- fetch / search / test ----------------------------------------------------------------------------------
    def fetch_series(
        self, symbol: str, start: Any = None, end: Any = None, *, asset_class: str | None = None, interval: str = "1d",
        **params: Any,
    ) -> ProviderResult:  # fmt: skip
        """``asset_class=None`` means the provider's default class: ``stock``, or ``macro`` for the macro-only adapters."""
        asset_class = asset_class or ("stock" if "stock" in self.SUPPORT else next(iter(self.SUPPORT), "stock"))
        self.check_support(asset_class, interval)  # before the key and the network: refusals need neither
        key = self._resolve_key()
        secret = self._resolve_secret()
        spec = self.build_request(symbol, start, end, asset_class, interval, **params)
        df, raw, safe = self._get(
            spec, key, lambda p: self.parse(p, symbol, start, end, asset_class, interval), secret=secret
        )
        safe = {**safe, "asset_class": asset_class, "interval": interval}
        return ProviderResult(df, self._provenance(spec, safe, raw, len(df)))

    def search_result(self, q: str, asset_class: str | None = None) -> tuple[list[dict[str, Any]], ProviderProvenance]:
        """Symbol search through the provider's own endpoint; results and provenance. UnsupportedRequestError if none."""
        if not self.CAPABILITIES.get("search"):
            raise self.unsupported("symbol search (the provider has no search endpoint)")
        if asset_class is not None and asset_class not in ASSET_CLASSES:
            raise self.unsupported(f"asset_class {str(asset_class)[:20]!r}")
        if not isinstance(q, str) or not q.strip():
            raise ProviderRequestError(f"{self.name}: empty search query")
        q = q.strip()
        spec = self.build_search(q, asset_class)  # may raise UnsupportedRequestError for an asset class it cannot search
        key = self._resolve_key()
        secret = self._resolve_secret()
        rows, raw, safe = self._get(spec, key, lambda p: self.parse_search(p, q, asset_class), secret=secret)
        return rows, self._provenance(spec, {**safe, "asset_class": asset_class}, raw, len(rows))

    def search(self, q: str, asset_class: str | None = None) -> list[dict[str, Any]]:
        return self.search_result(q, asset_class)[0]

    def test_key(self) -> dict[str, Any]:
        """Lightweight connectivity/auth check using the user's configured key(s). Never creates a dataset."""
        import time

        key = self._resolve_key()
        secret = self._resolve_secret()
        spec = self.build_test_request()
        if spec is None and self.CAPABILITIES.get("search"):
            spec = self.build_search("AAPL", None)
        if spec is None:
            return {"ok": True, "provider": self.name, "status": "key present (no test endpoint wired)", "latency_ms": 0.0}
        t0 = time.perf_counter()
        self._get(spec, key, lambda p: p, secret=secret)
        ms = (time.perf_counter() - t0) * 1000.0
        return {"ok": True, "provider": self.name, "status": "connected", "latency_ms": round(ms, 1)}
