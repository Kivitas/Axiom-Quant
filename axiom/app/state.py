"""In-memory state of the app: user datasets and user-supplied provider keys (docs/APP_DATA_POLICY.md).

* Datasets exist only because the user fetched them from a provider with their own key or uploaded a file. The store starts
  empty, lives in process memory and is never written to disk. Simulation output is never put here (there is no code path
  from ``simlab`` to this store).
* Provider keys live in this process's memory only (never persisted, logged, echoed or put in an exception message). A provider
  with no key in the store falls back to the adapter's own resolution (environment variable / OS keyring) and, failing that,
  raises ``MissingApiKeyError``; there is no other fallback.
"""

from __future__ import annotations

import hashlib
import os
import threading
import uuid
from dataclasses import dataclass
from typing import Any, Callable

import pandas as pd

from axiom.data.providers import PROVIDERS, Provider
from axiom.data.providers.base import ProviderResult


class NoDataError(Exception):
    """Raised when an analysis is requested but nothing has been fetched or uploaded."""


class DatasetNotFoundError(KeyError):
    pass


class InvalidInputError(ValueError):
    """Bad request parameters (shown to the user verbatim)."""


class InsufficientDataError(ValueError):
    """The dataset has too few usable rows for the requested analysis."""


class UnavailableError(RuntimeError):
    """A capability that cannot run here (reason is stated, never faked)."""


class DatasetLimitError(RuntimeError):
    """The in-memory dataset budget is used up (nothing is evicted)."""


MAX_DATASETS = 100
MAX_DATASET_MB = 1024


def _env_int(name: str, default: int) -> int:
    val = os.environ.get(name, "").strip()
    return int(val) if val.isdigit() else default


def table_sha256(df: pd.DataFrame) -> str:
    """Hash of the stored table (canonical CSV, NaN spelled explicitly) so a derived result names the exact table used."""
    sink = _HashSink()
    df.to_csv(sink, index=False, na_rep="NaN")  # streamed: the table is never held as one string
    return sink.hash.hexdigest()


class _HashSink:
    def __init__(self) -> None:
        self.hash = hashlib.sha256()

    def write(self, text: str) -> int:
        self.hash.update(text.encode("utf-8"))
        return len(text)


@dataclass(frozen=True)
class StoredDataset:
    id: str
    label: str
    kind: str  # "provider" | "upload" | "derived"
    data: pd.DataFrame
    provenance: dict[str, Any]  # contract form (kind, sha256, ...)
    table_sha256: str

    def bar_span(self) -> tuple[str | None, str | None]:
        """First and last timestamp of the dataset's date column (metadata of the user's own data; None if it has none)."""
        for c in self.data.columns:
            if pd.api.types.is_datetime64_any_dtype(self.data[c]):
                s = self.data[c].dropna()
                if len(s):
                    f = lambda t: pd.Timestamp(t).isoformat()  # noqa: E731
                    return f(s.iloc[0]), f(s.iloc[-1])
                break
        return None, None

    def summary(self) -> dict[str, Any]:
        first, last = self.bar_span()
        return {
            "id": self.id,
            "label": self.label,
            "kind": self.kind,
            "rows": int(self.data.shape[0]),
            "cols": int(self.data.shape[1]),
            "first_bar": first,
            "last_bar": last,
            "provenance": self.provenance,
        }


class DatasetStore:
    def __init__(self) -> None:
        self._items: dict[str, StoredDataset] = {}
        self._bytes: dict[str, int] = {}
        self._lock = threading.Lock()
        self.max_datasets = _env_int("AXIOM_MAX_DATASETS", MAX_DATASETS)
        self.max_bytes = _env_int("AXIOM_MAX_DATASET_MB", MAX_DATASET_MB) * 1024 * 1024

    def _check_budget(self, size: int) -> None:
        if len(self._items) >= self.max_datasets or sum(self._bytes.values()) + size > self.max_bytes:
            raise DatasetLimitError(
                f"dataset memory budget reached ({len(self._items)} of {self.max_datasets} datasets, "
                f"{sum(self._bytes.values()) / 1e6:.1f} of {self.max_bytes / 1e6:.1f} MB); delete datasets you no longer need")

    def add_provider_result(self, label: str, res: ProviderResult) -> StoredDataset:
        pv = res.provenance
        prov = {
            "kind": "provider",
            "provider": pv.provider,
            "endpoint": pv.endpoint,
            "params": dict(pv.params),
            "retrieved_at": pv.retrieved_at,
            "sha256": pv.response_sha256,
            "rows": int(pv.rows),
        }
        return self._add(label, "provider", res.data.copy(), prov)

    def add_upload(self, label: str, df: pd.DataFrame, up_prov: Any) -> StoredDataset:
        prov = {
            "kind": "upload",
            "filename": up_prov.filename,
            "sha256": up_prov.sha256,
            "uploaded_at": up_prov.uploaded_at,
            "rows": int(up_prov.rows),
            "cols": int(up_prov.cols),
            "transformations": list(up_prov.transformations),
        }
        return self._add(label, "upload", df.copy(), prov)

    def add_derived(self, label: str, df: pd.DataFrame, prov: dict[str, Any]) -> StoredDataset:
        """A dataset computed from a stored one (e.g. a resample). ``prov['sha256']`` is set to the derived table's hash."""
        with self._lock:
            self._check_budget(int(df.memory_usage(index=True, deep=True).sum()))  # before the costly hash
        digest = table_sha256(df)
        prov = {**prov, "kind": "derived", "sha256": digest, "rows": int(df.shape[0]), "cols": int(df.shape[1])}
        return self._add(label, "derived", df.copy(), prov, digest)

    def _add(self, label: str, kind: str, df: pd.DataFrame, prov: dict[str, Any], digest: str | None = None) -> StoredDataset:
        size = int(df.memory_usage(index=True, deep=True).sum())
        with self._lock:
            self._check_budget(size)
        ds = StoredDataset("ds_" + uuid.uuid4().hex[:12], label, kind, df, prov, digest or table_sha256(df))
        with self._lock:
            self._check_budget(size)
            self._items[ds.id] = ds
            self._bytes[ds.id] = size
        return ds

    def get(self, dataset_id: str) -> StoredDataset:
        with self._lock:
            try:
                return self._items[dataset_id]
            except KeyError:
                raise DatasetNotFoundError(f"no dataset with id {dataset_id!r}") from None

    def delete(self, dataset_id: str) -> None:
        with self._lock:
            if dataset_id not in self._items:
                raise DatasetNotFoundError(f"no dataset with id {dataset_id!r}")
            del self._items[dataset_id]
            self._bytes.pop(dataset_id, None)

    def list(self) -> list[StoredDataset]:
        with self._lock:
            return list(self._items.values())

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)


class KeyStore:
    """Provider API keys, secondary secrets, and webhook tokens (process memory only)."""

    def __init__(self) -> None:
        self._keys: dict[str, str] = {}
        self._secrets: dict[str, str] = {}
        self._lock = threading.Lock()

    def set(self, name: str, key: str) -> None:
        with self._lock:
            self._keys[name] = key

    def set_secret(self, name: str, secret: str) -> None:
        with self._lock:
            self._secrets[name] = secret

    def clear(self, name: str) -> None:
        with self._lock:
            self._keys.pop(name, None)
            self._secrets.pop(name, None)

    def get(self, name: str) -> str | None:
        with self._lock:
            return self._keys.get(name)

    def get_secret(self, name: str) -> str | None:
        with self._lock:
            return self._secrets.get(name)

    def all_secrets(self) -> list[str]:
        with self._lock:
            return [*self._keys.values(), *self._secrets.values()]

    def scrub(self, text: str) -> str:
        if not text:
            return text
        import json
        from urllib.parse import quote

        secrets = sorted({k for k in self.all_secrets() if k and len(k) >= 4}, key=len, reverse=True)
        for k in secrets:
            for v in sorted({k, quote(k, safe=""), json.dumps(k)[1:-1]}, key=len, reverse=True):
                if v and v in text:
                    text = text.replace(v, "***")
        return text

    def __repr__(self) -> str:  # never reveal contents
        with self._lock:
            names = sorted(set(self._keys) | set(self._secrets))
        return f"<KeyStore providers={names}>"


class WebhookLog:
    """Isolated in-memory ring buffer for incoming TradingView alert webhooks (never feeds DatasetStore)."""

    def __init__(self, maxlen: int = 200, max_per_min: int = 60) -> None:
        from collections import deque

        self._items: deque[dict[str, Any]] = deque(maxlen=maxlen)
        self._hits: deque[float] = deque()
        self._max_per_min = max_per_min
        self._lock = threading.Lock()

    def check_rate_limit(self) -> bool:
        import time

        now = time.monotonic()
        with self._lock:
            while self._hits and now - self._hits[0] > 60.0:
                self._hits.popleft()
            if len(self._hits) >= self._max_per_min:
                return False
            self._hits.append(now)
            return True

    def add(self, entry: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._items.appendleft(entry)
        return entry

    def list(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._items)[: max(1, min(limit, len(self._items) or 1))]

    def clear(self) -> int:
        with self._lock:
            n = len(self._items)
            self._items.clear()
            return n


ProviderFactory = Callable[[str, type], Provider]
TV_WEBHOOK_KEY = "__tv_webhook__"


class AppState:
    def __init__(self, provider_factory: ProviderFactory | None = None) -> None:
        self.datasets = DatasetStore()
        self.keys = KeyStore()
        self.webhooks = WebhookLog()
        self._factory = provider_factory

    def provider(self, name: str) -> Provider:
        cls = PROVIDERS.get(name)
        if cls is None:
            raise KeyError(name)
        inst = self._factory(name, cls) if self._factory else cls()
        inst.use_credentials(self.keys.get(name), self.keys.get_secret(name))
        return inst

    def key_present(self, name: str) -> bool:
        cls = PROVIDERS[name]
        has_key = bool(self.keys.get(name))
        if not has_key:
            try:
                cls()._resolve_key()
                has_key = True
            except Exception:
                has_key = False
        if not has_key:
            return False
        if getattr(cls, "env_var_secondary", None):
            if self.keys.get_secret(name):
                return True
            try:
                cls()._resolve_secret()
                return True
            except Exception:
                return False
        return True

    def provider_listing(self) -> list[dict[str, Any]]:
        out = []
        for name in sorted(PROVIDERS):
            cls = PROVIDERS[name]
            present = self.key_present(name)
            has_session = bool(self.keys.get(name) or self.keys.get_secret(name))
            src = "session memory" if has_session else "environment / keyring"
            if present:
                status = f"key set ({src})"
            elif getattr(cls, "env_var_secondary", None) and self.keys.get(name):
                status = f"secret missing: add {cls.env_var_secondary} to fetch data"
            else:
                status = "no key: add your own API key to fetch data"
            out.append(
                {
                    "name": name,
                    "env_var": cls.env_var,
                    "key_present": present,
                    "status": status,
                }
            )
        return out
