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


def table_sha256(df: pd.DataFrame) -> str:
    """Hash of the stored table (canonical CSV, NaN spelled explicitly) so a derived result names the exact table used."""
    return hashlib.sha256(df.to_csv(index=False, na_rep="NaN").encode("utf-8")).hexdigest()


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
        self._lock = threading.Lock()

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
        prov = {**prov, "kind": "derived", "sha256": table_sha256(df), "rows": int(df.shape[0]), "cols": int(df.shape[1])}
        return self._add(label, "derived", df.copy(), prov)

    def _add(self, label: str, kind: str, df: pd.DataFrame, prov: dict[str, Any]) -> StoredDataset:
        ds = StoredDataset("ds_" + uuid.uuid4().hex[:12], label, kind, df, prov, table_sha256(df))
        with self._lock:
            self._items[ds.id] = ds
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

    def list(self) -> list[StoredDataset]:
        with self._lock:
            return list(self._items.values())

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)


class KeyStore:
    """Provider API keys, process memory only."""

    def __init__(self) -> None:
        self._keys: dict[str, str] = {}
        self._lock = threading.Lock()

    def set(self, name: str, key: str) -> None:
        with self._lock:
            self._keys[name] = key

    def clear(self, name: str) -> None:
        with self._lock:
            self._keys.pop(name, None)

    def get(self, name: str) -> str | None:
        with self._lock:
            return self._keys.get(name)

    def all_secrets(self) -> list[str]:
        with self._lock:
            return list(self._keys.values())

    def scrub(self, text: str) -> str:
        for k in self.all_secrets():
            if k:
                text = text.replace(k, "***")
        return text

    def __repr__(self) -> str:  # never reveal contents
        return f"<KeyStore providers={sorted(self._keys)}>"


ProviderFactory = Callable[[str, type], Provider]


class AppState:
    def __init__(self, provider_factory: ProviderFactory | None = None) -> None:
        self.datasets = DatasetStore()
        self.keys = KeyStore()
        self._factory = provider_factory

    def provider(self, name: str) -> Provider:
        cls = PROVIDERS.get(name)
        if cls is None:
            raise KeyError(name)
        inst = self._factory(name, cls) if self._factory else cls()
        stored = self.keys.get(name)
        if stored:
            inst._resolve_key = lambda: stored  # type: ignore[method-assign]  # key lives in this closure only
        return inst

    def key_present(self, name: str) -> bool:
        if self.keys.get(name):
            return True
        try:
            PROVIDERS[name]()._resolve_key()
            return True
        except Exception:
            return False

    def provider_listing(self) -> list[dict[str, Any]]:
        out = []
        for name in sorted(PROVIDERS):
            present = self.key_present(name)
            src = "session memory" if self.keys.get(name) else "environment / keyring"
            out.append(
                {
                    "name": name,
                    "env_var": PROVIDERS[name].env_var,
                    "key_present": present,
                    "status": f"key set ({src})" if present else "no key: add your own API key to fetch data",
                }
            )
        return out
