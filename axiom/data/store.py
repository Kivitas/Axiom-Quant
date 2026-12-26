"""Real-data store with a provenance ledger (integrity rules R1, R2, R3).

* Every download goes through :func:`fetch`, which records source URL, retrieval time (UTC), size and SHA-256
  in ``data/MANIFEST.json`` (committed). Raw files live in ``data/raw/`` (gitignored: we do not redistribute data).
* A cached file is verified against the manifest hash on every load. If the bytes changed upstream (a revised
  vintage), :class:`DataIntegrityError` is raised instead of silently using different data; pass ``refresh=True``
  to re-download and re-pin deliberately.
* Nothing here ever fabricates a value: a failed download raises :class:`DataUnavailableError`.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path

from axiom.core import paths

try:
    import fcntl
except ImportError:  # pragma: no cover  (non-POSIX: the in-process lock still applies)
    fcntl = None

DATA_DIR = paths.data_dir()
ROOT = DATA_DIR.parent
RAW_DIR = DATA_DIR / "raw"
MANIFEST = paths.manifest_path()
MAX_DOWNLOAD_BYTES = 200 * 1024 * 1024
_LOCK = threading.Lock()


class DataUnavailableError(RuntimeError):
    pass


class DataIntegrityError(RuntimeError):
    pass


def _read_manifest() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {}


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_bytes(data)
        paths.replace_file(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _write_manifest(m: dict) -> None:
    _atomic_write(MANIFEST, (json.dumps(m, indent=2, sort_keys=True) + "\n").encode("utf-8"))


@contextlib.contextmanager
def _manifest_lock():
    """Serialise read-modify-write of the manifest across threads and processes."""
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        if fcntl is None:  # pragma: no cover
            yield
            return
        fd = os.open(MANIFEST.parent, os.O_RDONLY)  # lock the directory: no lock file is left behind
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _download(url: str, retries: int = 4, timeout: int = 60, headers: dict | None = None) -> bytes:
    # NOTE: no custom User-Agent by default. FRED was observed to stall (read timeout) on a descriptive custom
    # UA while serving the library default; pass ``headers`` explicitly for a host that needs one.
    last = None
    for k in range(retries):
        try:
            req = urllib.request.Request(url, headers=headers or {})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                blob = r.read(MAX_DOWNLOAD_BYTES + 1)
                if len(blob) > MAX_DOWNLOAD_BYTES:
                    raise DataUnavailableError(f"{url}: download is larger than {MAX_DOWNLOAD_BYTES} bytes")
                return blob
        except urllib.error.HTTPError as e:
            if e.code in (400, 401, 403, 404):
                raise DataUnavailableError(f"could not download {url}: {e}") from e
            last = e
            time.sleep(1.5 * (k + 1))
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:  # noqa: PERF203
            last = e
            time.sleep(1.5 * (k + 1))
    raise DataUnavailableError(f"could not download {url}: {last}")


def fetch(
    dataset_id: str, url: str, license_note: str = "", refresh: bool = False, headers: dict | None = None
) -> Path:
    """Return the path of the cached raw file for ``dataset_id``, downloading it once and pinning its hash."""
    if not dataset_id or "\x00" in dataset_id:
        raise ValueError(f"invalid dataset_id: {dataset_id!r}")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    raw_root = RAW_DIR.resolve()
    path = (raw_root / dataset_id).resolve()
    if path == raw_root or not path.is_relative_to(raw_root):
        raise ValueError(f"dataset_id escapes RAW_DIR: {dataset_id!r}")
    m = _read_manifest()
    entry = m.get(dataset_id)
    if path.exists() and entry and not refresh:
        if sha256_bytes(path.read_bytes()) != entry["sha256"]:
            raise DataIntegrityError(f"{dataset_id}: cached bytes do not match the pinned hash in data/MANIFEST.json")
        return path
    blob = _download(url, headers=headers)
    new = {
        "url": url,
        "sha256": sha256_bytes(blob),
        "bytes": len(blob),
        "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "license_note": license_note,
    }
    with _manifest_lock():
        m = _read_manifest()  # re-read: another fetch may have added entries while we downloaded
        entry = m.get(dataset_id)
        if entry and entry["sha256"] != new["sha256"] and not refresh:
            raise DataIntegrityError(f"{dataset_id}: upstream bytes differ from the pinned hash (revised data?)")
        _atomic_write(path, blob)
        m[dataset_id] = new
        _write_manifest(m)
    return path


def manifest_entry(dataset_id: str) -> dict:
    m = _read_manifest()
    if dataset_id not in m:
        raise KeyError(f"{dataset_id} is not in data/MANIFEST.json")
    return m[dataset_id]


def provenance_for(dataset_ids: list[str], note: str = ""):
    """A real-data Provenance whose note lists the pinned hashes of every dataset used."""
    from axiom.core.provenance import Provenance

    entries = [f"{d}@{manifest_entry(d)['sha256'][:12]}" for d in dataset_ids]
    return Provenance(
        synthetic=False,
        source="; ".join(dataset_ids),
        seed=None,
        note=(note + " | " if note else "") + ", ".join(entries),
    )
