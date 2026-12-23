"""Where writable data lives, in a source checkout and in an installed wheel.

Order: ``AXIOM_DATA_DIR``; else ``<checkout>/data``; else ``$AXIOM_HOME/data`` (default ``~/.axiom/data``), seeded with
the committed hash pins shipped in the package.
"""

from __future__ import annotations

import os
import pathlib

PACKAGE_ROOT = pathlib.Path(__file__).resolve().parents[1]
CHECKOUT_ROOT: pathlib.Path | None = PACKAGE_ROOT.parent if (PACKAGE_ROOT.parent / "pyproject.toml").is_file() else None
PACKAGED_MANIFEST = PACKAGE_ROOT / "data" / "MANIFEST.json"


def axiom_home() -> pathlib.Path:
    env = os.environ.get("AXIOM_HOME", "").strip()
    return pathlib.Path(env).expanduser() if env else pathlib.Path.home() / ".axiom"


def data_dir() -> pathlib.Path:
    env = os.environ.get("AXIOM_DATA_DIR", "").strip()
    if env:
        return pathlib.Path(env).expanduser()
    return CHECKOUT_ROOT / "data" if CHECKOUT_ROOT else axiom_home() / "data"


def manifest_path() -> pathlib.Path:
    """``MANIFEST.json`` in :func:`data_dir`, copied from the package on first use so the committed pins always apply."""
    target = data_dir() / "MANIFEST.json"
    if not target.exists() and not CHECKOUT_ROOT and PACKAGED_MANIFEST.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
        tmp.write_bytes(PACKAGED_MANIFEST.read_bytes())
        os.replace(tmp, target)
    return target


def results_dir() -> pathlib.Path:
    return CHECKOUT_ROOT / "benchmarks" / "results" if CHECKOUT_ROOT else axiom_home() / "results"
