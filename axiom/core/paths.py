"""Where writable data lives, in a source checkout and in an installed wheel.

Order: ``AXIOM_DATA_DIR``; else ``<checkout>/data``; else ``$AXIOM_HOME/data`` (default ``~/.axiom/data``), seeded with
the committed hash pins shipped in the package.
"""

from __future__ import annotations

import json
import os
import pathlib
import time

PACKAGE_ROOT = pathlib.Path(__file__).resolve().parents[1]
CHECKOUT_ROOT: pathlib.Path | None = PACKAGE_ROOT.parent if (PACKAGE_ROOT.parent / "pyproject.toml").is_file() else None
WINDOWS = os.name == "nt"
PACKAGED_MANIFEST = PACKAGE_ROOT / "data" / "MANIFEST.json"


def replace_file(src: pathlib.Path, dst: pathlib.Path, wait_s: float = 2.0) -> None:
    """``os.replace``, retried for up to ``wait_s`` on Windows, which refuses it while any program has ``dst`` open."""
    deadline = time.monotonic() + wait_s
    while True:
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if not WINDOWS or time.monotonic() > deadline:
                raise
            time.sleep(0.01)


def axiom_home() -> pathlib.Path:
    env = os.environ.get("AXIOM_HOME", "").strip()
    return pathlib.Path(env).expanduser() if env else pathlib.Path.home() / ".axiom"


def data_dir() -> pathlib.Path:
    env = os.environ.get("AXIOM_DATA_DIR", "").strip()
    if env:
        return pathlib.Path(env).expanduser()
    return CHECKOUT_ROOT / "data" if CHECKOUT_ROOT else axiom_home() / "data"


def manifest_path() -> pathlib.Path:
    """``MANIFEST.json`` in :func:`data_dir`. Outside a checkout the pins shipped in the package are merged into it: packaged
    entries win (so upgrades deliver new and corrected pins), entries only the user has are kept."""
    target = data_dir() / "MANIFEST.json"
    if CHECKOUT_ROOT or not PACKAGED_MANIFEST.is_file():
        return target
    packaged = json.loads(PACKAGED_MANIFEST.read_bytes())
    try:
        local = json.loads(target.read_bytes()) if target.exists() else {}
        merged = {**local, **packaged}
    except (ValueError, TypeError):
        return target  # an unreadable user file is left alone; reading it reports the problem
    if merged != local or not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(merged, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        replace_file(tmp, target)
    return target


def require_checkout(path: pathlib.Path, what: str) -> pathlib.Path:
    if CHECKOUT_ROOT is None:
        raise RuntimeError(f"{what} needs a source checkout of axiom-quant (not part of the installed package)")
    return path


def results_dir() -> pathlib.Path:
    return CHECKOUT_ROOT / "benchmarks" / "results" if CHECKOUT_ROOT else axiom_home() / "results"
