"""Minimal experiment registry: every benchmark writes a JSON record with provenance.

The record holds the config, seed, metrics, code version and environment. Reports and
figures are built *from these files only* (integrity rule R4: no hand-typed numbers).
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy

import axiom

from . import paths
from .codehash import package_hash
from .paths import results_dir
from .provenance import Provenance

RESULTS_DIR = results_dir()


def code_version() -> str:
    """Git commit of the source checkout; for an installed package, its version and a hash of its sources."""
    root = paths.CHECKOUT_ROOT
    if root is None or not (root / ".git").exists():  # never ask git about whatever project surrounds an install
        return f"axiom-{axiom.__version__}+{package_hash()[:12]}"
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()
        # only source files count as "dirty": generated results/figures must not change the version they record
        dirty = subprocess.run(
            [
                "git",
                "status",
                "--porcelain",
                "--",
                "axiom",
                "benchmarks/run_all.py",
                "scripts",
                "tests",
                "pyproject.toml",
            ],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return sha + ("+dirty" if dirty else "")
    except Exception:
        return "unversioned"


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def record_run(name: str, config: dict, metrics: dict, provenance: Provenance, out_dir: Path | None = None) -> dict:
    out_dir = Path(out_dir) if out_dir else RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = _jsonable(config)
    run_id = hashlib.sha256(
        json.dumps({"name": name, "config": cfg, "prov": provenance.to_dict()}, sort_keys=True).encode()
    ).hexdigest()[:12]
    record = {
        "name": name,
        "run_id": run_id,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "code_version": code_version(),
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "platform": platform.platform(),
        },
        "provenance": provenance.to_dict(),
        "config": cfg,
        "metrics": _jsonable(metrics),
    }
    (out_dir / f"{name}.json").write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8", newline="\n")
    return record


def load_run(name: str, out_dir: Path | None = None) -> dict:
    path = (Path(out_dir) if out_dir else RESULTS_DIR) / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"no recorded run {name!r} at {path}; run the benchmark first")
    return json.loads(path.read_text(encoding="utf-8"))
