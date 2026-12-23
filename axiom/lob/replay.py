"""Run the Rust matching engine (``engine/``) on a JSONL event stream via subprocess.

The binary is located (or built with cargo) on demand. If cargo is missing and no prebuilt binary
exists this raises ``EngineUnavailable``: it never silently falls back to something else.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

from axiom.core import paths

ENGINE_DIR = Path(__file__).resolve().parents[2] / "engine"


class EngineUnavailable(RuntimeError):
    pass


def find_cargo() -> str:
    c = shutil.which("cargo") or str(Path.home() / ".cargo" / "bin" / "cargo")
    if not Path(c).exists():
        raise EngineUnavailable("cargo not found on PATH or in ~/.cargo/bin; install Rust to build engine/")
    return c


def _stale(binary: Path) -> bool:
    if not binary.exists():
        return True
    t = binary.stat().st_mtime
    srcs = list((ENGINE_DIR / "src").rglob("*.rs")) + [ENGINE_DIR / "Cargo.toml"]
    return any(p.stat().st_mtime > t for p in srcs)


def build(release: bool = True, features: str | None = None, target_dir: Path | None = None) -> Path:
    """Build the engine binaries with cargo (no-op if up to date). Returns the CLI binary path."""
    if paths.CHECKOUT_ROOT is None:
        raise EngineUnavailable("the Rust engine needs a source checkout of axiom-quant (not part of the installed package)")
    cargo = find_cargo()
    cmd = [cargo, "build", "--bins", "--manifest-path", str(ENGINE_DIR / "Cargo.toml")]
    if release:
        cmd.append("--release")
    if features:
        cmd += ["--features", features]
    tdir = Path(target_dir) if target_dir else ENGINE_DIR / "target"
    cmd += ["--target-dir", str(tdir)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if r.returncode != 0:
        raise EngineUnavailable(f"cargo build failed:\n{r.stderr[-3000:]}")
    return tdir / ("release" if release else "debug") / "axiom_engine"


_BIN_CACHE: Path | None = None


def binary(rebuild: bool = False) -> Path:
    global _BIN_CACHE
    if _BIN_CACHE is None or rebuild:
        default = ENGINE_DIR / "target" / "release" / "axiom_engine"
        _BIN_CACHE = build() if _stale(default) else default
    return _BIN_CACHE


def run_events(
    events: list[dict], capacity: int = 1 << 18, ticks: int = 1 << 16, bin_path: Path | None = None,
    scalar: bool = False,
) -> list[dict]:
    """Feed events (dicts) to the Rust CLI, return parsed output events (dicts)."""
    exe = Path(bin_path) if bin_path else binary()
    cmd = [str(exe), "--capacity", str(capacity), "--ticks", str(ticks)] + (["--scalar"] if scalar else [])
    inp = "\n".join(json.dumps(e, separators=(",", ":")) for e in events) + "\n"
    r = subprocess.run(cmd, input=inp, capture_output=True, text=True, env={**os.environ}, timeout=60)
    if r.returncode != 0:
        raise RuntimeError(f"axiom_engine exited {r.returncode}: {r.stderr[-2000:]}")
    return [json.loads(line) for line in r.stdout.splitlines() if line]
