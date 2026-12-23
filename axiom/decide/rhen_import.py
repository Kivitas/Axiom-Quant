"""Import RHEN from the pinned git submodule (``third_party/rhen``) without polluting the namespace.

RHEN's repository root also contains top-level shim modules with generic names (``config``, ``model``, ``tokenizer``,
``optim``, ``cli``, ...). Putting that directory on ``sys.path`` permanently would let them shadow or collide with other
packages, so the path is added only while importing and removed afterwards. Only the ``rhen`` package is used.
"""

from __future__ import annotations

import contextlib
import importlib
import sys
from pathlib import Path

RHEN_ROOT = Path(__file__).resolve().parents[2] / "third_party" / "rhen"
EXPECTED_VERSION = "1.0.0"
EXPECTED_COMMIT = "db66a9d30a80bdf1a9f5823908bca66d30d2432f"
_SHIMS = ("config", "model", "tokenizer", "optim", "cli", "adapter", "agent_tools", "optimizers")


class RhenNotAvailableError(ImportError):
    pass


@contextlib.contextmanager
def rhen_path():
    if not (RHEN_ROOT / "rhen").is_dir():
        raise RhenNotAvailableError(
            f"RHEN submodule not found at {RHEN_ROOT}; in a source checkout (not available from an installed package) run `git submodule update --init third_party/rhen`"
        )
    sys.path.insert(0, str(RHEN_ROOT))
    try:
        yield
    finally:
        with contextlib.suppress(ValueError):
            sys.path.remove(str(RHEN_ROOT))


def load_rhen(submodule: str | None = None):
    """Return the ``rhen`` package (or ``rhen.<submodule>``), importing it with the path added only temporarily."""
    with rhen_path():
        mod = importlib.import_module("rhen" if submodule is None else f"rhen.{submodule}")
    if getattr(sys.modules["rhen"], "__version__", None) != EXPECTED_VERSION:
        raise RhenNotAvailableError(f"unexpected RHEN version {sys.modules['rhen'].__version__!r}")
    return mod


def leaked_shims() -> list[str]:
    """Names of RHEN's generic top-level shim modules that are present in ``sys.modules`` (should be empty)."""
    out = []
    for m in _SHIMS:
        f = getattr(sys.modules.get(m), "__file__", None)
        if f and str(RHEN_ROOT) in str(f):
            out.append(m)
    return out
