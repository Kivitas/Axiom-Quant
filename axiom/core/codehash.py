"""Content hash of the library sources, so that a recorded result names the code that computed it."""

from __future__ import annotations

import hashlib
import pathlib
from functools import lru_cache

PACKAGE_ROOT = pathlib.Path(__file__).resolve().parents[1]


def source_hash(root: pathlib.Path) -> str:
    h = hashlib.sha256()
    for p in sorted(root.rglob("*.py"), key=lambda p: p.relative_to(root).as_posix()):
        data = p.read_bytes()
        h.update(f"{p.relative_to(root).as_posix()}\0{len(data)}\0".encode())
        h.update(data)
    return h.hexdigest()


@lru_cache(maxsize=1)
def package_hash() -> str:
    return source_hash(PACKAGE_ROOT)
