"""Special functions shared across packages."""

from __future__ import annotations

import numpy as np


def bernoulli(z: np.ndarray) -> np.ndarray:
    """B(z) = z / (exp(z) - 1), evaluated stably (B(0) = 1)."""
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    small = np.abs(z) < 1e-6
    hi = z > 700.0
    lo = z < -700.0
    mid = ~(small | hi | lo)
    out[small] = 1.0 - z[small] / 2.0 + z[small] ** 2 / 12.0
    out[hi] = 0.0
    out[lo] = -z[lo]
    if np.any(mid):
        zz = z[mid]
        out[mid] = zz / np.expm1(zz)
    return out
