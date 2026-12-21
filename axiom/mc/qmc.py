"""Quasi-Monte Carlo: Sobol points with hash-based nested uniform (Owen-style) scrambling,
and Brownian-bridge path construction.

Honest notes
------------
* Base points: ``scipy.stats.qmc.Sobol`` (unscrambled, 32 bits), i.e. Joe-Kuo direction numbers.
* Scrambling: Burley (2020) "Practical Hash-based Owen Scrambling". It is a fast hash-based
  *approximation* to nested uniform (Owen) scrambling, not a table of truly independent random
  permutations. We test its defining properties (net structure preserved, uniform marginals,
  unbiased randomised estimates) rather than assume them.
* Halton sequences are not implemented in this release.
"""

from __future__ import annotations

from collections import deque

import numpy as np
from scipy.stats import qmc

_U32 = np.uint32
_SCALE = float(2**32)


def _reverse_bits32(x: np.ndarray) -> np.ndarray:
    x = x.astype(_U32, copy=True)
    x = ((x & _U32(0x55555555)) << _U32(1)) | ((x >> _U32(1)) & _U32(0x55555555))
    x = ((x & _U32(0x33333333)) << _U32(2)) | ((x >> _U32(2)) & _U32(0x33333333))
    x = ((x & _U32(0x0F0F0F0F)) << _U32(4)) | ((x >> _U32(4)) & _U32(0x0F0F0F0F))
    x = ((x & _U32(0x00FF00FF)) << _U32(8)) | ((x >> _U32(8)) & _U32(0x00FF00FF))
    return (x << _U32(16)) | (x >> _U32(16))


def _laine_karras(x: np.ndarray, seed: int) -> np.ndarray:
    with np.errstate(over="ignore"):
        x = x + _U32(int(seed) & 0xFFFFFFFF)
        x ^= x * _U32(0x6C50B47C)
        x ^= x * _U32(0xB82F1E52)
        x ^= x * _U32(0xC7AFE638)
        x ^= x * _U32(0x8D22F6E6)
    return x


def nested_uniform_scramble(x: np.ndarray, seed: int) -> np.ndarray:
    """Scramble uint32 fixed-point values in [0, 2^32) (Burley 2020)."""
    return _reverse_bits32(_laine_karras(_reverse_bits32(x), seed))


def sobol_owen(m: int, dim: int, seed: int) -> np.ndarray:
    """2**m Sobol points in (0,1)^dim, nested-uniform scrambled with an independent seed per dimension."""
    if m < 0 or m > 30:
        raise ValueError("m must be in [0, 30]")
    if dim < 1:
        raise ValueError("dim must be >= 1")
    raw = qmc.Sobol(dim, scramble=False, bits=32).random_base2(m)
    fixed = (raw * _SCALE).astype(_U32)
    seeds = np.random.SeedSequence(seed).generate_state(dim, dtype=np.uint32)
    out = np.empty(fixed.shape, dtype=np.float64)
    for j in range(dim):
        out[:, j] = nested_uniform_scramble(fixed[:, j], int(seeds[j]))
    return (out + 0.5) / _SCALE  # strictly inside (0,1)


def brownian_bridge_matrix(n: int, T: float = 1.0) -> np.ndarray:
    """Matrix A (n x n) with W(t_i) = (A z)_i for z ~ N(0, I), t_i = i T / n.

    Column 0 drives the terminal value, column 1 the midpoint, then successive bisections, so the
    leading (best-distributed) QMC coordinates carry most of the path variance.
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    t = np.linspace(0.0, T, n + 1)
    W = np.zeros((n + 1, n))
    W[n, 0] = np.sqrt(T)
    k = 1
    q = deque([(0, n)])
    while q:
        l, r = q.popleft()
        if r - l <= 1:
            continue
        m = (l + r) // 2
        W[m] = ((t[r] - t[m]) * W[l] + (t[m] - t[l]) * W[r]) / (t[r] - t[l])
        W[m, k] = np.sqrt((t[m] - t[l]) * (t[r] - t[m]) / (t[r] - t[l]))
        k += 1
        q.append((l, m))
        q.append((m, r))
    return W[1:]


def incremental_matrix(n: int, T: float = 1.0) -> np.ndarray:
    """Standard time-stepping construction: W(t_i) = sqrt(dt) * sum_{j<=i} z_j."""
    return np.sqrt(T / n) * np.tril(np.ones((n, n)))
