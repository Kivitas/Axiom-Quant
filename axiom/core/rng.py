from __future__ import annotations

import numpy as np


def spawn(seed: int, n: int) -> list[np.random.Generator]:
    """Independent generators from one root seed (SeedSequence spawn tree)."""
    return [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(n)]
