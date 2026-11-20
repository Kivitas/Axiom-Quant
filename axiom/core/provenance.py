"""Provenance: every result says where its data came from.

Integrity rule R1: simulator output is always flagged ``synthetic=True`` and is never
presented as market evidence.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Provenance:
    synthetic: bool
    source: str
    seed: int | None = None
    note: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    def label(self) -> str:
        kind = "SYNTHETIC (simulated, not market data)" if self.synthetic else f"REAL: {self.source}"
        return kind
