"""Simulator pack: ``manual_replay`` scores a manual bar-replay session (axiom/app/replay.py). Simulated trading on real data."""

from __future__ import annotations

from axiom.app import replay, strategy
from axiom.app.kernel import Simulator

SIMULATORS_EXT = [
    Simulator(
        "manual_replay", "Manual replay session (scored)",
        "Replays the orders you placed while stepping through your own data (fills at the next bar's open, with your fees and "
        "slippage) and compares the result with buy-and-hold. Simulated trading on real data - no real orders.",
        replay.PARAMS, replay.s_manual_replay, needs_dataset=True, resolver=strategy.resolve),
]
