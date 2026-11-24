"""Synthetic order-flow generator: Hawkes arrivals + a documented event mix around a random-walk mid.

SIMULATED DATA. Nothing here is estimated from, or evidence about, any real market.

Model.
  * Arrival times: univariate exponential-kernel Hawkes process (``axiom.stochastic.hawkes.simulate_thinning``),
    intensity ``lambda(t) = mu + sum alpha exp(-beta (t - t_i))``, branching ratio ``n = alpha / beta < 1``;
    this produces bursty (clustered) arrivals with count Fano factor -> 1 / (1 - n)^2 at long windows.
  * Mid price (in integer ticks): Gaussian random walk, ``d mid = sigma sqrt(dt) Z``, re-rounded each event.
  * Event type i.i.d. given the arrival, with probabilities ``p_limit / p_market / p_cancel / p_replace``
    (defaults 0.52 / 0.08 / 0.32 / 0.08; of the limits, ``p_ioc`` are IOC and ``p_postonly`` post-only).
  * Limit price: ``mid -/+ off`` for buy/sell with ``off = Geometric(p_off) - 2`` (so ``off >= -1``; ``off <= 0``
    is marketable). Sizes: ``1 + Geometric(p_qty) - 1`` capped at 100.
  * Cancel/replace pick a uniformly random id from the ids this generator has submitted as resting limits and not
    cancelled. Some of those have meanwhile been filled, so a fraction of cancels/replaces hit unknown ids and are
    REJECTED by the engine (realistic stale cancels); this is intended.
  * Initial book: ``seed_levels`` price levels per side with ``seed_orders`` orders each, at t = 0.
Limits: one instrument, no participant identity, no queue-position-dependent behaviour, no information content in the
flow (the mid does not respond to the flow), constant parameters (no intraday seasonality).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from axiom.stochastic.hawkes import simulate_thinning

FLOW_LABEL = "SIMULATED order flow (Hawkes arrivals, random-walk mid, random event mix); not market data"


@dataclass(frozen=True)
class FlowParams:
    mu: float = 5.0
    branching: float = 0.8  # n = alpha / beta
    beta: float = 10.0
    mid0: int = 2048
    ticks: int = 4096
    sigma_ticks: float = 0.8  # random-walk volatility, ticks per sqrt(time unit)
    p_limit: float = 0.52
    p_market: float = 0.08
    p_cancel: float = 0.32
    p_replace: float = 0.08
    p_ioc: float = 0.08
    p_postonly: float = 0.05
    p_off: float = 0.25
    p_qty: float = 0.15
    seed_levels: int = 20
    seed_orders: int = 4


def generate_flow(n_events: int, seed: int = 0, params: FlowParams | None = None) -> tuple[list[dict], dict]:
    """Generate about ``n_events`` events (arrivals) after the initial book. Returns (events, meta).

    Each event is a dict in the engine's JSONL schema plus an informational ``t`` (arrival time); the engine
    ignores ``t``. ``meta`` carries the parameters and the SIMULATED label.
    """
    p = params or FlowParams()
    if not (0 < p.branching < 1):
        raise ValueError("branching ratio must be in (0, 1)")
    probs = np.array([p.p_limit, p.p_market, p.p_cancel, p.p_replace], dtype=float)
    if abs(probs.sum() - 1.0) > 1e-9 or (probs < 0).any():
        raise ValueError("event-type probabilities must be non-negative and sum to 1")
    rng = np.random.default_rng(seed)
    alpha = p.branching * p.beta
    rate = p.mu / (1.0 - p.branching)  # stationary mean intensity
    T = n_events / rate
    times = simulate_thinning(p.mu, alpha, p.beta, T, rng, burn_in=20.0 / (p.beta * (1 - p.branching)))
    n = len(times)

    events: list[dict] = []
    live: list[int] = []
    next_id = 1

    def limit(side: str, price: int, qty: int, t: float, tif: str = "GTC", post_only: bool = False) -> dict:
        nonlocal next_id
        e = {"op": "limit", "id": next_id, "side": side, "price": int(price), "qty": int(qty), "t": t}
        if tif != "GTC":
            e["tif"] = tif
        if post_only:
            e["post_only"] = True
        if tif == "GTC":
            live.append(next_id)
        next_id += 1
        return e

    mid = float(p.mid0)
    for lvl in range(1, p.seed_levels + 1):
        for _ in range(p.seed_orders):
            for side, px in (("B", p.mid0 - lvl), ("S", p.mid0 + lvl)):
                events.append(limit(side, px, int(rng.integers(5, 21)), 0.0))

    kinds = rng.choice(4, size=n, p=probs)
    u = rng.random((n, 4))
    steps = rng.standard_normal(n)
    offs = rng.geometric(p.p_off, size=n) - 2
    qtys = np.minimum(rng.geometric(p.p_qty, size=n), 100)
    mqty = np.minimum(rng.geometric(0.3, size=n), 100)
    sides = rng.integers(0, 2, size=n)
    prev_t = 0.0
    for i in range(n):
        t = float(times[i])
        mid += p.sigma_ticks * np.sqrt(max(t - prev_t, 0.0)) * steps[i]
        prev_t = t
        m = int(round(mid))
        side = "B" if sides[i] == 0 else "S"
        k = int(kinds[i])
        if k in (2, 3) and not live:
            k = 0
        if k == 0:
            off = int(offs[i])
            px = m - off if side == "B" else m + off
            px = min(max(px, 1), p.ticks - 1)
            tif = "IOC" if u[i, 0] < p.p_ioc else "GTC"
            events.append(limit(side, px, int(qtys[i]), t, tif, post_only=bool(u[i, 1] < p.p_postonly)))
        elif k == 1:
            events.append({"op": "market", "id": next_id, "side": side, "qty": int(mqty[i]), "t": t})
            next_id += 1
        elif k == 2:
            j = int(u[i, 2] * len(live))
            live[j], live[-1] = live[-1], live[j]
            events.append({"op": "cancel", "id": live.pop(), "t": t})
        else:
            j = int(u[i, 2] * len(live))
            off = max(int(offs[i]), 1)
            px = min(max(m - off if u[i, 3] < 0.5 else m + off, 1), p.ticks - 1)
            events.append({"op": "replace", "id": live[j], "price": px, "qty": int(qtys[i]), "t": t})
    meta = {
        "label": FLOW_LABEL,
        "synthetic": True,
        "seed": seed,
        "n_arrivals": n,
        "n_events_total": len(events),
        "params": asdict(p),
        "hawkes": {"mu": p.mu, "alpha": alpha, "beta": p.beta, "T": T, "stationary_rate": rate},
    }
    return events, meta


def with_snapshots(events: list[dict], every: int = 100) -> list[dict]:
    """Insert a ``snapshot`` op every ``every`` events and at the end (for book-state comparisons)."""
    out: list[dict] = []
    for i, e in enumerate(events, 1):
        out.append(e)
        if i % every == 0:
            out.append({"op": "snapshot"})
    out.append({"op": "snapshot"})
    return out
