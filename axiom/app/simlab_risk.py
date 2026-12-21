"""Simulation Lab pack: risk of ruin and Kelly betting (auto-discovered by ``axiom.app.simlab``).

Both simulators run on TYPED parameters only (no dataset, ``needs_dataset=False``); ``simlab.run_simulation`` adds the
"SIMULATION - not market data" watermark and banner. They are textbook models of repeated independent bets; they say nothing about
any real market, strategy or edge.

Risk of ruin: each trade multiplies equity by ``1 + fraction * R`` where ``R = win_return`` with probability ``p_win`` and
``R = -loss_return`` otherwise. "Ruin" = equity ever at or below ``(1 - ruin_level) x start``.  Lundberg's inequality gives the
infinite-horizon bound ``exp(-R_adj L)`` with ``L = -ln(1 - ruin_level)`` and ``R_adj`` the positive root of
``E[m^-R] = 1`` for the multiplier ``m``; it is an equality when log-equity is a skip-free (lattice) walk, e.g. when the win multiplier is the
reciprocal of the loss multiplier (gambler's ruin ``((1-p)/p)^K``), which the tests use as the exact check.

Kelly: for a bet that pays ``b`` per unit staked with probability ``p`` and loses ``loss_fraction`` (default the whole stake) otherwise, the
growth rate of a fraction ``f`` is ``g(f) = p ln(1 + f b) + (1-p) ln(1 - f l)`` and the maximiser is ``f* = (p b - (1-p) l)/(b l)``.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import optimize

from axiom.app.analyses import SEED, P, Resolved, _kv, _ser, _tab
from axiom.app.simlab import Simulator, _grid_series
from axiom.app.state import InvalidInputError


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def lundberg_coefficient(p: float, m_win: float, m_loss: float) -> float | None:
    """Positive root R of p m_win^-R + (1-p) m_loss^-R = 1 (None if the log-drift is not positive, i.e. ruin is certain)."""
    if not (0 < m_loss < 1 < m_win) or p * math.log(m_win) + (1 - p) * math.log(m_loss) <= 0:
        return None
    f = lambda r: p * m_win ** (-r) + (1 - p) * m_loss ** (-r) - 1.0  # noqa: E731
    hi = 1.0
    while f(hi) <= 0 and hi < 1e4:
        hi *= 2.0
    if f(hi) <= 0:
        return None
    return float(optimize.brentq(f, 1e-9, hi))


def ruin_paths(p: dict[str, Any], rng: np.random.Generator) -> np.ndarray:
    M, N = p["n_paths"], p["n_trades"]
    win = rng.random((M, N)) < p["p_win"]
    mult = np.where(win, 1.0 + p["fraction"] * p["win_return"], 1.0 - p["fraction"] * p["loss_return"])
    return np.concatenate([np.ones((M, 1)), np.cumprod(mult, axis=1)], axis=1)


def s_risk_of_ruin(p: dict[str, Any], seed: int, res: Resolved | None) -> dict[str, Any]:
    if p["fraction"] * p["loss_return"] >= 1.0:
        raise InvalidInputError("fraction x loss_return must be below 1 (a loss would wipe out all equity in one trade)")
    rng = np.random.default_rng(seed)
    E = ruin_paths(p, rng)
    floor = (1.0 - p["ruin_level"]) * (1.0 + 1e-12)
    ruined = E.min(axis=1) <= floor
    peak = np.maximum.accumulate(E, axis=1)
    mdd = (1.0 - E / peak).max(axis=1)
    k = int(ruined.sum())
    lo, hi = wilson(k, len(E))
    m_win, m_loss = 1.0 + p["fraction"] * p["win_return"], 1.0 - p["fraction"] * p["loss_return"]
    R = lundberg_coefficient(p["p_win"], m_win, m_loss)
    L = -math.log(1.0 - p["ruin_level"])
    bound = None if R is None else math.exp(-R * L)
    drift = p["p_win"] * math.log(m_win) + (1 - p["p_win"]) * math.log(m_loss)
    fin = E[:, -1]
    tab = _kv("Risk of ruin", {
        "simulated P(equity ever <= (1 - ruin_level) x start) within the horizon": k / len(E),
        "95% Wilson interval (Monte-Carlo error only)": f"{lo:.4g} to {hi:.4g}",
        "Lundberg infinite-horizon upper bound exp(-R L)": bound,
        "adjustment coefficient R": R,
        "expected log growth per trade": drift,
        "P(max drawdown from a peak >= ruin_level)": float(np.mean(mdd >= p["ruin_level"])),
        "median terminal equity": float(np.median(fin)), "5th percentile terminal equity": float(np.quantile(fin, 0.05)),
        "95th percentile terminal equity": float(np.quantile(fin, 0.95))},
        "the bound is exact for skip-free log-equity walks (e.g. win multiplier = 1/loss multiplier) and otherwise conservative")
    q = np.quantile(E, np.array([float(x) for x in "5,25,50,75,95".split(",")]) / 100, axis=0)
    t = np.arange(E.shape[1])
    txt = ["Typed-parameter model of repeated independent bets with fixed fractional sizing; not a model of any real strategy or market.",
           "Ruin is measured from the starting equity; independence, a constant edge and no costs are assumed. Real edges are estimated with error "
           "and drift, so true ruin risk is higher than any number typed in here would suggest.",
           f"Finite horizon of {p['n_trades']} trades: paths that have not hit the floor by then are counted as survivors."]
    if R is None:
        txt.append("Expected log growth per trade is not positive: eventual ruin is certain in the infinite-horizon limit.")
    return {"tables": [tab], "series": [_ser("Equity percentiles (5/25/50/75/95)", {"p5": q[0], "p25": q[1], "p50": q[2], "p75": q[3], "p95": q[4]},
                                             x=t, x_label="trade"), _grid_series("Sample equity paths", t.astype(float), E)], "text": txt}


def parse_multiples(text: str) -> list[float]:
    try:
        v = [float(x) for x in text.replace(";", ",").split(",") if x.strip()]
    except ValueError:
        raise InvalidInputError("kelly_multiples must be comma-separated numbers, e.g. 0.25,0.5,1,1.5,2") from None
    if not v or len(v) > 12 or any(x <= 0 or not math.isfinite(x) for x in v):
        raise InvalidInputError("kelly_multiples must hold 1 to 12 positive numbers")
    return v


def kelly_fraction(p: float, b: float, loss: float) -> float:
    return (p * b - (1 - p) * loss) / (b * loss)


def growth_rate(f: float, p: float, b: float, loss: float) -> float:
    return p * math.log(1 + f * b) + (1 - p) * math.log(1 - f * loss)


def s_kelly(p: dict[str, Any], seed: int, res: Resolved | None) -> dict[str, Any]:
    pw, b, loss = p["p_win"], p["payout"], p["loss_fraction"]
    fs = kelly_fraction(pw, b, loss)
    if fs <= 0:
        raise InvalidInputError(f"no edge: Kelly fraction {fs:.4g} <= 0 (p x payout <= (1-p) x loss); the optimal bet is zero")
    mults = parse_multiples(p["kelly_multiples"])
    rng = np.random.default_rng(seed)
    M, N = p["n_paths"], p["n_bets"]
    sd = p["p_estimation_sd"]
    p_hat = np.clip(pw + sd * rng.standard_normal(M), 0.0, 1.0) if sd > 0 else np.full(M, pw)  # each bettor's ESTIMATE of the truth pw
    f_star_hat = np.clip((p_hat * b - (1 - p_hat) * loss) / (b * loss), 0.0, None)  # Kelly fraction implied by that estimate (no short side)
    win = rng.random((M, N)) < pw  # outcomes always follow the true typed probability
    rows, series_cols = [], {}
    notes = []
    fgrid = np.linspace(0.0, min(2.2 * fs, 0.999 / loss), 45)
    for m in mults:
        f = m * fs
        if f * loss >= 1.0:
            notes.append(f"multiple {m:g}: fraction {f:.4g} would lose more than the whole equity on a loss; skipped")
            continue
        fp = np.minimum(m * f_star_hat, 0.999999 / loss)[:, None] if sd > 0 else f  # per-path fraction when the edge is estimated with error
        z = np.where(win, 1.0 + fp * b, 1.0 - fp * loss)
        lg = np.log(z).cumsum(axis=1)
        eq = np.exp(lg)
        peak = np.maximum.accumulate(np.concatenate([np.ones((M, 1)), eq], axis=1), axis=1)[:, 1:]
        dd = (1.0 - eq / peak).max(axis=1)
        gm = lg[:, -1] / N
        rows.append([m, f, growth_rate(f, pw, b, loss), float(gm.mean()), float(gm.std(ddof=1) / math.sqrt(M)), float(np.median(eq[:, -1])),
                     float(np.mean(eq[:, -1] < 1.0)), float(np.mean(dd >= 0.5)), float(np.median(dd))])
        series_cols[f"{m:g} x Kelly"] = np.median(np.concatenate([np.ones((M, 1)), eq], axis=1), axis=0)
    tab = _tab("Sizing comparison", ["multiple of Kelly", "fraction f", "theoretical growth g(f) per bet (for the typed p)",
                                     "simulated mean log growth per bet", "s.e. of simulated mean", "median terminal wealth",
                                     "P(terminal wealth < start)", "P(drawdown >= 50%)", "median max drawdown"], rows,
               "with p_estimation_sd > 0 each path sizes its bets with its own noisy estimate of p, so simulated growth falls below g(f) (Jensen: g is concave in f)")
    head = _kv("Kelly", {"full Kelly fraction f* = (p b - (1-p) l)/(b l)": fs, "growth at f* (per bet)": growth_rate(fs, pw, b, loss),
                         "edge: expected return per unit staked": pw * b - (1 - pw) * loss,
                         "fraction at which growth returns to zero (approx. 2 f* for small edges)": float(optimize.brentq(
                             lambda f: growth_rate(f, pw, b, loss), fs, 0.999999 / loss)) if growth_rate(0.999999 / loss, pw, b, loss) < 0 else None})
    txt = notes + [
        "Typed-parameter model: independent bets with a known win probability. Kelly maximises long-run log growth ONLY if the typed probability is "
        "the truth. Real edges are estimated with error: set p_estimation_sd > 0 to size each path's bets with a noisy estimate of p and see the loss of growth.",
        "Full Kelly has large drawdowns by design (see P(drawdown >= 50%)); fractional Kelly trades growth for much smaller drawdowns. "
        "Growth is asymmetric: it falls faster for bets above f* than below it.",
        "No costs, no limits, no correlation between bets, no change of edge; not investment advice."]
    return {"tables": [head, tab],
            "series": [_ser("Growth rate g(f) per bet (closed form)", {"g(f)": [growth_rate(float(f), pw, b, loss) for f in fgrid]}, x=fgrid, x_label="fraction f"),
                       _ser("Median wealth path by sizing", series_cols, x=list(range(N + 1)), x_label="bet")], "text": txt}


SIMULATORS_EXT: list[Simulator] = [
    Simulator("risk_of_ruin_sim", "Risk of ruin (typed parameters)",
              "Monte Carlo of repeated fixed-fraction bets with a Lundberg infinite-horizon bound. Parameters only, no data; independent trades, "
              "constant edge, no costs: a teaching model, not a forecast.",
              [P("p_win", "float", 0.55, 0.001, 0.999), P("win_return", "float", 1.0, 0.001, 100.0, description="gain per unit staked on a win"),
               P("loss_return", "float", 1.0, 0.001, 1.0, description="loss per unit staked on a loss"),
               P("fraction", "float", 0.1, 0.001, 1.0, description="fraction of equity staked per trade"),
               P("n_trades", "int", 500, 1, 5000), P("n_paths", "int", 2000, 10, 20000),
               P("ruin_level", "float", 0.5, 0.01, 0.999, description="ruin = equity at or below (1 - ruin_level) x start"), SEED], s_risk_of_ruin),
    Simulator("kelly_sim", "Kelly criterion (typed parameters)",
              "Growth rate and simulated wealth paths of fractions of the Kelly bet, with optional uncertainty in the win probability to show the "
              "cost of an overestimated edge. Parameters only, no data.",
              [P("p_win", "float", 0.55, 0.001, 0.999), P("payout", "float", 1.0, 0.001, 1000.0, description="gain per unit staked on a win"),
               P("loss_fraction", "float", 1.0, 0.001, 1.0, description="share of the stake lost on a loss"),
               P("kelly_multiples", "str", "0.25,0.5,1,1.5,2", description="comma-separated multiples of the Kelly fraction to compare"),
               P("p_estimation_sd", "float", 0.0, 0.0, 0.5, description="s.d. of the bettor's estimate of the win probability around the true typed p (per path)"),
               P("n_bets", "int", 500, 1, 5000), P("n_paths", "int", 2000, 10, 20000), SEED], s_kelly),
]
