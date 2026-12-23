"""Simulation Lab pack: option strategy payoff and P&L ("option_payoff").

Auto-discovered by ``axiom.app.simlab`` (exposes ``SIMULATORS_EXT``).  It runs ONLY on parameters the user types (legs, spot, vol,
rate, horizon, scenario): no market data, no dataset (``needs_dataset`` is False and the simulator refuses a dataset_id).  The
Simulation Lab plumbing adds the watermark "SIMULATION - not market data" and the banner to the response exactly as for every
other simulator; this module only returns ``{tables, series, text}``.

Legs (string parameter ``legs``): ``type,strike,qty,premium`` separated by ``;`` -- for example ``call,100,1,4.5; put,95,-1,1.2``.
type is ``call`` or ``put``; qty > 0 is long, qty < 0 is short; premium is the price per unit paid (long) or received (short), >= 0,
typed by you (it need not equal the Black-Scholes value).  P&L = multiplier * sum_i qty_i (payoff_i - premium_i), undiscounted.

Math
* Expiry P&L is piecewise linear in the spot with kinks at the strikes; breakevens and the maximum gain/loss are computed EXACTLY
  from the knots and the slope beyond the last strike (not from the display grid); "unbounded" is reported when the slope is
  non-zero as S -> infinity.
* Greeks and the P&L at the horizon use European Black-Scholes with ONE flat volatility ``sigma``, rate ``r`` and dividend yield
  ``q`` for all legs; remaining time = T - horizon.  Greeks: delta, gamma, vega (per 1.00 of vol), theta (per year, dV/dt), rho
  (per 1.00 of rate), aggregated as multiplier * sum qty_i * greek_i.
* Monte Carlo scenario (real-world style growth rate ``mu`` that you type): GBM draws S_horizon and S_T exactly from the lognormal
  transition; Heston uses full-truncation Euler with ``n_steps`` steps (discretisation bias is not removed) and reports the expiry
  P&L only (revaluing at the horizon would need a Heston pricer; none is substituted).  The P&L at the GBM horizon revalues the
  position with Black-Scholes at the flat ``sigma``.  The GBM mean P&L is compared with its closed form; the Heston run reports the
  martingale check E[S_T] = S0 exp(mu T).
Limits: European exercise only; one expiry for all legs; no bid/ask, margin, assignment, commissions or taxes; the scenario
parameters are yours, not estimates of any market, and a scenario distribution is not a forecast.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from axiom.app.analyses_vol import bs_greeks, bs_price
from axiom.app.kernel import SEED, P, Resolved, Simulator, kv_block, table_block
from axiom.app.state import InvalidInputError

MAX_LEGS = 20
PCTS = "5,25,50,75,95".split(",")
Leg = tuple[int, float, float, float]  # cp (+1 call / -1 put), strike, qty, premium


def parse_legs(text: str) -> list[Leg]:
    legs: list[Leg] = []
    items = [s.strip() for s in text.split(";") if s.strip()]
    if not items:
        raise InvalidInputError("legs is empty; type at least one leg such as 'call,100,1,4.5'")
    if len(items) > MAX_LEGS:
        raise InvalidInputError(f"at most {MAX_LEGS} legs")
    for i, it in enumerate(items, 1):
        parts = [x.strip() for x in it.split(",")]
        if len(parts) != 4:
            raise InvalidInputError(f"leg {i} ({it!r}): expected 'type,strike,qty,premium'")
        kind = parts[0].lower()
        if kind not in ("call", "put", "c", "p"):
            raise InvalidInputError(f"leg {i}: type must be call or put, got {parts[0]!r}")
        try:
            k, q, pr = float(parts[1]), float(parts[2]), float(parts[3])
        except ValueError:
            raise InvalidInputError(f"leg {i} ({it!r}): strike, qty and premium must be numbers") from None
        if not all(math.isfinite(v) for v in (k, q, pr)):
            raise InvalidInputError(f"leg {i}: strike, qty and premium must be finite")
        if k <= 0:
            raise InvalidInputError(f"leg {i}: strike must be positive")
        if q == 0:
            raise InvalidInputError(f"leg {i}: qty must be non-zero (positive long, negative short)")
        if pr < 0:
            raise InvalidInputError(f"leg {i}: premium must be >= 0 (price per unit; the sign of the cash flow follows qty)")
        legs.append((1 if kind[0] == "c" else -1, k, q, pr))
    return legs


def payoff(legs: list[Leg], S: Any, mult: float = 1.0, net: bool = True) -> np.ndarray:
    """Position value at expiry (net of premiums if ``net``): mult * sum qty (max(cp (S-K), 0) - premium)."""
    S = np.asarray(S, float)
    out = np.zeros_like(S)
    for cp, K, q, pr in legs:
        out = out + q * (np.maximum(cp * (S - K), 0.0) - (pr if net else 0.0))
    return mult * out


def value_now(legs: list[Leg], S: Any, tau: float, sigma: float, r: float, q_div: float, mult: float = 1.0) -> np.ndarray:
    """Black-Scholes value of the position (no premiums) with ``tau`` years left; tau = 0 gives the payoff."""
    S = np.asarray(S, float)
    if tau <= 0:
        return payoff(legs, S, mult, net=False)
    out = np.zeros_like(S)
    for cp, K, q, _ in legs:
        out = out + q * bs_price(S, K, tau, r, q_div, sigma, cp)
    return mult * out


def agg_greeks(legs: list[Leg], S: Any, tau: float, sigma: float, r: float, q_div: float, mult: float = 1.0) -> dict[str, np.ndarray]:
    S = np.asarray(S, float)
    tot = {k: np.zeros_like(S) for k in ("delta", "gamma", "vega", "theta", "rho")}
    for cp, K, q, _ in legs:
        g = bs_greeks(S, K, tau, r, q_div, sigma, cp)
        for k in tot:
            tot[k] = tot[k] + q * g[k]
    return {k: mult * v for k, v in tot.items()}


def exact_summary(legs: list[Leg], mult: float) -> dict[str, Any]:
    """Breakevens, maximum gain and loss of the expiry P&L, exactly (piecewise linear with kinks at the strikes)."""
    knots = [0.0] + sorted({k for _, k, _, _ in legs})
    vals = [float(payoff(legs, kk, mult)) for kk in knots]
    slope_inf = mult * sum(q for cp, _, q, _ in legs if cp > 0)
    scale = max(1.0, max(abs(v) for v in vals), abs(slope_inf) * knots[-1])
    tol = 1e-12 * scale
    roots: list[float] = []
    flat_zero: list[tuple[float, float]] = []
    for (a, va), (b, vb) in zip(zip(knots[:-1], vals[:-1]), zip(knots[1:], vals[1:])):
        if abs(va) <= tol and abs(vb) <= tol:
            flat_zero.append((a, b))
        elif va * vb < 0:
            roots.append(a + (b - a) * (-va) / (vb - va))
        else:
            if abs(va) <= tol:
                roots.append(a)
            if abs(vb) <= tol:
                roots.append(b)
    if abs(slope_inf) > 0:
        x = knots[-1] - vals[-1] / slope_inf
        if x > knots[-1] + 1e-12 * max(1.0, knots[-1]):
            roots.append(x)
    roots = sorted(roots)
    uniq: list[float] = []
    for x in roots:
        if not uniq or x - uniq[-1] > 1e-9 * max(1.0, x):
            uniq.append(x)
    prem = mult * sum(q * pr for _, _, q, pr in legs)
    return {
        "breakevens": uniq, "flat_zero": flat_zero, "net_premium": prem,
        "max_gain": "unbounded" if slope_inf > 0 else max(vals), "max_loss": "unbounded" if slope_inf < 0 else min(vals),
        "pnl_at_zero_spot": vals[0], "slope_at_infinity": slope_inf,
    }


def heston_terminal(S0: float, mu: float, kappa: float, theta: float, xi: float, rho: float, v0: float, T: float, n_steps: int,
                    n_paths: int, rng: np.random.Generator) -> np.ndarray:
    """Terminal spot under full-truncation Euler for dS/S = mu dt + sqrt(v) dW1, dv = kappa(theta - v)dt + xi sqrt(v) dW2."""
    dt = T / n_steps
    x = np.full(n_paths, math.log(S0))
    v = np.full(n_paths, v0)
    for _ in range(n_steps):
        z1 = rng.standard_normal(n_paths)
        z2 = rho * z1 + math.sqrt(1.0 - rho * rho) * rng.standard_normal(n_paths)
        vp = np.maximum(v, 0.0)
        x = x + (mu - 0.5 * vp) * dt + np.sqrt(vp * dt) * z1
        v = v + kappa * (theta - vp) * dt + xi * np.sqrt(vp * dt) * z2
    return np.exp(x)


def pnl_stats(x: np.ndarray, label: str, premium_paid: float) -> list[list[Any]]:
    n = len(x)
    rows: list[list[Any]] = [[f"{label}: mean", float(x.mean())], [f"{label}: standard error of mean", float(x.std(ddof=1) / math.sqrt(n))],
                             [f"{label}: standard deviation", float(x.std(ddof=1))], [f"{label}: min", float(x.min())],
                             [f"{label}: max", float(x.max())]]
    qs = np.percentile(x, [float(p) for p in PCTS])
    rows += [[f"{label}: p{p}", float(v)] for p, v in zip(PCTS, qs)]
    q5 = float(np.percentile(x, 5.0))
    tail = x[x <= q5]
    rows += [[f"{label}: 5% value-at-risk (loss at the 5th percentile)", -q5],
             [f"{label}: 5% expected shortfall (mean loss in the worst 5%)", float(-tail.mean())],
             [f"{label}: probability of a profit (P&L > 0)", float(np.mean(x > 0))],
             [f"{label}: probability of losing the whole net premium or more", float(np.mean(x <= -premium_paid)) if premium_paid > 0 else None]]
    return rows


def s_option_payoff(p: dict[str, Any], seed: int, res: Resolved | None) -> dict[str, Any]:
    legs = parse_legs(p["legs"])
    mult, S0, sigma, r, qd, T, h = p["multiplier"], p["S0"], p["sigma"], p["r"], p["q"], p["T"], p["horizon"]
    if h > T:
        raise InvalidInputError("horizon must be <= T (the common expiry, in years)")
    if p["spot_min_frac"] >= p["spot_max_frac"]:
        raise InvalidInputError("spot_min_frac must be below spot_max_frac")
    ex = exact_summary(legs, mult)
    grid = np.linspace(S0 * p["spot_min_frac"], S0 * p["spot_max_frac"], p["n_grid"])
    grid = np.unique(np.concatenate([grid, [k for _, k, _, _ in legs if grid[0] <= k <= grid[-1]]]))
    tau = T - h
    pnl_exp = payoff(legs, grid, mult)
    cols: dict[str, Any] = {"payoff at expiry (before premiums)": payoff(legs, grid, mult, net=False), "P&L at expiry": pnl_exp}
    prem = ex["net_premium"]
    if 0 < h < T:
        cols[f"P&L at horizon ({h:g} y; {tau:g} y left; flat-vol Black-Scholes)"] = value_now(legs, grid, tau, sigma, r, qd, mult) - prem
    cols["P&L today (model value minus premium)"] = value_now(legs, grid, T, sigma, r, qd, mult) - prem
    series = [{"title": "Payoff diagram and P&L vs spot", "columns": cols, "x": grid, "x_label": "spot"}]
    tables = []
    be = ex["breakevens"]
    tables.append(kv_block("Position summary at expiry (exact)", {
        "legs": len(legs), "net premium paid (+) / received (-)": prem,
        "breakeven spot(s) at expiry": ", ".join(f"{b:.6g}" for b in be) if be else "none (P&L never crosses zero)",
        "maximum gain": ex["max_gain"], "maximum loss": ex["max_loss"],
        "P&L at zero spot": ex["pnl_at_zero_spot"],
        "P&L slope as spot -> infinity (per unit of spot)": ex["slope_at_infinity"],
    }, "Computed from the piecewise-linear payoff (kinks at the strikes), not from the display grid. Spot is limited to >= 0."
        + (" P&L is exactly zero on " + ", ".join(f"[{a:g}, {b:g}]" for a, b in ex["flat_zero"]) + "." if ex["flat_zero"] else "")))
    tables.append(table_block("Legs as read", ["#", "type", "strike", "qty", "premium per unit", "Black-Scholes value per unit today (flat vol)"],
                       [[i + 1, "call" if cp > 0 else "put", k, q, pr, float(bs_price(S0, k, T, r, qd, sigma, cp)) if T > 0 else None]
                        for i, (cp, k, q, pr) in enumerate(legs)],
                       "Your typed premiums are used for P&L; the model value column is shown only for comparison."))
    if tau > 0:
        g = agg_greeks(legs, grid, tau, sigma, r, qd, mult)
        g0 = agg_greeks(legs, np.array([S0]), tau, sigma, r, qd, mult)
        tables.append(kv_block(f"Aggregated Black-Scholes Greeks at spot {S0:g} with {tau:g} y left",
                          {k: float(v[0]) for k, v in g0.items()} | {"theta per day (theta / 365)": float(g0["theta"][0] / 365.0)},
                          "delta per 1 of spot; gamma per 1 of spot^2; vega per 1.00 (100 vol points); theta per year; rho per 1.00 of rate; "
                          "all multiplied by qty and the multiplier."))
        for k, v in g.items():
            series.append({"title": f"Aggregated {k} vs spot", "columns": {k: v}, "x": grid, "x_label": "spot"})
    else:
        tables.append(kv_block("Aggregated Greeks", {"note": "horizon equals expiry: no time value is left, Greeks are not defined"}))
    # ---- Monte Carlo scenario
    rng = np.random.default_rng(seed)
    n = p["n_paths"]
    text = [
        "Parameters typed by you; no market data is used. European exercise, one expiry, flat volatility for Greeks and horizon revaluation, "
        "P&L undiscounted, no commissions, margin, assignment or bid/ask.",
        f"Premium convention: premium is the price per unit paid by the buyer; qty > 0 long, qty < 0 short; P&L = {mult:g} x sum qty "
        "(payoff - premium).",
    ]
    if p["scenario"] == "gbm":
        mu = p["mu"]
        z1, z2 = rng.standard_normal(n), rng.standard_normal(n)
        Sh = S0 * np.exp((mu - 0.5 * sigma**2) * h + sigma * math.sqrt(h) * z1)
        ST = Sh * np.exp((mu - 0.5 * sigma**2) * (T - h) + sigma * math.sqrt(T - h) * z2)
        pnl_T = payoff(legs, ST, mult)
        # closed form: E[(S_T - K)+] = e^{mu T} BS_call(S0, K, T, r = mu, q = 0, sigma) for lognormal S_T with growth rate mu
        cf = mult * sum(q * (math.exp(mu * T) * float(bs_price(S0, k, T, mu, 0.0, sigma, cp)) - pr) for cp, k, q, pr in legs)
        rows = pnl_stats(pnl_T, "P&L at expiry", max(prem, 0.0))
        tables.append(kv_block(f"Monte Carlo P&L distribution (GBM, mu = {mu:g}, sigma = {sigma:g}, {n} paths, seed {seed})",
                          {r_[0]: r_[1] for r_ in rows}))
        se = float(pnl_T.std(ddof=1) / math.sqrt(n))
        tables.append(kv_block("Monte Carlo vs closed form (GBM)", {
            "simulated mean expiry P&L": float(pnl_T.mean()), "closed-form mean expiry P&L": cf, "standard error of the simulated mean": se,
            "difference in standard errors": (float(pnl_T.mean()) - cf) / se if se > 0 else None,
            "simulated mean S_T": float(ST.mean()), "closed-form E[S_T] = S0 exp(mu T)": S0 * math.exp(mu * T)},
            "The closed form uses E[(S_T - K)+] = e^{mu T} BS(S0, K, T, r = mu, q = 0, sigma) for each leg."))
        if h > 0 and T > h:
            pnl_h = value_now(legs, Sh, T - h, sigma, r, qd, mult) - prem
            rows_h = pnl_stats(pnl_h, "P&L at horizon", max(prem, 0.0))
            tables.append(kv_block(f"Monte Carlo P&L at the horizon ({h:g} y), revalued with flat-vol Black-Scholes", {r_[0]: r_[1] for r_ in rows_h}))
        hist_src = pnl_T
        text.append("GBM scenario: drift mu is the total growth rate of the spot (dividends included) in the real-world-style scenario you "
                    "typed; the Black-Scholes revaluation at the horizon uses r and q. This is a scenario, not a forecast.")
    else:
        hp = {k: p[k] for k in ("kappa", "theta", "xi", "rho", "v0")}
        ST = heston_terminal(S0, p["mu"], hp["kappa"], hp["theta"], hp["xi"], hp["rho"], hp["v0"], T, p["n_steps"], n, rng)
        pnl_T = payoff(legs, ST, mult)
        rows = pnl_stats(pnl_T, "P&L at expiry", max(prem, 0.0))
        tables.append(kv_block(f"Monte Carlo P&L distribution (Heston, {n} paths, {p['n_steps']} Euler steps, seed {seed})", {r_[0]: r_[1] for r_ in rows}))
        se_s = float(ST.std(ddof=1) / math.sqrt(n))
        tables.append(kv_block("Heston martingale check", {
            "simulated mean S_T": float(ST.mean()), "closed form S0 exp(mu T)": S0 * math.exp(p["mu"] * T), "standard error": se_s,
            "difference in standard errors": (float(ST.mean()) - S0 * math.exp(p["mu"] * T)) / se_s if se_s > 0 else None,
            "Feller condition 2 kappa theta >= xi^2": bool(2 * hp["kappa"] * hp["theta"] >= hp["xi"] ** 2)}))
        hist_src = pnl_T
        text.append("Heston scenario: full-truncation Euler, discretisation bias not removed; the distribution is for the expiry P&L only "
                    "(the horizon curves above use flat-vol Black-Scholes with the typed sigma, which need not match the Heston parameters).")
    cnt, edges = np.histogram(hist_src, bins=30)
    tables.append(table_block("Histogram of simulated expiry P&L", ["bin low", "bin high", "paths"],
                       [[float(edges[i]), float(edges[i + 1]), int(cnt[i])] for i in range(len(cnt))]))
    series.append({"title": "Simulated expiry P&L histogram", "columns": {"paths": cnt.astype(float)}, "x": 0.5 * (edges[:-1] + edges[1:]),
                   "x_label": "P&L"})
    return {"tables": tables, "series": series, "text": text}


SIMULATORS_EXT: list[Simulator] = [
    Simulator(
        "option_payoff", "Option strategy payoff and P&L",
        "Typed option legs (call/put, strike, qty, premium): payoff diagram, exact breakevens and max gain/loss, aggregated Black-Scholes "
        "Greeks vs spot, P&L at expiry and at a chosen horizon, and a Monte Carlo P&L distribution under a typed GBM or Heston scenario. "
        "Runs on typed parameters only (no market data). European exercise, flat vol, one expiry; the scenario is not a forecast.",
        [P("legs", "str", "call,100,1,5.0", description="type,strike,qty,premium; separated by ';' (type call|put, qty<0 short, premium per unit)"),
         P("S0", "float", 100.0, 1e-6, 1e9, description="spot for Greeks, scenario start and the display range"),
         P("sigma", "float", 0.2, 1e-4, 5.0, description="flat Black-Scholes volatility for Greeks/horizon value (and the GBM scenario)"),
         P("r", "float", 0.03, -0.5, 1.0), P("q", "float", 0.0, -0.5, 1.0, description="continuous dividend yield"),
         P("T", "float", 0.5, 1e-4, 30.0, description="years to the common expiry"),
         P("horizon", "float", 0.0, 0.0, 30.0, description="years from now for the P&L-at-horizon curve (<= T)"),
         P("multiplier", "float", 1.0, 1e-6, 1e6, description="contract multiplier"),
         P("spot_min_frac", "float", 0.5, 0.0, 1.0), P("spot_max_frac", "float", 1.5, 1.0, 10.0),
         P("n_grid", "int", 121, 11, 2001),
         P("scenario", "str", "gbm", choices=["gbm", "heston"], description="Monte Carlo scenario"),
         P("mu", "float", 0.05, -5.0, 5.0, description="scenario growth rate of the spot"),
         P("kappa", "float", 2.0, 1e-4, 50.0), P("theta", "float", 0.04, 1e-6, 4.0), P("xi", "float", 0.3, 1e-4, 5.0),
         P("rho", "float", -0.7, -0.999, 0.999), P("v0", "float", 0.04, 1e-6, 4.0),
         P("n_paths", "int", 5000, 100, 50000), P("n_steps", "int", 100, 5, 2000, description="Heston Euler steps"), SEED],
        s_option_payoff),
]
