"""Simulation Lab registry (docs/APP_DATA_POLICY.md, owner decision 2026-11-25).

Simulations are NOT data. They run only on parameters the user types (mode a) or, for ``simulation on real data`` (mode b), on a
dataset the user fetched/uploaded and that is replayed through a simulator (e.g. paper trading). Every response carries the
watermark and a banner; the output is never stored, never given a dataset id, never returned by ``/api/datasets`` and never
mixed with provider/uploaded data. There is no code path from this module to ``DatasetStore``.
"""

from __future__ import annotations

import datetime as dt
import math
import threading
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from axiom.app import strategy
from axiom.app.analyses import (
    CODE_VERSION,
    PAPER_PARAMS,
    PERIODS,
    SEED,
    P,
    Resolved,
    _kv,
    _need,
    _ser,
    _tab,
    clean,
    dataset_provenance,
    paper_result,
    prep_series,
    resolve_series,
    validate_params,
)
from axiom.app.state import AppState, InvalidInputError, NoDataError

WATERMARK = "SIMULATION - not market data"
WATERMARK_REAL = "SIMULATED ON REAL DATA - no real orders"
BANNER_PURE = ("Simulations are not real market data. This output is generated from the parameters you typed and from the "
               "project's simulators; it says nothing about any real market and must not be used or exported as data.")
BANNER_REAL = ("simulated trading on real data - no real orders. Your own provider/uploaded series is replayed through a "
               "simulator with assumed costs; the result is a simulation, not market data and not evidence about the future.")
MAX_PATHS_RETURNED = 20


def _grid_series(title: str, t: np.ndarray, paths: np.ndarray, n_show: int = MAX_PATHS_RETURNED) -> dict[str, Any]:
    k = min(n_show, paths.shape[0])
    return _ser(title, {f"path {i + 1}": paths[i] for i in range(k)}, x=t, x_label="time")


def _stats_tab(title: str, x: np.ndarray) -> dict[str, Any]:
    return _kv(title, {"mean": x.mean(), "std": x.std(ddof=1), "min": x.min(), "max": x.max(),
                       "standard error of mean": x.std(ddof=1) / math.sqrt(len(x))})


# ----------------------------------------------------------------------------------------------------- simulators
def s_gbm(p: dict[str, Any], seed: int, res: Resolved | None) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    S0, mu, sigma, T, n, M = p["S0"], p["mu"], p["sigma"], p["T"], p["n_steps"], p["n_paths"]
    text = []
    if res is not None:  # simulation on real data: calibrate drift/vol from the user's series, start at its last price
        pr = prep_series(res, p["input_kind"])
        _need(len(pr.values), 30, "calibrating GBM to the dataset")
        if p["input_kind"] != "price":
            raise InvalidInputError("GBM on a dataset needs a price column (input_kind='price')")
        px = res.frame[res.names[0]].dropna().to_numpy()
        S0 = float(px[-1])
        per = p["periods_per_year"]
        sigma = float(pr.values.std(ddof=1) * math.sqrt(per))
        mu = float(pr.values.mean() * per + 0.5 * sigma**2)
        text = pr.notes + [f"calibrated from the dataset: S0 = last price, sigma = {sigma:.6g} (annualised), mu = {mu:.6g}"]
    dt_ = T / n
    z = rng.standard_normal((M, n))
    logS = np.log(S0) + np.cumsum((mu - 0.5 * sigma**2) * dt_ + sigma * math.sqrt(dt_) * z, axis=1)
    S = np.concatenate([np.full((M, 1), S0), np.exp(logS)], axis=1)
    t = np.linspace(0, T, n + 1)
    ST = S[:, -1]
    tab = _kv("Terminal price: simulation vs closed form", {
        "simulated mean S_T": ST.mean(), "closed-form E[S_T] = S0 exp(mu T)": S0 * math.exp(mu * T),
        "standard error of simulated mean": ST.std(ddof=1) / math.sqrt(M),
        "simulated mean ln(S_T/S0)": float(np.log(ST / S0).mean()),
        "closed-form E[ln(S_T/S0)] = (mu - sigma^2/2) T": (mu - 0.5 * sigma**2) * T})
    return {"tables": [tab, _stats_tab("Terminal price distribution", ST)], "series": [_grid_series("GBM paths", t, S)],
            "text": text + ["Geometric Brownian motion with constant drift and volatility: a textbook model, not a fit of any market."]}


def s_heston(p: dict[str, Any], seed: int, res: Resolved | None) -> dict[str, Any]:
    from axiom.stochastic.heston import HestonParams

    rng = np.random.default_rng(seed)
    hp = HestonParams(p["kappa"], p["theta"], p["xi"], p["rho"], p["v0"])
    T, n, M = p["T"], p["n_steps"], p["n_paths"]
    dt_ = T / n
    x = np.full(M, math.log(p["S0"]))
    v = np.full(M, p["v0"])
    X = [x.copy()]
    V = [v.copy()]
    for _ in range(n):  # full-truncation Euler
        z1 = rng.standard_normal(M)
        z2 = hp.rho * z1 + math.sqrt(1 - hp.rho**2) * rng.standard_normal(M)
        vp = np.maximum(v, 0.0)
        x = x + (p["mu"] - 0.5 * vp) * dt_ + np.sqrt(vp * dt_) * z1
        v = v + hp.kappa * (hp.theta - vp) * dt_ + hp.xi * np.sqrt(vp * dt_) * z2
        X.append(x.copy())
        V.append(v.copy())
    S = np.exp(np.array(X).T)
    Vm = np.maximum(np.array(V).T, 0.0)
    t = np.linspace(0, T, n + 1)
    return {"tables": [_kv("Setup", {"Feller condition 2 kappa theta >= xi^2": hp.feller(),
                                     "E[S_T] closed form S0 exp(mu T)": p["S0"] * math.exp(p["mu"] * T),
                                     "simulated mean S_T": S[:, -1].mean(),
                                     "s.e.": S[:, -1].std(ddof=1) / math.sqrt(M)}), _stats_tab("Terminal price", S[:, -1])],
            "series": [_grid_series("Heston price paths", t, S), _grid_series("Heston variance paths", t, Vm)],
            "text": ["Full-truncation Euler scheme; discretisation bias is not removed. Parameters are the ones you typed."]}


def s_rough_bergomi(p: dict[str, Any], seed: int, res: Resolved | None) -> dict[str, Any]:
    from axiom.stochastic.rough import RoughBergomi

    rng = np.random.default_rng(seed)
    m = RoughBergomi(p["n_steps"], p["T"], p["H"], p["eta"], p["rho"], p["xi0"])
    S, V = m.simulate(p["n_paths"], p["S0"], p["r"], rng)
    t = np.concatenate([[0.0], m.t])
    S = np.concatenate([np.full((S.shape[0], 1), p["S0"]), S], axis=1)
    V = np.concatenate([np.full((V.shape[0], 1), p["xi0"]), V], axis=1)
    ST = S[:, -1]
    return {"tables": [_kv("Martingale check", {"E[S_T] closed form S0 exp(rT)": p["S0"] * math.exp(p["r"] * p["T"]),
                                                "simulated mean S_T": ST.mean(), "s.e.": ST.std(ddof=1) / math.sqrt(len(ST))}),
                       _stats_tab("Terminal price", ST)],
            "series": [_grid_series("rough Bergomi price paths", t, S), _grid_series("rough Bergomi variance paths", t, V)],
            "text": ["Exact Cholesky simulation of the Volterra process on the grid (cost grows as n^3); Hurst H < 0.5 = rough."]}


def s_ising(p: dict[str, Any], seed: int, res: Resolved | None) -> dict[str, Any]:
    from axiom.statphys.ising import TC_ISING, onsager_magnetization, simulate

    rng = np.random.default_rng(seed)
    out = simulate("ising", p["L"], p["T"], p["algo"], p["n_therm"], p["n_meas"], rng, h=p["h"])
    m, e = out["m"][:, 0], out["e"][:, 0]
    spins = np.asarray(out["spins"]).reshape(-1, p["L"], p["L"])[0]
    ref = {"critical temperature (infinite 2D lattice, exact)": TC_ISING, "mean |m| (simulated)": float(np.abs(m).mean()),
           "mean energy per spin (simulated)": float(e.mean())}
    if p["h"] == 0:
        ref["Onsager spontaneous |m| (infinite lattice)"] = float(onsager_magnetization(p["T"]))
    return {"tables": [_kv("Measured vs exact", ref, "Finite L and few sweeps: |m| above the Onsager value near/above Tc is a finite-size effect.")],
            "series": [_ser("Magnetisation per spin per sweep", {"m": m}, x=list(range(len(m))), x_label="sweep"),
                       _ser("Energy per spin per sweep", {"e": e}, x=list(range(len(e))), x_label="sweep")],
            "lattice": {"title": "Final spin configuration (+1 / -1)", "grid": spins.astype(int)},
            "text": ["Ising model on a periodic square lattice: a statistical-physics model, only a loose analogy for markets."]}


def s_hawkes(p: dict[str, Any], seed: int, res: Resolved | None) -> dict[str, Any]:
    from axiom.stochastic.hawkes import expected_count, intensity_at, simulate_thinning

    if p["alpha"] >= p["beta"]:
        raise InvalidInputError("alpha/beta (branching ratio) must be < 1 for a stationary process")
    n_branch = p["alpha"] / p["beta"]
    exp_n = p["mu"] * p["T"] / (1.0 - n_branch)
    if exp_n > 60000:
        raise InvalidInputError(f"expected about {exp_n:.0f} events; reduce T or mu (limit 60000)")
    rng = np.random.default_rng(seed)
    times = simulate_thinning(p["mu"], p["alpha"], p["beta"], p["T"], rng)
    nb = 100
    counts, edges = np.histogram(times, bins=nb, range=(0.0, p["T"]))
    grid = np.linspace(0.0, p["T"], 400)
    lam = intensity_at(grid, times, p["mu"], p["alpha"], p["beta"]) if len(times) else np.full(400, p["mu"])
    return {"tables": [_kv("Counts", {"events": len(times), "expected count (exact, started empty)": expected_count(p["mu"], p["alpha"], p["beta"], p["T"]),
                                      "branching ratio alpha/beta": n_branch,
                                      "stationary intensity mu/(1-n)": p["mu"] / (1 - n_branch),
                                      "empirical rate": len(times) / p["T"]})],
            "series": [_ser("Events per bin", {"count": counts}, x=0.5 * (edges[1:] + edges[:-1]), x_label="time"),
                       _ser("Conditional intensity", {"lambda(t)": lam}, x=grid, x_label="time")],
            "text": ["Univariate exponential-kernel Hawkes process (self-exciting arrivals) simulated by Ogata thinning."]}


def s_almgren_chriss(p: dict[str, Any], seed: int, res: Resolved | None) -> dict[str, Any]:
    from axiom.execution.almgren_chriss import ACParams, cost_variance, discrete_trajectory, simulate_shortfall

    rng = np.random.default_rng(seed)
    try:
        ap = ACParams(p["X"], p["T"], p["N"], p["sigma"], p["gamma"], p["eta"], p["eps"], p["lam"], p["S0"])
    except ValueError as exc:
        raise InvalidInputError(str(exc)) from None
    x = discrete_trajectory(ap)
    twap = ap.X * (1.0 - ap.t / ap.T)
    e, v = cost_variance(ap, x)
    e0, v0 = cost_variance(ap, twap)
    sf = simulate_shortfall(ap, x, p["n_paths"], rng)
    return {"tables": [_tab("Execution cost (implementation shortfall)", ["strategy", "expected cost (model)", "std of cost (model)", "simulated mean", "simulated s.e."],
                            [["Almgren-Chriss optimal", e, math.sqrt(v), float(sf.mean()), float(sf.std(ddof=1) / math.sqrt(len(sf)))],
                             ["TWAP", e0, math.sqrt(v0), None, None]])],
            "series": [_ser("Holdings x_k (shares remaining)", {"optimal": x, "TWAP": twap}, x=ap.t, x_label="time")],
            "text": ["Discrete Almgren-Chriss with linear impact; parameters are the ones you typed, nothing is calibrated to a market."]}


def s_order_book(p: dict[str, Any], seed: int, res: Resolved | None) -> dict[str, Any]:
    from collections import Counter

    from axiom.lob.flow import FlowParams, generate_flow, with_snapshots
    from axiom.lob.reference import run

    fp = FlowParams(mu=p["mu"], branching=p["branching"], beta=p["beta"], sigma_ticks=p["sigma_ticks"])
    events, meta = generate_flow(p["n_events"], seed, fp)
    every = max(1, len(events) // 100)
    out = run(with_snapshots(events, every=every))
    cnt = Counter(o["ev"] for o in out)
    snaps = [o for o in out if o["ev"] == "snap"]
    bid = [s["bids"][0][0] if s["bids"] else np.nan for s in snaps]
    ask = [s["asks"][0][0] if s["asks"] else np.nan for s in snaps]
    spread = np.array(ask, float) - np.array(bid, float)
    fills = [o for o in out if o["ev"] == "fill"]
    return {"tables": [_kv("Engine output", {"input events": len(events), **{f"{k} events": v for k, v in sorted(cnt.items())},
                                             "filled quantity": int(sum(f["qty"] for f in fills))}),
                       _kv("Flow model", {"label": meta["label"], "Hawkes stationary rate": meta["hawkes"]["stationary_rate"]})],
            "series": [_ser("Best bid / ask (ticks) at snapshots", {"best bid": bid, "best ask": ask}, x=list(range(len(snaps))), x_label="snapshot"),
                       _ser("Spread (ticks) at snapshots", {"spread": spread}, x=list(range(len(snaps))), x_label="snapshot"),
                       _ser("Trade prices (ticks)", {"price": [f["price"] for f in fills]}, x=list(range(len(fills))), x_label="fill")],
            "text": ["Synthetic Hawkes-driven order flow replayed through the project's limit-order-book reference engine. "
                     "The flow has no information content and is not estimated from any market."]}


def s_kyle(p: dict[str, Any], seed: int, res: Resolved | None) -> dict[str, Any]:
    from axiom.games.games import kyle_closed_form, kyle_simulate

    cf = kyle_closed_form(p["sigma0_sq"], p["sigma_u"])
    sim = kyle_simulate(p["n"], p["sigma0_sq"], p["sigma_u"], seed)
    grid = np.asarray(sim.pop("beta_grid"))
    prof = np.asarray(sim.pop("profit_grid"))
    return {"tables": [_tab("Kyle (1985) single auction", ["quantity", "closed form", "simulated"],
                            [["lambda (price impact)", cf["lam"], sim["lam_hat"]], ["posterior variance", cf["post_var"], sim["post_var_hat"]],
                             ["informed profit", cf["informed_profit"], sim["informed_profit_hat"]],
                             ["informed best-response beta", cf["beta"], sim["beta_best_response"]]]),
                       _kv("Simulation standard errors", {k: v for k, v in sim.items() if k.endswith("_se")})],
            "series": [_ser("Informed profit vs trading intensity beta", {"expected profit": prof}, x=grid, x_label="beta")],
            "text": ["Closed-form equilibrium of a one-shot model checked by simulation; typed parameters only."]}


def s_glosten_milgrom(p: dict[str, Any], seed: int, res: Resolved | None) -> dict[str, Any]:
    from axiom.games.games import gm_simulate

    if p["v_high"] <= p["v_low"]:
        raise InvalidInputError("v_high must exceed v_low")
    sim = gm_simulate(p["n_paths"], p["n_steps"], p["theta0"], p["mu"], p["v_low"], p["v_high"], seed)
    hi, lo = sim.pop("belief_path_high"), sim.pop("belief_path_low")
    return {"tables": [_kv("Glosten-Milgrom sequential trade", sim)],
            "series": [_ser("Mean belief P(V high), by true value", {"V high": hi, "V low": lo}, x=list(range(len(hi))), x_label="trade")],
            "text": ["Zero-expected-profit market maker updating by Bayes' rule; typed parameters only."]}


def s_amplitude_estimation(p: dict[str, Any], seed: int, res: Resolved | None) -> dict[str, Any]:
    from axiom.quantum.qfin import BSParams, bs_call, load_call, mc_run, mlae_cost, mlae_run, mlae_schedule

    rng = np.random.default_rng(seed)
    bp = BSParams(p["S0"], p["K"], p["r"], p["sigma"], p["T"])
    try:
        load = load_call(bp, p["n_qubits"])
    except ValueError as exc:
        raise InvalidInputError(str(exc)) from None
    ml = mlae_run(load, p["L"], p["n_shot"], rng, p["reps"])
    mc = mc_run(load, max(1, ml["a_applications"]), rng, p["reps"])
    scale = math.exp(-bp.r * bp.T) * load.scale
    return {"tables": [_kv("Target", {"Black-Scholes call (closed form)": bs_call(bp), "discretised call (exact on the grid)": load.discrete_price,
                                      "amplitude a (exact)": load.a_exact}),
                       _tab("Amplitude estimation vs plain Monte Carlo at equal oracle calls", ["method", "RMSE of a", "bias of a", "RMSE of price", "A-applications per estimate"],
                            [["MLAE (classically simulated)", ml["rmse"], ml["bias"], ml["rmse"] * scale, ml["a_applications"]],
                             ["Monte Carlo, same budget", mc["rmse"], mc["bias"], mc["rmse"] * scale, ml["a_applications"]]]),
                       _kv("MLAE schedule", {"grover powers": ", ".join(map(str, mlae_schedule(p["L"]))), **mlae_cost(mlae_schedule(p["L"]), p["n_shot"])})],
            "series": [],
            "text": ["Quantum circuits are simulated classically with exact statevectors: this measures oracle-call counts, "
                     "not wall-clock speed, and shows no quantum advantage by itself. The classical Monte Carlo baseline is reported alongside."]}


def s_paper_trading(p: dict[str, Any], seed: int, res: Resolved | None) -> dict[str, Any]:
    assert res is not None
    result, _ = paper_result(res, p)
    result["text"] = ["Simulated trading on real data - no real orders."] + result["text"]
    return result


# ----------------------------------------------------------------------------------------------------- registry
@dataclass(frozen=True)
class Simulator:
    id: str
    title: str
    description: str
    params: list[dict[str, Any]]
    fn: Callable[[dict[str, Any], int, Resolved | None], dict[str, Any]]
    needs_dataset: bool = False
    accepts_dataset: bool = False
    resolver: Callable[[AppState, dict[str, Any]], Resolved] | None = None  # custom dataset selection (default: one series)
    list_params: dict[str, list[str]] | None = None  # list-of-choices parameters validated outside validate_params

    def meta(self) -> dict[str, Any]:
        lists = [{"name": k, "type": "list", "default": [], "choices": v} for k, v in (self.list_params or {}).items()]
        return {"id": self.id, "title": self.title, "description": self.description, "params": self.params + lists,
                "needs_dataset": self.needs_dataset, "accepts_dataset": self.accepts_dataset or self.needs_dataset}


_PATHS = [P("n_paths", "int", 200, 1, 5000), P("n_steps", "int", 252, 2, 5000)]

class _PackDict(dict):
    """Dict that imports extension packs on first read, so pack modules may import axiom.app.strategy etc. without import cycles."""

    def __init__(self, base: dict, loader_name: str) -> None:
        super().__init__(base)
        self._loader_name = loader_name
        self._loading = False
        self._loaded = False
        self._lock = threading.RLock()

    def _ensure(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded or self._loading:
                return
            self._loading = True
            try:
                globals()[self._loader_name](self)
                self._loaded = True
            finally:
                self._loading = False

    def __getitem__(self, k):
        self._ensure()
        return super().__getitem__(k)

    def __contains__(self, k):
        self._ensure()
        return super().__contains__(k)

    def __iter__(self):
        self._ensure()
        return super().__iter__()

    def __len__(self):
        self._ensure()
        return super().__len__()

    def get(self, k, d=None):
        self._ensure()
        return super().get(k, d)

    def keys(self):
        self._ensure()
        return super().keys()

    def values(self):
        self._ensure()
        return super().values()

    def items(self):
        self._ensure()
        return super().items()


SIMULATORS_BASE: dict[str, Simulator] = {s.id: s for s in [
    Simulator("gbm", "Geometric Brownian motion", "GBM paths from typed parameters, or calibrated to your dataset (simulation on real data).",
              [P("S0", "float", 100.0, 1e-6, 1e9), P("mu", "float", 0.05, -5, 5), P("sigma", "float", 0.2, 1e-6, 5), P("T", "float", 1.0, 1e-4, 100),
               P("n_steps", "int", 252, 2, 5000), P("n_paths", "int", 200, 1, 5000), SEED,
               P("input_kind", "str", "price", choices=["price"], description="dataset mode: price column"), PERIODS], s_gbm, accepts_dataset=True),
    Simulator("heston", "Heston stochastic volatility", "Full-truncation Euler paths of price and variance.",
              [P("S0", "float", 100.0, 1e-6, 1e9), P("mu", "float", 0.05, -5, 5), P("kappa", "float", 2.0, 1e-4, 50), P("theta", "float", 0.04, 1e-6, 4),
               P("xi", "float", 0.3, 1e-4, 5), P("rho", "float", -0.7, -0.999, 0.999), P("v0", "float", 0.04, 1e-6, 4), P("T", "float", 1.0, 1e-3, 20),
               P("n_steps", "int", 252, 2, 3000), P("n_paths", "int", 200, 1, 5000), SEED], s_heston),
    Simulator("rough_bergomi", "Rough Bergomi", "Rough-volatility paths (Volterra fBm, exact Cholesky).",
              [P("S0", "float", 100.0, 1e-6, 1e9), P("r", "float", 0.0, -1, 1), P("H", "float", 0.1, 0.01, 0.5), P("eta", "float", 1.5, 1e-3, 5),
               P("rho", "float", -0.7, -0.999, 0.999), P("xi0", "float", 0.04, 1e-6, 4), P("T", "float", 1.0, 1e-2, 10),
               P("n_steps", "int", 100, 4, 200), P("n_paths", "int", 100, 1, 500), SEED], s_rough_bergomi),
    Simulator("ising", "Ising lattice", "2D Ising model by Metropolis or Swendsen-Wang.",
              [P("L", "int", 24, 4, 64), P("T", "float", 2.269, 0.05, 20), P("h", "float", 0.0, -5, 5), P("algo", "str", "sw", choices=["sw", "metropolis"]),
               P("n_therm", "int", 200, 0, 3000), P("n_meas", "int", 400, 10, 3000), SEED], s_ising),
    Simulator("hawkes", "Hawkes process", "Self-exciting point process (exponential kernel).",
              [P("mu", "float", 1.0, 1e-6, 1e4), P("alpha", "float", 0.6, 0.0, 1e4), P("beta", "float", 1.0, 1e-6, 1e4), P("T", "float", 200.0, 1e-3, 1e6), SEED], s_hawkes),
    Simulator("almgren_chriss", "Almgren-Chriss execution", "Optimal liquidation trajectory and Monte Carlo shortfall.",
              [P("X", "float", 1e5, 1.0, 1e12), P("T", "float", 1.0, 1e-4, 100), P("N", "int", 20, 2, 500), P("sigma", "float", 0.5, 0.0, 100),
               P("gamma", "float", 1e-7, 0.0, 1.0), P("eta", "float", 1e-6, 1e-12, 1.0), P("eps", "float", 0.0, 0.0, 10.0), P("lam", "float", 1e-6, 0.0, 1.0),
               P("S0", "float", 50.0, 1e-6, 1e9), P("n_paths", "int", 2000, 10, 20000), SEED], s_almgren_chriss),
    Simulator("order_book", "Order-book flow replay", "Synthetic Hawkes order flow through the limit-order-book reference engine.",
              [P("n_events", "int", 1000, 50, 5000), P("mu", "float", 5.0, 0.1, 100), P("branching", "float", 0.8, 0.0, 0.99),
               P("beta", "float", 10.0, 0.1, 1000), P("sigma_ticks", "float", 0.8, 0.0, 20), SEED], s_order_book),
    Simulator("kyle", "Kyle (1985) auction", "Informed trader, noise traders and a market maker.",
              [P("sigma0_sq", "float", 1.0, 1e-6, 1e6), P("sigma_u", "float", 1.0, 1e-6, 1e6), P("n", "int", 20000, 100, 200000), SEED], s_kyle),
    Simulator("glosten_milgrom", "Glosten-Milgrom", "Sequential trade with Bayesian bid/ask updating.",
              [P("theta0", "float", 0.5, 0.01, 0.99), P("mu", "float", 0.3, 0.0, 1.0), P("v_low", "float", 0.0, -1e6, 1e6), P("v_high", "float", 1.0, -1e6, 1e6),
               P("n_paths", "int", 2000, 10, 20000), P("n_steps", "int", 50, 1, 500), SEED], s_glosten_milgrom),
    Simulator("amplitude_estimation", "Amplitude-estimation demo", "Classically simulated quantum amplitude estimation of a call price vs Monte Carlo.",
              [P("S0", "float", 100.0, 1e-3, 1e6), P("K", "float", 100.0, 1e-3, 1e6), P("r", "float", 0.03, -0.5, 1), P("sigma", "float", 0.25, 1e-3, 3),
               P("T", "float", 1.0, 1e-3, 20), P("n_qubits", "int", 6, 2, 8), P("L", "int", 4, 0, 8), P("n_shot", "int", 100, 1, 1000), P("reps", "int", 50, 2, 200), SEED],
              s_amplitude_estimation),
    Simulator("paper_trading", "Paper trading on your data", "Replays your dataset through a chosen rule with costs. No real orders.",
              PAPER_PARAMS + [SEED], s_paper_trading, needs_dataset=True),
    Simulator("strategy_tester", "Strategy tester on your data",
              "Backtests a rule (SMA/EMA/MACD cross, RSI/Bollinger reversion, Donchian breakout, momentum, vol target) on your OHLC(V) "
              "series with fees, slippage and stops, against buy-and-hold. Simulated trading on real data - no real orders.",
              strategy.PARAMS, strategy.s_strategy_tester, needs_dataset=True, resolver=strategy.resolve,
              list_params=strategy.LIST_PARAMS),
]}


def _load_extension_modules(target: dict) -> None:
    """Simulator packs live in ``axiom/app/simlab_<pack>.py`` and expose ``SIMULATORS_EXT: list[Simulator]`` (discovered at import)."""
    import importlib
    import pkgutil

    import axiom.app as _pkg

    for mod in sorted(m.name for m in pkgutil.iter_modules(_pkg.__path__) if m.name.startswith("simlab_")):
        for sim in getattr(importlib.import_module(f"axiom.app.{mod}"), "SIMULATORS_EXT", []):
            if dict.__contains__(target, sim.id):
                raise RuntimeError(f"duplicate simulator id {sim.id!r} from {mod}")
            dict.__setitem__(target, sim.id, sim)


SIMULATORS: dict[str, Simulator] = _PackDict(SIMULATORS_BASE, "_load_extension_modules")


def list_meta() -> list[dict[str, Any]]:
    return [s.meta() for s in SIMULATORS.values()]


def run_simulation(state: AppState, body: Any) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise InvalidInputError("request body must be a JSON object")
    sim_id = body.get("simulator")
    if not isinstance(sim_id, str):
        raise InvalidInputError(f"simulator must be a string; available: {sorted(SIMULATORS)}")
    sim = SIMULATORS.get(sim_id)
    if sim is None:
        raise InvalidInputError(f"unknown simulator {sim_id!r}; available: {sorted(SIMULATORS)}")
    seed = body.get("seed", 0)
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**31:
        raise InvalidInputError("seed must be an integer in [0, 2^31)")
    raw_params = body.get("params")
    extra: dict[str, Any] = {}
    if sim.list_params and isinstance(raw_params, dict):
        raw_params = dict(raw_params)
        for name, allowed in sim.list_params.items():
            if name in raw_params:
                v = raw_params.pop(name)
                if v is None:
                    v = []
                if not isinstance(v, list) or not all(isinstance(x, str) and x in allowed for x in v) or len(set(v)) != len(v):
                    raise InvalidInputError(f"parameter {name!r} must be a list of distinct names from {allowed}")
                extra[name] = v
    params = validate_params(sim.params, raw_params)
    params.update(extra)
    if "seed" in params:  # a seed given inside params must agree with the top-level seed
        params["seed"] = seed
    did = body.get("dataset_id")
    res = None
    if did is not None:
        if not (sim.accepts_dataset or sim.needs_dataset):
            raise InvalidInputError(f"simulator {sim.id!r} runs on typed parameters only and does not accept a dataset_id")
        res = (sim.resolver or resolve_series)(state, body)
    elif sim.needs_dataset:
        if len(state.datasets) == 0:
            raise NoDataError(f"{sim.title} needs a dataset: connect a provider and fetch a series, or upload a file first")
        raise InvalidInputError("dataset_id is required for this simulator")
    result = sim.fn(params, seed, res)
    on_real = res is not None
    result["watermark"] = WATERMARK
    if on_real:
        result["watermark_secondary"] = WATERMARK_REAL
    result["kind"] = "simulation"
    sim_prov = {
        "kind": "simulation", "simulator": sim.id, "params": params, "seed": seed, "watermark": WATERMARK,
        "on_real_data": {"dataset_ids": [d.id for d in res.datasets]} if on_real else False,
        "code_version": CODE_VERSION, "computed_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    prov = [sim_prov] + ([dataset_provenance(d) for d in res.datasets] if res else [])
    return clean({"result": result, "provenance": prov, "watermark": WATERMARK, "banner": BANNER_REAL if on_real else BANNER_PURE})
