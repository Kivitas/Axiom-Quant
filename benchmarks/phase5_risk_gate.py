"""Phase 5 capstone / risk gate: formal verification (Z3), mutation testing, integration on real data, adversarial simulation.

Records
-------
SYNTHETIC / non-market (synthetic=True; no market data is involved):
  p5rg_smt          - Z3 proofs of the gate's linear core (n=3 headline, n=2..6 scaling study, solver times, model size),
                      mutation testing (6 deliberately broken variants: caught by Z3? by hypothesis?), coverage statistics of a
                      larger hypothesis audit of the properties.
  p5rg_adversarial  - SIMULATED crash/gap + injected NaN/inf/negative/bad-tick input stream; gated vs ungated leveraged momentum.
REAL DATA (synthetic=False; axiom.data only, pinned by SHA-256):
  p5rg_real_market  - Fama-French market (Mkt-RF + RF) daily 1926-2026: leveraged time-series momentum, ungated vs gated variants.
  p5rg_real_25      - the 25 size/book-to-market portfolios (value-weighted, daily): the same rule across 25 assets.
The rule (sign of the trailing-L-day return times leverage/N per asset) is FIXED in advance, is NOT tuned, and is only a generator of
proposals that sometimes violate limits.  Results say what the gate does to this rule on this history, not that the rule or the
gate improve out-of-sample returns.  Leakage: weights at row t use rows <= t (prefix-invariance asserted); the gate sees only the
trailing window <= t and the account state; no parameter was fitted on the data.
Usage: PYTHONPATH=. python benchmarks/phase5_risk_gate.py [--quick]
"""

from __future__ import annotations

import argparse
import importlib.util
import pathlib
import time

import numpy as np
import pandas as pd

from axiom.backtest.engine import CostModel, max_drawdown, performance_stats, run_backtest
from axiom.core.provenance import Provenance
from axiom.core.registry import record_run
from axiom.data import french
from axiom.data.store import provenance_for
from axiom.risk import gate as G
from axiom.risk import gate_smt as S

DS = ["french_F-F_Research_Data_Factors_daily.zip", "french_25_Portfolios_5x5_Daily.zip"]
SUB = 5  # figure series are block-aggregated over SUB trading days (stats are computed on every day)
NEVER = G.Limits(max_weight=1e6, gross_cap=1e6, net_cap=1e6, leverage_cap=1e6, allow_short=True, allow_margin=True, cash_floor=-1e6, dd_limit=1.0)


def _t(msg, t0):
    print(f"  [{time.time() - t0:6.1f}s] {msg}", flush=True)


def _f(x):
    x = float(x)
    return x if np.isfinite(x) else None


def _r(x, nd=5):
    return [None if not np.isfinite(v) else round(float(v), nd) for v in np.asarray(x, dtype=float)]


# =============================================================================================== rule + gated engine
def momentum_rule(lookback: int, lev: float):
    """Proposal generator: w_i = (lev/N) * sign(sum of the last ``lookback`` returns of asset i). Row t uses rows <= t only."""

    def fn(panel):
        X = panel.to_numpy(float)
        T, N = X.shape
        cs = np.vstack([np.zeros((1, N)), np.cumsum(X, axis=0)])
        sc = np.zeros((T, N))
        if T >= lookback:
            sc[lookback - 1:] = cs[lookback:] - cs[: T - lookback + 1]
        return pd.DataFrame((lev / N) * np.sign(sc), index=panel.index, columns=panel.columns)

    return fn


def audit_step(w, wcur, lim: G.Limits, dd: float) -> bool:
    """Independent, simple per-step invariant check (True = violation). VaR is checked by ``G.violations`` in the gate itself."""
    tol = 1e-9
    n = len(w)
    caps = np.broadcast_to(np.asarray(lim.max_weight, float), (n,))
    gmax = min(lim.gross_cap, lim.leverage_cap)
    floor = lim.cash_floor if lim.allow_margin else max(lim.cash_floor, 0.0)
    if not np.isfinite(w).all():
        return True
    if (np.abs(w) > caps + tol).any() or np.abs(w).sum() > gmax + tol or abs(w.sum()) > lim.net_cap + tol or 1 - w.sum() < floor - tol:
        return True
    if not lim.allow_short and (w < -tol).any():
        return True
    if dd > lim.dd_limit and ((np.abs(w) > lim.breaker_derisk * np.abs(wcur) + tol).any() or (w * wcur < -tol).any()):
        return True
    return False


def gated_backtest(R: pd.DataFrame, rule, lim: G.Limits, cost_bps: float = 0.0, rf=0.0, borrow_spread: float = 0.0,
                   hwm_window: int | None = None, window: int = 250, bad_stream=None) -> dict:
    """Day-by-day backtest with the gate between the rule and the book. Accounting is EXACTLY that of ``axiom.backtest.engine``:
    held_t = W[t-1]; g_t = held.r + (1-sum held) rf - borrow*max(sum held - 1, 0); drift d_t = held(1+r)/(1+g); the trade at the
    close of t pays cost_bps*sum|W[t]-d_t| on day t+1.  With non-binding limits it reproduces ``run_backtest`` (checked).

    ``bad_stream``: optional callable (t, state_dict, proposal) -> (state_dict, proposal) that CORRUPTS the inputs seen by the gate
    (adversarial test). A rejected decision (accepted=False) keeps the drifted position (no trade).
    """
    X = R.to_numpy(float)
    T, N = X.shape
    rfa = np.full(T, float(rf)) if np.isscalar(rf) else np.asarray(rf, float)
    Wraw = np.nan_to_num(rule(R).to_numpy(float))
    W = np.zeros((T, N))
    H = np.zeros((T, N))
    net = np.zeros(T)
    eq = np.ones(T)
    dds = np.zeros(T)
    alpha = np.ones(T)
    beta = np.ones(T)
    rules_ct: dict = {}
    n_viol = n_fail = n_rej = n_hold = 0
    status = np.zeros(T, dtype=int)  # 0 accepted, 1 hold (collar / order size / forced), 2 invalid input -> rejected
    reasons_rej: dict = {}
    E, prev_cost, Wp = 1.0, 0.0, np.zeros(N)
    hist = [1.0]
    for t in range(T):
        H[t] = Wp
        g = float(Wp @ X[t]) + (1.0 - Wp.sum()) * rfa[t] - borrow_spread / 252.0 * max(Wp.sum() - 1.0, 0.0)
        net[t] = g - prev_cost
        E = E * (1.0 + net[t])
        eq[t] = E
        hist.append(E)
        hwm = max(hist[-hwm_window:]) if hwm_window else max(hist)
        D = Wp * (1.0 + X[t]) / (1.0 + g)
        win = X[max(0, t - window + 1): t + 1]
        sd = dict(weights=D, equity=E, hwm=hwm, prices=np.ones(N), ref_prices=None, returns=win)
        prop = Wraw[t]
        if bad_stream is not None:
            sd, prop = bad_stream(t, sd, prop)
        res = G.gate(G.AccountState(**sd), lim, prop)
        dds[t] = max(0.0, 1.0 - E / hwm)
        if not res.accepted:
            n_rej += 1
            status[t] = 2
            for rs in res.reasons:
                k = rs.split(":")[0]
                reasons_rej[k] = reasons_rej.get(k, 0) + 1
            Wt = D
        else:
            Wt = res.target
            alpha[t], beta[t] = res.alpha, res.beta
            n_fail += int(res.failsafe)
            n_hold += int(res.kind == "hold")
            status[t] = int(res.kind == "hold")
            n_viol += int(res.violations_remaining or audit_step(Wt, D, lim, res.drawdown))
            for k, v in res.rules.items():
                if v not in ("pass", "off", "inactive"):
                    rules_ct[k] = rules_ct.get(k, 0) + 1
        W[t] = Wt
        prev_cost = cost_bps / 1e4 * float(np.abs(Wt - D).sum())
        Wp = Wt
    return dict(net=net, equity=eq, weights=W, held=H, dd=dds, alpha=alpha, beta=beta, rules=rules_ct, n_violations=n_viol,
                n_failsafe=n_fail, n_rejected=n_rej, n_hold=n_hold, n_steps=T, rejected_by=reasons_rej, status=status,
                turnover=float(np.abs(np.diff(np.vstack([np.zeros(N), W]), axis=0)).sum() / T * 252))


def _stats(net, rf, held, eq):
    st = performance_stats(net, rf)
    gross = np.abs(held).sum(axis=1)
    return {"cagr": _f(st["cagr"]), "ann_vol": _f(st["ann_vol"]), "sharpe": _f(st["sharpe"]), "sharpe_se_hac": _f(st["sharpe_se_hac"]),
            "max_drawdown": _f(st["max_drawdown"]), "final_wealth": _f(eq[-1]), "mean_gross": _f(gross.mean()), "max_gross": _f(gross.max()),
            "worst_day": _f(net.min()), "n": int(len(net))}


def _blocks(a, f):
    a = np.asarray(a, float)
    k = len(a) // SUB
    return f(a[: k * SUB].reshape(k, SUB), axis=1)


# =============================================================================================== real data
def real_experiment(R: pd.DataFrame, rf: pd.Series, name: str, lev: float, lim_lin: G.Limits, quick: bool, t0) -> dict:
    rule = momentum_rule(126, lev)
    cost, bor = 5.0, 0.01
    rfa = rf.to_numpy()
    eng = run_backtest(R, rule, rf=rfa, costs=CostModel(cost_bps=cost, borrow_spread=bor), check_causal=True)
    chk = gated_backtest(R, rule, NEVER, cost_bps=cost, rf=rfa, borrow_spread=bor)
    identity = float(np.max(np.abs(chk["net"] - eng.net.to_numpy())))
    _t(f"{name}: engine identity check max|net diff| = {identity:.2e}", t0)
    var_kw = dict(var_limit=0.03 if R.shape[1] == 1 else 0.02, var_method="hist_es", var_p=0.975, var_window=250, var_min_obs=60)
    L = lim_lin.__dict__
    cfgs = {
        "linear_caps": (G.Limits(**{**L, "dd_limit": 1.0}), None),
        "caps+VaR": (G.Limits(**{**L, "dd_limit": 1.0, **var_kw}), None),
        "caps+breaker(all-time HWM, freeze)": (G.Limits(**{**L, "dd_limit": 0.15, "breaker_derisk": 1.0}), None),
        "caps+breaker(252d HWM, derisk 0.5)": (G.Limits(**{**L, "dd_limit": 0.15, "breaker_derisk": 0.5}), 252),
        "full(caps+VaR+breaker 252d)": (G.Limits(**{**L, "dd_limit": 0.15, "breaker_derisk": 0.5, **var_kw}), 252),
    }
    out = {"ungated": {"stats": _stats(eng.net.to_numpy(), rfa, eng.held.to_numpy(), np.cumprod(1 + eng.net.to_numpy()))}}
    series = {"ungated": {"gross": _r(_blocks(np.abs(eng.held.to_numpy()).sum(1), np.mean), 4),
                          "dd": _r(_blocks(1 - np.cumprod(1 + eng.net.to_numpy()) / np.maximum.accumulate(np.cumprod(1 + eng.net.to_numpy())), np.max), 4)}}
    for k, (lim, hw) in cfgs.items():
        res = gated_backtest(R, rule, lim, cost_bps=cost, rf=rfa, borrow_spread=bor, hwm_window=hw)
        s = _stats(res["net"], rfa, res["held"], res["equity"])
        s.update(turnover_per_year=_f(res["turnover"]), n_steps=res["n_steps"], n_violations=res["n_violations"], n_failsafe=res["n_failsafe"],
                 n_rejected=res["n_rejected"], n_hold=res["n_hold"], rule_firings=res["rules"], rejected_by=res["rejected_by"],
                 rule_firing_frac={a: b / res["n_steps"] for a, b in res["rules"].items()})
        out[k] = {"stats": s}
        eqc = res["equity"]
        series[k] = {"gross": _r(_blocks(np.abs(res["held"]).sum(1), np.mean), 4),
                     "dd": _r(_blocks(1 - eqc / np.maximum.accumulate(eqc), np.max), 4),
                     "alpha_min": _r(_blocks(res["alpha"], np.min), 4), "beta_min": _r(_blocks(res["beta"], np.min), 4)}
        _t(f"{name}: {k}: viol={res['n_violations']} failsafe={res['n_failsafe']} rej={res['n_rejected']} maxDD={s['max_drawdown']:.3f} "
           f"cagr={s['cagr']:.4f}", t0)
    dates = [str(d.date()) for d in R.index[: (len(R) // SUB) * SUB : SUB]]
    return {"strategies": out, "series": series, "dates": dates, "engine_identity_max_abs_diff": identity,
            "first_date": str(R.index[0].date()), "last_date": str(R.index[-1].date()), "n_days": int(len(R)), "n_assets": int(R.shape[1]),
            "limits_linear": {k: (None if v is None else v) for k, v in L.items()}, "var_settings": var_kw,
            "rule": {"lookback": 126, "leverage": lev, "cost_bps": cost, "borrow_spread": bor}}


def run_real(quick: bool, t0) -> list[dict]:
    fac = french.daily_factors()
    P25 = french.daily_table("25_Portfolios_5x5_Daily")
    miss = P25.index[P25.isna().any(axis=1)]
    P25 = P25.drop(index=miss)
    mkt = ((fac["Mkt-RF"] + fac["RF"]) / 100.0).to_frame("MKT")
    rf_all = fac["RF"] / 100.0
    if quick:
        mkt, P25 = mkt.iloc[-3000:], P25.iloc[-3000:]
    R25 = P25 / 100.0
    recs = []
    lim_m = G.Limits(max_weight=1.5, gross_cap=1.5, net_cap=1.5, leverage_cap=1.5, allow_short=True, allow_margin=True, cash_floor=-0.5)
    lim_p = G.Limits(max_weight=0.15, gross_cap=1.5, net_cap=1.0, leverage_cap=1.5, allow_short=True, allow_margin=True, cash_floor=0.0)
    for nm, R, lev, lim, ds in (("p5rg_real_market", mkt, 3.0, lim_m, DS[:1]), ("p5rg_real_25", R25, 3.0, lim_p, DS)):
        rf = rf_all.reindex(R.index)
        assert not rf.isna().any() and not R.isna().any().any()
        cfg = real_experiment(R, rf, nm, lev, lim, quick, t0)
        cfg["dropped_missing_days_25"] = [str(d.date()) for d in miss] if nm.endswith("25") else []
        prov = provenance_for(ds, "Fama-French daily returns; leveraged TS-momentum rule fixed a priori (not tuned); gate parameters fixed a priori; "
                                  "descriptive study of the gate's effect on this history, NOT out-of-sample evidence of profitability")
        recs.append(record_run(nm, {k: v for k, v in cfg.items() if k not in ("strategies", "series", "dates")}, cfg, prov))
    return recs


# =============================================================================================== adversarial (simulated)
def sim_returns(T: int, N: int, seed: int) -> tuple[np.ndarray, dict]:
    rng = np.random.default_rng(seed)
    omega, a, b = 2e-6, 0.08, 0.90
    h = np.full(T, 1e-4)
    f = np.zeros(T)
    X = np.zeros((T, N))
    load = rng.uniform(0.6, 1.0, N)
    for t in range(T):
        if t:
            h[t] = omega + a * f[t - 1] ** 2 + b * h[t - 1]
        f[t] = np.sqrt(h[t]) * rng.standard_t(5) / np.sqrt(5 / 3)
        X[t] = load * f[t] + np.sqrt(h[t]) * 0.6 * rng.standard_t(5, N) / np.sqrt(5 / 3) + 0.0004
    gaps = {int(0.40 * T): -0.30, int(0.75 * T): -0.22}  # crash/gap days applied to every asset (plus noise): fixed a priori
    for d, g in gaps.items():
        X[d] = g * rng.uniform(0.85, 1.15, N)
        X[d + 1: d + 11] *= 3.0  # vol shock aftermath
    return np.clip(X, -0.95, 5.0), gaps


def run_adversarial(quick: bool, t0) -> dict:
    T, N, seed = (900, 4, 20261124) if quick else (2500, 4, 20261124)
    X, gaps = sim_returns(T, N, seed)
    R = pd.DataFrame(X, columns=[f"A{i}" for i in range(N)])
    rule = momentum_rule(30, 3.0)
    lim = G.Limits(max_weight=0.4, gross_cap=1.0, net_cap=1.0, leverage_cap=1.0, allow_short=False, dd_limit=0.15, breaker_derisk=0.5,
                   var_limit=0.02, var_method="hist_es", var_p=0.975, var_window=120, var_min_obs=40, price_collar=0.25, max_order_frac=0.5)
    floor = 0.5
    ung = run_backtest(R, rule, rf=0.0, costs=CostModel(cost_bps=5.0), check_causal=True)
    eq_u = np.cumprod(1 + ung.net.to_numpy())
    clean = gated_backtest(R, rule, lim, cost_bps=5.0, window=120, hwm_window=250)  # rolling 250d high-water mark: an all-time HWM would lock the book flat before the gaps (found in a first run)
    # injected faults: corrupt the gate's inputs at ~3% of steps (seeded): NaN/inf/negative prices, NaN in the newest return row,
    # NaN in the proposal, plus FINITE bad ticks (x1.5 price) that must be caught by the price collar rather than by validation
    rng = np.random.default_rng(seed + 1)
    kinds = ["nan_price", "inf_price", "neg_price", "nan_return", "nan_proposal", "bad_tick"]
    plan = {int(t): kinds[int(rng.integers(0, len(kinds)))] for t in rng.choice(np.arange(130, T), size=int(0.03 * T), replace=False)}
    log = {"n_injected": len(plan), "by_kind": {k: 0 for k in kinds}, "rejected": {k: 0 for k in kinds}, "held_by_collar": 0}
    seen: dict = {}

    def bad(t, sd, prop):
        k = plan.get(t)
        seen[t] = k
        if k is None:
            sd = dict(sd)
            sd["ref_prices"] = np.ones(N)
            return sd, prop
        sd = dict(sd)
        sd["prices"] = np.ones(N)
        sd["ref_prices"] = np.ones(N)
        log["by_kind"][k] += 1
        i = int(rng.integers(0, N))
        if k == "nan_price":
            sd["prices"][i] = np.nan
        elif k == "inf_price":
            sd["prices"][i] = np.inf
        elif k == "neg_price":
            sd["prices"][i] = -1.0
        elif k == "nan_return":
            r = sd["returns"].copy()
            r[-1, i] = np.nan
            sd["returns"] = r
        elif k == "nan_proposal":
            prop = prop.copy()
            prop[i] = np.nan
        else:
            sd["prices"][i] = 1.5
        return sd, prop

    faulty = gated_backtest(R, rule, lim, cost_bps=5.0, window=120, hwm_window=250, bad_stream=bad)
    # how many injected faults were rejected / held (rejected_by aggregates reasons; recompute per-fault outcome directly)
    st = faulty["status"]
    outcome = {k: {"injected": 0, "rejected_invalid": 0, "held": 0, "passed_through": 0} for k in kinds}
    for t, k in plan.items():
        outcome[k]["injected"] += 1
        outcome[k]["rejected_invalid" if st[t] == 2 else "held" if st[t] == 1 else "passed_through"] += 1
    n_warm = int(clean["n_rejected"])  # warm-up rejections (history < var_min_obs) also occur without faults
    nan_outputs = int(np.isnan(faulty["weights"]).sum() + np.isnan(faulty["net"]).sum())
    # an UNGATED harness fed the same corrupted stream (corrupted newest return row -> NaN weights -> NaN equity)
    Rc = R.copy()
    for t, k in plan.items():
        if k in ("nan_return", "nan_price", "nan_proposal"):
            Rc.iloc[t, int(rng.integers(0, N))] = np.nan
    try:
        run_backtest(Rc, rule, rf=0.0, costs=CostModel(cost_bps=5.0), check_causal=False)
        ungated_corrupt = "ran"
    except ValueError as e:
        ungated_corrupt = f"engine raised: {str(e)[:140]}"
    # one-bar bound implied by the gross cap: 1+net_t >= 1 - Gmax*max_i max(0,-r_it)  (minus cost slack)
    worst = np.maximum(0.0, -X).max(axis=1)
    held_gross = np.abs(clean["held"]).sum(axis=1)
    bound_ok = bool(np.all(1 + clean["net"] + 5e-4 * 1.0 >= 1 - held_gross * worst - 1e-12))
    eq_c, eq_f = clean["equity"], faulty["equity"]
    for nm, e in (("ungated", eq_u), ("gated_clean", eq_c), ("gated_faulty_stream", eq_f)):
        _t(f"adversarial {nm}: min equity {e.min():.3f} final {e[-1]:.3f}", t0)
    res = {
        "T": T, "N": N, "seed": seed, "gaps": {str(k): v for k, v in gaps.items()}, "equity_floor": floor,
        "limits": {k: v for k, v in lim.__dict__.items()},
        "ungated": {"min_equity": _f(eq_u.min()), "final_equity": _f(eq_u[-1]), "max_drawdown": _f(max_drawdown(ung.net.to_numpy())),
                    "floor_held": bool(eq_u.min() >= floor), "worst_day": _f(ung.net.min()), "ungated_with_corrupt_input": ungated_corrupt},
        "gated_clean": {"min_equity": _f(eq_c.min()), "final_equity": _f(eq_c[-1]), "max_drawdown": _f(max_drawdown(clean["net"])),
                        "floor_held": bool(eq_c.min() >= floor), "worst_day": _f(clean["net"].min()), "n_violations": clean["n_violations"],
                        "n_failsafe": clean["n_failsafe"], "rule_firings": clean["rules"], "one_bar_gross_cap_bound_holds": bound_ok,
                        "gross_held_on_gap_days": {str(d): _f(held_gross[d]) for d in gaps},
                        "gated_return_on_gap_days": {str(d): _f(clean["net"][d]) for d in gaps},
                        "ungated_return_on_gap_days": {str(d): _f(ung.net.to_numpy()[d]) for d in gaps},
                        "n_steps": clean["n_steps"]},
        "gated_faulty_stream": {"min_equity": _f(eq_f.min()), "final_equity": _f(eq_f[-1]), "max_drawdown": _f(max_drawdown(faulty["net"])),
                                "floor_held": bool(eq_f.min() >= floor), "n_nan_outputs": nan_outputs, "n_violations": faulty["n_violations"],
                                "n_failsafe": faulty["n_failsafe"], "n_rejected": faulty["n_rejected"], "n_hold": faulty["n_hold"],
                                "rejected_by": faulty["rejected_by"], "rule_firings": faulty["rules"], "n_injected": log["n_injected"],
                                "injected_by_kind": log["by_kind"], "n_steps": faulty["n_steps"], "fault_outcome": outcome,
                                "n_warmup_rejections_in_clean_run": n_warm},
        "series": {"gross_ungated": _r(_blocks(np.abs(ung.held.to_numpy()).sum(1), np.mean), 4),
                   "gross_gated": _r(_blocks(np.abs(clean["held"]).sum(1), np.mean), 4),
                   "equity_ungated": _r(_blocks(eq_u, np.min), 4), "equity_gated": _r(_blocks(eq_c, np.min), 4),
                   "equity_faulty": _r(_blocks(eq_f, np.min), 4)},
    }
    return res


# =============================================================================================== SMT + mutation + coverage
def _load_tests():
    p = pathlib.Path(__file__).resolve().parents[1] / "tests" / "test_risk_gate.py"
    spec = importlib.util.spec_from_file_location("test_risk_gate_bench", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def hypo_hunt(tm, mutation, max_examples, counter, seeds=(11, 22, 33)) -> dict:
    """Run the property hunt under several FIXED hypothesis seeds (the catch is probabilistic, so report it per seed)."""
    from hypothesis import Phase, given, seed, settings

    runs = []
    t = time.perf_counter()
    for sd in seeds:
        counter[0] = 0

        @seed(sd)
        @settings(max_examples=max_examples, phases=[Phase.generate], **{**tm.CI, "derandomize": False})
        @given(tm.cases())
        def inner(c):
            counter[0] += 1
            tm.check_case(c, mutation)

        try:
            inner()
            caught = False
        except AssertionError:
            caught = True
        runs.append({"seed": sd, "caught": caught, "examples_run": counter[0]})
    return {"caught": all(r["caught"] for r in runs), "n_caught": sum(r["caught"] for r in runs), "n_seeds": len(seeds), "runs": runs,
            "examples_run": max(r["examples_run"] for r in runs), "max_examples": max_examples, "seconds": time.perf_counter() - t}


def hypo_audit(tm, n_examples) -> dict:
    from hypothesis import Phase, given, settings

    tally = {"cases": 0, "kinds": {}, "breaker_active": 0, "var_clipped": 0, "order_rejected": 0, "collar_rejected": 0, "var_enabled": 0}

    @settings(max_examples=n_examples, phases=[Phase.generate], **tm.CI)
    @given(tm.cases())
    def inner(c):
        r = tm.check_case(c)
        tally["cases"] += 1
        tally["kinds"][r.kind] = tally["kinds"].get(r.kind, 0) + 1
        tally["breaker_active"] += int(r.breaker_active)
        tally["var_clipped"] += int(r.rules.get("var") == "clipped")
        tally["var_enabled"] += int(c["limits"].var_limit is not None)
        tally["order_rejected"] += int(r.rules.get("order_size") == "rejected")
        tally["collar_rejected"] += int(r.rules.get("price_collar") == "rejected")

    t = time.perf_counter()
    inner()  # raises AssertionError on any counterexample
    tally["seconds"] = time.perf_counter() - t
    tally["counterexamples"] = 0
    return tally


def run_smt(quick: bool, t0) -> dict:
    tm = _load_tests()
    to = 20000 if quick else 60000
    head = S.prove_all(3, None, to)  # direct IDEMPOT only up to S.DIRECT_IDEMPOT_MAX_N (=2)
    _t("z3 n=3: " + ", ".join(f"{r['property']}:{r['result'][:3]}:{r['seconds']:.1f}s" for r in head), t0)
    idem2 = S.check(2, "IDEMPOT", None, to)
    scaling = []
    for n in (2, 3, 4) if quick else (2, 3, 4, 5):
        # n=5 is near the limit of nlsat on this model (earlier probe: several properties 10-60 s, SHRINK unknown at 60 s): timeout 10 s, so
        # 'unknown' entries are recorded, not hidden
        rs = S.prove_all(n, None, to if n <= 4 else 10000, direct_idempotence=False)
        scaling.append({"n": n, "model": S.model_size(n), "total_seconds": sum(r["seconds"] for r in rs),
                        "max_seconds": max(r["seconds"] for r in rs), "results": {r["property"]: r["result"] for r in rs},
                        "seconds": {r["property"]: r["seconds"] for r in rs}})
        _t(f"z3 scaling n={n}: total {scaling[-1]['total_seconds']:.1f}s {set(scaling[-1]['results'].values())}", t0)
    mut = []
    ctr = [0]
    for m in G.MUTATIONS:
        rs = S.prove_all(3, m, to, direct_idempotence=False)
        ce = [r for r in rs if r["result"] == "counterexample"]
        hy = hypo_hunt(tm, m, 300 if quick else 600, ctr)
        mut.append({"mutation": m, "z3_caught": bool(ce), "z3_properties_violated": [r["property"] for r in ce],
                    "z3_seconds_to_first_ce": float(min((r["seconds"] for r in ce), default=float("nan"))),
                    "z3_example": (ce[0]["model"] if ce else None), "z3_unknown": [r["property"] for r in rs if r["result"] == "unknown"],
                    "hypothesis": hy})
        _t(f"mutant {m}: z3 caught={bool(ce)} {[r['property'] for r in ce]}; hypothesis {hy}", t0)
    base = hypo_hunt(tm, None, 300 if quick else 600, ctr)
    audit = hypo_audit(tm, 300 if quick else 1500)
    _t(f"hypothesis audit: {audit}", t0)
    return {"n_assets_headline": 3, "headline": head, "idempotence_direct_n2": idem2, "scaling": scaling, "mutants": mut,
            "unmutated_hypothesis_hunt": base, "hypothesis_audit": audit, "properties": list(S.PROPERTIES), "z3_version": __import__("z3").get_version_string(),
            "hypothesis_version": __import__("hypothesis").__version__, "timeout_ms": to}


# =============================================================================================== entry
def run(quick: bool = False) -> list[dict]:
    t0 = time.time()
    recs = []
    print("SMT / mutation / property audit", flush=True)
    smt = run_smt(quick, t0)
    recs.append(record_run("p5rg_smt", {"quick": quick, "n_headline": 3}, smt,
                           Provenance(synthetic=True, source="Z3 SMT proofs + hypothesis property tests (no market data)", seed=0,
                                      note="proofs cover the exact-arithmetic linear core only; VaR scaling and floating point are tested, not proven")))
    print("adversarial simulation", flush=True)
    adv = run_adversarial(quick, t0)
    recs.append(record_run("p5rg_adversarial", {"quick": quick, "T": adv["T"], "N": adv["N"]}, adv,
                           Provenance(synthetic=True, source="AXIOM simulators (numpy): GARCH-t returns + injected crash gaps + corrupted inputs",
                                      seed=adv["seed"], note="SIMULATED stress scenario; not market data")))
    print("real data integration", flush=True)
    recs += run_real(quick, t0)
    return recs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    out = run(a.quick)
    print([r["name"] for r in out])
