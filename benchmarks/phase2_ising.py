"""Phase 2 benchmark: statistical mechanics of a lattice "market" (2-D Ising / 3-state Potts).

MODEL ANALOGY ONLY: spins = liquidity providers vs aggressive takers, T = stand-in for macro uncertainty,
h = news / order-flow imbalance.  Everything is simulated and flagged synthetic=True; no real-data calibration.

Records written (benchmarks/results/): ising_validation, ising_autocorr, ising_phase, ising_fss, potts3,
ising_hysteresis, ising_quench.  Usage:  PYTHONPATH=. python benchmarks/phase2_ising.py [--quick]
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from axiom.core.provenance import Provenance
from axiom.core.registry import record_run
from axiom.statphys import ising as I

TC = I.TC_ISING
PROV = lambda seed, note="": Provenance(  # noqa: E731
    synthetic=True, source="AXIOM simulators (numpy/scipy)", seed=seed, note="MODEL ANALOGY. " + note
)


def _rng(*key) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(list(key)))


# ------------------------------------------------------------------ 1. validation against exact enumeration
def validation(quick: bool) -> dict:
    n_meas = 2500 if quick else 6000
    n_seq = 800 if quick else 4000
    temps = [1.5, TC, 3.0, 5.0]
    fields = [0.0, 0.3]
    rows = []

    def add(model, L, algo, T, h, q, ex, series_e, series_m, key):
        me, se = I.block_stats(series_e)
        mm, sm = I.block_stats(series_m)
        rows.append(
            dict(model=model, L=L, algo=algo, T=T, h=h, q=q, e=me, e_se=se, e_exact=ex["e"],
                 m=mm, m_se=sm, m_exact=ex["absm"] if model == "ising" else ex["m"],
                 z_e=(me - ex["e"]) / se, z_m=(mm - (ex["absm"] if model == "ising" else ex["m"])) / sm,
                 tau_m=I.tau_int(series_m)["tau"], n=series_e.size)
        )

    combos = [(T, h) for T in temps for h in fields]
    Tv = np.array([c[0] for c in combos])
    hv = np.array([c[1] for c in combos])
    for L in (3, 4):
        exact = [I.exact_ising(L, T, h) for T, h in combos]
        for algo in ("sw", "metropolis"):
            if algo == "metropolis" and L % 2:
                continue  # checkerboard needs even L; L=3 is covered by the sequential reference below
            r = I.simulate("ising", L, Tv, algo, 500, n_meas, _rng(1, L, len(algo)), h=hv, init="cold")
            for k, (T, h) in enumerate(combos):
                add("ising", L, algo, T, h, 2, exact[k], r["e"][:, k], np.abs(r["m"][:, k]), None)
    # pure-python sequential Metropolis on the odd 3x3 lattice (independent implementation)
    rng = _rng(2, 3)
    for T, h in combos:
        ex = I.exact_ising(3, T, h)
        s = I.init_spins(3, 1, 2, "cold")[0]
        e = np.empty(n_seq)
        m = np.empty(n_seq)
        for _ in range(200):
            I.metropolis_sweep_sequential(s, T, h, rng)
        for t in range(n_seq):
            I.metropolis_sweep_sequential(s, T, h, rng)
            e[t], m[t] = I.ising_energy(s, h), abs(I.ising_magnetization(s))
        add("ising", 3, "metropolis_sequential", T, h, 2, ex, e, m, None)
    # Potts q=3 and q=2, L=3 (3^9 and 2^9 states)
    for q in (3, 2):
        for T in (0.7, I.TC_POTTS3, 1.5):
            ex = I.exact_potts(3, q, T)
            r = I.simulate("potts", 3, [T], "sw", 500, n_meas, _rng(3, q, int(T * 100)), q=q)
            ex2 = dict(ex)
            ex2["absm"] = ex["m"]
            add("potts", 3, "sw", T, 0.0, q, ex2, r["e"][:, 0], r["m"][:, 0], None)
    zs = np.array([[r["z_e"], r["z_m"]] for r in rows])
    # exact infinite-lattice checks of the analytic formulas themselves
    metrics = dict(
        rows=rows,
        n_comparisons=int(zs.size),
        max_abs_z=float(np.abs(zs).max()),
        frac_abs_z_gt_2=float((np.abs(zs) > 2).mean()),
        frac_abs_z_gt_3=float((np.abs(zs) > 3).mean()),
        rms_z=float(np.sqrt((zs**2).mean())),
        tc_ising=TC,
        tc_ising_closed_form="2/ln(1+sqrt(2))",
        onsager_energy_at_tc=float(I.onsager_energy(TC)),
        minus_sqrt2=-float(np.sqrt(2)),
        tc_potts3=I.TC_POTTS3,
    )
    return record_run(
        "ising_validation",
        dict(sizes=[3, 4], temps=temps, fields=fields, n_meas=n_meas, n_seq=n_seq, nblocks=20,
             note="z = (sampler mean - exact)/blocking s.e."),
        metrics,
        PROV(1, "brute-force enumeration vs samplers; z-scores use 20-block standard errors"),
    )


# ------------------------------------------------------------------ 2. autocorrelation: Metropolis vs Swendsen-Wang
def autocorr(quick: bool) -> dict:
    spec = {
        "metropolis": dict(Ls=[8, 16] if quick else [8, 16, 32], n=[2000, 5000] if quick else [4000, 12000, 30000], R=6),
        "sw": dict(Ls=[8, 16] if quick else [8, 16, 32, 64], n=[1500, 1500] if quick else [4000, 4000, 4000, 3000], R=4),
    }
    out = {}
    for algo, sp in spec.items():
        rows = []
        for L, n in zip(sp["Ls"], sp["n"]):
            R = sp["R"]
            T = np.full(R, TC)
            rng = _rng(10, L, len(algo))
            n_therm = n // 4 if algo == "metropolis" else 300
            t0 = time.perf_counter()
            r = I.simulate("ising", L, T, algo, n_therm, n, rng, init="hot")
            wall = (time.perf_counter() - t0) / (n_therm + n) / R  # seconds per sweep per replica (batched)
            ta = I.tau_int(np.abs(r["m"]))
            te = I.tau_int(r["e"])
            rows.append(dict(L=L, n=n, R=R, tau_absm=ta["tau"], tau_absm_err=ta["err"], tau_absm_ok=ta["ok"],
                             tau_e=te["tau"], tau_e_ok=te["ok"], sec_per_sweep=wall,
                             sec_per_indep_sample=2 * ta["tau"] * wall))
        L_ = [r["L"] for r in rows]
        fit = I.wls_loglog(L_, [r["tau_absm"] for r in rows], [max(r["tau_absm_err"], 1e-3) for r in rows])
        out[algo] = dict(rows=rows, z_fit=fit["slope"], z_fit_err=fit["slope_err"])
    ratio = {
        str(rm["L"]): rm["sec_per_indep_sample"] / rs["sec_per_indep_sample"]
        for rm in out["metropolis"]["rows"]
        for rs in out["sw"]["rows"]
        if rm["L"] == rs["L"]
    }
    return record_run(
        "ising_autocorr",
        dict(T=TC, observable="|m|", window_c=6.0, spec=spec,
             note="tau in sweeps; sec/sweep measured for batched replicas (not single-lattice latency)"),
        dict(algos=out, cost_ratio_metropolis_over_sw=ratio),
        PROV(10, "integrated autocorrelation time of |m| at Tc; wall-clock per independent sample = 2 tau x t_sweep"),
    )


# ------------------------------------------------------------------ 3. phase diagram, broad T grid
def phase(quick: bool) -> dict:
    Ls = [8, 16] if quick else [16, 32, 64]
    Ts = np.array([1.2, 1.6, 1.9, 2.05, 2.15, 2.22, TC, 2.32, 2.4, 2.5, 2.7, 3.0, 3.5, 4.0])
    n = 400 if quick else 1500
    per = {}
    for L in Ls:
        r = I.simulate("ising", L, Ts, "sw", 100, n, _rng(20, L))
        st = [I.ising_stats(r["m"][:, k], r["e"][:, k], Ts[k], L) for k in range(Ts.size)]
        per[str(L)] = {k: [s[k] for s in st] for k in ("absm", "absm_err", "e", "e_err", "chi", "chi_err", "binder", "binder_err")}
    dense = np.linspace(0.8, 4.0, 400)
    metrics = dict(
        T=Ts, per_L=per, onsager_m=I.onsager_magnetization(Ts), onsager_e=I.onsager_energy(Ts),
        T_dense=dense, onsager_m_dense=I.onsager_magnetization(dense), tc=TC,
    )
    return record_run(
        "ising_phase",
        dict(L=Ls, n_meas=n, n_therm=100, algo="sw", J=1.0, h=0.0, note="Swendsen-Wang; hot start"),
        metrics,
        PROV(20, "order parameter |m| (net liquidity imbalance) vs T, exact Onsager curve for comparison"),
    )


# ------------------------------------------------------------------ 4. finite-size scaling near Tc
def fss(quick: bool) -> dict:
    Ls = [8, 12, 16] if quick else [8, 16, 24, 32, 48, 64]
    nmeas = {8: 600, 12: 600, 16: 600} if quick else {8: 5000, 16: 4500, 24: 3500, 32: 3000, 48: 2500, 64: 2200}
    xs = np.linspace(-3, 3, 9 if quick else 13)  # T = Tc + x/L (nu = 1 exactly, used for the grid only)
    data = {}
    for L in Ls:
        Ts = TC + xs / L
        r = I.simulate("ising", L, Ts, "sw", 200, nmeas[L], _rng(30, L))
        st = [I.ising_stats(r["m"][:, k], r["e"][:, k], Ts[k], L) for k in range(Ts.size)]
        d = {k: [s[k] for s in st] for k in ("absm", "absm_err", "e", "e_err", "chi", "chi_err", "binder", "binder_err")}
        d["T"] = Ts
        d["tau_absm_at_tc"] = I.tau_int(np.abs(r["m"][:, int(np.argmin(np.abs(xs)))]))["tau"]
        data[L] = d
    i0 = int(np.argmin(np.abs(xs)))  # x = 0 exactly -> T = Tc
    assert abs(xs[i0]) < 1e-12
    # peak of the susceptibility
    pk = {}
    for L in Ls:
        d = data[L]
        tp, yp, ep = I.peak_location(np.array(d["T"]), np.array(d["chi"]), np.array(d["chi_err"]))
        pk[L] = (tp, yp, ep)
    Larr = np.array(Ls)

    def fits(sel):
        Lsel = [L for L in Ls if sel(L)]
        if len(Lsel) < 3:
            return None
        f_chimax = I.wls_loglog(Lsel, [pk[L][1] for L in Lsel], [pk[L][2] for L in Lsel])
        f_chitc = I.wls_loglog(Lsel, [data[L]["chi"][i0] for L in Lsel], [data[L]["chi_err"][i0] for L in Lsel])
        f_m = I.wls_loglog(Lsel, [data[L]["absm"][i0] for L in Lsel], [data[L]["absm_err"][i0] for L in Lsel])
        return dict(L_used=Lsel, chi_max=f_chimax, chi_at_tc=f_chitc, absm_at_tc=f_m)

    fit_all = fits(lambda L: True)
    fit_big = fits(lambda L: L >= 16) if not quick else fits(lambda L: L >= 12)
    # exponents: gamma/nu from chi, beta/nu from -slope of |m|
    # energy at Tc: e_L = e_inf + a / L  (weighted linear fit in 1/L)
    inv = 1.0 / Larr
    ee = np.array([data[L]["e"][i0] for L in Ls])
    es = np.array([data[L]["e_err"][i0] for L in Ls])
    A = np.stack([np.ones_like(inv), inv], 1)
    W = 1 / es**2
    cov = np.linalg.inv(A.T @ (A * W[:, None]))
    beta_e = cov @ (A.T @ (W * ee))
    chi2e = float((W * (ee - A @ beta_e) ** 2).sum())
    e_fit = dict(e_inf=float(beta_e[0]), e_inf_err=float(np.sqrt(cov[0, 0]) * np.sqrt(max(1, chi2e / max(len(Ls) - 2, 1)))),
                 a=float(beta_e[1]), chi2=chi2e, dof=len(Ls) - 2, exact=I.E_CRIT_ISING)
    # Binder crossings
    grids = {L: dict(T=data[L]["T"], binder=data[L]["binder"], binder_err=data[L]["binder_err"]) for L in Ls}
    cross = I.binder_crossings(grids, n_boot=100 if quick else 400, seed=31)
    good = [c for c in cross if np.isfinite(c["Tc"]) and c["L1"] >= 16] or [c for c in cross if np.isfinite(c["Tc"])]
    if good:
        vals = np.array([c["Tc"] for c in good])
        stat = float(np.mean([c["err"] for c in good if np.isfinite(c["err"])] or [np.nan]))
        syst = float(0.5 * (vals.max() - vals.min())) if len(vals) > 1 else float("nan")
        tc_est = dict(Tc=float(vals.mean()), stat_err=stat, syst_err=syst,
                      total_err=float(np.hypot(stat, 0 if np.isnan(syst) else syst)),
                      pairs_used=[[c["L1"], c["L2"]] for c in good], onsager=TC)
        tc_est["z_vs_onsager"] = float((tc_est["Tc"] - TC) / tc_est["total_err"]) if tc_est["total_err"] > 0 else float("nan")
    else:
        tc_est = dict(Tc=float("nan"), onsager=TC)
    # collapse quality (common x grid for all L): relative spread of M L^(1/8) across L >= 16
    scal = np.array([np.array(data[L]["absm"]) * L**0.125 for L in Ls if L >= (16 if not quick else 8)])
    rel = scal.std(0, ddof=1) / scal.mean(0)
    metrics = dict(
        Ls=Ls, x=xs, data={str(L): data[L] for L in Ls}, i0=i0,
        chi_peak={str(L): dict(T=pk[L][0], chi=pk[L][1], err=pk[L][2]) for L in Ls},
        fit_all_L=fit_all, fit_L_ge_16=fit_big, energy_fit=e_fit, binder_crossings=cross, tc_estimate=tc_est,
        exact=dict(gamma_over_nu=7 / 4, beta_over_nu=1 / 8, nu=1.0, tc=TC, e_crit=I.E_CRIT_ISING, binder_note="exact values of 2-D Ising (Onsager/Yang)"),
        collapse=dict(rel_spread_by_x=rel, max_rel_spread=float(rel.max()), mean_rel_spread=float(rel.mean()),
                      beta_over_nu=0.125, one_over_nu=1.0),
    )
    return record_run(
        "ising_fss",
        dict(Ls=Ls, n_meas=nmeas, n_therm=200, x_grid=xs, algo="sw", nblocks=20, grid="T = Tc + x/L"),
        metrics,
        PROV(30, "finite-size scaling near Tc; errors are 20-block jackknife; exponents are fitted then compared with exact values"),
    )


# ------------------------------------------------------------------ 5. Potts q = 3
def potts3(quick: bool) -> dict:
    q = 3
    Tc = I.TC_POTTS3
    Ls = [8, 16] if quick else [8, 16, 32, 48]
    nmeas = {8: 600, 16: 600} if quick else {8: 5000, 16: 4000, 32: 3000, 48: 2500}
    xs = np.linspace(-3, 3, 9 if quick else 13)
    data = {}
    for L in Ls:
        Ts = Tc + xs / L**1.2  # 1/nu = 6/5 for q=3 (UNVERIFIED literature value; only sets the grid spacing)
        r = I.simulate("potts", L, Ts, "sw", 200, nmeas[L], _rng(40, L), q=q)
        st = [I.ising_stats(r["m"][:, k], r["e"][:, k], Ts[k], L) for k in range(Ts.size)]
        d = {k: [s[k] for s in st] for k in ("absm", "absm_err", "e", "e_err", "chi", "chi_err", "binder", "binder_err")}
        d["T"] = Ts
        data[L] = d
    grids = {L: dict(T=data[L]["T"], binder=data[L]["binder"], binder_err=data[L]["binder_err"]) for L in Ls}
    cross = I.binder_crossings(grids, n_boot=100 if quick else 400, seed=41)
    good = [c for c in cross if np.isfinite(c["Tc"])]
    if good:
        vals = np.array([c["Tc"] for c in good])
        stat = float(np.mean([c["err"] for c in good if np.isfinite(c["err"])] or [np.nan]))
        syst = float(0.5 * (vals.max() - vals.min())) if len(vals) > 1 else float("nan")
        tot = float(np.hypot(stat, 0 if np.isnan(syst) else syst))
        est = dict(Tc=float(vals.mean()), stat_err=stat, syst_err=syst, total_err=tot, exact=Tc,
                   z_vs_exact=float((vals.mean() - Tc) / tot) if tot > 0 else float("nan"), n_pairs=len(good))
    else:
        est = dict(Tc=float("nan"), exact=Tc)
    return record_run(
        "potts3",
        dict(q=q, Ls=Ls, n_meas=nmeas, xs=xs, grid="T = Tc + x/L^1.2", algo="sw",
             order_parameter="m = (q max_k n_k/N - 1)/(q-1); U = 1 - <m^4>/(3<m^2>^2)"),
        dict(Ls=Ls, data={str(L): data[L] for L in Ls}, binder_crossings=cross, tc_estimate=est, tc_exact=Tc,
             tc_closed_form="1/ln(1+sqrt(3))"),
        PROV(40, "q=3 Potts Binder crossing vs exact Tc=1/ln(1+sqrt3) (self-duality)"),
    )


# ------------------------------------------------------------------ 6. hysteresis (flash-crash-like switching)
def hysteresis(quick: bool) -> dict:
    L = 16 if quick else 32
    n_steps = 60 if quick else 200
    h_max = 1.0
    R = 3 if quick else 4
    temps = {"below_Tc": 0.8 * TC, "at_Tc": TC, "above_Tc": 1.3 * TC}
    spp_main = 5 if quick else 10
    loops = {}

    def metrics_of(res):
        h, m = res["h"], res["m"]
        half = n_steps + 1
        down_h, down_m = h[:half], m[:half]
        coer, jumps = [], []
        w = max(1, int(round(0.05 / (2 * h_max / n_steps))))  # window spanning a field change of ~0.05
        for r in range(m.shape[1]):
            md = down_m[:, r]
            k = int(np.argmax(md < 0)) if np.any(md < 0) else None
            if k is None or k == 0:
                coer.append(float("nan"))
            else:  # linear interpolation of the zero crossing of the descending branch
                coer.append(abs(float(down_h[k - 1] + (down_h[k] - down_h[k - 1]) * md[k - 1] / (md[k - 1] - md[k]))))
            mr = m[:, r]
            jumps.append(float(np.abs(mr[w:] - mr[:-w]).max() / (mr.max() - mr.min())))
        area = [float(abs(np.trapezoid(m[:, r], h))) for r in range(m.shape[1])]  # |closed integral of m dh|
        return dict(coercive_field=coer, abruptness=jumps, window_steps=w, loop_area=area)

    for name, T in temps.items():
        res = I.hysteresis_loop(L, T, h_max, n_steps, spp_main, R, _rng(50, int(T * 100)))
        loops[name] = dict(T=T, h=res["h"], m=res["m"], **metrics_of(res))
    rate = {}
    for spp in (2, 10, 40) if not quick else (2, 8):
        res = I.hysteresis_loop(L, temps["below_Tc"], h_max, n_steps, spp, R, _rng(51, spp))
        rate[str(spp)] = metrics_of(res)
    return record_run(
        "ising_hysteresis",
        dict(L=L, n_steps_per_branch=n_steps, h_max=h_max, sweeps_per_step=spp_main, replicas=R, temps=temps,
             algo="checkerboard Metropolis (single-spin dynamics)", rate_scan_sweeps_per_step=list(rate)),
        dict(loops=loops, rate_scan_below_Tc=rate, tc=TC),
        PROV(50, "quasi-static field sweep; switching field depends on the sweep rate (non-equilibrium)"),
    )


# ------------------------------------------------------------------ 7. quench of T across Tc
def quench(quick: bool) -> dict:
    L = 24 if quick else 64
    R = 4 if quick else 6
    n_pre, n_post = (30, 100) if quick else (60, 500)
    cases = {
        "cool_h0": dict(T0=4.0, T1=1.5, h=0.0, init="hot"),
        "cool_h_small": dict(T0=4.0, T1=1.5, h=0.02, init="hot"),
        "heat_h0": dict(T0=1.5, T1=4.0, h=0.0, init="cold"),
    }
    out = {}
    for k, (name, c) in enumerate(cases.items()):
        r = I.quench_series(L, c["T0"], c["T1"], n_pre, n_post, R, _rng(60, k), h=c["h"], init=c["init"])
        am = np.abs(r["m"])
        post = r["t"] > 0
        mean_abs = am.mean(1)
        thr = 0.8 if c["T1"] < TC else 0.2
        hit = np.nonzero((mean_abs >= thr) if c["T1"] < TC else (mean_abs <= thr))[0]
        hit = hit[r["t"][hit] > 0]
        out[name] = dict(
            **c, t=r["t"], m=r["m"], e=r["e"],
            mean_abs_m_final=float(mean_abs[post][-50:].mean()),
            mean_abs_m_pre=float(mean_abs[r["t"] <= 0][-20:].mean()),
            first_passage_threshold=thr,
            first_passage_sweeps=float(r["t"][hit[0]]) if hit.size else float("nan"),
            n_replicas_ordered=int((am[post][-50:].mean(0) > 0.8).sum()),
        )
    return record_run(
        "ising_quench",
        dict(L=L, replicas=R, n_pre=n_pre, n_post=n_post, cases={k: dict(v) for k, v in cases.items()}, algo="checkerboard Metropolis"),
        dict(cases=out, tc=TC),
        PROV(60, "sudden T quench; Metropolis sweeps used as a (non-physical) time unit"),
    )


def run(quick: bool) -> list[dict]:
    recs = []
    for fn in (validation, autocorr, phase, fss, potts3, hysteresis, quench):
        t0 = time.perf_counter()
        recs.append(fn(quick))
        print(f"  {fn.__name__:12s} {time.perf_counter() - t0:6.1f}s", flush=True)
    return recs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    t = time.perf_counter()
    run(a.quick)
    print(f"total {time.perf_counter() - t:.1f}s")
