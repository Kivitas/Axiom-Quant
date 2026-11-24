"""Phase 5 / execution: Almgren-Chriss, Obizhaeva-Wang, HJB market making (Avellaneda-Stoikov), mean-field execution game.

ALL data are SIMULATED (synthetic=True). No real limit-order-book or trade data is available in this environment; nothing here is
calibrated to, or says anything about, real market impact. Records (benchmarks/results/*.json):
  exec_ac_validation, exec_ac_montecarlo, exec_ac_nonlinear, exec_ow, exec_ac_dp,
  exec_hjb_solution, exec_hjb_simulation, exec_mfg_equilibrium, exec_mfg_convergence

Usage:  PYTHONPATH=. python benchmarks/phase5_execution.py [--quick]
"""

from __future__ import annotations

import argparse
import time
from dataclasses import replace

import numpy as np

from axiom.core.provenance import Provenance
from axiom.execution import almgren_chriss as ac
from axiom.execution import hjb, mfg

SEED = 50501
SOURCE = "AXIOM simulators (numpy/scipy)"
NOTE = ("SIMULATED model experiment; no real order-book/trade data used (none available); parameters illustrative, "
        "not calibrated to any market")


def PROV(seed: int | None = SEED, note: str = "") -> Provenance:
    return Provenance(synthetic=True, source=SOURCE, seed=seed, note=(NOTE + ("; " + note if note else "")))


def _P(**kw):
    base = dict(X=1e6, T=5.0, N=50, sigma=0.3, gamma=2.5e-7, eta=2.5e-6, eps=0.0625, lam=2e-6, S0=50.0)
    base.update(kw)
    return ac.ACParams(**base)


# ------------------------------------------------------------------------------------------------ 1. AC validation
def ac_validation(quick: bool):
    from scipy import integrate  # noqa: F401

    base = _P()
    lams = [1e-9, 1e-7, 1e-6, 2e-6, 1e-5, 1e-4]
    rows, traj = [], {}
    for lam in lams:
        p = replace(base, lam=lam)
        x = ac.discrete_trajectory(p)
        E, V = ac.cost_variance(p, x)
        Ec, Vc = ac.cost_variance_closed_discrete(p)
        xo, r = ac.optimise_discrete(p)
        Eo, Vo = ac.cost_variance(p, xo)
        kc = ac.continuous_kappa(p)
        Ecc, Vcc = ac.cost_variance_closed_continuous(p.X, p.T, p.sigma, p.gamma, p.eta, p.eps, kc)
        Eq, Vq = ac.continuous_cost_variance_quad(p.X, p.T, p.sigma, p.gamma, p.eta, p.eps, kc)
        # perturbation optimality: random perturbations of the closed form must not lower the objective
        rng = np.random.default_rng(SEED)
        J0 = E + lam * V
        worse = 0
        for _ in range(50):
            xp = x.copy()
            xp[1:-1] += 1e-3 * p.X * rng.standard_normal(p.N - 1)
            Ep, Vp = ac.cost_variance(p, xp)
            worse += (Ep + lam * Vp) >= J0
        rows.append({
            "lam": lam, "kappa_discrete": ac.discrete_kappa(p), "kappa_continuous": kc, "kappa_T": ac.discrete_kappa(p) * p.T,
            "traj_vs_scipy_maxrel": float(np.max(np.abs(x - xo)) / p.X),
            "objective_closed": J0, "objective_scipy": Eo + lam * Vo, "objective_rel_gap": float((Eo + lam * Vo - J0) / J0),
            "foc_residual": ac.foc_residual(p, x), "scipy_status": str(r.status),
            "E": E, "V": V, "E_closed_formula": Ec, "V_closed_formula": Vc,
            "E_rel_err_formula": abs(E - Ec) / E, "V_rel_err_formula": abs(V - Vc) / V,
            "E_cont_closed": Ecc, "V_cont_closed": Vcc, "E_cont_quad": Eq, "V_cont_quad": Vq,
            "cont_rel_err": max(abs(Ecc - Eq) / Eq, abs(Vcc - Vq) / Vq),
            "perturbation_all_worse": bool(worse == 50),
        })
        traj[f"{lam:g}"] = x
    t = base.t
    # limits
    twap = base.X * (1 - t / base.T)
    p0 = replace(base, lam=1e-14)
    dev0 = float(np.max(np.abs(ac.discrete_trajectory(p0) - twap)) / base.X)
    pinf = replace(base, lam=1e6)
    xinf = ac.discrete_trajectory(pinf)
    # frontier
    fl = np.logspace(-10, -2.5, 25 if quick else 60)
    fr = ac.frontier(base, fl)
    p_tw = replace(base, lam=0.0)
    E_tw, V_tw = ac.cost_variance(p_tw, twap)
    E_im, V_im = ac.cost_variance(p_tw, np.concatenate(([base.X], np.zeros(base.N))))
    # discrete vs continuous convergence in N at fixed lam
    conv = []
    for N in (5, 10, 20, 50, 100, 200, 400):
        q = replace(base, N=N, lam=2e-6)
        e, v = ac.cost_variance(q, ac.discrete_trajectory(q))
        kc = ac.continuous_kappa(q)
        ec, vc = ac.cost_variance_closed_continuous(q.X, q.T, q.sigma, q.gamma, q.eta, q.eps, kc)
        conv.append({"N": N, "E_rel": abs(e - ec) / ec, "V_rel": abs(v - vc) / vc})
    cfg = {"params": base.__dict__, "lams": lams, "frontier_lams": fl}
    met = {
        "rows": rows, "t": t, "trajectories": traj, "twap": twap,
        "limit_lambda_to_0_maxdev_from_twap_rel": dev0, "limit_lambda_inf_first_trade_fraction": float((base.X - xinf[1]) / base.X),
        "frontier": fr, "twap_point": [E_tw, V_tw], "immediate_point": [E_im, V_im], "N_convergence": conv,
    }
    return record("exec_ac_validation", cfg, met)


def record(name, cfg, met, seed=SEED, note=""):
    from axiom.core.registry import record_run

    return record_run(name, cfg, met, PROV(seed, note))


# ------------------------------------------------------------------------------------------------ 2. AC Monte Carlo
def ac_montecarlo(quick: bool):
    base = _P()
    n = 40_000 if quick else 1_000_000
    rows, hist = [], {}
    for i, lam in enumerate([1e-8, 2e-6, 1e-5, 1e-4]):
        p = replace(base, lam=lam)
        x = ac.discrete_trajectory(p)
        E, V = ac.cost_variance(p, x)
        rng = np.random.default_rng(SEED + 10 + i)
        s = ac.simulate_shortfall(p, x, n, rng)
        m, v = float(s.mean()), float(s.var(ddof=1))
        se_m, se_v = float(s.std(ddof=1) / np.sqrt(n)), float(v * np.sqrt(2.0 / (n - 1)))
        rows.append({"lam": lam, "n_paths": n, "E_closed": E, "mean_mc": m, "mean_se": se_m, "z_mean": (m - E) / se_m,
                     "V_closed": V, "var_mc": v, "var_se": se_v, "z_var": (v - V) / se_v})
        h, edges = np.histogram(s, bins=60, density=True)
        hist[f"{lam:g}"] = {"density": h, "edges": edges, "sd_closed": float(np.sqrt(V)), "mean_closed": E}
    return record("exec_ac_montecarlo", {"params": base.__dict__, "n_paths": n}, {"rows": rows, "hist": hist}, SEED + 10)


# ------------------------------------------------------------------------------------------------ 3. nonlinear impact
def ac_nonlinear(quick: bool):
    base = _P()
    out = []
    trajs = {}
    for lam in (1e-8, 2e-6, 2e-5):
        p = replace(base, lam=lam)
        xl = ac.discrete_trajectory(p)
        for beta in (1.0, 0.5):
            t0 = time.time()
            xo, r = ac.optimise_discrete(p, beta)
            eb = p.eta * (p.X / p.T) ** (1 - beta)
            E, V = ac.cost_variance(p, xo, beta, eb)
            out.append({
                "lam": lam, "beta": beta, "rel_L2_vs_linear_closed": float(np.linalg.norm(xo - xl) / np.linalg.norm(xl)),
                "max_dev_vs_linear_closed_rel": float(np.max(np.abs(xo - xl)) / p.X), "E": E, "V": V,
                "hessian_min_eig_scaled": ac.ac_hessian_min_eig(p, beta, eb, xo), "solver_success": bool(r.success),
                "monotone": bool(np.all(np.diff(xo) <= 1e-9 * p.X)),
                "grad_rel": float(np.max(np.abs(ac.objective_grad(p, xo[1:-1], beta, eb)[1])) / (2 * p.eta_t / p.tau * p.X)),
                "seconds": time.time() - t0,
            })
            trajs[f"{beta:g}_{lam:g}"] = xo
    return record("exec_ac_nonlinear", {"params": base.__dict__, "betas": [1.0, 0.5], "lams": [1e-8, 2e-6, 2e-5],
                                        "eta_beta_rule": "eta_beta (X/T)^beta = eta (X/T)"},
                  {"rows": out, "trajectories": trajs, "t": base.t, "linear": {f"{l:g}": ac.discrete_trajectory(replace(base, lam=l))
                                                                                for l in (1e-8, 2e-6, 2e-5)}})


# ------------------------------------------------------------------------------------------------ 4. Obizhaeva-Wang
def ow(quick: bool):
    X, T, b = 1.0, 1.0, 1.0
    rows = []
    store = {}
    for rho in (0.5, 2.0, 10.0):
        for N in (10, 20, 50, 100):
            xc = ac.ow_closed_form(X, N, rho, T)
            xd, r = ac.ow_direct(X, N, rho, T, b)
            cc, cd = ac.ow_cost(xc, b, rho, T), ac.ow_cost(xd, b, rho, T)
            twap = np.full(N + 1, X / (N + 1))
            rows.append({
                "rho": rho, "N": N, "maxdiff_closed_vs_direct": float(np.max(np.abs(xc - xd))), "cost_closed": cc, "cost_direct": cd,
                "cost_twap": ac.ow_cost(twap, b, rho, T), "end_block": float(xc[0]), "end_block_continuum": X / (rho * T + 2),
                "interior_rate_per_time": float(xc[1] * N / T), "interior_rate_continuum": rho * X / (rho * T + 2),
                "all_nonneg": bool(np.all(xd > -1e-8)), "direct_success": bool(r.success),
            })
            if N == 20:
                store[f"{rho:g}"] = {"closed": xc, "direct": xd}
    return record("exec_ow", {"X": X, "T": T, "b": b, "model": "exponential decay, risk neutral"}, {"rows": rows, "profiles": store})


# ------------------------------------------------------------------------------------------------ 5. DP
def ac_dp(quick: bool):
    p = _P(lam=2e-6)
    x = ac.discrete_trajectory(p)
    E, V = ac.cost_variance(p, x)
    target = E - 0.5 * p.gamma * p.X**2 - p.eps * p.X + p.lam * V
    rows = []
    for m in (26, 51, 101, 201) if quick else (26, 51, 101, 201, 401):
        d = ac.dp_discrete(p, m)
        rows.append({"grid": m, "value": d["value"], "target": target, "rel_err": abs(d["value"] - target) / target,
                     "path_maxdev_rel": float(np.max(np.abs(d["path"] - x)) / p.X), "dx_rel": 1.0 / (m - 1)})
        last = d["path"]
    return record("exec_ac_dp", {"params": p.__dict__}, {"rows": rows, "t": p.t, "dp_path": last, "closed_path": x})


# ------------------------------------------------------------------------------------------------ 6. HJB solution
def hjb_solution(quick: bool):
    p = hjb.MMParams()
    nt = 400 if quick else 1000
    t, th = hjb.solve_theta(p, nt)
    ref_nt = 1600 if quick else 4000
    _, thr = hjb.solve_theta(p, ref_nt)
    res = hjb.hjb_residual(p, t, th, n_times=6 if quick else 12)
    r, sp = hjb.quotes(p, th[0])
    # surfaces on a coarse time subsample
    tsel = np.linspace(0, nt, 21).astype(int)
    R = np.full((len(tsel), 2 * p.Q + 1), np.nan)
    S = np.full_like(R, np.nan)
    for i, n in enumerate(tsel):
        R[i], S[i] = hjb.quotes(p, th[n])
    qs = p.q
    a_slope, a_spread = hjb.as_approx(p, t[tsel])
    inner = (np.abs(qs) <= 5)
    # per-unit-inventory reservation slope from the HJB (regression on |q|<=5, interior) vs AS
    slope = np.array([np.polyfit(qs[inner], R[i][inner], 1)[0] for i in range(len(tsel))])
    spread_mid = np.array([S[i][p.Q] for i in range(len(tsel))])
    # convergence
    t_ref, th_ref = hjb.solve_theta(p, 8000 if not quick else 3200, "rk4")
    conv = {"rk4": [], "euler": []}
    for scheme, nts in (("rk4", [5, 10, 20, 40, 80]), ("euler", [25, 50, 100, 200, 400, 800] if not quick else [25, 50, 100, 200])):
        for n in nts:
            with np.errstate(all="ignore"):
                _, thn = hjb.solve_theta(p, n, scheme)
            stride = (len(th_ref) - 1) // n
            e = float(np.max(np.abs(thn - th_ref[::stride])))
            conv[scheme].append({"nt": n, "err_max": e if np.isfinite(e) else None, "unstable": not np.isfinite(e)})
    # truncation in Q
    trunc = []
    for Q in (3, 5, 8, 12, 15, 25):
        q_ = replace(p, Q=Q)
        _, tq = hjb.solve_theta(q_, 400, "rk4")
        trunc.append({"Q": Q, "theta00": float(tq[0][Q])})
    # bid/ask quotes at q=0 across t, and delta tables for plot
    qi = [p.Q - 8, p.Q, p.Q + 8]
    return record("exec_hjb_solution", {"params": p.__dict__, "nt": nt, "ref_nt": ref_nt},
                  {"t": t[tsel], "q": qs, "reservation_offset": R, "spread": S, "as_reservation_slope": a_slope, "as_spread": a_spread,
                   "hjb_reservation_slope_fit": slope, "hjb_spread_q0": spread_mid, "residual": res,
                   "rk4_vs_ref_nt_err": float(np.max(np.abs(th - thr[:: ref_nt // nt]))), "convergence": conv,
                   "Q_truncation": trunc, "theta_00": float(th[0][p.Q]), "theta_T_max_abs": float(np.abs(th[-1]).max()),
                   "quote_q_index": qi, "quote_offsets_at_t0": {str(int(p.q[i])): float(R[0][i]) for i in qi},
                   "max_rel_diff_spread_vs_as_t0_interior": float(np.max(np.abs(S[0][inner] - a_spread[0]) / a_spread[0])),
                   "reservation_slope_ratio_t0": float(slope[0] / a_slope[0])})


# ------------------------------------------------------------------------------------------------ 7. HJB simulation
def hjb_simulation(quick: bool):
    p = hjb.MMParams()
    nt = 500 if quick else 1000
    n = 5000 if quick else 30_000
    t, th = hjb.solve_theta(p, nt)
    rng = np.random.default_rng(SEED + 20)
    a = hjb.simulate(p, th, n, rng, "hjb")
    rng2 = np.random.default_rng(SEED + 21)
    b = hjb.simulate(p, th, n, rng2, "naive", a["mean_half_spread"])
    sa = hjb.summarise(a["W"], a["q_T"], a["q2_time_avg"], p.gamma, p.Q)
    sb = hjb.summarise(b["W"], b["q_T"], b["q2_time_avg"], p.gamma, p.Q)
    th00 = float(th[0][p.Q])
    z = (sa["certainty_equiv"] - th00) / sa["certainty_equiv_se"]
    wa, wb = a["W"], b["W"]
    ha, ea = np.histogram(wa, bins=50, density=True)
    hb_ = np.histogram(wb, bins=ea, density=True)[0]
    qa = np.unique(a["q_T"], return_counts=True)
    qb = np.unique(b["q_T"], return_counts=True)
    return record("exec_hjb_simulation", {"params": p.__dict__, "nt": nt, "n_paths": n, "naive_half_spread_rule": "mean HJB half-spread"},
                  {"hjb": sa, "naive": sb, "naive_delta": a["mean_half_spread"], "theta_00": th00,
                   "ce_hjb_minus_theta00_z": float(z), "pnl_hist": {"edges": ea, "hjb": ha, "naive": hb_},
                   "qT_hist": {"q": qa[0], "hjb": qa[1] / n, "naive_q": qb[0], "naive": qb[1] / n}}, SEED + 20)


# ------------------------------------------------------------------------------------------------ 8. MFG
def _eq(b, **kw):
    return mfg.MFGParams(b=b, **kw)


def mfg_equilibrium(quick: bool):
    nq, nt = (120, 240) if quick else (200, 400)
    bs = [0.0, 1.0, 2.0, 4.0, 8.0]
    rows, store = [], {}
    p0 = _eq(0.0)
    t_fine = np.linspace(0, p0.T, 2001)
    q0_path, _ = mfg.closed_form(p0, t_fine)
    for b in bs:
        p = _eq(b)
        r = mfg.solve_mfg(p, nq=nq, nt=nt, omega=0.7)
        qb, nb = mfg.closed_form(p, r["t"])
        # feedback comparison on region carrying mass
        fb = mfg.feedback(p, r["t"][::20], r["x"])
        fbn = r["nu"][::20]
        mask = np.zeros_like(fb, dtype=bool)
        for i in range(fb.shape[0]):
            mask[i] = r["p"][min(i * 20, len(r["t"]) - 1)] > 1e-3 * r["p"][0].max()
        # trader objective: equilibrium path vs the no-feedback path against the same crowd
        qe, ne = mfg.closed_form(p, t_fine)
        crowd = ne
        Je = mfg.trader_objective(p, t_fine, qe, crowd)
        Jn = mfg.trader_objective(p, t_fine, q0_path, crowd)
        rng = np.random.default_rng(SEED + 30)
        dJ = []
        for _ in range(20):  # perturbed paths (endpoints fixed) must do no better than equilibrium
            pert = qe + 1e-2 * np.sin(np.pi * t_fine / p.T * rng.integers(1, 5)) * rng.standard_normal()
            dJ.append(Je - mfg.trader_objective(p, t_fine, pert, crowd))
        half = float(np.interp(0.5 * p.q0_mean, qe[::-1], t_fine[::-1])) if qe[-1] < 0.5 * p.q0_mean else float("nan")
        pm = np.array([r["p"][min(i * 20, len(r["t"]) - 1)] for i in range(fb.shape[0])])
        rms = float(np.sqrt(np.sum(pm * (fb - fbn) ** 2) / np.sum(pm)))
        rows.append({
            "b": b, "kc": p.kc, "feedback_rms_err_mass_weighted": rms, "dq": float(r["x"][1] - r["x"][0]), "iterations": r["iterations"], "converged": r["converged"],
            "qbar_maxerr_vs_closed": float(np.max(np.abs(r["qbar"] - qb))), "nubar_maxerr_vs_closed": float(np.max(np.abs(r["nubar"] - nb))),
            "feedback_maxerr_on_mass": float(np.max(np.abs(fb - fbn)[mask])),
            "max_mass_drift": r["max_mass_drift"], "min_density": r["min_density"],
            "initial_rate": float(nb[0]), "initial_rate_noFeedback": float(mfg.closed_form(p0, np.array([0.0]))[1][0]),
            "t_half": half, "J_equilibrium": Je, "J_noFeedback_path": Jn, "gain_from_accounting_for_crowd": Je - Jn,
            "perturbation_min_gap": float(min(dJ)), "history": r["history"],
        })
        store[f"{b:g}"] = {"qbar_fd": r["qbar"], "nubar_fd": r["nubar"], "qbar_closed": qb, "nubar_closed": nb}
    # crowding curve from closed form
    bgrid = np.linspace(0, 12, 49)
    cr = {"b": bgrid, "rate0": [], "t_half": [], "gain": [], "qT": []}
    for b in bgrid:
        p = _eq(float(b))
        qe, ne = mfg.closed_form(p, t_fine)
        cr["rate0"].append(float(ne[0]))
        cr["qT"].append(float(qe[-1]))
        cr["t_half"].append(float(np.interp(0.5 * p.q0_mean, qe[::-1], t_fine[::-1])))
        cr["gain"].append(mfg.trader_objective(p, t_fine, qe, ne) - mfg.trader_objective(p, t_fine, q0_path, ne))
    # AC reduction: b = 0, zeta -> large, closed form vs Almgren-Chriss kappa = rho
    zs = [5.0, 50.0, 1e3, 1e8]
    red = []
    for z in zs:
        p = _eq(0.0, zeta=z)
        qc, _ = mfg.closed_form(p, t_fine)
        qa = ac.continuous_trajectory(t_fine, p.q0_mean, p.T, p.rho)
        red.append({"zeta": z, "maxdev_vs_AC": float(np.max(np.abs(qc - qa)))})
    p_ = _eq(0.0)
    return record("exec_mfg_equilibrium",
                  {"params": p_.__dict__, "nq": nq, "nt": nt, "omega": 0.7, "b_values": bs, "q_domain": [-1.5, 3.5]},
                  {"rows": rows, "paths": store, "t": r["t"], "t_fine": t_fine, "noFeedback_path": q0_path, "crowding": cr,
                   "ac_reduction_closed_form": red, "riccati_vs_rk4_maxerr": mfg.riccati_check(p_)}, SEED + 30)


def mfg_convergence(quick: bool):
    grids = [(50, 100), (100, 200), (200, 400)] + ([] if quick else [(400, 800)])
    b = 2.0
    p = _eq(b)
    rows = []
    for nq, nt in grids:
        r = mfg.solve_mfg(p, nq=nq, nt=nt)
        qb, nb = mfg.closed_form(p, r["t"])
        rows.append({"nq": nq, "nt": nt, "qbar_err": float(np.max(np.abs(r["qbar"] - qb))), "nubar_err": float(np.max(np.abs(r["nubar"] - nb))),
                     "iterations": r["iterations"], "mass_drift": r["max_mass_drift"]})
    damp = []
    for bb in (4.0, 12.0, 24.0):
        for om in (1.0, 0.7, 0.4):
            r = mfg.solve_mfg(_eq(bb), nq=100, nt=200, omega=om, maxit=60, tol=1e-9)
            damp.append({"b": bb, "omega": om, "iterations": r["iterations"], "converged": r["converged"], "diverged": r["diverged"],
                         "history": r["history"]})
    return record("exec_mfg_convergence", {"params": p.__dict__, "b": b}, {"grid_rows": rows, "damping": damp}, SEED + 31)


def run(quick: bool) -> list[dict]:
    out = []
    for fn in (ac_validation, ac_montecarlo, ac_nonlinear, ow, ac_dp, hjb_solution, hjb_simulation, mfg_equilibrium, mfg_convergence):
        t0 = time.time()
        out.append(fn(quick))
        print(f"  {fn.__name__}: {time.time() - t0:.1f}s", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    run(a.quick)
    print(f"done in {time.time() - t0:.1f}s")
