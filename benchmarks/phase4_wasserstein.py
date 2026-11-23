"""Phase 4 / Wasserstein geometry: validation, synthetic regime-change detection, real-data regime study.

SYNTHETIC records (synthetic=True, known truth):
  wass_val_1d            exact 1-D W_p vs Gaussian closed form, scipy and POT; n^-1/2 convergence; the finite-sample null bias
  wass_val_sinkhorn      log-domain Sinkhorn vs exact LP, vs POT, epsilon -> 0 limit, entropic bias, divergence, naive failure
  wass_val_sliced        sliced W2 on Gaussians vs closed form; Monte-Carlo convergence in the number of projections
  wass_val_barycenter    exact 1-D barycenter and entropic Bregman barycenter vs the Gaussian closed form
  wass_synth_detect      mean / variance / tail-only (matched variance) / correlation shifts: W1 vs variance-ratio, KS, mean tests
REAL-DATA records (synthetic=False; axiom.data only, hashes pinned in data/MANIFEST.json):
  wass_real_market       rolling W1 of the US market excess return vs data-derived drawdowns, vol and VIX baselines
  wass_real_panel        sliced-W on the 48-industry panel, same protocol
  wass_real_timesfm      (optional) W1 between TimesFM predictive laws and realised outcomes as a reliability monitor

Everything is a finite-sample research study, not investment advice. Usage: PYTHONPATH=. python benchmarks/phase4_wasserstein.py [--quick]
"""

from __future__ import annotations

import argparse
import time
import warnings

import numpy as np
import pandas as pd
import scipy.optimize as so
import scipy.stats as st
from numpy.lib.stride_tricks import sliding_window_view

from axiom.core.provenance import Provenance
from axiom.core.registry import record_run
from axiom.data import fred, french
from axiom.data.store import provenance_for
from axiom.geometry import wasserstein as W

warnings.filterwarnings("ignore", message="Sinkhorn did not converge")  # POT cross-check at small eps; reported via plan_maxdiff
SRC = "AXIOM simulators (numpy/scipy)"


def _syn(seed: int, note: str) -> Provenance:
    return Provenance(synthetic=True, source=SRC, seed=seed, note=note)


def _t(msg, t0):
    print(f"  [{time.time() - t0:6.1f}s] {msg}", flush=True)


def _nm(base: str, quick: bool) -> str:
    return base + ("_quick" if quick else "")


# =============================================================================================== validation records
def val_1d(quick: bool) -> dict:
    g = np.random.default_rng(1)
    out = {}
    # scipy / POT cross-checks on random unequal-weight cases
    import ot

    d_sp, d_pot = [], []
    for _ in range(30):
        x, y = g.standard_t(4, g.integers(20, 400)), g.normal(1, 2, g.integers(20, 400))
        a, b = g.random(x.size), g.random(y.size)
        mine1 = W.wasserstein_1d(x, y, 1, a, b)
        d_sp.append(abs(mine1 - st.wasserstein_distance(x, y, a, b)))
        mine2 = W.wasserstein_1d(x, y, 2, a, b)
        d_pot.append(abs(mine2**2 - float(ot.wasserstein_1d(x, y, a / a.sum(), b / b.sum(), p=2))))
    out["max_abs_diff_scipy_w1"] = float(max(d_sp))
    out["max_abs_diff_pot_w2sq"] = float(max(d_pot))
    # location-scale closed forms with a heavy-tailed base: W2(X, aX+c)^2 = c^2 + (a-1)^2 E X^2; E X^2 = nu/(nu-2)
    nu, a_, c_ = 5.0, 1.7, 0.4
    big = st.t.rvs(nu, size=400_000, random_state=2)
    out["loc_scale"] = {"w2sq_emp": W.wasserstein_1d(big, a_ * big + c_, 2) ** 2, "w2sq_true": c_**2 + (a_ - 1) ** 2 * nu / (nu - 2)}
    # convergence with n: location shift (truth W1 = |dm|), W2^2 of N(0,1) vs N(1,2^2) (truth 2), and H0 bias
    ns = [50, 100, 200, 400, 800, 1600, 3200] if quick else [50, 100, 200, 400, 800, 1600, 3200, 6400, 12800]
    R = 60 if quick else 200
    rows = {"n": ns, "rmse_w1_shift": [], "bias_w2sq_scale": [], "rmse_w2sq_scale": [], "null_w1_mean": [], "null_w1_sd": []}
    for n in ns:
        e1, e2, h0 = [], [], []
        for r in range(R):
            z = np.random.default_rng(10_000 * n + r)
            x, y, y2 = z.normal(size=n), z.normal(size=n), z.normal(size=n)
            e1.append(W.wasserstein_1d(x, y2 + 0.5, 1) - 0.5)
            e2.append(W.wasserstein_1d(x, 2 * y2 + 1.0, 2) ** 2 - 2.0)
            h0.append(W.wasserstein_1d(x, y, 1))
        rows["rmse_w1_shift"].append(float(np.sqrt(np.mean(np.square(e1)))))
        rows["bias_w2sq_scale"].append(float(np.mean(e2)))
        rows["rmse_w2sq_scale"].append(float(np.sqrt(np.mean(np.square(e2)))))
        rows["null_w1_mean"].append(float(np.mean(h0)))
        rows["null_w1_sd"].append(float(np.std(h0, ddof=1)))
    ln = np.log(ns)
    rows["slope_rmse_w1_shift"] = float(np.polyfit(ln, np.log(rows["rmse_w1_shift"]), 1)[0])
    rows["slope_rmse_w2sq_scale"] = float(np.polyfit(ln, np.log(rows["rmse_w2sq_scale"]), 1)[0])
    rows["slope_null_w1_mean"] = float(np.polyfit(ln, np.log(rows["null_w1_mean"]), 1)[0])
    out["convergence"] = rows
    out["truth_w2sq_scale"] = 2.0
    return {"cfg": {"R": R, "ns": ns}, "metrics": out}


def _exact_ot(a, b, C):
    n, m = C.shape
    A = np.zeros((n + m, n * m))
    for i in range(n):
        A[i, i * m:(i + 1) * m] = 1
    for j in range(m):
        A[n + j, j::m] = 1
    r = so.linprog(C.ravel(), A_eq=A, b_eq=np.concatenate([a, b]), bounds=(0, None), method="highs")
    return float(r.fun), r.x.reshape(n, m)


def val_sinkhorn(quick: bool) -> dict:
    import ot

    g = np.random.default_rng(3)
    n = 24 if quick else 30
    x = g.normal(size=(n, 2))
    y = g.normal(size=(n, 2)) * np.array([1.0, 0.6]) + np.array([2.0, 0.5])
    a, b = np.full(n, 1 / n), np.full(n, 1 / n)
    C = W.sq_cost(x, y)
    ex, Pex = _exact_ot(a, b, C)
    ex_pot = float(ot.emd2(a, b, C))
    epss = [3.0, 1.0, 0.3, 0.1] if quick else [3.0, 1.0, 0.3, 0.1, 0.05]
    rows = []
    plans = {}
    for eps in epss:
        t0 = time.perf_counter()
        r = W.sinkhorn_log(a, b, C, eps, max_iter=20_000, tol=1e-9, eps_scaling=0.5)
        dt = time.perf_counter() - t0
        pot = ot.sinkhorn(a, b, C, eps, method="sinkhorn_log", numItermax=20_000, stopThr=1e-10)
        div = W.sinkhorn_divergence(x, y, eps, max_iter=20_000)
        P = r["plan"]
        kl = float(np.sum(P * np.log(P / np.outer(a, b) + 1e-300)))
        rows.append({"eps": eps, "cost": r["cost"], "reg_cost": r["reg_cost"], "divergence": div["divergence"],
                     "iters": r["iters"], "converged": bool(r["converged"]), "seconds": dt, "final_err": r["err"][-1],
                     "row_err": float(np.abs(P.sum(1) - a).sum()), "col_err": float(np.abs(P.sum(0) - b).sum()),
                     "dual_primal_gap": abs(r["reg_cost"] - (r["cost"] + eps * kl)),
                     "plan_maxdiff_vs_pot": float(np.abs(P - pot).max()), "plan_fro_vs_exact": float(np.linalg.norm(P - Pex)),
                     "err_hist": r["err"][:4000:4], "plan_mass_offdiag_gt_1e-3": float((P > 1e-3 * P.max()).mean())})
        if eps in (1.0, 0.1, epss[-1]):
            plans[str(eps)] = P
    # naive kernel Sinkhorn failure
    naive = []
    for eps in (1.0, 0.1, 0.02, 0.005):
        Pn = W.sinkhorn_naive(a, b, C, eps, iters=2000)
        ok = bool(np.all(np.isfinite(Pn)))
        naive.append({"eps": eps, "finite": ok, "marg_err": float(np.abs(Pn.sum(1) - a).sum()) if ok else None})
    lg = []
    for eps in (0.02, 0.005):
        r = W.sinkhorn_log(a, b, C, eps, max_iter=3000, tol=1e-9, eps_scaling=0.5)
        lg.append({"eps": eps, "finite": bool(np.all(np.isfinite(r["plan"]))), "cost_err_vs_exact": r["cost"] - ex,
                   "final_marg_err": r["err"][-1], "converged": bool(r["converged"])})
    e = np.array([r["eps"] for r in rows])
    gap = np.array([r["cost"] - ex for r in rows])
    big_ok = e <= 0.3
    slope = float(np.polyfit(np.log(e[big_ok]), np.log(np.abs(gap[big_ok]) + 1e-16), 1)[0])
    # identity check: S(x,x) = 0 while OT_eps(x,x) > 0
    ident = W.sinkhorn_divergence(x, x, 0.3)["divergence"]
    ident_ot = W.sinkhorn_log(a, a, W.sq_cost(x, x), 0.3)["reg_cost"]
    # scale: cost per iteration and Sinkhorn vs exact LP time at larger n
    return {"cfg": {"n": n, "epss": epss}, "metrics": {
        "exact_cost_lp": ex, "exact_cost_pot_emd2": ex_pot, "rows": rows, "naive": naive, "log_small_eps": lg,
        "loglog_slope_cost_gap_vs_eps": slope, "identity_divergence": float(ident), "identity_ot_eps": float(ident_ot),
        "x": x, "y": y, "plans": plans, "plan_exact": Pex}}


def val_sliced(quick: bool) -> dict:
    out = {"cases": []}
    nproj = [4, 8, 16, 32, 64, 128, 256, 512]
    R = 15 if quick else 50
    for d in (5, 50):
        g = np.random.default_rng(d)
        n = 2000
        dm, s1, s2 = 1.5, 1.0, 1.4
        m = np.zeros(d)
        m[0] = dm
        X, Y = g.normal(0, s1, (n, d)), g.normal(0, s2, (n, d)) + m
        truth = np.sqrt(dm**2 / d + (s1 - s2) ** 2)
        full = np.sqrt(dm**2 + d * (s1 - s2) ** 2)
        # reference: sample-level SW2 with many projections (the sample SW converges to its own population value + n-bias)
        ref = W.sliced_wasserstein(X, Y, 4000, 2, rng=np.random.default_rng(7))
        sd, mean = [], []
        for L in nproj:
            v = [W.sliced_wasserstein(X, Y, L, 2, rng=np.random.default_rng(1000 * L + r)) for r in range(R)]
            mean.append(float(np.mean(v)))
            sd.append(float(np.std(v, ddof=1)))
        out["cases"].append({"d": d, "n": n, "truth_sw2": float(truth), "truth_full_w2": float(full), "sample_ref_4000proj": float(ref),
                             "nproj": nproj, "mean": mean, "sd": sd, "slope_sd_vs_L": float(np.polyfit(np.log(nproj), np.log(sd), 1)[0])})
    # n-dependence of the finite-sample bias at d=20 (many projections)
    d = 20
    rows = []
    for n in (50, 200, 800, 3200):
        v = []
        for r in range(15 if quick else 40):
            g = np.random.default_rng(555 + 100 * n + r)
            X, Y = g.normal(size=(n, d)), g.normal(size=(n, d))  # H0: both N(0,I): truth SW = 0
            v.append(W.sliced_wasserstein(X, Y, 300, 2, rng=g))
        rows.append({"n": n, "null_sw2_mean": float(np.mean(v))})
    out["null_bias"] = rows
    return {"cfg": {"R": R, "nproj": nproj}, "metrics": out}


def val_barycenter(quick: bool) -> dict:
    g = np.random.default_rng(5)
    ms, ss, lam = [-2.0, 1.0, 4.0], [1.0, 2.0, 0.5], np.array([0.2, 0.5, 0.3])
    rows = []
    for n in (200, 1000, 5000, 20000):
        samples = [g.normal(m, s, n) for m, s in zip(ms, ss)]
        bar = W.barycenter_1d(samples, lam, m=4000)
        rows.append({"n": n, "mean": float(bar.mean()), "sd": float(bar.std()),
                     "w2_to_truth": W.wasserstein_1d(bar, st.norm.ppf((np.arange(4000) + 0.5) / 4000, lam @ ms, lam @ ss), 2)})
    truth = {"mean": float(lam @ ms), "sd": float(lam @ ss)}
    # entropic fixed-support barycenter
    x = np.linspace(-9, 12, 211)
    dx = x[1] - x[0]
    ms2, ss2 = [-2.0, 4.0], [1.0, 1.0]
    A = np.stack([st.norm.pdf(x, m, s) * dx for m, s in zip(ms2, ss2)], 1)
    A /= A.sum(0)
    bre = []
    bars = {}
    for eps in (4.0, 1.0, 0.3, 0.1) if quick else (4.0, 1.0, 0.3, 0.1, 0.03):
        t0 = time.perf_counter()
        r = W.barycenter_bregman(A, x, eps, [0.5, 0.5], max_iter=4000, tol=1e-9)
        b = r["b"]
        mu = float(b @ x)
        sd = float(np.sqrt(b @ (x - mu) ** 2))
        bre.append({"eps": eps, "mean": mu, "sd": sd, "iters": r["iters"], "seconds": time.perf_counter() - t0,
                    "converged": bool(r["err"][-1] < 1e-9), "tv_to_true": float(0.5 * np.abs(b - st.norm.pdf(x, 1.0, 1.0) * dx / (st.norm.pdf(x, 1.0, 1.0) * dx).sum()).sum()),
                    "err_hist": r["err"][::5]})
        bars[str(eps)] = b
    return {"cfg": {"lam": lam, "ms": ms, "ss": ss}, "metrics": {"exact_1d": rows, "truth_1d": truth, "bregman": bre,
            "bregman_truth_sd": 1.0, "bregman_truth_mean": 1.0, "x": x, "A": A, "bars": bars}}


# =============================================================================================== synthetic detection
N_REC, N_REF = 60, 240
T_TOT, TAU = 800, 500
T0 = N_REC + N_REF - 1
NL = 16  # projections for the multivariate sliced W


def _rolling_var(x, n):
    return sliding_window_view(x, n).var(axis=1, ddof=1)


def _stats_1d(x: np.ndarray) -> dict[str, np.ndarray]:
    """Per-time statistics (index T0..T-1) comparing the last N_REC points with the preceding N_REF. No look-ahead."""
    T = x.size
    w = W.rolling_w1(x, N_REC, N_REF)[T0:]
    t = np.arange(T0, T)
    rec = sliding_window_view(x, N_REC)[t - N_REC + 1]
    ref = sliding_window_view(x, N_REF)[t - N_REC - N_REF + 1]
    vr, vf = rec.var(1, ddof=1), ref.var(1, ddof=1)
    mr, mf = rec.mean(1), ref.mean(1)
    tt = np.abs(mr - mf) / np.sqrt(vr / N_REC + vf / N_REF)
    pooled = np.concatenate([rec, ref], 1)
    order = np.argsort(pooled, 1)
    sign = np.where(order < N_REC, 1.0 / N_REC, -1.0 / N_REF)
    ks = np.abs(np.cumsum(sign, 1)).max(1)
    return {"W1": w, "var": np.abs(np.log(vr / vf)), "KS": ks, "mean": tt}


def _stats_multi(X: np.ndarray, dirs: np.ndarray) -> dict[str, np.ndarray]:
    T, d = X.shape
    P = X @ dirs.T
    w = np.mean([W.rolling_w1(P[:, k], N_REC, N_REF)[T0:] for k in range(P.shape[1])], axis=0)
    marg = [_stats_1d(X[:, j]) for j in range(d)]
    t = np.arange(T0, T)
    rec = sliding_window_view(X, N_REC, axis=0)[t - N_REC + 1]  # (T', d, N_REC)
    ref = sliding_window_view(X, N_REF, axis=0)[t - N_REC - N_REF + 1]

    def corr(z):
        z = z - z.mean(2, keepdims=True)
        c = np.einsum("tin,tjn->tij", z, z)
        s = np.sqrt(np.einsum("tii->ti", c))
        return c / (s[:, :, None] * s[:, None, :])

    dc = corr(rec) - corr(ref)
    return {"W1": w, "var": np.max([m["var"] for m in marg], 0), "KS": np.max([m["KS"] for m in marg], 0),
            "mean": np.max([m["mean"] for m in marg], 0), "corr": np.sqrt((dc**2).sum((1, 2)))}


def _scenario(name: str, rng, T=T_TOT):
    """Return series with a change at TAU (0-based index of the first post-change observation). Marginal variance is
    matched in the tail and correlation scenarios by construction."""
    nu = 3.0
    if name == "null":
        return rng.normal(size=T)
    if name == "mean_shift":
        return np.r_[rng.normal(size=TAU), rng.normal(0.6, 1.0, T - TAU)]
    if name == "var_shift":
        return np.r_[rng.normal(size=TAU), rng.normal(0, 1.5, T - TAU)]
    if name == "tail_shift":  # unit-variance Student-t(3): same mean, same variance, heavier tails
        return np.r_[rng.normal(size=TAU), rng.standard_t(nu, T - TAU) / np.sqrt(nu / (nu - 2))]
    raise KeyError(name)


def _scenario_multi(name: str, rng, d: int, T=T_TOT):
    if name == "null":
        return rng.normal(size=(T, d))
    rho0, rho1 = (0.0, 0.7) if d == 2 else (0.0, 0.35)

    def cov(r):
        return (1 - r) * np.eye(d) + r * np.ones((d, d))

    A0, A1 = np.linalg.cholesky(cov(rho0)), np.linalg.cholesky(cov(rho1))
    z = rng.normal(size=(T, d))
    return np.vstack([z[:TAU] @ A0.T, z[TAU:] @ A1.T])  # marginals stay N(0,1): correlation-only change


def _calibrate_and_score(null_stats: dict, alt_stats: dict, alpha: float = 0.05) -> dict:
    """Threshold per detector = (1-alpha) quantile of the max over the pre-change monitoring window [T0,TAU) across null runs.
    Then on the alt runs: false alarm = first crossing before TAU; detection = first crossing at/after TAU with no earlier alarm."""
    res = {}
    pre = TAU - T0
    for k in alt_stats:
        nmax = null_stats[k][:, :pre].max(1)
        thr = float(np.quantile(nmax, 1 - alpha))
        S = alt_stats[k]
        cross = S > thr
        first = np.where(cross.any(1), cross.argmax(1), -1)
        fa = (first >= 0) & (first < pre)
        det = (first >= pre)
        delay = np.where(det, first - pre, np.nan)
        cap = S.shape[1] - pre
        res[k] = {"threshold": thr, "false_alarm": float(fa.mean()), "power": float(det.mean()),
                  "median_delay_detected": float(np.nanmedian(delay)) if det.any() else None,
                  "mean_delay_censored": float(np.mean(np.where(det, first - pre, cap))),
                  "null_max_pre": nmax, "alt_max_post": S[:, pre:].max(1), "alt_max_pre": S[:, :pre].max(1),
                  "delays": np.where(det, first - pre, -1)}
    return res


def _w1_cusum_series(x_or_X, dirs, rng, kfac=0.5, B=60):
    """CUSUM of the standardised W1 series. Standardisation (mu0, sd0) from the permutation null of the FIRST pooled window
    (all pre-change by construction): no look-ahead, no knowledge of the change."""
    if dirs is None:
        w = W.rolling_w1(x_or_X, N_REC, N_REF)[T0:]
        pooled = x_or_X[:T0 + 1]
        null = W.block_permutation_null(pooled[-N_REC:], pooled[:N_REF], B=B, rng=rng)
    else:
        P = x_or_X @ dirs.T
        w = np.mean([W.rolling_w1(P[:, k], N_REC, N_REF)[T0:] for k in range(P.shape[1])], axis=0)
        null = W.sliced_permutation_null(x_or_X[T0 + 1 - N_REC:T0 + 1], x_or_X[:N_REF], dirs, B=B, rng=rng)
    z = (w - null.mean()) / null.std(ddof=1)
    return W.cusum(z, kfac, np.inf)[0]


def _perm_test_alarms(x_or_X, dirs, rng, stride=20, B=99, alpha=0.01):
    """Per-test permutation p-value of W1 every ``stride`` steps (uncalibrated for repeated testing). Returns p-values."""
    ps = []
    for t in range(T0, x_or_X.shape[0], stride):
        if dirs is None:
            rec, ref = x_or_X[t - N_REC + 1:t + 1], x_or_X[t - N_REC - N_REF + 1:t - N_REC + 1]
            obs = W.wasserstein_1d(rec, ref, 1)
            null = W.block_permutation_null(rec, ref, B=B, rng=rng)
        else:
            rec, ref = x_or_X[t - N_REC + 1:t + 1], x_or_X[t - N_REC - N_REF + 1:t - N_REC + 1]
            obs = W.sliced_wasserstein(rec, ref, directions=dirs, p=1.0)
            null = W.sliced_permutation_null(rec, ref, dirs, B=B, rng=rng)
        ps.append((1 + np.sum(null >= obs)) / (B + 1))
    return np.array(ps), np.arange(T0, x_or_X.shape[0], stride)


def synth_detect(quick: bool) -> dict:
    N = 60 if quick else 250
    Np = 20 if quick else 40
    seed0 = 4242
    out = {}
    t0 = time.time()

    def run_group(kind, scen_list, d=None, N=N, Np=Np):
        dirs = None if d is None else W.random_directions(d, NL, np.random.default_rng(99))
        sc_rng = np.random.default_rng(seed0 + (0 if d is None else d))
        sims = {}
        for s in ["null"] + scen_list:
            st_list, perm = [], []
            for r in range(N if s != "null" else 2 * N):
                g = np.random.default_rng(sc_rng.integers(1 << 62))
                x = _scenario(s, g) if d is None else _scenario_multi(s, g, d)
                stt = _stats_1d(x) if d is None else _stats_multi(x, dirs)
                stt["W1_CUSUM"] = _w1_cusum_series(x, dirs, g)
                st_list.append(stt)
                if r < Np:
                    perm.append(_perm_test_alarms(x, dirs, g))
            sims[s] = ({k: np.stack([q[k] for q in st_list]) for k in st_list[0]}, perm)
        null_all = sims["null"][0]
        # calibration set = first N null runs; evaluation null (false-alarm check) = the other N independent runs
        cal = {k: v[:N] for k, v in null_all.items()}
        chk = {k: v[N:] for k, v in null_all.items()}
        group = {}
        for s in scen_list:
            group[s] = _calibrate_and_score(cal, sims[s][0])
        # independent null check of the realised false-alarm rate with the calibrated thresholds
        pre = TAU - T0
        fa_check = {k: float(np.mean((chk[k][:, :pre] > group[scen_list[0]][k]["threshold"]).any(1))) for k in chk}
        # per-test permutation alarms (alpha = 0.01 each): realised per-run false-alarm and power
        permres = {}
        for s in (["null"] + scen_list) if Np else []:
            pv = sims[s][1]
            pre_k = np.array([(p[1] < TAU) for p in pv])
            al = [(p[0] <= 0.01) for p in pv]
            fa = float(np.mean([a[m].any() for a, m in zip(al, pre_k)]))
            post = float(np.mean([a[~m].any() for a, m in zip(al, pre_k)]))
            per_test_pre = float(np.mean(np.concatenate([a[m] for a, m in zip(al, pre_k)])))
            permres[s] = {"per_run_alarm_pre": fa, "per_run_alarm_post": post, "per_test_rate_pre": per_test_pre}
        out[kind] = {"scenarios": group, "null_false_alarm_check": fa_check, "perm_test": permres, "d": d, "N": N, "N_perm": Np}
        _t(f"synthetic group {kind} done", t0)

    run_group("1d", ["mean_shift", "var_shift", "tail_shift"])
    run_group("corr2", ["corr_shift"], d=2, N=40 if quick else 100, Np=Np)
    Nm = 40 if quick else 80
    run_group("corr8", ["corr_shift"], d=8, N=Nm, Np=0)
    cfg = {"N_runs": N, "N_runs_corr2": 40 if quick else 100, "N_runs_corr8": Nm, "N_perm_runs": Np, "T": T_TOT, "tau": TAU, "n_recent": N_REC, "n_ref": N_REF, "alpha_per_run": 0.05,
           "scenarios": {"mean_shift": "N(0,1)->N(0.6,1)", "var_shift": "N(0,1)->N(0,1.5^2)",
                         "tail_shift": "N(0,1)->Student t3 scaled to unit variance (same mean/variance)",
                         "corr_shift": "N(0,I) -> equicorrelated N(0,R(rho)), marginals unchanged; rho=0.7 (d=2), 0.35 (d=8)"},
           "n_projections": NL,
           "threshold_rule": "per detector, (1-alpha) quantile over null runs of the max of the statistic over the pre-change window"}
    return {"cfg": cfg, "metrics": out}


# =============================================================================================== real data
HORIZON = 60
MIN_HIST = 1260  # expanding-percentile warm-up (5 trading years): no score is used before it
IDS_MKT = ["french_F-F_Research_Data_Factors_daily.zip"]


def bear_episodes(cum: np.ndarray, down: float = 0.2, up: float = 0.2) -> tuple[np.ndarray, list[dict]]:
    """Data-derived drawdown episodes from a cumulative-return index (causal state machine, no dates typed by hand).

    Bull mode tracks the running peak; a decline of ``down`` from it opens an episode (bear mode); the episode closes when the
    index rallies ``up`` from its trough, after which the peak is reset. Returns the causal drawdown-from-peak series (known
    at each t from data <= t) and the episodes (peak, first -10%, first -20%, trough, end indices; the peak and trough are
    ex-post labels used only for scoring, never as inputs of a detector).
    """
    n = cum.size
    dd = np.zeros(n)
    eps: list[dict] = []
    peak, bear, trough, cur = 0, False, 0, None
    for t in range(1, n):
        if not bear:
            if cum[t] > cum[peak]:
                peak = t
            dd[t] = cum[t] / cum[peak] - 1
            if dd[t] <= -down:
                bear, trough = True, t
                idx10 = peak + int(np.argmax(cum[peak:t + 1] <= 0.9 * cum[peak]))
                cur = {"peak": peak, "dd10": idx10, "dd20": t}
        else:
            dd[t] = cum[t] / cum[peak] - 1
            if cum[t] < cum[trough]:
                trough = t
            if cum[t] >= cum[trough] * (1 + up):
                cur.update(trough=trough, end=t, depth=float(cum[trough] / cum[cur["peak"]] - 1))
                eps.append(cur)
                bear, peak, cur = False, t, None
    if bear:
        cur.update(trough=trough, end=n - 1, depth=float(cum[trough] / cum[cur["peak"]] - 1))
        eps.append(cur)
    return dd, eps


def expanding_pct(x: np.ndarray, min_hist: int = MIN_HIST) -> np.ndarray:
    """Percentile rank (mid-rank, in [0,1]) of x[t] among x[0..t-1] only (strictly past); NaN until ``min_hist`` past values."""
    from bisect import bisect_left, bisect_right, insort

    out = np.full(x.size, np.nan)
    seen: list[float] = []
    for t, v in enumerate(x):
        if np.isnan(v):
            continue
        if len(seen) >= min_hist:
            out[t] = (bisect_left(seen, v) + bisect_right(seen, v)) / (2.0 * len(seen))
        insort(seen, float(v))
    return out


def _auc(score: np.ndarray, y: np.ndarray) -> float:
    r = st.rankdata(score)
    n1 = y.sum()
    n0 = y.size - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 > 0 and n0 > 0 else float("nan")


def _block_idx(n: int, bl: int, B: int, rng) -> np.ndarray:
    nb = int(np.ceil(n / bl))
    starts = rng.integers(0, n - bl + 1, (B, nb))
    return (starts[:, :, None] + np.arange(bl)[None, None, :]).reshape(B, nb * bl)[:, :n]


def auc_table(scores: dict[str, np.ndarray], y: np.ndarray, mask: np.ndarray, B: int, seed: int, block: int = 120,
              pairs: list[tuple[str, str]] | None = None) -> dict:
    """AUC of each score for label y on the common sample ``mask & all scores finite``, with moving-block-bootstrap 95% CIs
    (block 120 days > the 60-day label overlap) and paired CIs of AUC differences."""
    m = mask.copy()
    for v in scores.values():
        m &= np.isfinite(v)
    ys = y[m]
    sc = {k: v[m] for k, v in scores.items()}
    out = {"n_days": int(m.sum()), "n_pos": int(ys.sum()), "pos_frac": float(ys.mean()) if ys.size else None, "auc": {}, "diff": {}}
    if ys.sum() < 5 or ys.sum() == ys.size:
        return out
    idx = _block_idx(ys.size, block, B, np.random.default_rng(seed))
    boots = {k: np.array([_auc(v[i], ys[i]) for i in idx]) for k, v in sc.items()}
    for k, v in sc.items():
        a = boots[k][np.isfinite(boots[k])]
        out["auc"][k] = {"auc": _auc(v, ys), "lo": float(np.quantile(a, 0.025)), "hi": float(np.quantile(a, 0.975))}
    for a_, b_ in pairs or []:
        if a_ in sc and b_ in sc:
            d = boots[a_] - boots[b_]
            d = d[np.isfinite(d)]
            out["diff"][f"{a_} - {b_}"] = {"diff": out["auc"][a_]["auc"] - out["auc"][b_]["auc"], "lo": float(np.quantile(d, 0.025)),
                                           "hi": float(np.quantile(d, 0.975)), "frac_boot_positive": float((d > 0).mean())}
    return out


def oos_logit(feats: list[np.ndarray], y: np.ndarray, elig: np.ndarray, start: int, refit: int = 252) -> np.ndarray:
    """Expanding-window logistic regression, refit every ``refit`` days using only rows whose 60-day label is fully
    observed by the refit date (i <= r - HORIZON - 1). Out-of-sample probabilities for the following ``refit`` days."""
    from sklearn.linear_model import LogisticRegression

    X = np.column_stack(feats)
    ok = np.isfinite(X).all(1) & elig
    pred = np.full(y.size, np.nan)
    for r in range(start, y.size, refit):
        tr = np.where(ok[:r - HORIZON])[0]
        if y[tr].sum() < 20:
            continue
        clf = LogisticRegression(C=1.0, max_iter=300).fit(X[tr], y[tr])
        te = np.arange(r, min(r + refit, y.size))
        te = te[ok[te]]
        if te.size == 0:
            continue
        pred[te] = clf.predict_proba(X[te])[:, 1]
    return pred


def alarm_events(pct: np.ndarray, level: float = 0.95, refractory: int = HORIZON) -> np.ndarray:
    a = np.where(np.nan_to_num(pct, nan=0.0) >= level)[0]
    ev, last = [], -10**9
    for i in a:
        if i - last > refractory:
            ev.append(i)
        last = i
    return np.array(ev, int)


def alarm_scores(pct: np.ndarray, eps: list[dict], first: int, last: int, years: float, level: float = 0.95) -> dict:
    """Detection of data-derived episodes by percentile-threshold alarms. Episode detected (early) if an alarm event falls in
    [peak-60, first -10% date]; delay = alarm - peak in trading days (negative = before the peak); false alarm = event outside
    every [peak-60, trough] interval. Only episodes whose peak-60 >= first valid day are scored."""
    ev = alarm_events(pct, level)
    ev = ev[(ev >= first) & (ev <= last)]
    rows = []
    for e in eps:
        if e["peak"] - HORIZON < first or e["peak"] > last:
            continue
        early = ev[(ev >= e["peak"] - HORIZON) & (ev <= e["dd10"])]
        inside = ev[(ev >= e["peak"] - HORIZON) & (ev <= e["trough"])]
        rows.append({"peak": e["peak"], "detected_early": bool(early.size), "delay_early": int(early[0] - e["peak"]) if early.size else None,
                     "detected_by_trough": bool(inside.size), "delay_by_trough": int(inside[0] - e["peak"]) if inside.size else None})
    in_any = np.zeros(ev.size, bool)
    for e in eps:
        in_any |= (ev >= e["peak"] - HORIZON) & (ev <= e["trough"])
    days = np.isfinite(pct[first:last + 1])
    return {"n_events": int(ev.size), "n_false_alarm_events": int((~in_any).sum()), "false_alarms_per_year": float((~in_any).sum() / years),
            "frac_days_flagged": float((np.nan_to_num(pct[first:last + 1], nan=0) >= level)[days].mean()),
            "episodes": rows, "n_episodes_scored": len(rows), "n_detected_early": int(sum(r["detected_early"] for r in rows)),
            "n_detected_by_trough": int(sum(r["detected_by_trough"] for r in rows))}


def event_study(pct: dict[str, np.ndarray], eps: list[dict], first: int, B: int, seed: int, pre: int = 120, post: int = 60) -> dict:
    """Average expanding-percentile score around each episode's peak (offset 0), CI by bootstrap over episodes."""
    rng = np.random.default_rng(seed)
    grid = np.arange(-pre, post + 1)
    out = {"offsets": grid, "series": {}}
    for k, v in pct.items():
        rows = []
        for e in eps:
            if e["peak"] - pre < first or e["peak"] + post >= v.size:
                continue
            seg = v[e["peak"] - pre:e["peak"] + post + 1]
            if np.isfinite(seg).all():
                rows.append(seg)
        if len(rows) < 2:
            out["series"][k] = {"n_episodes": len(rows)}
            continue
        A = np.array(rows)
        bs = np.array([A[rng.integers(0, len(A), len(A))].mean(0) for _ in range(B)])
        out["series"][k] = {"n_episodes": len(rows), "mean": A.mean(0), "lo": np.quantile(bs, 0.025, 0), "hi": np.quantile(bs, 0.975, 0)}
    return out


def _market_frames():
    f = french.daily_factors()
    x = f["Mkt-RF"].to_numpy(float)
    tot = (f["Mkt-RF"] + f["RF"]).to_numpy(float) / 100.0
    cum = np.cumprod(1 + tot)
    vix = fred.series("VIXCLS").reindex(f.index)  # NaN stays NaN
    return f, x, cum, vix.to_numpy(float)


def _scores_market(x: np.ndarray, vix: np.ndarray, n_rec=21, n_ref=252) -> dict[str, np.ndarray]:
    s = pd.Series(x)
    rv21, rv63, rv252 = (s.rolling(w).std().to_numpy() for w in (21, 63, 252))
    v = pd.Series(vix)
    return {"W1": W.rolling_w1(x, n_rec, n_ref), "W1_63": W.rolling_w1(x, 63, n_ref), "rv21": rv21, "rv63": rv63,
            "vol_ratio": np.log(rv21 / rv252), "vix": vix, "vix_ratio": np.log(vix / v.rolling(252, min_periods=200).mean().to_numpy())}


def _labels(n: int, eps: list[dict], key: str) -> np.ndarray:
    y = np.zeros(n, int)
    for e in eps:
        lo, hi = max(e[key] - HORIZON, 0), e[key]
        y[lo:hi] = 1  # day t labelled 1 if the event index lies in (t, t+HORIZON]
    return y


def _block_null_check(x: np.ndarray, n_rec: int, n_ref: int, B: int, stride: int, seed: int, first: int) -> dict:
    """Realised rejection rate of per-test permutation p-values (alpha=0.05) on real market data: validity check of the
    exchangeability null. Under a valid null this would be 0.05."""
    rng = np.random.default_rng(seed)
    out = {}
    for block in (1, 21):
        rej, tot = 0, 0
        for t in range(max(first, n_rec + n_ref), x.size, stride):
            rec, ref = x[t - n_rec + 1:t + 1], x[t - n_rec - n_ref + 1:t - n_rec + 1]
            obs = W.wasserstein_1d(rec, ref, 1)
            null = W.block_permutation_null(rec, ref, B=B, block=block, rng=rng)
            rej += (1 + np.sum(null >= obs)) / (B + 1) <= 0.05
            tot += 1
        out[f"block_{block}"] = {"reject_rate": rej / tot, "n_tests": tot}
    return out


def real_market(quick: bool) -> list[dict]:
    t0 = time.time()
    f, x, cum, vix = _market_frames()
    dates = f.index
    n = x.size
    dd, eps = bear_episodes(cum)
    ep_tab = [{"peak": str(dates[e["peak"]].date()), "dd10": str(dates[e["dd10"]].date()), "dd20": str(dates[e["dd20"]].date()),
               "trough": str(dates[e["trough"]].date()), "end": str(dates[e["end"]].date()), "depth": e["depth"]} for e in eps]
    sc = _scores_market(x, vix)
    pct = {k: expanding_pct(v) for k, v in sc.items()}
    first = MIN_HIST + 252  # first day with all market scores defined, then percentile warm-up
    B = 60 if quick else 400
    elig_all = np.ones(n, bool)
    elig_nd = dd > -0.10  # not already in a >10% causal drawdown
    pairs = [("W1", "vol_ratio"), ("W1", "rv21"), ("W1", "vix"), ("W1", "vix_ratio")]
    res: dict = {"episodes": ep_tab, "n_episodes": len(eps)}
    for tgt, key in (("peak", "peak"), ("dd10", "dd10")):
        y = _labels(n, eps, key)
        for samp, lo_i in (("1931+", first), ("1991+", int(np.searchsorted(dates, pd.Timestamp("1991-01-02"))) + 0)):
            keys = ["W1", "W1_63", "rv21", "rv63", "vol_ratio"] + (["vix", "vix_ratio"] if samp == "1991+" else [])
            base = np.zeros(n, bool)
            base[lo_i:n - HORIZON] = True
            for elig_name, elig in (("not_in_drawdown", elig_nd), ("all_days", elig_all)):
                res.setdefault("auc", {})[f"{tgt}|{samp}|{elig_name}"] = auc_table({k: pct[k] for k in keys}, y, base & elig, B,
                                                                                   seed=11, pairs=[p_ for p_ in pairs if p_[1] in keys and p_[1] != "vix" or samp == "1991+"])
    _t("market AUC tables", t0)
    # out-of-sample logistic: does W add to volatility?
    y = _labels(n, eps, "peak")
    start = int(np.searchsorted(dates, pd.Timestamp("1950-01-03")))
    p_vol = oos_logit([pct["rv21"], pct["vol_ratio"]], y, elig_nd, start)
    p_both = oos_logit([pct["rv21"], pct["vol_ratio"], pct["W1"]], y, elig_nd, start)
    p_w = oos_logit([pct["W1"]], y, elig_nd, start)
    base = np.zeros(n, bool)
    base[start:n - HORIZON] = True
    res["oos_logit"] = auc_table({"vol_only": p_vol, "vol_plus_W1": p_both, "W1_only": p_w}, y, base & elig_nd, B, seed=12,
                                 pairs=[("vol_plus_W1", "vol_only")])
    # alarms
    yrs = lambda a, b_: (dates[b_] - dates[a]).days / 365.25  # noqa: E731
    last = n - 1
    res["alarms"] = {}
    for samp, lo_i in (("1931+", first), ("1991+", int(np.searchsorted(dates, pd.Timestamp("1991-01-02"))))):
        keys = ["W1", "rv21", "vol_ratio"] + (["vix", "vix_ratio"] if samp == "1991+" else [])
        res["alarms"][samp] = {k: alarm_scores(pct[k], eps, lo_i, last, yrs(lo_i, last)) for k in keys}
    res["event_study"] = event_study({k: pct[k] for k in ("W1", "rv21", "vol_ratio")}, eps, first, 300 if quick else 2000, seed=13)
    res["event_study_1991"] = event_study({k: pct[k] for k in ("W1", "rv21", "vol_ratio", "vix")}, eps,
                                          int(np.searchsorted(dates, pd.Timestamp("1991-01-02"))) + 252, 300 if quick else 2000, seed=14)
    res["block_null_check"] = _block_null_check(x, 21, 252, 99 if quick else 199, 63 if quick else 21, 5, first)
    _t("market alarms/event study/null check", t0)
    ds = np.arange(0, n, 5)
    res["series"] = {"date": [str(d.date()) for d in dates[ds]], "W1": sc["W1"][ds], "rv21": sc["rv21"][ds], "vix": sc["vix"][ds],
                     "cum": cum[ds]}
    res["sample"] = {"first_date": str(dates[0].date()), "last_date": str(dates[-1].date()), "n_days": n,
                     "first_scored_date_1931": str(dates[first].date()), "vix_first": str(fred.series("VIXCLS").index[0].date()),
                     "vix_nan_on_market_days_since_vix_start": int(np.isnan(vix[int(np.searchsorted(dates, fred.series("VIXCLS").index[0])):]).sum()),
                     "n_market_days_since_vix_start": int(n - np.searchsorted(dates, fred.series("VIXCLS").index[0]))}
    cfg = {"series": "French Mkt-RF (percent, excess) for W1/vol; total market = Mkt-RF+RF for drawdowns", "n_recent": 21, "n_ref": 252,
           "robustness_window": [63, 252], "horizon_days": HORIZON, "min_hist_days": MIN_HIST, "episode_rule": "bear market: -20% from peak, ends at +20% rally from trough",
           "bootstrap": {"type": "moving block", "block": 120, "B": B}, "alarm_level": "expanding 95th percentile, 60-day refractory",
           "vix": "FRED VIXCLS aligned to market dates, NaN kept (no fill); only 1990+", "data_end": str(dates[-1].date()),
           "leakage_risk": "no model is fit on data after the score date except the expanding logistic (refit yearly, labels known only up to t-60); "
                           "episode peaks/troughs are ex-post labels used only for scoring; 20% thresholds fixed a priori; the 21/252 windows "
                           "were fixed before looking at results (the 63/252 variant is reported as robustness)."}
    rec = record_run(_nm("wass_real_market", quick), cfg, res,
                     provenance_for(IDS_MKT + ["fred_VIXCLS.csv"], note="US market daily excess return, no pretrained model"))
    return [rec]


def real_panel(quick: bool) -> list[dict]:
    t0 = time.time()
    f, x, cum, vix = _market_frames()
    tab = french.daily_table("48_Industry_Portfolios_daily").reindex(f.index)
    dates = f.index
    n = x.size
    dd, eps = bear_episodes(cum)
    Xv = tab.to_numpy(float)
    nrec, nref, L, dmin = 21, 252, 48, 10
    win = nrec + nref
    idx = np.arange(n)[:, None]
    last_nan = np.maximum.accumulate(np.where(np.isnan(Xv), idx, -1), axis=0)
    G = np.random.default_rng(2024).standard_normal((L, Xv.shape[1]))
    plan = W.MergePlan(nrec, nref)
    sw, dcount = np.full(n, np.nan), np.zeros(n, int)
    step = 4 if quick else 1
    for t in range(win - 1, n, step):
        cols = np.where(t - last_nan[t] >= win)[0]
        dcount[t] = cols.size
        if cols.size < dmin:
            continue
        D = G[:, cols]
        D = D / np.linalg.norm(D, axis=1, keepdims=True)
        P = Xv[t - win + 1:t + 1][:, cols] @ D.T
        sw[t] = float(plan.distance(np.sort(P[nref:], 0).T, np.sort(P[:nref], 0).T, 1.0).mean())
    _t("panel sliced-W series", t0)
    sc = _scores_market(x, vix)
    sc["SW1_panel"] = sw
    # fair like-for-like panel baseline: cross-sectional mean of industry 21-day vol, same column sets
    rv_panel = np.full(n, np.nan)
    sd21 = pd.DataFrame(Xv).rolling(21).std().to_numpy()
    for t in range(win - 1, n, step):
        cols = np.where(t - last_nan[t] >= win)[0]
        if cols.size >= dmin:
            rv_panel[t] = np.nanmean(sd21[t, cols])
    sc["rv21_panel"] = rv_panel
    keys = ["SW1_panel", "W1", "rv21", "rv21_panel", "vol_ratio"]
    pct = {k: expanding_pct(sc[k]) for k in keys}
    first_def = int(np.where(np.isfinite(sw))[0][0])
    first = first_def + MIN_HIST
    B = 60 if quick else 400
    res: dict = {"n_episodes": len(eps), "panel_dim": {"min": int(dcount[dcount > 0].min()), "max": int(dcount.max()),
                 "first_defined": str(dates[first_def].date()), "first_scored": str(dates[min(first, n - 1)].date())}}
    elig_nd = dd > -0.10
    y = _labels(n, eps, "peak")
    base = np.zeros(n, bool)
    base[first:n - HORIZON] = True
    res["auc"] = {}
    for name, elig in (("not_in_drawdown", elig_nd), ("all_days", np.ones(n, bool))):
        res["auc"][f"peak|{name}"] = auc_table({k: pct[k] for k in keys}, y, base & elig, B, seed=21,
                                               pairs=[("SW1_panel", "W1"), ("SW1_panel", "rv21"), ("SW1_panel", "rv21_panel"), ("SW1_panel", "vol_ratio")])
    start = first + 252
    p_vol = oos_logit([pct["rv21"], pct["vol_ratio"]], y, elig_nd, start)
    p_both = oos_logit([pct["rv21"], pct["vol_ratio"], pct["SW1_panel"]], y, elig_nd, start)
    b2 = np.zeros(n, bool)
    b2[start:n - HORIZON] = True
    res["oos_logit"] = auc_table({"vol_only": p_vol, "vol_plus_SW1": p_both}, y, b2 & elig_nd, B, seed=22, pairs=[("vol_plus_SW1", "vol_only")])
    last = n - 1
    res["alarms"] = {k: alarm_scores(pct[k], eps, first, last, (dates[last] - dates[first]).days / 365.25) for k in keys}
    res["event_study"] = event_study({k: pct[k] for k in ("SW1_panel", "W1", "rv21")}, eps, first, 300 if quick else 2000, seed=23)
    # relation to the market-only W: correlation of the percentile scores
    ok = np.isfinite(pct["SW1_panel"]) & np.isfinite(pct["W1"])
    res["corr_pct_SW1_vs_W1"] = float(st.spearmanr(pct["SW1_panel"][ok], pct["W1"][ok])[0])
    ds = np.arange(0, n, 5)
    res["series"] = {"date": [str(d.date()) for d in dates[ds]], "SW1_panel": sw[ds], "W1": sc["W1"][ds], "d": dcount[ds]}
    cfg = {"panel": "French 48 industry portfolios (value-weighted, daily, percent); per window use industries with NO missing day in the "
                    "273-day window (>=10 required)", "n_recent": nrec, "n_ref": nref, "n_projections": L, "projection_seed": 2024,
           "stride_days": step, "horizon_days": HORIZON, "min_hist_days": MIN_HIST,
           "note": "directions are fixed Gaussian rows restricted to the complete columns and renormalised; the dimension d_t changes over "
                   "time (more industries have data later), so SW1 levels are not strictly comparable across eras (percentile ranks are expanding)",
           "bootstrap": {"type": "moving block", "block": 120, "B": B}}
    rec = record_run(_nm("wass_real_panel", quick), cfg, res,
                     provenance_for(IDS_MKT + ["french_48_Industry_Portfolios_daily.zip"], note="48-industry panel; sliced W1; no pretrained model"))
    return [rec]


# =============================================================================================== optional: TimesFM reliability monitor
def real_timesfm(quick: bool) -> list[dict]:
    from axiom.forecasting import baselines as FB
    from axiom.forecasting.timesfm_wrapper import TimesFMForecaster, weights_available

    t0 = time.time()
    f = french.daily_factors()
    x = f["Mkt-RF"].to_numpy(float)
    dates = f.index
    n = x.size
    lv = FB.LEVELS
    # origins: every 3rd trading day from 2024-01-02 (after the documented TimesFM data cutoffs: Wikipedia Nov 2023, Google Trends 2022)
    i0 = int(np.searchsorted(dates, pd.Timestamp("2024-01-02")))
    n_orig = 30 if quick else 150
    origins = np.arange(i0, n - 1, 3)[:n_orig]
    ctx = 512
    models: dict = {"empirical_iid_252": FB.EmpiricalIID(window=252)}
    use_tfm = weights_available()
    if use_tfm:
        models["timesfm"] = TimesFMForecaster(license_acknowledged=True, batch_size=8, context_len=ctx, num_threads=2, local_files_only=True)
    Q: dict = {}
    for name, m in models.items():
        hist = [x[o - ctx:o] for o in origins]  # data strictly before the origin day; forecast the return of day o
        fcs = m.forecast_batch(hist, 1)
        Q[name] = np.array([fc.quantiles[0] for fc in fcs])
        _t(f"{name} forecasts", t0)
    y = x[origins]
    K = 20 if quick else 30  # rolling window of origins
    res: dict = {"origins": [str(dates[o].date()) for o in origins], "K": K, "models": {}}
    for name, q in Q.items():
        w1 = np.full(len(origins), np.nan)
        pin = np.zeros(len(origins))
        cov80 = np.zeros(len(origins))
        for j in range(len(origins)):
            pin[j] = np.mean([max(lv_ * (y[j] - q[j, i]), (lv_ - 1) * (y[j] - q[j, i])) for i, lv_ in enumerate(lv)])
            cov80[j] = float(q[j, 0] <= y[j] <= q[j, -1])
        for j in range(K - 1, len(origins)):
            sl = slice(j - K + 1, j + 1)
            w1[j] = W.pit_mixture_w1(lv, q[sl], y[sl], 99)
        pinr = pd.Series(pin).rolling(K).mean().to_numpy()
        cov = pd.Series(cov80).rolling(K).mean().to_numpy()
        ok = np.isfinite(w1)
        # permutation reference for the rolling W1: shuffle outcomes among origins in the window (breaks forecast-outcome pairing)
        res["models"][name] = {"w1": w1, "pinball_roll": pinr, "coverage80_roll": cov, "mean_w1": float(np.nanmean(w1)),
                               "mean_pinball": float(pin.mean()), "coverage80": float(cov80.mean()),
                               "spearman_w1_vs_pinball": float(st.spearmanr(w1[ok], pinr[ok])[0]),
                               "spearman_w1_vs_abscov_err": float(st.spearmanr(w1[ok], np.abs(cov[ok] - 0.8))[0])}
    mkt_vol = pd.Series(np.abs(y)).rolling(K).mean().to_numpy()
    for name in res["models"]:
        w1 = np.array(res["models"][name]["w1"], float)
        ok = np.isfinite(w1) & np.isfinite(mkt_vol)
        res["models"][name]["spearman_w1_vs_realised_abs_return"] = float(st.spearmanr(w1[ok], mkt_vol[ok])[0])
    res["note"] = {"representation_error": "nine deciles linearly interpolated, linear tail extension: W1 of a perfect Gaussian forecast is ~0.1 (in units of the return sd) from the representation alone"}
    cfg = {"target": "next-day French Mkt-RF (percent)", "H": 1, "context_len": ctx, "origins_stride_days": 3, "n_origins": int(len(origins)),
           "first_origin": str(dates[origins[0]].date()), "last_origin": str(dates[origins[-1]].date()), "K_window": K,
           "timesfm_used": use_tfm, "leakage": "origins start 2024-01-02, after the documented TimesFM pretraining cutoffs (Wikipedia pageviews Nov 2023, "
                                                "Google Trends end-2022); the GiftEvalPretrain content is UNVERIFIED so residual leakage cannot be excluded",
           "license": "TimesFM weights: non-commercial research use, acknowledged"}
    return [record_run(_nm("wass_real_timesfm", quick), cfg, res, provenance_for(IDS_MKT, note="TimesFM 3.0 zero-shot vs empirical-quantile baseline, "
                                                                                              "next-day market excess return"))]


# =============================================================================================== driver
def run(quick: bool) -> list[dict]:
    t0 = time.time()
    recs = []
    for name, fn in (("wass_val_1d", val_1d), ("wass_val_sinkhorn", val_sinkhorn), ("wass_val_sliced", val_sliced),
                     ("wass_val_barycenter", val_barycenter)):
        r = fn(quick)
        recs.append(record_run(_nm(name, quick), r["cfg"], r["metrics"], _syn(1, "known-truth validation; no market data")))
        _t(name, t0)
    r = synth_detect(quick)
    recs.append(record_run(_nm("wass_synth_detect", quick), r["cfg"], r["metrics"],
                           _syn(4242, "simulated regime changes with known change point; says nothing about markets")))
    _t("wass_synth_detect", t0)
    recs += real_market(quick)
    _t("wass_real_market", t0)
    recs += real_panel(quick)
    _t("wass_real_panel", t0)
    try:
        recs += real_timesfm(quick)
        _t("wass_real_timesfm", t0)
    except Exception as e:  # noqa: BLE001 - optional part: report, do not hide
        print(f"  TimesFM part skipped: {type(e).__name__}: {e}")
    return recs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    run(ap.parse_args().quick)
