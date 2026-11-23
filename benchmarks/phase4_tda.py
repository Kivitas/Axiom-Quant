"""Phase 4 / TDA: persistent homology validated on known shapes, then a synthetic regime-change study, then a
Gidea-Katz-style study on REAL daily returns.

Records written (benchmarks/results/*.json; ``_quick`` suffix in quick mode):
  tda_validation      synthetic=True   own H0/H1 vs ripser/gudhi, bottleneck/Wasserstein vs gudhi/POT, shapes with known
                                       topology (circle, two circles, figure eight, sphere, torus, noise), false-positive
                                       rate of 'significant H1' on noise, stability theorem, landscape norm vs signal
  tda_synth_regime    synthetic=True   factor model whose correlation (or volatility only) changes at a known date:
                                       landscape-norm detection delay vs mean-correlation / lambda_1 / volatility
  tda_real_regime     synthetic=False  rolling-window H1 landscape norms of daily returns of 6 Fama-French 5x5 portfolios
                                       (and 8 industries) vs drawdown onsets, VIX, volatility, lambda_1

REAL DATA NOTES.  Data: Kenneth French library daily value-weighted portfolios (25 size/BM, 48 industries), daily market
factors (Mkt-RF + RF = total US market return), FRED VIXCLS (from 1990).  Crisis labels are DERIVED from the cumulative
market return (peak-to-trough drawdown >= 10% / 20%); nothing is typed by hand.  Features at window end t use only data
<= t; labels look forward (onset of a drawdown within the next 60 trading days).  Leakage risks: (i) drawdown ONSET is the
preceding peak date and is only known ex post -- it is used only as a label; (ii) overlapping labels (60 days) inflate
the autocorrelation of the evaluation, handled by block bootstrap; (iii) the choices of assets, window and horizon were
fixed before looking at results, but 48 TDA specifications were scored in total (counted in the record).
UNVERIFIED: the claim (Gidea & Katz, 2018 and follow-ups) that landscape norms rise before crashes and before the VIX
reacts: not checked against the paper here; it is tested below and the outcome is whatever the data say.

Usage:  PYTHONPATH=. python benchmarks/phase4_tda.py [--quick]
"""

from __future__ import annotations

import argparse
import math
import os
import time
import zlib

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
from scipy.stats import rankdata, spearmanr  # noqa: E402

from axiom.core.provenance import Provenance  # noqa: E402
from axiom.core.registry import record_run  # noqa: E402
from axiom.data import fred, french  # noqa: E402
from axiom.data.store import provenance_for  # noqa: E402
from axiom.tda import persistence as P  # noqa: E402

BASE_SEED = 20261123
HORIZON = 60  # trading days: "a drawdown begins within the next 60 trading days"
STEP = 5  # window step (trading days)


def PROV(seed, note=""):
    return Provenance(synthetic=True, source="AXIOM simulators (numpy/scipy), ripser/gudhi/POT as cross-checks", seed=seed, note=note)


def _rng(*key) -> np.random.Generator:
    return np.random.default_rng([BASE_SEED, *key])


def _r(x, nd=6):
    """Round to ``nd`` significant figures (keeps JSON records small); non-finite values become None."""
    a = np.asarray(x, float)
    f = np.vectorize(lambda v: float(f"{v:.{nd}g}") if np.isfinite(v) else None, otypes=[object])
    out = f(a)
    return out.tolist() if a.ndim else out.item()


def _h(*key) -> int:
    """Stable (process-independent) small integer from a key, for seeding."""
    return zlib.crc32(repr(key).encode()) % 100_000


def _top(dgm, k=4):
    life = np.sort(P.lifetimes(dgm))[::-1][:k]
    return [float(v) for v in np.concatenate([life, np.zeros(k - len(life))])]


# ===================================================================================================== 1. validation
def tda_validation(quick: bool):
    t0 = time.time()
    g = _rng(1)
    # ---- (a) own engines vs ripser and gudhi
    N = 8 if quick else 40
    err = {"h0_ripser": 0.0, "h0_gudhi": 0.0, "h1_ripser": 0.0, "h1_gudhi": 0.0, "mst_vs_scipy": 0.0}
    counts_equal, n_h1 = True, 0
    from scipy.sparse.csgraph import minimum_spanning_tree

    for _ in range(N):
        n, d = int(g.integers(18, 31)), int(g.integers(2, 6))
        X = g.standard_normal((n, d))
        D = P.pairwise_distances(X)
        own, rip, gud = P.own_diagrams(D), P.ripser_diagrams(D, distance_matrix=True), P.gudhi_diagrams(D)
        for k, tag in ((0, "h0"), (1, "h1")):
            counts_equal &= len(own[k]) == len(rip[k]) == len(gud[k])
            if len(own[k]) == len(rip[k]):
                err[f"{tag}_ripser"] = max(err[f"{tag}_ripser"], float(np.abs(P.sort_diagram(own[k]) - P.sort_diagram(rip[k])).max(initial=0)))
            if len(own[k]) == len(gud[k]):
                err[f"{tag}_gudhi"] = max(err[f"{tag}_gudhi"], float(np.abs(P.sort_diagram(own[k]) - P.sort_diagram(gud[k])).max(initial=0)))
        n_h1 += len(own[1])
        err["mst_vs_scipy"] = max(err["mst_vs_scipy"], float(np.abs(np.sort(P.mst_edges(D)) - np.sort(minimum_spanning_tree(D).data)).max()))
    # distances vs gudhi / POT
    import gudhi
    from gudhi.wasserstein import wasserstein_distance as gw

    dist_err = {"bottleneck": 0.0, "w1": 0.0, "w2": 0.0}
    for _ in range(N):
        a = P.ripser_diagrams(g.standard_normal((30, 3)), 1)[1]
        b = P.ripser_diagrams(g.standard_normal((30, 3)), 1)[1]
        dist_err["bottleneck"] = max(dist_err["bottleneck"], abs(P.bottleneck_distance(a, b) - gudhi.bottleneck_distance(a, b)))
        dist_err["w1"] = max(dist_err["w1"], abs(P.wasserstein_distance(a, b, 1) - gw(a, b, order=1, internal_p=np.inf)))
        dist_err["w2"] = max(dist_err["w2"], abs(P.wasserstein_distance(a, b, 2) - gw(a, b, order=2, internal_p=np.inf)))
    crosscheck = {"n_clouds": N, "n_h1_classes_compared": n_h1, "diagram_counts_equal": bool(counts_equal),
                  "max_abs_diff": err, "distance_max_abs_diff": dist_err}

    # ---- (b) shapes with known topology
    n_c = 150 if quick else 200
    box_null_reps = 20 if quick else 100

    def box_sampler(X):
        lo, hi = X.min(axis=0), X.max(axis=0)
        return lambda gg: gg.uniform(lo, hi, size=X.shape)

    shapes = {
        "circle": (P.circle(n_c, 1.0, 0.0, _rng(2)), 1, 0, 0),
        "two_circles": (P.two_circles(n_c, 1.0, 4.0, 0.0, _rng(3)), 2, 0, 0),
        "figure_eight": (P.figure_eight(n_c, 1.0, 0.0, _rng(4)), 2, 0, 0),
        "noise": (_rng(5).uniform(-1, 1, (n_c, 2)), 0, 0, 0),
        "sphere": (P.sphere(120 if quick else 150, 1.0, 0.0, _rng(6)), 0, 1, 0),
        "torus": (P.torus(300 if quick else 400, 2.0, 1.0, 0.0, _rng(7)), 2, 1, 0),
    }
    shape_out, gallery = {}, {}
    for name, (X, exp_h1, exp_h2, _) in shapes.items():
        maxdim = 2 if X.shape[1] == 3 else 1
        thresh = 2.5 if name == "torus" else np.inf
        dg = P.ripser_diagrams(X, maxdim=maxdim, thresh=thresh)
        reps_n = box_null_reps if X.shape[1] == 2 else (20 if quick else 60)
        thr1, _ = P.null_max_lifetime(box_sampler(X), reps_n, 0.05, _rng(8, _h(name)), dim=1)
        l1, l2 = _top(dg[1]), (_top(dg[2]) if maxdim == 2 else None)
        h0 = np.sort(dg[0][:, 1])[::-1]
        shape_out[name] = {
            "n": len(X), "expected_h1": exp_h1, "expected_h2": exp_h2 if maxdim == 2 else None,
            "h1_top_lifetimes": l1, "h2_top_lifetimes": l2, "h1_null_threshold_alpha05": thr1,
            "h1_significant": P.count_significant(dg[1], thr1),
            "h2_dominance_ratio": (l2[0] / l2[1] if (l2 and l2[1] > 0) else None),
            "h0_top_deaths": [float(v) for v in h0[:3]],
        }
        gallery[name] = {"points": _r(X[:, :3] if X.shape[1] > 2 else X), "dgm0": _r(dg[0]), "dgm1": _r(dg[1]),
                         "dgm2": _r(dg[2]) if maxdim == 2 else None}

    # ---- (c) circle lifetime scales with radius
    radii = [0.5, 1.0, 2.0, 4.0]
    circ_scale = []
    for r in radii:
        X = P.circle(300, r, 0.0, _rng(9))
        h1 = P.ripser_diagrams(X, 1)[1]
        i = int(np.argmax(P.lifetimes(h1)))
        circ_scale.append({"r": r, "lifetime": float(P.lifetimes(h1)[i]), "birth": float(h1[i, 0]), "death": float(h1[i, 1]),
                           "lifetime_over_r": float(P.lifetimes(h1)[i] / r), "death_over_sqrt3_r": float(h1[i, 1] / (math.sqrt(3) * r)),
                           "n_classes": int(len(h1))})

    # ---- (d) false positives of 'significant H1' on noise
    n_noise, reps_cal, reps_test = 100, (80 if quick else 300), (150 if quick else 500)
    fp = {}
    for nm, samp in (("uniform_square", lambda gg: gg.uniform(size=(n_noise, 2))), ("gaussian_2d", lambda gg: gg.standard_normal((n_noise, 2))),
                     ("gaussian_6d", lambda gg: gg.standard_normal((n_noise, 6)))):
        thr, mx = P.null_max_lifetime(samp, reps_cal, 0.05, _rng(10, len(nm)))
        gg = _rng(11, len(nm))
        diam_rel, cnt = [], []
        for _ in range(reps_test):
            X = samp(gg)
            dg1 = P.ripser_diagrams(X, 1)[1]
            cnt.append(P.count_significant(dg1, thr))
            life = P.lifetimes(dg1)
            diam_rel.append((life.max() if len(life) else 0.0) / P.pairwise_distances(X).max())
        diam_rel = np.array(diam_rel)
        fp[nm] = {"n": n_noise, "calibration_alpha": 0.05, "calibration_reps": reps_cal, "test_reps": reps_test, "threshold": thr,
                  "fp_rate_calibrated": float(np.mean(np.array(cnt) > 0)),
                  "fp_rate_se": float(math.sqrt(0.05 * 0.95 / reps_test)),
                  "mean_n_significant": float(np.mean(cnt)),
                  "naive_fp_rate_life_gt_10pct_diameter": float(np.mean(diam_rel > 0.10)),
                  "naive_fp_rate_life_gt_5pct_diameter": float(np.mean(diam_rel > 0.05)),
                  "mean_max_lifetime_over_diameter": float(diam_rel.mean())}

    # ---- (e) stability theorem
    stab = []
    reps_s = 6 if quick else 20
    bases = {"noisy_circle": P.circle(60, 1.0, 0.05, _rng(12)), "gaussian_cloud": _rng(13).standard_normal((60, 3))}
    for nm, X in bases.items():
        gg = _rng(14, len(nm))
        a = P.ripser_diagrams(X, 1)
        for eps in (0.005, 0.01, 0.02, 0.05, 0.1, 0.2):
            for _ in range(reps_s):
                dxy = gg.standard_normal(X.shape)
                dxy *= eps * gg.uniform(0.1, 1.0, (len(X), 1)) / np.linalg.norm(dxy, axis=1, keepdims=True)
                delta = float(np.linalg.norm(dxy, axis=1).max())
                b = P.ripser_diagrams(X + dxy, 1)
                stab.append({"cloud": nm, "delta": delta, "bn_h0": P.bottleneck_distance(a[0], b[0]),
                             "bn_h1": P.bottleneck_distance(a[1], b[1]), "w1_h1": P.wasserstein_distance(a[1], b[1], 1)})
    ratios = [max(s["bn_h0"], s["bn_h1"]) / (2 * s["delta"]) for s in stab]
    stability = {"points": stab, "max_ratio_bottleneck_over_2delta": float(max(ratios)), "n_violations": int(sum(r > 1 + 1e-12 for r in ratios))}

    # ---- (f) landscape norm vs signal strength
    sig_grid = [0.6, 0.4, 0.25, 0.15, 0.08, 0.03]
    reps_l = 10 if quick else 40
    gg = _rng(15)
    land = []
    for s in sig_grid:
        v = np.array([[P.landscape_norm(dg, 1), P.landscape_norm(dg, 2), P.total_persistence(dg)]
                      for dg in (P.ripser_diagrams(P.circle(80, 1.0, s, gg), 1)[1] for _ in range(reps_l))])
        land.append({"noise_sd": s, "L1_mean": float(v[:, 0].mean()), "L1_se": float(v[:, 0].std(ddof=1) / math.sqrt(reps_l)),
                     "L2_mean": float(v[:, 1].mean()), "L2_se": float(v[:, 1].std(ddof=1) / math.sqrt(reps_l)),
                     "total_persistence_mean": float(v[:, 2].mean())})
    land_noise = np.array([[P.landscape_norm(dg, 1), P.landscape_norm(dg, 2)] for dg in
                           (P.ripser_diagrams(gg.standard_normal((80, 2)) * 0.7, 1)[1] for _ in range(reps_l))]).mean(axis=0)
    metrics = {"crosscheck": crosscheck, "shapes": shape_out, "circle_radius_scaling": circ_scale, "false_positive": fp, "stability": stability,
               "landscape_vs_signal": land, "pure_noise_landscape_L1_L2": [float(land_noise[0]), float(land_noise[1])], "gallery": gallery,
               "runtime_s": time.time() - t0}
    cfg = {"quick": quick, "n_shape": n_c, "box_null_reps": box_null_reps, "noise_n": n_noise, "stability_reps": reps_s,
           "landscape_reps": reps_l, "filtration": "Vietoris-Rips, Euclidean distance (parameter = diameter)"}
    return record_run("tda_validation" + ("_quick" if quick else ""), cfg, metrics, PROV(BASE_SEED, "known-topology validation"))


# ===================================================================================================== 2. synthetic regime
def _factor_returns(rng, T, T0, k, beta0, beta1, vol0, vol1):
    """r_t = vol_t * (beta_t f_t + sqrt(1-beta_t^2) e_t): unit-variance assets, one common factor, loading beta_t and a
    common volatility multiplier vol_t that switch at T0 (correlation-only change: vol const; vol-only: beta const)."""
    f, e = rng.standard_normal((T, 1)), rng.standard_normal((T, k))
    beta = np.where(np.arange(T) < T0, beta0, beta1)[:, None]
    vol = np.where(np.arange(T) < T0, vol0, vol1)[:, None]
    return vol * (beta * f + np.sqrt(1 - beta**2) * e)


def _window_table(R, w, step):
    rows = []
    for end, W in P.window_clouds(R, w, step):
        f = P.tda_features(W, standardise=True)
        raw = P.tda_features(W, standardise=False)
        c = P.corr_features(W)
        rows.append((end, f["h1_L1"], f["h1_L2"], f["h0_total"], raw["h1_L2"], c["mean_corr"], c["lambda1"], float(np.mean(W.std(axis=0, ddof=1)))))
    return np.array(rows)


SYN_FEATS = ["h1_L1", "h1_L2", "h0_total", "h1_L2_rawcloud", "mean_corr", "lambda1", "rv"]


def tda_synth_regime(quick: bool):
    t0 = time.time()
    T, T0, k, w, step = (700, 350, 6, 50, 5) if quick else (1000, 500, 6, 50, 5)
    R, R0 = (6, 12) if quick else (20, 40)  # replications per change scenario / for the no-change calibration scenario
    calib_end = T0 - 200  # windows ending <= this give mu, sd of each replication; (calib_end, T0) is the false-alarm stretch
    scen = {
        "corr_change": dict(beta0=0.3, beta1=0.8, vol0=1.0, vol1=1.0),
        "vol_change_only": dict(beta0=0.5, beta1=0.5, vol0=1.0, vol1=2.5),
        "no_change": dict(beta0=0.5, beta1=0.5, vol0=1.0, vol1=1.0),
    }
    reps = {"corr_change": R, "vol_change_only": R, "no_change": R0}
    Zs, ends = {}, None
    for si, (sn, sp) in enumerate(scen.items()):
        tabs = np.array([_window_table(_factor_returns(_rng(20, si, r), T, T0, k, **sp), w, step) for r in range(reps[sn])])
        ends = tabs[0, :, 0].astype(int)
        cal = ends <= calib_end
        Zs[sn] = {}
        for fi, fname in enumerate(SYN_FEATS):
            F = tabs[:, :, 1 + fi]
            Zs[sn][fname] = (F - F[:, cal].mean(axis=1, keepdims=True)) / F[:, cal].std(axis=1, ddof=1, keepdims=True)
    ends2 = ends[1:]
    mon = ends2 > calib_end

    def pair_stat(Z):  # |z| of the weaker of two consecutive windows: exceeds c <=> 2 consecutive alarms at level c
        return np.minimum(np.abs(Z[:, 1:]), np.abs(Z[:, :-1]))

    # alarm level c_f: 95th percentile of the monitoring-period maximum of pair_stat under NO change (own replications,
    # separate seeds from the change scenarios): family-wise 5% false-alarm rate over the whole monitoring stretch.
    crit = {f: float(np.quantile(pair_stat(Zs["no_change"][f])[:, mon].max(axis=1), 0.95)) for f in SYN_FEATS}
    out, mean_z_path = {}, {}
    steady = ends - w + 1 >= T0 + 50  # windows entirely post-change and 50 days past it
    for sn in scen:
        res = {}
        for fname in SYN_FEATS:
            Z = Zs[sn][fname]
            ps = pair_stat(Z)
            n = Z.shape[0]
            fa = (ps[:, (ends2 > calib_end) & (ends2 < T0)] > crit[fname]).any(axis=1) if sn != "no_change" else (ps[:, mon] > crit[fname]).any(axis=1)
            delays = []
            for i in range(n):
                idx = np.where((ps[i] > crit[fname]) & (ends2 >= T0))[0]
                if len(idx):
                    delays.append(int(ends2[idx[0]] - T0))
            res[fname] = {
                "alarm_level_z": crit[fname], "false_alarm_rate": float(np.mean(fa)), "n_reps": n,
                "detection_rate": len(delays) / n, "median_delay_days": (float(np.median(delays)) if delays else None), "delays_days": delays,
                "steady_state_mean_z": float(Z[:, steady].mean()), "steady_state_mean_z_se": float(Z[:, steady].mean(axis=1).std(ddof=1) / math.sqrt(n)),
            }
            mean_z_path.setdefault(sn, {})[fname] = _r(Z.mean(axis=0))
        out[sn] = res
        mean_z_path[sn]["ends"] = ends.tolist()
    metrics = {"scenarios": out, "mean_z_path": mean_z_path, "features": SYN_FEATS, "elapsed_s": time.time() - t0}
    cfg = {"quick": quick, "T": T, "T0": T0, "n_assets": k, "window": w, "step": step, "replications": reps, "calibration_windows_end_le": calib_end,
           "alarm_rule": "two consecutive windows with |z| above the feature's level c_f (95% quantile of the monitoring-period max under no change), "
                         "z vs the replication's own calibration windows; two-sided",
           "scenarios": scen, "note": "unit-variance assets; corr 0.09->0.64 in corr_change; volatility x2.5 in vol_change_only; "
                                      "h1_L2_rawcloud = same L2 norm WITHOUT within-window standardisation"}
    return record_run("tda_synth_regime" + ("_quick" if quick else ""), cfg, metrics, PROV(BASE_SEED, "factor-model regime change"))


# ===================================================================================================== 3. real data
PORTS6 = ["SMALL LoBM", "SMALL HiBM", "ME3 BM3", "ME4 BM2", "BIG LoBM", "BIG HiBM"]
IND8 = ["Food", "Oil", "Util", "Telcm", "Banks", "Chems", "Steel", "Autos"]


def drawdown_episodes(wealth: np.ndarray, thr: float) -> list[dict]:
    """Drawdown episodes with peak-to-trough decline >= thr, derived from a wealth index.  One episode per running peak:
    onset = date of the peak, trigger = first day the decline reaches thr, trough = lowest point before a new high."""
    eps, peak, flagged = [], 0, False
    cur = None
    for t in range(len(wealth)):
        if wealth[t] >= wealth[peak]:
            if cur is not None:
                cur["recovery"] = t
                eps.append(cur)
                cur = None
            peak, flagged = t, False
            continue
        if not flagged and wealth[t] / wealth[peak] - 1 <= -thr:
            flagged, cur = True, {"onset": peak, "trigger": t, "trough": t, "depth": wealth[t] / wealth[peak] - 1, "recovery": None}
        if cur is not None and wealth[t] / wealth[peak] - 1 < cur["depth"]:
            cur["depth"], cur["trough"] = wealth[t] / wealth[peak] - 1, t
    if cur is not None:
        eps.append(cur)
    return eps


def auc_score(score: np.ndarray, y: np.ndarray) -> float:
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def block_boot_auc(score, y, rng, B, block):
    n = len(y)
    nb = math.ceil(n / block)
    out = np.empty(B)
    for b in range(B):
        starts = rng.integers(0, n - block + 1, nb)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n]
        out[b] = auc_score(score[idx], y[idx])
    return out


def logit_fit(X, y, ridge=1e-3, iters=25):
    Xb = np.column_stack([np.ones(len(X)), X])
    b = np.zeros(Xb.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(Xb @ b, -30, 30)))
        W = p * (1 - p) + 1e-9
        H = Xb.T @ (Xb * W[:, None]) + ridge * np.eye(len(b))
        step = np.linalg.solve(H, Xb.T @ (y - p) - ridge * b)
        b = b + step
        if np.abs(step).max() < 1e-8:
            break
    return b


def expanding_logit_oos(X, y, eval_start, h, refit_every):
    """Expanding-window out-of-sample logistic predictions.  At each refit time i0 the model is trained on windows j <= i0-h
    (label of window j looks h windows ahead, so the label must be fully observed at i0: purge) with training-set
    standardisation; windows i0 .. i0+refit_every-1 are predicted.  X: n x p (no NaN rows inside the eval range)."""
    n = len(y)
    pred = np.full(n, np.nan)
    i0 = eval_start
    while i0 < n:
        tr = np.arange(0, i0 - h + 1)
        tr = tr[np.isfinite(X[tr]).all(axis=1) & np.isfinite(y[tr])]
        blk = np.arange(i0, min(n, i0 + refit_every))
        if y[tr].sum() >= 5 and (len(tr) - y[tr].sum()) >= 5:
            mu, sd = X[tr].mean(axis=0), X[tr].std(axis=0)
            sd = np.where(sd > 0, sd, 1)
            b = logit_fit((X[tr] - mu) / sd, y[tr])
            Xt = (X[blk] - mu) / sd
            pred[blk] = np.column_stack([np.ones(len(blk)), Xt]) @ b
        i0 += refit_every
    return pred


def trailing_z(x: np.ndarray, m: int) -> np.ndarray:
    """z-score of x_j against the m PREVIOUS values (strictly past; needs all m finite)."""
    z = np.full(len(x), np.nan)
    for j in range(m, len(x)):
        h = x[j - m : j]
        if np.isfinite(h).all() and h.std() > 0:
            z[j] = (x[j] - h.mean()) / h.std()
    return z


def tda_real_regime(quick: bool):
    t0 = time.time()
    ports = french.daily_table("25_Portfolios_5x5_Daily")
    inds = french.daily_table("48_Industry_Portfolios_daily")
    fac = french.daily_factors()
    vix = fred.series("VIXCLS")
    usrec = fred.series("USREC")
    ds = ["french_25_Portfolios_5x5_Daily.zip", "french_48_Industry_Portfolios_daily.zip", "french_F-F_Research_Data_Factors_daily.zip",
          "fred_VIXCLS.csv", "fred_USREC.csv"]
    prov = provenance_for(ds, note="daily value-weighted portfolio returns, market factors, VIX; windows/labels derived in code")

    idx = fac.index.intersection(ports.index).intersection(inds.index)
    if quick:
        idx = idx[idx >= "1985-01-01"]  # smoke run only: post-1985 subsample (fewer windows)
    mkt = ((fac.loc[idx, "Mkt-RF"] + fac.loc[idx, "RF"]) / 100.0).to_numpy()
    wealth = np.cumprod(1 + mkt)
    dates = idx
    T = len(idx)
    sets = {"ports6": ports.loc[idx, PORTS6].to_numpy(), "ind8": inds.loc[idx, IND8].to_numpy()}
    n_nan = {k: int(np.isnan(v).any(axis=1).sum()) for k, v in sets.items()}
    wins = [50, 100]
    ends = np.arange(max(wins) - 1, T, STEP)
    if quick:
        ends = ends[::2]

    feats: dict[str, np.ndarray] = {}
    for sname, A in sets.items():
        for w in wins:
            cols = {k: np.full(len(ends), np.nan) for k in ["h1_L1", "h1_L2", "h0_total", "lambda1", "mean_corr"]}
            for i, e in enumerate(ends):
                W = A[e - w + 1 : e + 1]
                if np.isnan(W).any():
                    continue
                f, c = P.tda_features(W), P.corr_features(W)
                for kk in ("h1_L1", "h1_L2", "h0_total"):
                    cols[kk][i] = f[kk]
                cols["lambda1"][i], cols["mean_corr"][i] = c["lambda1"], c["mean_corr"]
            for kk, v in cols.items():
                feats[f"{sname}_w{w}_{kk}"] = v
    for w in wins:
        feats[f"w{w}_rv"] = np.array([np.std(mkt[e - w + 1 : e + 1], ddof=1) * math.sqrt(252) for e in ends])
    wend_dates = dates[ends]
    vix_clean = vix.dropna()
    feats["vix"] = vix_clean.reindex(vix_clean.index.union(wend_dates)).ffill().reindex(wend_dates).to_numpy().copy()  # as-of last obs
    feats["vix"][wend_dates < vix_clean.index[0]] = np.nan
    t_feat = time.time() - t0

    # ---- labels derived from the data
    eps = {f"{int(th * 100)}": drawdown_episodes(wealth, th) for th in (0.10, 0.20)}
    run_max = np.maximum.accumulate(wealth)
    dd_now = wealth / run_max - 1
    n_w = len(ends)
    label_obs = ends + HORIZON < T  # label observable
    labels = {}
    for nm, th in (("dd10", "10"), ("dd20", "20")):
        onset = np.zeros(T, bool)
        onset[[e["onset"] for e in eps[th]]] = True
        cs = np.concatenate([[0], np.cumsum(onset)])
        y = (cs[np.minimum(ends + HORIZON, T - 1) + 1] - cs[ends + 1]) > 0  # an onset in (end, end+60]
        labels[nm] = np.where(label_obs, y.astype(float), np.nan)
    not_in_dd = dd_now[ends] > -0.10  # observable at t: not already in a 10% drawdown
    label_defs = {
        "dd10_all": (labels["dd10"], np.ones(n_w, bool)),
        "dd10_not_in_drawdown": (labels["dd10"], not_in_dd),
        "dd20_all": (labels["dd20"], np.ones(n_w, bool)),
        "dd20_not_in_drawdown": (labels["dd20"], not_in_dd),
    }

    periods = {"1950+": dates[ends] >= "1950-01-01", "1990+": dates[ends] >= "1990-01-01"}
    if quick:
        periods = {"1990+": dates[ends] >= "1990-01-01"}
    boot_B = 100 if quick else 200
    block = 24  # windows (= 120 trading days): longer than the 60-day label overlap
    tda_specs = [f"{s}_w{w}_{f}" for s in sets for w in wins for f in ("h1_L1", "h1_L2", "h0_total")]
    base_specs = [f"{s}_w{w}_{f}" for s in sets for w in wins for f in ("lambda1", "mean_corr")] + [f"w{w}_rv" for w in wins] + ["vix"]
    auc_tab = {}
    for ld, (y_all, msk) in label_defs.items():
        for pn, pm in periods.items():
            m = msk & pm & np.isfinite(y_all)
            y = y_all[m]
            base_rate = float(y.mean()) if m.sum() else float("nan")
            for sp in tda_specs + base_specs:
                s = feats[sp][m]
                ok = np.isfinite(s)
                if ok.sum() < 200 or y[ok].sum() < 5:
                    continue
                a = auc_score(s[ok], y[ok])
                bs = block_boot_auc(s[ok], y[ok], _rng(30, _h(ld, pn, sp)), boot_B, block)
                auc_tab[f"{ld}|{pn}|{sp}"] = {"auc": a, "ci95": [float(np.nanquantile(bs, 0.025)), float(np.nanquantile(bs, 0.975))],
                                              "n": int(ok.sum()), "n_pos": int(y[ok].sum()), "base_rate": base_rate,
                                              "is_tda": sp in tda_specs}

    # ---- expanding-window logistic: does TDA add to volatility / (volatility, lambda_1, mean corr)?
    h = HORIZON // STEP
    oos_start = int(np.searchsorted(dates[ends], np.datetime64("1950-01-01"))) if not quick else int(0.4 * n_w)
    y10 = labels["dd10"]

    def logf(name):
        return np.log(feats[name])

    inc = {}
    primary = ["ports6_w50_h1_L1", "ports6_w50_h1_L2"]
    n_perm = 60 if quick else 200
    for tname in primary:
        sname, wtag = tname.split("_")[0], tname.split("_")[1]
        rv = logf(f"{wtag}_rv")
        l1, mc = np.log(feats[f"{sname}_{wtag}_lambda1"]), feats[f"{sname}_{wtag}_mean_corr"]
        tda = np.log(feats[tname])
        for bname, Xb in (("rv", np.column_stack([rv])), ("rv+lambda1+mean_corr", np.column_stack([rv, l1, mc]))):
            okr = np.isfinite(np.column_stack([Xb, tda])).all(axis=1)
            Xb_, tda_, y_ = Xb.copy(), tda.copy(), y10.copy()
            Xb_[~okr], tda_[~okr] = np.nan, np.nan
            evalm = np.arange(len(y_)) >= oos_start
            evalm &= okr & np.isfinite(y_)

            def oos_auc(Xmat, evalm=evalm, y_=y_):
                pr = expanding_logit_oos(Xmat, y_, oos_start, h, 50)
                mm = evalm & np.isfinite(pr)
                return auc_score(pr[mm], y_[mm].astype(int)), pr

            a_base, pr_base = oos_auc(Xb_)
            a_full, pr_full = oos_auc(np.column_stack([Xb_, tda_]))
            # null: TDA = fitted(baseline) + circularly shifted residual (keeps autocorrelation; removes link to the label)
            A = np.column_stack([np.ones(okr.sum()), Xb[okr], Xb[okr] ** 2])
            coef = np.linalg.lstsq(A, tda[okr], rcond=None)[0]
            fit = np.full(len(tda), np.nan)
            fit[okr] = A @ coef
            res = tda - fit
            r_ok = res[okr]
            gain_null = []
            gp = _rng(31, len(tname), len(bname))
            for _ in range(n_perm):
                sh = int(gp.integers(h * 5, len(r_ok) - h * 5))
                tp = np.full(len(tda), np.nan)
                tp[okr] = fit[okr] + np.roll(r_ok, sh)
                gain_null.append(oos_auc(np.column_stack([Xb_, tp]))[0] - a_base)
            gain = a_full - a_base
            inc[f"{tname}|{bname}"] = {"oos_start": str(dates[ends][oos_start].date()), "auc_baseline": a_base, "auc_with_tda": a_full,
                                       "auc_gain": gain, "perm_p": float((1 + np.sum(np.array(gain_null) >= gain)) / (1 + n_perm)),
                                       "null_gain_mean": float(np.mean(gain_null)), "null_gain_q95": float(np.quantile(gain_null, 0.95)), "n_perm": n_perm}

    # ---- event study around drawdown onsets (trailing-z features, strictly past normalisation)
    m_z = 50  # windows (250 days)
    zser = {nm: trailing_z(feats[nm], m_z) for nm in ["ports6_w50_h1_L1", "ports6_w50_h1_L2", "ports6_w50_lambda1", "ports6_w50_mean_corr", "w50_rv", "vix"]}
    K = 24
    event = {}
    for th, el in eps.items():
        pos_list = []
        for e in el:
            pos = int(np.searchsorted(ends, e["onset"], side="right") - 1)
            if pos >= m_z and pos + K < n_w:
                pos_list.append(pos)
        event[th] = {"n_events_total": len(el), "n_events_used": len(pos_list), "onset_dates": [str(dates[e["onset"]].date()) for e in el],
                     "depth": [float(e["depth"]) for e in el], "offsets_days": [k * STEP for k in range(-K, K + 1)], "series": {}}
        for nm, z in zser.items():
            M = np.array([[z[p + k] for k in range(-K, K + 1)] for p in pos_list]) if pos_list else np.zeros((0, 2 * K + 1))
            ok_ev = np.isfinite(M).all(axis=1)  # require complete path (VIX: post-1990 events only)
            M = M[ok_ev]
            if len(M) >= 3:
                gb = _rng(32, len(nm), int(th))
                bm = np.array([M[gb.integers(0, len(M), len(M))].mean(axis=0) for _ in range(1000)])
                event[th]["series"][nm] = {"n": int(len(M)), "mean": _r(M.mean(axis=0)), "lo": _r(np.quantile(bm, 0.025, axis=0)), "hi": _r(np.quantile(bm, 0.975, axis=0))}
            else:
                event[th]["series"][nm] = {"n": int(len(M)), "mean": None}

    # ---- lead-lag cross-correlations of 20-day log changes (post-1990 where VIX exists)
    lag_grid = list(range(-12, 13))

    def dlog(x, d=4):
        v = np.log(x)
        o = np.full(len(v), np.nan)
        o[d:] = v[d:] - v[:-d]
        return o

    d_tda, d_l1, d_rv, d_vix = dlog(feats["ports6_w50_h1_L2"]), dlog(feats["ports6_w50_lambda1"]), dlog(feats["w50_rv"]), dlog(feats["vix"])
    post = dates[ends] >= "1990-03-01"
    leadlag = {}
    for nm, other in (("vix", d_vix), ("rv", d_rv), ("lambda1", d_l1)):
        res = {}
        cc, lo, hi = [], [], []
        gb = _rng(33, len(nm))
        for lag in lag_grid:  # corr(d_tda[j], other[j+lag]); lag>0: TDA leads
            xa = d_tda[post]
            xb = np.roll(other[post], -lag)
            valid = np.ones(post.sum(), bool)
            if lag > 0:
                valid[-lag:] = False
            elif lag < 0:
                valid[:-lag] = False
            valid &= np.isfinite(xa) & np.isfinite(xb)
            a, b = xa[valid], xb[valid]
            cc.append(float(np.corrcoef(a, b)[0, 1]))
            bs = []
            nb = math.ceil(len(a) / block)
            for _ in range(200 if not quick else 60):
                st = gb.integers(0, len(a) - block + 1, nb)
                ii = (st[:, None] + np.arange(block)[None, :]).ravel()[: len(a)]
                bs.append(np.corrcoef(a[ii], b[ii])[0, 1])
            lo.append(float(np.quantile(bs, 0.025)))
            hi.append(float(np.quantile(bs, 0.975)))
        res = {"lags_days": [l_ * STEP for l_ in lag_grid], "corr": cc, "lo": lo, "hi": hi, "n": int(post.sum())}
        leadlag[nm] = res
    spearman_levels = {}
    okp = post & np.isfinite(feats["ports6_w50_h1_L2"]) & np.isfinite(feats["vix"])
    for nm in ["vix", "w50_rv", "ports6_w50_lambda1", "ports6_w50_mean_corr"]:
        okk = okp & np.isfinite(feats[nm])
        spearman_levels[nm] = float(spearmanr(feats["ports6_w50_h1_L2"][okk], feats[nm][okk])[0])
    full_ok = np.isfinite(feats["ports6_w50_h1_L2"])
    spearman_full = {nm: float(spearmanr(feats["ports6_w50_h1_L2"][full_ok & np.isfinite(feats[nm])], feats[nm][full_ok & np.isfinite(feats[nm])])[0])
                     for nm in ["w50_rv", "ports6_w50_lambda1", "ports6_w50_mean_corr"]}

    series = {"dates": [str(d.date()) for d in wend_dates], "wealth_at_end": _r(wealth[ends]), "dd_now": _r(dd_now[ends])}
    for nm in ["ports6_w50_h1_L1", "ports6_w50_h1_L2", "ports6_w50_h0_total", "ports6_w50_lambda1", "ports6_w50_mean_corr", "w50_rv", "vix"]:
        series[nm] = _r(feats[nm])
    series["label_dd10"] = _r(labels["dd10"])
    series["label_dd20"] = _r(labels["dd20"])
    usr = usrec.reindex(wend_dates, method="ffill").to_numpy()
    series["usrec"] = [None if not np.isfinite(v) else int(v) for v in usr]
    episodes_out = {th: [{"onset": str(dates[e["onset"]].date()), "trigger": str(dates[e["trigger"]].date()), "trough": str(dates[e["trough"]].date()),
                          "depth": float(e["depth"]), "recovery": (None if e["recovery"] is None else str(dates[e["recovery"]].date()))} for e in el]
                    for th, el in eps.items()}
    n_specs = len(tda_specs) * len(label_defs)
    metrics = {
        "series": series, "episodes": episodes_out, "auc": auc_tab, "incremental_logit": inc, "event_study": event, "leadlag": leadlag,
        "spearman_levels_post1990": spearman_levels, "spearman_levels_full": spearman_full,
        "n_windows": int(n_w), "n_windows_with_tda_ports6_w50": int(np.isfinite(feats["ports6_w50_h1_L2"]).sum()),
        "base_rate_dd10_all": float(np.nanmean(labels["dd10"])), "base_rate_dd20_all": float(np.nanmean(labels["dd20"])),
        "n_tda_specifications_scored": n_specs, "tda_specs": tda_specs, "label_variants": list(label_defs), "periods": list(periods),
        "primary_specs_declared_before_results": primary,
        "n_days_with_nan_in_set": n_nan, "feature_runtime_s": t_feat, "runtime_s": time.time() - t0,
    }
    cfg = {"quick": quick, "sample_start": str(dates[0].date()), "sample_end": str(dates[-1].date()), "n_days": int(T),
           "assets": {"ports6": PORTS6, "ind8": IND8}, "windows": wins, "step_days": STEP, "horizon_days": HORIZON, "drawdown_thresholds": [0.10, 0.20],
           "standardisation": "z-score of each series inside the window; point cloud = the w days in R^k; Rips H1/H0 via ripser (own engines cross-checked in tda_validation)",
           "windows_with_nan_are_skipped": True, "vix_alignment": "as-of last non-NaN VIXCLS on or before the window end (no fill beyond that)",
           "label": "an onset (date of the pre-drawdown peak of the market wealth index Mkt-RF+RF) in (t, t+60]; 'not_in_drawdown' excludes windows with current drawdown <= -10%",
           "auc": f"higher score = higher risk (fixed a priori); moving-block bootstrap, block={block} windows, B={boot_B}",
           "logit": f"expanding window, refit every 50 windows (250 days), labels purged {h} windows, OOS from {oos_start}; null = circular shift of the TDA residual after regressing on baseline",
           "trailing_z_windows": m_z, "n_tda_specifications_scored": n_specs,
           "leakage": "features use data <= t; label horizon looks forward; onsets are ex post peak dates; see module docstring",
           "unverified_claim": "Gidea-Katz: TDA norms rise before crashes and before VIX (UNVERIFIED, tested here)"}
    return record_run("tda_real_regime" + ("_quick" if quick else ""), cfg, metrics, prov)


def run(quick: bool) -> list[dict]:
    return [tda_validation(quick), tda_synth_regime(quick), tda_real_regime(quick)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    for r in run(a.quick):
        print(r["name"], r["run_id"], f"{r['metrics'].get('runtime_s', r['metrics'].get('elapsed_s', 0)):.1f}s")
