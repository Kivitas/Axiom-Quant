"""Phase 7 / gaugeqft: holonomy (gauge-theory) view of triangular arbitrage + Feynman-diagram expansion of a toy nonlinear impact model.

Records
  p7gq_holonomy_sim   synthetic=True   no-arbitrage rates (H = 0), injected curvature recovered, quote-noise scaling, Hodge identity.
  p7gq_fx_real        synthetic=False  FRED H.10 noon-NY USD quotes vs ECB 14:15 CET reference crosses (hash-pinned via axiom.data).
  p7gq_qft_series     synthetic=True   coupling (lambda) expansion of <x^2>: exact coefficients, Wick diagrams, divergence, Pade.
  p7gq_qft_loop       synthetic=True   tree + one-loop (small-noise) expansion with a source; breakdown at V''->0.
  p7gq_qft_dynamic    synthetic=True   first-order autocorrelation vs exact spectral truth and Euler-Maruyama Monte Carlo.
Market readings are ANALOGIES.  The FX record reports a residual between two independently published quote sets; it is NOT an
arbitrage claim.  Usage: PYTHONPATH=. python benchmarks/phase7_gaugeqft.py [--quick]
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from axiom.core.provenance import Provenance
from axiom.core.registry import record_run
from axiom.data import fred
from axiom.data.store import RAW_DIR, fetch, provenance_for
from axiom.gauge import gaugeqft as G

SIM = dict(synthetic=True, source="AXIOM simulators / exact numerics (numpy/scipy); no market data")
ECB_ID = "ecb_exr_daily_usd_jpy_gbp_chf_cad.csv"
ECB_URL = (
    "https://data-api.ecb.europa.eu/service/data/EXR/D.USD+JPY+GBP+CHF+CAD.EUR.SP00.A"
    "?format=csvdata&startPeriod=1999-01-01&endPeriod=2026-11-13"
)
# X per USD leg from FRED; invert=True when FRED quotes USD per X (DEXUSUK).
FRED_LEGS = {"JPY": ("DEXJPUS", False), "GBP": ("DEXUSUK", True), "CHF": ("DEXSZUS", False), "CAD": ("DEXCAUS", False)}


def _t(msg, t0):
    print(f"  [{time.time() - t0:6.1f}s] {msg}", flush=True)


# ============================================================================================ simulated holonomy
def rec_holonomy_sim(quick: bool) -> dict:
    rng = np.random.default_rng(7)
    n, T = 8, (200 if quick else 2000)
    phi = np.cumsum(0.005 * rng.standard_normal((T, n)), axis=0)
    A = G.pure_gauge_log_rates(phi)
    H0 = G.holonomy(A)
    kappa = 0.002  # 20 bp
    inj = []
    for tri in [(0, 1, 2), (1, 4, 6), (3, 5, 7)]:
        H = G.holonomy(G.inject_curvature(A, tri, kappa))
        pred = G.predicted_holonomy_shift(n, tri, kappa)
        k = [list(x) for x in G.triangles(n)].index(list(tri))
        inj.append({"triangle": list(tri), "kappa": kappa, "recovered_on_target_mean": float(H[:, k].mean()),
                    "max_abs_error_all_triangles_vs_prediction": float(np.max(np.abs(H - pred[None, :]))),
                    "n_triangles_nonflat": int(np.count_nonzero(pred))})
    noise = []
    for sig in [1e-5, 1e-4, 1e-3]:
        e = rng.standard_normal((T * 20, 3)) * sig
        h = e.sum(axis=1)
        noise.append({"sigma_edge": sig, "std_H": float(h.std()), "predicted_sqrt3_sigma": G.holonomy_noise_std(sig),
                      "se_of_std": float(G.holonomy_noise_std(sig) / np.sqrt(2 * h.size))})
    X = rng.standard_normal((n, n))
    Aa = X - X.T
    _, C = G.hodge_split(Aa)
    ident = float(np.sum(G.holonomy(Aa) ** 2) / (n * np.sum(np.triu(C, 1) ** 2)))
    met = {"n_currencies": n, "n_times": T, "n_triangles": int(G.triangles(n).shape[0]),
           "pure_gauge_max_abs_H": float(np.max(np.abs(H0))), "max_abs_phi": float(np.max(np.abs(phi))),
           "injected": inj, "noise": noise, "hodge_energy_ratio": ident}
    return record_run("p7gq_holonomy_sim", {"quick": quick, "n": n, "T": T}, met, Provenance(**SIM, seed=7,
                      note="simulated pure-gauge log-rates; injected curvature; ANALOGY only"))


# ============================================================================================ real FX
def _decimals(path, col) -> int:
    s = pd.read_csv(path, dtype=str)[col].dropna()
    return int(s.str.extract(r"\.(\d+)$")[0].fillna("").str.len().max())


def rec_fx_real(quick: bool) -> dict:
    p_ecb = fetch(ECB_ID, ECB_URL, "ECB Data Portal EXR daily euro foreign exchange reference rates (ECB reuse policy)")
    ecb_raw = pd.read_csv(p_ecb)
    title = str(ecb_raw["TITLE_COMPL"].iloc[0])
    ecb = ecb_raw.pivot(index="TIME_PERIOD", columns="CURRENCY", values="OBS_VALUE")
    ecb.index = pd.to_datetime(ecb.index)
    ecb_dec = {c: int(ecb_raw[ecb_raw.CURRENCY == c]["OBS_VALUE"].dropna().astype(str).str.extract(r"\.(\d+)$")[0]
                      .fillna("").str.len().max()) for c in ecb.columns}
    ids = [ECB_ID, "fred_DEXUSEU.csv"]
    eurusd_f = fred.series("DEXUSEU")
    fred_dec = {"DEXUSEU": _decimals(RAW_DIR / "fred_DEXUSEU.csv", "DEXUSEU")}
    out: dict = {}
    fred_only = {}
    for x, (sid, inv) in FRED_LEGS.items():
        ids.append(f"fred_{sid}.csv")
        leg = fred.series(sid)
        fred_dec[sid] = _decimals(RAW_DIR / f"fred_{sid}.csv", sid)
        xper_usd = 1.0 / leg if inv else leg  # X per USD, FRED-quoted
        # (a) FRED-only triangle EUR-USD-X: the EUR/X "cross" is DERIVED from the two USD legs: holonomy is zero by construction
        j = pd.concat([eurusd_f.rename("eurusd"), xper_usd.rename("xusd")], axis=1, sort=True).dropna()
        lu, lx = np.log(j.eurusd.to_numpy()), np.log(j.xusd.to_numpy())
        A = np.zeros((len(j), 3, 3))
        for (a_, b_), v in {(0, 1): lu, (1, 2): lx, (0, 2): lu + lx}.items():  # EUR=0, USD=1, X=2; EUR->X derived
            A[:, a_, b_], A[:, b_, a_] = v, -v
        fred_only[x] = {"n_days": int(len(j)), "max_abs_H": float(np.max(np.abs(G.holonomy(A)))),
                        "interpretation": "zero up to float rounding: the cross is computed from the USD legs"}
        # (b) independent cross: ECB EUR/X (14:15 CET) vs FRED-derived EUR/X (USD quotes at noon New York)
        d = pd.concat([ecb[x].rename("ecb_eurx"), ecb["USD"].rename("ecb_eurusd"), j], axis=1, sort=True).dropna()
        f_eurx = d.eurusd * d.xusd
        resid = np.log(f_eurx) - np.log(d.ecb_eurx)  # = holonomy of EUR->USD(FRED) ->X(FRED) ->EUR(ECB)
        resid_mix = np.log(d.ecb_eurusd * d.xusd) - np.log(d.ecb_eurx)  # EUR->USD from ECB too
        resid_eurusd = np.log(d.eurusd) - np.log(d.ecb_eurusd)  # same-currency pair quoted by both sources
        # rounding-only prediction (uniform rounding of each of the 3 published numbers)
        var = (G.rounding_std(d.ecb_eurx.to_numpy(), ecb_dec[x]) ** 2
               + G.rounding_std(d.eurusd.to_numpy(), fred_dec["DEXUSEU"]) ** 2
               + G.rounding_std(j.loc[d.index, "xusd"].to_numpy() if not inv else 1.0 / j.loc[d.index, "xusd"].to_numpy(),
                                fred_dec[sid]) ** 2)
        rr = float(np.sqrt(np.mean(var)))
        # timing test: resid_t ~ log-return of EUR/X from the ECB fixing to NY noon.  If so, it correlates with the NEXT ECB
        # close-to-close return (which contains that interval) and not with the PREVIOUS one.
        le = np.log(d.ecb_eurx.to_numpy())
        r_next = np.diff(le, append=np.nan)
        r_prev = np.diff(le, prepend=np.nan)
        dt = d.index.to_series().diff().dt.days.to_numpy()
        gap_ok_next = np.append(dt[1:] <= 4, False)
        gap_ok_prev = dt <= 4
        rs = resid.to_numpy()
        mn = np.isfinite(r_next) & gap_ok_next
        mp = np.isfinite(r_prev) & gap_ok_prev
        c_next, c_prev = float(np.corrcoef(rs[mn], r_next[mn])[0, 1]), float(np.corrcoef(rs[mp], r_prev[mp])[0, 1])
        sig_d = float(np.nanstd(r_next[mn]))
        yr = d.index.year
        per_year = []
        for y in sorted(set(yr)):
            m = yr == y
            mm = m & mn
            per_year.append({"year": int(y), "n": int(m.sum()), "rms_resid_bp": float(1e4 * np.sqrt(np.mean(rs[m] ** 2))),
                             "rms_ecb_daily_ret_bp": float(1e4 * np.sqrt(np.nanmean(r_next[mm] ** 2))) if mm.any() else None})
        yrs = [r for r in per_year if r["rms_ecb_daily_ret_bp"]]
        corr_year = float(np.corrcoef([r["rms_resid_bp"] for r in yrs], [r["rms_ecb_daily_ret_bp"] for r in yrs])[0, 1])
        q = np.quantile(np.abs(rs), [0.5, 0.9, 0.99, 0.999, 1.0])
        out[x] = {
            "fred_series": sid, "n_days": int(len(d)), "first": str(d.index[0].date()), "last": str(d.index[-1].date()),
            "mean_bp": float(1e4 * rs.mean()), "std_bp": float(1e4 * rs.std()), "rms_bp": float(1e4 * np.sqrt(np.mean(rs**2))),
            "se_mean_bp": float(1e4 * rs.std() / np.sqrt(len(rs))),
            "abs_quantiles_bp": {k: float(1e4 * v) for k, v in zip(["p50", "p90", "p99", "p99.9", "max"], q)},
            "frac_abs_gt_1bp": float(np.mean(np.abs(rs) > 1e-4)), "frac_abs_gt_5bp": float(np.mean(np.abs(rs) > 5e-4)),
            "rounding_only_rms_bp": 1e4 * rr, "rms_over_rounding": float(np.sqrt(np.mean(rs**2)) / rr),
            "ecb_daily_ret_std_bp": 1e4 * sig_d, "rms_over_daily_vol": float(np.sqrt(np.mean(rs**2)) / sig_d),
            "corr_resid_next_ecb_return": c_next, "corr_resid_prev_ecb_return": c_prev,
            "corr_yearly_rms_resid_vs_vol": corr_year, "per_year": per_year,
            "lag1_autocorr": float(np.corrcoef(rs[1:], rs[:-1])[0, 1]),
            "mix_ecb_eurusd_rms_bp": float(1e4 * np.sqrt(np.mean(resid_mix.to_numpy() ** 2))),
            "eurusd_fred_vs_ecb_rms_bp": float(1e4 * np.sqrt(np.mean(resid_eurusd.to_numpy() ** 2))),
            "series_dates": [str(t.date()) for t in d.index], "series_bp": [round(1e4 * v, 4) for v in rs],
        }
    # independence of the two sources' fixing times, read from the ECB file itself (not typed in)
    met = {"fred_only_holonomy": fred_only, "ecb_vs_fred": out, "ecb_title": title, "ecb_decimals": ecb_dec,
           "fred_decimals": fred_dec,
           "ecb_nan_observations": int(ecb_raw["OBS_VALUE"].isna().sum()),
           "timing_model_expected_corr_next": float(np.sqrt(3.75 / 24)),
           "timing_model_note": "ASSUMPTION (UNVERIFIED): FRED/H.10 values are noon New York (~18:00 CET winter) vs ECB 14:15 CET: ~3.75 h "
                                "of a 24 h day; with variance uniform in time the residual/daily-vol ratio and corr(resid, next ECB return) "
                                "would both be about sqrt(3.75/24) = 0.395; real FX variance is not uniform over the day"}
    cfg = {"quick": quick, "ecb_url": ECB_URL, "fred_series": ["DEXUSEU"] + [v[0] for v in FRED_LEGS.values()],
           "alignment": "inner join on calendar date; NaN observations dropped (never filled)", "window": "1999-01-04 .. 2026-11-13 (ECB window; FRED legs to 2026-11-13/20)",
           "leakage": "none: descriptive comparison of two published quote sets, nothing is fitted or forecast"}
    return record_run("p7gq_fx_real", cfg, met, provenance_for(ids, note="holonomy residual: ECB 14:15 CET reference crosses vs FRED H.10-derived crosses"))


# ============================================================================================ QFT
def rec_qft_series(quick: bool) -> dict:
    K = 20 if quick else 30
    c2, c4 = G.series_moment(2, K), G.series_moment(4, K)
    wick = G.wick_diagrams_order2()
    gs = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5]
    rows = []
    pades = {"6/6": G.pade(c2, 6, 6), "10/10": G.pade(c2, 10, 10)}
    for g in gs:
        ex = G.exact_moment(g, 2)
        ps = [G.partial_sum(c2, g, k) for k in range(K + 1)]
        err = [abs(p - ex) for p in ps]
        ko = int(np.argmin(err))
        rows.append({"g": g, "exact": ex, "partial_sums": ps, "abs_err": err, "optimal_order": ko, "min_err": err[ko],
                     "pade": {k: G.pade_eval(p, q, g) for k, (p, q) in pades.items()},
                     "pade_abs_err": {k: abs(G.pade_eval(p, q, g) - ex) for k, (p, q) in pades.items()}})
    # excess kurtosis kappa4/<x^2>^2 = <x^4>/<x^2>^2 - 3 : first coefficient
    ratios = [float(c2[k + 1] / c2[k]) for k in range(K)]
    k0 = np.arange(5, K)
    slope = float(np.polyfit(k0, np.abs(ratios)[5:K], 1)[0])
    # first order of excess kurtosis from the exact series: <y^4>/<y^2>^2 - 3
    kurt_first = float(c4[1] - 6 * c2[1])  # d/dg of <y^4> - 3<y^2>^2 at 0 = c4[1] - 6*1*c2[1]
    exk = [G.exact_moment(g, 4) / G.exact_moment(g, 2) ** 2 - 3 for g in (1e-3, 2e-3)]
    met = {"K": K, "coef_x2": [str(x) for x in c2], "coef_x2_float": [float(x) for x in c2], "coef_x4_float": [float(x) for x in c4],
           "ratios_x2": ratios, "abs_ratio_slope_per_order": slope, "wick_order2": wick, "rows": rows,
           "kurtosis_first_order_coeff": kurt_first, "exact_excess_kurtosis_g_1e3_2e3": exk,
           "kurtosis_slope_measured": float((exk[1] - exk[0]) / 1e-3)}
    return record_run("p7gq_qft_series", {"quick": quick, "gs": gs, "K": K, "model": "weight exp(-y^2/2 - g y^4/4), g = lam G0/m"}, met,
                      Provenance(**SIM, seed=None, note="exact rational series + trapezoid quadrature; deterministic; ANALOGY to nonlinear impact"))


def rec_qft_loop(quick: bool) -> dict:
    m, lam, h = 1.0, 1.0, 0.5
    Ds = [0.08, 0.04, 0.02, 0.01, 0.005, 0.0025]
    xs = G.tree_solution(m, lam, h)
    x1 = G.one_loop_shift(m, lam, h)
    rows = []
    for D in Ds:
        ex = G.exact_mean(m, lam, h, D)
        rows.append({"D": D, "exact": ex, "tree": xs, "one_loop": xs + D * x1, "err_tree": abs(ex - xs), "err_one_loop": abs(ex - xs - D * x1)})
    sl_t = float(np.polyfit(np.log(Ds), np.log([r["err_tree"] for r in rows]), 1)[0])
    sl_l = float(np.polyfit(np.log(Ds[:-1]), np.log([r["err_one_loop"] for r in rows][:-1]), 1)[0])
    # breakdown: m -> 0 at fixed small source and noise
    D, h2 = 0.05, 0.02
    br = []
    for mm in [2.0, 1.0, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.0]:
        xs2 = G.tree_solution(mm, lam, h2)
        ex = G.exact_mean(mm, lam, h2, D)
        v2 = mm + 3 * lam * xs2**2
        br.append({"m": mm, "exact": ex, "tree": xs2, "one_loop": xs2 + D * G.one_loop_shift(mm, lam, h2), "Vpp_at_tree": v2,
                   "loop_parameter_D_over_Vpp_3_2": D * lam / v2**1.5,
                   "err_tree": abs(ex - xs2), "err_one_loop": abs(ex - xs2 - D * G.one_loop_shift(mm, lam, h2))})
    # MC check of the exact quadrature itself at one point
    D0 = 0.04
    t, X = G.simulate_sde(m, lam, h, D0, T=10.0, dt=0.002 if not quick else 0.005, n_paths=2000 if quick else 20000, seed=11,
                          record_every=500 if not quick else 200)
    last = X[-1]
    mc = {"D": D0, "mc_mean": float(last.mean()), "mc_se": float(last.std() / np.sqrt(last.size)),
          "exact_mean": G.exact_mean(m, lam, h, D0), "n_paths": int(last.size),
          "note": "Euler-Maruyama bias O(dt); paths started at 0, read at t=T >> 1/V''"}
    met = {"m": m, "lam": lam, "h": h, "tree": xs, "one_loop_coeff": x1, "scan": rows, "slope_tree_err": sl_t, "slope_one_loop_err": sl_l,
           "breakdown": {"D": D, "h": h2, "lam": lam, "rows": br}, "mc_check": mc}
    return record_run("p7gq_qft_loop", {"quick": quick, "Ds": Ds}, met, Provenance(**SIM, seed=11, note="tree + one-loop vs exact quadrature; MC cross-check; ANALOGY"))


def rec_qft_dynamic(quick: bool) -> dict:
    m, D = 1.0, 1.0
    ts = np.linspace(0, 4, 41)
    lams = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
    rows = []
    for lam in lams:
        ex = G.autocorr_exact(m, lam, D, ts, n_grid=4000)
        fo = G.autocorr_first_order(m, lam, D, ts)
        zo = D / m * np.exp(-m * ts)
        rows.append({"lam": lam, "max_err_first": float(np.max(np.abs(ex - fo))), "max_err_zeroth": float(np.max(np.abs(ex - zo))),
                     "C0_exact": float(ex[0])})
    sl = float(np.polyfit(np.log(lams[:4]), np.log([r["max_err_first"] for r in rows][:4]), 1)[0])
    lam_show = 0.1
    ex = G.autocorr_exact(m, lam_show, D, ts, n_grid=4000)
    fo = G.autocorr_first_order(m, lam_show, D, ts)
    # Monte Carlo (Euler-Maruyama), stationary: burn-in then time-average of x(s) x(s+t) over paths
    dt, rec = (0.01, 20)
    npth, T = (500, 20.0) if quick else (4000, 40.0)
    t, X = G.simulate_sde(m, lam_show, 0.0, D, T=T, dt=dt, n_paths=npth, seed=5, record_every=rec)
    burn = int(round(5.0 / (dt * rec)))
    Y = X[burn:]
    lags = np.arange(0, 21)  # recorded step 0.2
    mc, se = [], []
    for L in lags:
        prod = Y[: len(Y) - L] * Y[L:] if L else Y * Y
        per_path = prod.mean(axis=0)
        mc.append(float(per_path.mean()))
        se.append(float(per_path.std() / np.sqrt(npth)))
    tl = lags * dt * rec
    exl = G.autocorr_exact(m, lam_show, D, tl, n_grid=4000)
    fol = G.autocorr_first_order(m, lam_show, D, tl)
    met = {"m": m, "D": D, "g_equals_lam": True, "lams": lams, "scan": rows, "slope_first_order_error": sl,
           "show": {"lam": lam_show, "t": ts, "exact": ex, "first_order": fo, "zeroth": D / m * np.exp(-m * ts),
                    "mc_t": tl, "mc": mc, "mc_se": se, "mc_exact": exl, "mc_first_order": fol,
                    "mc_dt": dt, "mc_paths": npth, "mc_T": T, "mc_burn_in": 5.0}}
    return record_run("p7gq_qft_dynamic", {"quick": quick, "lams": lams}, met, Provenance(**SIM, seed=5, note="spectral Fokker-Planck truth + EM Monte Carlo; ANALOGY"))


def run(quick: bool) -> list[dict]:
    t0 = time.time()
    recs = []
    for f in (rec_holonomy_sim, rec_qft_series, rec_qft_loop, rec_qft_dynamic, rec_fx_real):
        recs.append(f(quick))
        _t(recs[-1]["name"], t0)
    return recs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    print([r["name"] for r in run(a.quick)])
