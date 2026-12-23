"""Market-structure analyses (pack ``structure``): single-series diagnostics, a correlation network and microstructure measures.

Every analysis is computed ONLY from the dataset(s) the user fetched with their own provider key or uploaded
(docs/APP_DATA_POLICY.md): this module contains no data, only algorithms.  Each estimator is validated in
``tests/test_app_structure.py`` against a truth built by simulation or first principles, and each ``description`` says where the
method fails.  The results are statistical summaries of the supplied sample, not statements about the market and not advice.

Single series (input_kind: ``price`` -> log returns, ``return`` -> as given, ``level`` -> first differences)
* ``hurst``          Hurst exponent by rescaled range (raw and Anis-Lloyd corrected) and DFA-1 with an iid-shuffle null.
* ``variance_ratio`` Lo-MacKinlay (1988) variance ratios with homoskedastic and heteroskedasticity-robust z, Chow-Denning joint test.
* ``change_points``  CUSUM binary segmentation (permutation threshold) and Bayesian online change-point detection (Adams-MacKay).
* ``entropy``        Sample entropy and permutation entropy with a shuffle-surrogate test.
* ``tail_diagnostics`` QQ against normal / Student-t, Hill tail index with stability plot.
* ``seasonality``    Day-of-week / month / hour effects with permutation p-values, Holm adjustment and an honest multiplicity note.
* ``drawdowns``      Underwater curve, drawdown episode table, Ulcer index.
* ``acf_arch``       Autocorrelation, Ljung-Box (plain and heteroskedasticity-robust) and Engle's ARCH-LM test.
Panel
* ``corr_network``   Correlation minimum spanning tree, hierarchical-clustering order, eigen/absorption summary.
* ``microstructure`` Roll spread, Amihud illiquidity, Kyle lambda, Corwin-Schultz spread, VPIN, quoted/effective spread from
  trades/quotes columns the user uploaded (documented in the analysis description).
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster import hierarchy
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import squareform
from scipy.special import gammaln

from axiom.app.analyses import (
    INPUT_KIND,
    SEED,
    Analysis,
    P,
    Resolved,
    _kv,
    _need,
    _ser,
    _tab,
    prep_panel,
    prep_series,
)
from axiom.app.state import InvalidInputError

MAX_OBS = 20000


# --------------------------------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------------------------------
def _xaxis(index: list[str] | None, n: int) -> dict[str, Any]:
    return {"dates": index} if index else {"x": list(range(n)), "x_label": "observation"}


def _cap(x: np.ndarray, index: list[str] | None, notes: list[str], limit: int = MAX_OBS) -> tuple[np.ndarray, list[str] | None]:
    if len(x) > limit:
        notes.append(f"{len(x)} observations: only the most recent {limit} are used (computational limit, stated, not silent)")
        return x[-limit:], (index[-limit:] if index else None)
    return x, index


def _ser2(title: str, cols: dict[str, Any], index: list[str] | None, n: int) -> dict[str, Any]:
    ax = _xaxis(index, n)
    return _ser(title, cols, ax.get("dates"), x=ax.get("x"), x_label=ax.get("x_label", ""))


def _holm(p: np.ndarray) -> np.ndarray:
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i]))
        adj[i] = run
    return adj


def _slope(lx: np.ndarray, ly: np.ndarray) -> tuple[float, float]:
    """OLS slope and its (naive) standard error across scales; scales overlap so this is NOT a confidence interval."""
    b, a = np.polyfit(lx, ly, 1)
    res = ly - (a + b * lx)
    dof = max(len(lx) - 2, 1)
    se = math.sqrt(float(res @ res) / dof / float(((lx - lx.mean()) ** 2).sum()))
    return float(b), se


# --------------------------------------------------------------------------------------------------------------------
# A1. Hurst exponent: R/S and DFA
# --------------------------------------------------------------------------------------------------------------------
def _geom_sizes(lo: int, hi: int, k: int = 16) -> np.ndarray:
    return np.unique(np.round(np.geomspace(lo, max(hi, lo + 1), k)).astype(int))


def rs_curve(x: np.ndarray, sizes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean rescaled range (R/S) over non-overlapping blocks of each size.  R = max - min of the cumulative demeaned block sum,
    S = block standard deviation (ddof 0).  Returns (sizes used, mean R/S)."""
    out_s, out_rs = [], []
    for s in sizes:
        m = len(x) // s
        if m < 1 or s < 4:
            continue
        b = x[: m * s].reshape(m, s)
        y = b - b.mean(1, keepdims=True)
        z = np.cumsum(y, axis=1)
        r = np.maximum(z.max(1), 0.0) - np.minimum(z.min(1), 0.0)
        sd = b.std(1)
        ok = sd > 0
        if ok.any():
            out_s.append(s)
            out_rs.append(float(np.mean(r[ok] / sd[ok])))
    return np.array(out_s), np.array(out_rs)


@lru_cache(maxsize=512)
def anis_lloyd(n: int) -> float:
    """E[R/S]_n for iid Gaussian increments (Anis & Lloyd 1976): Gamma((n-1)/2) / (sqrt(pi) Gamma(n/2)) * sum_i sqrt((n-i)/i)."""
    i = np.arange(1, n)
    return float(math.exp(gammaln((n - 1) / 2) - gammaln(n / 2)) / math.sqrt(math.pi) * np.sum(np.sqrt((n - i) / i)))


def dfa_curve(x: np.ndarray, sizes: np.ndarray, order: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Detrended fluctuation analysis: profile y = cumsum(x - mean); in non-overlapping boxes of size s remove a polynomial trend
    of the given order; F(s) = sqrt(mean squared residual).  F(s) ~ s^alpha with alpha = H for fractional Gaussian noise."""
    y = np.cumsum(x - x.mean())
    out_s, out_f = [], []
    for s in sizes:
        m = len(y) // s
        if m < 2 or s < order + 3:
            continue
        t = np.arange(s, dtype=float)
        X = np.vander((t - t.mean()) / s, order + 1)
        b = y[: m * s].reshape(m, s)
        res = b - (b @ X) @ np.linalg.pinv(X)  # b (I - X X+) without forming the s x s projector
        out_s.append(s)
        out_f.append(math.sqrt(float(np.mean(res**2))))
    return np.array(out_s), np.array(out_f)


def hurst_estimates(x: np.ndarray, rs_sizes: np.ndarray, dfa_sizes: np.ndarray) -> dict[str, float]:
    s1, rs = rs_curve(x, rs_sizes)
    h_rs = _slope(np.log(s1), np.log(rs))[0]
    exp = np.array([anis_lloyd(int(s)) for s in s1])
    h_al = 0.5 + _slope(np.log(s1), np.log(rs / exp))[0]
    s2, f = dfa_curve(x, dfa_sizes)
    return {"rs": h_rs, "rs_al": h_al, "dfa": _slope(np.log(s2), np.log(f))[0]}


def a_hurst(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    pr = prep_series(res, p["input_kind"])
    notes = list(pr.notes)
    x, idx = _cap(pr.values, pr.index, notes, 20000)
    n = len(x)
    _need(n, 200, "Hurst exponent")
    rs_sizes = _geom_sizes(8, n // 2)
    dfa_sizes = _geom_sizes(10, n // 4)
    est = hurst_estimates(x, rs_sizes, dfa_sizes)
    rng = np.random.default_rng(p["seed"])
    null = {k: [] for k in est}
    for _ in range(p["n_shuffles"]):
        e = hurst_estimates(rng.permutation(x), rs_sizes, dfa_sizes)
        for k in null:
            null[k].append(e[k])
    labels = {"rs": "R/S (raw slope)", "rs_al": "R/S, Anis-Lloyd corrected", "dfa": "DFA-1"}
    rows = []
    for k in ("rs", "rs_al", "dfa"):
        nv = np.array(null[k])
        if len(nv):
            lo, hi = np.percentile(nv, [2.5, 97.5])
            pv = float((1 + np.sum(np.abs(nv - nv.mean()) >= abs(est[k] - nv.mean()))) / (len(nv) + 1))
            rows.append([labels[k], est[k], float(nv.mean()), float(lo), float(hi), pv])
        else:
            rows.append([labels[k], est[k], None, None, None, None])
    s1, rs = rs_curve(x, rs_sizes)
    s2, f = dfa_curve(x, dfa_sizes)
    tab = _tab("Hurst exponent of the increments", ["method", "H", "iid-shuffle mean", "shuffle 2.5%", "shuffle 97.5%",
                                                    "permutation p (two-sided, H != shuffle mean)"], rows,
               "H = 0.5 no linear memory, > 0.5 persistent, < 0.5 anti-persistent.  The shuffle columns show what the same estimator "
               "returns on this sample's values in random order (finite-sample bias and noise under iid): compare H with them, not "
               "with 0.5.")
    text = notes + [
        f"{n} increments; R/S block sizes {int(rs_sizes[0])}..{int(rs_sizes[-1])}, DFA box sizes {int(dfa_sizes[0])}..{int(dfa_sizes[-1])}.",
        "Bias: raw R/S is biased upwards in finite samples (the Anis-Lloyd line removes the iid-Gaussian part of that bias only); "
        "DFA is closer to unbiased but noisy for short samples.  The slope s.e. across scales is naive: scales overlap.",
        "Where it fails: short-memory dependence (AR(1) with positive coefficient, volatility clustering), heavy tails, level shifts and "
        "trends all push H above 0.5 without any long memory; H is defined for stationary increments (DFA alpha > 1 means the input "
        "is not an increment series, e.g. prices passed as returns).  Estimates are not tests of 'market efficiency'.",
    ]
    return {"tables": [tab],
            "series": [_ser("R/S log-log", {"log10 mean R/S": np.log10(rs), "log10 E[R/S] iid (Anis-Lloyd)": np.log10([anis_lloyd(int(s)) for s in s1])},
                            x=np.log10(s1), x_label="log10 block size"),
                       _ser("DFA-1 log-log", {"log10 F(s)": np.log10(f)}, x=np.log10(s2), x_label="log10 box size")],
            "text": text, "missing": {"n_missing": pr.n_missing, "n_observations": pr.n_raw}}


# --------------------------------------------------------------------------------------------------------------------
# A2. Variance ratio (Lo-MacKinlay)
# --------------------------------------------------------------------------------------------------------------------
def variance_ratio(r: np.ndarray, q: int) -> dict[str, float]:
    """Lo & MacKinlay (1988).  r = increments of the (log) price, T = len(r).  VR(q) = sigma_c^2(q) / sigma_a^2 with the
    unbiased overlapping estimators; z (iid) and z* (heteroskedasticity-consistent) are asymptotically N(0,1) under H0."""
    T = len(r)
    mu = r.mean()
    p = np.concatenate([[0.0], np.cumsum(r)])
    sa = float(np.sum((r - mu) ** 2) / (T - 1))
    m = q * (T - q + 1) * (1.0 - q / T)
    sc = float(np.sum((p[q:] - p[:-q] - q * mu) ** 2) / m)
    vr = sc / sa
    phi = 2.0 * (2 * q - 1) * (q - 1) / (3.0 * q * T)
    a = (r - mu) ** 2
    den = float(a.sum()) ** 2
    var_rob = 0.0
    for j in range(1, q):
        var_rob += (2.0 * (q - j) / q) ** 2 * float(np.dot(a[j:], a[:-j])) / den
    return {"vr": vr, "z": (vr - 1.0) / math.sqrt(phi), "z_robust": (vr - 1.0) / math.sqrt(var_rob)}


def _parse_ints(s: str, name: str, lo: int, hi: int) -> list[int]:
    try:
        v = sorted({int(t) for t in s.replace(";", ",").split(",") if t.strip()})
    except ValueError:
        raise InvalidInputError(f"{name} must be comma-separated integers") from None
    if not v or v[0] < lo or v[-1] > hi:
        raise InvalidInputError(f"{name} values must be integers in [{lo}, {hi}]")
    return v


def a_variance_ratio(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    pr = prep_series(res, p["input_kind"])
    r = pr.values
    qs = _parse_ints(p["horizons"], "horizons", 2, 500)
    _need(len(r), max(60, 4 * max(qs)), "variance-ratio test (need at least 4 x the longest horizon)")
    rows, zr = [], []
    for q in qs:
        v = variance_ratio(r, q)
        rows.append([q, v["vr"], v["z"], float(2 * stats.norm.sf(abs(v["z"]))), v["z_robust"],
                     float(2 * stats.norm.sf(abs(v["z_robust"])))])
        zr.append(abs(v["z_robust"]))
    m = len(qs)
    cd = float(1.0 - (2.0 * stats.norm.cdf(max(zr)) - 1.0) ** m)  # Chow-Denning (1993) Sidak bound
    tab = _tab("Lo-MacKinlay variance ratios", ["q", "VR(q)", "z (iid)", "p (iid)", "z* (robust)", "p (robust)"], rows,
               "H0: increments are uncorrelated (random walk with possibly heteroskedastic increments for z*).  VR(q) ~ 1 + 2 "
               "sum of the first q-1 weighted autocorrelations: VR > 1 positive autocorrelation (momentum), < 1 mean reversion.")
    joint = _kv("Chow-Denning joint test", {"horizons tested": m, "max |z*|": max(zr), "p-value (Sidak bound)": cd},
                "Controls the size over the horizons tested; it is conservative.")
    text = pr.notes + [
        f"{len(r)} increments.  VR is computed on {p['input_kind']}-based increments as the 'one-period' series.",
        "Where it fails: z (iid) over-rejects under volatility clustering - use z*.  Asymptotic normality is poor for large q "
        "relative to T (the estimate is biased downward and skewed), for heavy tails, and with few effective observations; "
        "a rejection is evidence of serial correlation, not of an exploitable strategy (costs, capacity and data snooping).",
    ]
    return {"tables": [tab, joint],
            "series": [_ser("Variance ratio by horizon", {"VR(q)": [x[1] for x in rows], "1 (random walk)": [1.0] * m},
                            x=qs, x_label="q")],
            "text": text, "missing": {"n_missing": pr.n_missing, "n_observations": pr.n_raw}}


# --------------------------------------------------------------------------------------------------------------------
# A3. Change points: CUSUM binary segmentation and BOCPD
# --------------------------------------------------------------------------------------------------------------------
def _cusum_argmax(x: np.ndarray) -> tuple[int, float]:
    n = len(x)
    s = np.cumsum(x - x.mean())[:-1]
    sd = float(x.std())
    if sd == 0 or n < 2:
        return 1, 0.0
    k = int(np.argmax(np.abs(s)))
    return k + 1, float(abs(s[k]) / (sd * math.sqrt(n)))


def cusum_segments(x: np.ndarray, rng: np.random.Generator, alpha: float = 0.05, n_perm: int = 199, min_size: int = 20,
                   max_changes: int = 10) -> tuple[list[int], list[dict[str, float]]]:
    """Binary segmentation: split where the standardised CUSUM |S_k| / (sigma sqrt n) peaks if its permutation p-value (shuffling the
    segment's values) is below alpha, then recurse.  Returns sorted change indices (first index of the new regime) and details.

    The permutation null assumes exchangeable (iid) values: serial correlation or volatility clustering inflates false detections."""
    found: list[int] = []
    info: list[dict[str, float]] = []
    stack = [(0, len(x))]
    while stack and len(found) < max_changes:
        a, b = stack.pop()
        seg = x[a:b]
        if len(seg) < 2 * min_size:
            continue
        k, stat = _cusum_argmax(seg)
        k = int(np.clip(k, min_size, len(seg) - min_size))
        sh = rng.permuted(np.tile(seg, (n_perm, 1)), axis=1)
        sd = float(seg.std())
        null = np.abs(np.cumsum(sh - seg.mean(), axis=1)[:, :-1]).max(1) / (sd * math.sqrt(len(seg)))
        pv = float((1 + np.sum(null >= stat)) / (n_perm + 1))
        if pv <= alpha:
            found.append(a + k)
            info.append({"index": a + k, "statistic": stat, "p": pv})
            stack += [(a, a + k), (a + k, b)]
    order = np.argsort(found)
    return [found[i] for i in order], [info[i] for i in order]


def bocpd(x: np.ndarray, hazard: float, prior: tuple[float, float, float, float] | None = None
          ) -> tuple[np.ndarray, np.ndarray]:
    """Bayesian online change-point detection (Adams & MacKay 2007) with a Normal-Inverse-Gamma conjugate model for an unknown mean
    and variance (Student-t predictive) and a constant hazard.  ``x`` should be standardised; prior = (mu0, kappa0, alpha0, beta0).

    Returns (MAP run length at each time, P(run length at t <= 5)).  O(T^2) time."""
    mu0, k0, a0, b0 = prior if prior is not None else (0.0, *[1.0] * 3)
    T = len(x)
    R = np.array([1.0])
    mu, kap, al, be = np.array([mu0]), np.array([k0]), np.array([a0]), np.array([b0])
    map_rl = np.zeros(T, dtype=int)
    recent = np.zeros(T)
    for t in range(T):
        v = x[t]
        nu = 2.0 * al
        scale2 = be * (kap + 1.0) / (al * kap)
        logpdf = (gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(nu * np.pi * scale2)
                  - (nu + 1) / 2 * np.log1p((v - mu) ** 2 / (nu * scale2)))
        pred = np.exp(logpdf - logpdf.max())  # common factor cancels in the normalisation
        growth = R * pred * (1.0 - hazard)
        cp = float(np.sum(R * pred * hazard))
        Rn = np.concatenate([[cp], growth])
        Rn /= Rn.sum()
        mu_n = np.concatenate([[mu0], (kap * mu + v) / (kap + 1.0)])
        be_n = np.concatenate([[b0], be + kap * (v - mu) ** 2 / (2.0 * (kap + 1.0))])
        kap, al = np.concatenate([[k0], kap + 1.0]), np.concatenate([[a0], al + 0.5])
        mu, be, R = mu_n, be_n, Rn
        map_rl[t] = int(np.argmax(R))
        recent[t] = float(R[:6].sum())
    return map_rl, recent


def bocpd_segments(map_rl: np.ndarray, min_size: int = 10) -> list[int]:
    """Back-trace the MAP run length from the last observation: the final segment started at T - rl, the one before it at
    (that start - 1) - rl(there), ...  Returns the first index of every regime except the first."""
    cps: list[int] = []
    t = len(map_rl) - 1
    while t > 0:
        start = t - int(map_rl[t])
        if start <= 0:
            break
        cps.append(start)
        t = start - 1
    cps = sorted(cps)
    merged: list[int] = []
    for c in cps:
        if merged and c - merged[-1] < min_size:
            continue
        merged.append(c)
    return merged


def a_change_points(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    pr = prep_series(res, p["input_kind"])
    notes = list(pr.notes)
    x, idx = _cap(pr.values, pr.index, notes, 3000)
    n = len(x)
    _need(n, 100, "change-point detection")
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med))) * 1.4826
    if mad == 0:
        raise InvalidInputError("the series is constant over more than half of its observations: no scale to standardise by")
    z = (x - med) / mad
    rng = np.random.default_rng(p["seed"])
    target = p["target"]
    stat_series = z if target == "mean" else np.abs(z - np.mean(z))
    cps, info = cusum_segments(stat_series, rng, p["alpha"], p["n_perm"], p["min_segment"], p["max_changes"])
    map_rl, recent = bocpd(z, 1.0 / p["expected_run_length"])
    bo = bocpd_segments(map_rl, p["min_segment"] // 2)

    def lab(i: int) -> str:
        return idx[i] if idx else str(i)

    def seg_table(cp: list[int]) -> list[list[Any]]:
        b = [0] + cp + [n]
        return [[lab(b[i]), b[i + 1] - b[i], float(np.mean(x[b[i]:b[i + 1]])), float(np.std(x[b[i]:b[i + 1]], ddof=1))
                 if b[i + 1] - b[i] > 1 else None] for i in range(len(b) - 1)]

    t1 = _tab("CUSUM binary segmentation: regimes", ["regime start", "length", "mean", "std"], seg_table(cps),
              f"target = {target}; permutation p-value threshold {p['alpha']} at every split ({len(info)} splits accepted).")
    t1b = _tab("CUSUM splits", ["split at", "standardised CUSUM", "permutation p"],
               [[lab(int(i['index'])), i["statistic"], i["p"]] for i in info])
    t2 = _tab("Bayesian online change-point: regimes (back-traced MAP run length)", ["regime start", "length", "mean", "std"],
              seg_table(bo), f"hazard 1/{p['expected_run_length']}; NIG prior with mean 0, scale 1 on the robustly standardised series.")
    text = notes + [
        f"{n} observations, standardised with the median and 1.4826 x MAD (the BOCPD prior is therefore data-derived, as stated).",
        "CUSUM looks for ONE shift of the mean (or, with target = variance, of the mean absolute deviation) per segment and splits "
        "recursively; its permutation threshold assumes exchangeable values.  Serial correlation or volatility clustering produce "
        "spurious breaks (a break is not a regime change in the economy).  A change point is located to within a window whose size "
        "shrinks with (shift / noise)^2; small shifts are missed.",
        "BOCPD infers change points of mean AND variance jointly under the hazard you chose; the segmentation depends on the hazard "
        "and prior, and the back-trace is a filtering (not smoothing) summary.  Both methods flag candidates, not confirmed regimes.",
    ]
    return {"tables": [t1, t1b, t2],
            "series": [_ser2("Standardised series", {"z": z}, idx, n),
                       _ser2("BOCPD MAP run length", {"MAP run length": map_rl}, idx, n),
                       _ser2("BOCPD P(run length <= 5): recent-change probability", {"P(change within 5 obs)": recent}, idx, n)],
            "text": text, "missing": {"n_missing": pr.n_missing, "n_observations": pr.n_raw},
            "change_points": {"cusum": [int(c) for c in cps], "bocpd": [int(c) for c in bo]}}


# --------------------------------------------------------------------------------------------------------------------
# A4. Entropy
# --------------------------------------------------------------------------------------------------------------------
def sample_entropy(x: np.ndarray, m: int = 2, r: float | None = None) -> float:
    """SampEn(m, r) = -ln(A / B) (Richman & Moorman 2000): B = #pairs of length-m templates within Chebyshev distance r, A = the same
    for length m+1, both on the first n-m templates, self-matches excluded.  Returns inf when A = 0.  r defaults to 0.2 sd."""
    x = np.asarray(x, float)
    n = len(x)
    r = 0.2 * float(x.std(ddof=1)) if r is None else r
    N = n - m
    emb = np.stack([x[i:i + N] for i in range(m + 1)], axis=1)  # N x (m+1)
    A = B = 0
    for i in range(N - 1):
        d = np.abs(emb[i + 1:, :m] - emb[i, :m]).max(1)
        close = d <= r
        B += int(close.sum())
        A += int(np.sum(close & (np.abs(emb[i + 1:, m] - emb[i, m]) <= r)))
    return math.inf if A == 0 or B == 0 else -math.log(A / B)


def permutation_entropy(x: np.ndarray, order: int = 5, delay: int = 1, normalise: bool = True) -> tuple[float, float]:
    """Bandt-Pompe permutation entropy: Shannon entropy of the distribution of ordinal patterns of ``order`` values spaced by
    ``delay``; normalised by ln(order!).  Ties are broken by position (stable sort); returns (entropy, fraction of windows with ties)."""
    x = np.asarray(x, float)
    n = len(x) - (order - 1) * delay
    win = np.stack([x[i * delay:i * delay + n] for i in range(order)], axis=1)
    ties = float(np.mean((np.diff(np.sort(win[:5000], axis=1), axis=1) == 0).any(axis=1))) if n > 0 else 0.0
    perm = np.argsort(win, axis=1, kind="stable")
    code = (perm * (order ** np.arange(order))).sum(1)
    _, cnt = np.unique(code, return_counts=True)
    pr = cnt / cnt.sum()
    h = float(-np.sum(pr * np.log(pr)))
    return (h / math.log(math.factorial(order)) if normalise else h), ties


def a_entropy(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    pr = prep_series(res, p["input_kind"])
    notes = list(pr.notes)
    x, idx = _cap(pr.values, pr.index, notes, 5000)
    n = len(x)
    order = p["pe_order"]
    _need(n, max(100, 5 * math.factorial(order)), f"entropy (permutation order {order} needs about 5 x {order}! windows)")
    rng = np.random.default_rng(p["seed"])
    se = sample_entropy(x, p["se_m"], p["se_r"] * float(x.std(ddof=1)))
    pe, ties = permutation_entropy(x, order, p["pe_delay"])
    sur = np.array([permutation_entropy(rng.permutation(x), order, p["pe_delay"])[0] for _ in range(p["n_surrogates"])])
    pval = float((1 + np.sum(sur <= pe)) / (len(sur) + 1))
    r_abs = p["se_r"]
    ref = -math.log(math.erf(r_abs / 2.0)) if p["se_m"] >= 1 else None
    tab = _kv("Entropy", {
        "n": n, "sample entropy SampEn(m, r)": se, "m": p["se_m"], "r (fraction of sd)": p["se_r"],
        "SampEn of iid Gaussian noise (closed form -ln erf(r/2sd))": ref,
        f"permutation entropy (order {order}, delay {p['pe_delay']}, normalised to [0,1])": pe,
        "shuffle surrogates: mean PE": float(sur.mean()), "shuffle surrogates: 5th percentile": float(np.percentile(sur, 5)),
        "P(surrogate PE <= observed) (one-sided: less random than shuffled)": pval,
        "fraction of windows with tied values": ties,
    }, "Low SampEn / low PE = more regular (predictable) than a random sequence; iid noise gives PE close to 1 and SampEn close to "
       "the closed-form value for Gaussian noise.")
    text = notes + [
        "Where it fails: both are estimated from finite samples and are biased low for short series (SampEn also depends strongly on "
        "r and m); price returns with many ties (rounded prices, zero returns) lower PE artificially (see the tie fraction); "
        "volatility clustering reduces SampEn without any predictable direction; the surrogate test shuffles values, so it tests "
        "'any temporal structure' and cannot tell which.  Low entropy does not imply a profitable rule.",
    ]
    return {"tables": [tab], "series": [], "text": text, "missing": {"n_missing": pr.n_missing, "n_observations": pr.n_raw}}


# --------------------------------------------------------------------------------------------------------------------
# A5. Distribution diagnostics, Hill estimator
# --------------------------------------------------------------------------------------------------------------------
def hill(x_pos: np.ndarray, ks: np.ndarray) -> np.ndarray:
    """Hill (1975) tail-index estimates alpha(k) = [ (1/k) sum_{i<=k} ln X_(i) - ln X_(k+1) ]^-1 from the k+1 largest positive values."""
    s = np.sort(x_pos)[::-1]
    ls = np.log(s)
    cs = np.cumsum(ls)
    return np.array([1.0 / (cs[k - 1] / k - ls[k]) for k in ks])


def _qq_idx(n: int, m: int = 150) -> np.ndarray:
    """Order-statistic indices for a QQ plot: all of the 30 most extreme in each tail plus an even grid in between."""
    tails = np.concatenate([np.arange(min(30, n // 2)), n - 1 - np.arange(min(30, n // 2))])
    mid = np.linspace(0, n - 1, m).astype(int)
    return np.unique(np.concatenate([tails, mid]))


def a_tail_diagnostics(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    pr = prep_series(res, p["input_kind"])
    notes = list(pr.notes)
    x, _ = _cap(pr.values, pr.index, notes, MAX_OBS)
    n = len(x)
    _need(n, 200, "distribution diagnostics")
    mu, sd = float(x.mean()), float(x.std(ddof=1))
    zs = (x - mu) / sd
    srt = np.sort(zs)
    pp = (np.arange(1, n + 1) - 0.5) / n
    df, loc, sc = stats.t.fit(x)
    ll_n = float(np.sum(stats.norm.logpdf(x, mu, x.std())))
    ll_t = float(np.sum(stats.t.logpdf(x, df, loc, sc)))
    sel = _qq_idx(n)
    tq_std = stats.t.ppf(pp, df)
    tq_std = tq_std * (sc / sd)  # fitted t quantiles expressed in units of the sample sd
    qq = _ser("QQ plot vs normal and fitted Student-t (standardised by sample mean/sd)",
              {"sample": srt[sel], "normal": stats.norm.ppf(pp)[sel], "Student-t fit": ((loc - mu) / sd + tq_std)[sel]},
              x=stats.norm.ppf(pp)[sel], x_label="normal theoretical quantile")
    jb = stats.jarque_bera(x)
    summary = _kv("Distribution summary", {
        "n": n, "mean": mu, "std": sd, "skewness": float(stats.skew(x)), "excess kurtosis": float(stats.kurtosis(x)),
        "Jarque-Bera": float(jb.statistic), "Jarque-Bera p": float(jb.pvalue),
        "Student-t fit: degrees of freedom": float(df), "Student-t fit: location": float(loc), "Student-t fit: scale": float(sc),
        "log-likelihood normal": ll_n, "log-likelihood Student-t": ll_t, "AIC normal": 4.0 - 2 * ll_n, "AIC Student-t": 6.0 - 2 * ll_t,
        "max |QQ deviation| vs normal (sd units)": float(np.max(np.abs(srt - stats.norm.ppf(pp)))),
    }, "Student-t df is a scale-free summary of tail weight (df -> infinity = normal); a ML df near its optimiser bound is unreliable.")
    out_tabs, out_series = [summary], [qq]
    hill_rows = []
    kfrac = p["tail_fraction"]
    for name, vals in (("right tail (gains)", x - np.median(x)), ("left tail (losses)", -(x - np.median(x)))):
        pos = vals[vals > 0]
        k0 = int(max(10, round(kfrac * len(pos))))
        if len(pos) < 60:
            hill_rows.append([name, len(pos), None, None, None, None])
            continue
        kmax = int(max(k0 + 1, min(len(pos) - 2, round(0.3 * len(pos)))))
        ks = np.unique(np.linspace(5, kmax, 60).astype(int))
        a_k = hill(pos, ks)
        a0 = float(hill(pos, np.array([k0]))[0])
        lo, hi = max(5, k0 // 2), min(kmax, 2 * k0)
        win = a_k[(ks >= lo) & (ks <= hi)]
        hill_rows.append([name, len(pos), k0, a0, a0 / math.sqrt(k0), float(np.std(win) / np.mean(win)) if len(win) > 1 else None])
        out_series.append(_ser(f"Hill stability plot, {name}", {"alpha(k)": a_k, f"alpha at k={k0}": np.full(len(ks), a0)},
                               x=ks, x_label="k (number of upper order statistics)"))
    out_tabs.append(_tab(f"Hill tail index (k = {kfrac:.0%} of the positive deviations from the median)",
                         ["tail", "positive observations", "k", "alpha (Hill)", "asymptotic s.e. alpha/sqrt(k)",
                          "instability: CV of alpha(k) for k in [k/2, 2k]"], hill_rows,
                         "Tail index alpha: P(X > x) ~ x^-alpha.  alpha near 2-4 is typical of daily returns (UNVERIFIED as a statement "
                         "about any market).  A flat stability plot supports a power law; a steadily rising or falling one does not."))
    text = notes + [
        "Where it fails: the Hill estimator presumes a regularly varying (Pareto-type) tail; for light tails (e.g. normal) it returns "
        "values that drift upward with k instead of a plateau, it is sensitive to k (bias-variance trade-off), and serial dependence "
        "and volatility clustering make its standard error optimistic.  Deviations are taken around the sample median.",
        "The Student-t fit describes the whole distribution, not just the tails, and a good QQ fit does not establish a tail law.",
    ]
    return {"tables": out_tabs, "series": out_series, "text": text, "missing": {"n_missing": pr.n_missing, "n_observations": pr.n_raw}}


# --------------------------------------------------------------------------------------------------------------------
# A6. Seasonality with permutation tests
# --------------------------------------------------------------------------------------------------------------------
_DOW = "Mon Tue Wed Thu Fri Sat Sun".split()
_MON = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()


def perm_group_test(y: np.ndarray, labels: np.ndarray, n_perm: int, rng: np.random.Generator
                    ) -> dict[str, Any]:
    """Label-permutation test of group means.  For each group g: stat_g = |mean_g - overall mean| (two-sided permutation p).  Omnibus:
    sum_g n_g (mean_g - mean)^2.  Also a max-|t| (Westfall-Young) family-wise adjusted p per group.  Labels are integers >= 0."""
    levels, inv = np.unique(labels, return_inverse=True)
    G = len(levels)
    cnt = np.bincount(inv, minlength=G).astype(float)
    tot = y.sum()
    sdv = float(y.std(ddof=1))
    ym = y.mean()

    def stats_of(lab: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        gm = np.bincount(lab, weights=y, minlength=G) / cnt
        dev = gm - ym
        return np.abs(dev), np.abs(dev) * np.sqrt(cnt) / sdv, float(np.sum(cnt * dev**2))

    obs_dev, obs_t, obs_omni = stats_of(inv)
    ge = np.zeros(G)
    ge_max = np.zeros(G)
    ge_omni = 0
    for _ in range(n_perm):
        d, t, om = stats_of(rng.permutation(inv))
        ge += d >= obs_dev - 1e-15
        ge_max += t.max() >= obs_t - 1e-15
        ge_omni += om >= obs_omni - 1e-15
    return {"levels": levels, "n": cnt.astype(int), "mean": (np.bincount(inv, weights=y, minlength=G) / cnt),
            "p": (1 + ge) / (n_perm + 1), "p_maxt": (1 + ge_max) / (n_perm + 1), "omnibus_p": (1 + ge_omni) / (n_perm + 1),
            "sum": tot}


def a_seasonality(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    if not res.has_dates:
        raise InvalidInputError("seasonality needs a date column in the dataset")
    pr = prep_series(res, p["input_kind"])
    r = pr.values
    _need(len(r), 100, "seasonality")
    ts = pd.DatetimeIndex(pd.to_datetime(pr.index, format="ISO8601"))
    y = np.abs(r - r.mean()) if p["statistic"] == "abs_return" else r
    rng = np.random.default_rng(p["seed"])
    fams: dict[str, tuple[np.ndarray, list[str]]] = {"day of week": (ts.day_of_week.to_numpy(), _DOW),
                                                      "month": (ts.month.to_numpy() - 1, _MON)}
    intraday = len(np.unique(ts.hour)) > 1
    if intraday:
        fams["hour"] = (ts.hour.to_numpy(), [f"{h:02d}h" for h in range(24)])
    rows, all_p, where = [], [], []
    omni = {}
    for fam, (lab, names) in fams.items():
        if len(np.unique(lab)) < 2:
            continue
        t = perm_group_test(y, lab, p["n_perm"], rng)
        omni[fam] = float(t["omnibus_p"])
        for i, lv in enumerate(t["levels"]):
            rows.append([fam, names[int(lv)], int(t["n"][i]), float(t["mean"][i]), float(t["mean"][i] - y.mean()), float(t["p"][i]),
                         float(t["p_maxt"][i]), None])
            all_p.append(float(t["p"][i]))
            where.append(len(rows) - 1)
    adj = _holm(np.array(all_p))
    for j, i in enumerate(where):
        rows[i][7] = float(adj[j])
    m = len(all_p)
    tab = _tab(f"Seasonality of {'mean absolute deviation (volatility proxy)' if p['statistic'] == 'abs_return' else 'mean return'}",
               ["family", "bucket", "n", "bucket mean", "mean minus overall", "permutation p (raw)",
                "p adjusted within family (max-|t|)", f"Holm-adjusted p over all {m} buckets"], rows,
               "Permutation p: share of random relabellings giving a bucket mean at least this far from the overall mean.")
    om = _kv("Omnibus permutation tests (any difference between buckets)", omni)
    floor_note = []
    if m / (p["n_perm"] + 1) > 0.05:
        floor_note = [f"With n_perm = {p['n_perm']} and {m} tests the smallest possible Holm-adjusted p-value is "
                      f"{m / (p['n_perm'] + 1):.3f} (> 0.05): raise n_perm (>= {int(20 * m)}) or nothing can be called significant."]
    text = pr.notes + floor_note + [
        f"{m} bucket-level tests were run on one sample ({', '.join(fams)}).  Unadjusted p-values will fall below 0.05 for about "
        f"{0.05 * m:.1f} buckets even with no seasonality: judge buckets by the adjusted columns, and treat any calendar effect found "
        "by looking at several calendars (and several datasets) as a hypothesis for out-of-sample testing, not a finding.",
        "Permuting labels assumes exchangeable observations: volatility clustering and autocorrelation make the p-values too small, "
        "and bucket labels use the dataset's own timestamps (no time-zone or holiday adjustment; thin buckets are noisy).",
        "Hour buckets appear only when the dates carry a time of day.",
    ]
    return {"tables": [tab, om], "series": [], "text": text, "missing": {"n_missing": pr.n_missing, "n_observations": pr.n_raw}}


# --------------------------------------------------------------------------------------------------------------------
# A7. Drawdown analytics
# --------------------------------------------------------------------------------------------------------------------
def drawdown_path(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    peak = np.maximum.accumulate(w)
    return w / peak - 1.0, peak


def drawdown_episodes(w: np.ndarray) -> list[dict[str, Any]]:
    """Each episode runs from a running-maximum bar (peak) to the first later bar that regains it (recovery, or None)."""
    dd, peak = drawdown_path(w)
    eps: list[dict[str, Any]] = []
    i, n = 0, len(w)
    while i < n:
        if dd[i] < 0:
            pk = i - 1
            j = i
            while j < n and dd[j] < 0:
                j += 1
            seg = dd[i:j]
            tr = i + int(np.argmin(seg))
            eps.append({"peak": pk, "trough": tr, "recovery": j if j < n else None, "depth": float(dd[tr]),
                        "to_trough": tr - pk, "to_recover": (j - tr) if j < n else None,
                        "length": (j - pk) if j < n else (n - 1 - pk)})
            i = j
        else:
            i += 1
    return eps


def ulcer_index(w: np.ndarray) -> float:
    """Martin & McCann (1989): sqrt(mean(D^2)) with D the percentage drawdown from the running maximum."""
    dd, _ = drawdown_path(w)
    return float(math.sqrt(np.mean((100.0 * dd) ** 2)))


def a_drawdowns(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    col = res.names[0]
    s = res.frame[col]
    ok = s.notna().to_numpy() & np.isfinite(s.to_numpy())
    notes = list(res.notes)
    n_missing = int((~ok).sum())
    v = s.to_numpy()[ok]
    idx_all = res.frame.index[ok]
    if n_missing:
        notes.append(f"{n_missing} missing/non-finite observations dropped (stored data unchanged)")
    if p["input_kind"] == "return":
        w = np.concatenate([[1.0], np.cumprod(1.0 + v)])
        if np.any(1.0 + v <= 0):
            raise InvalidInputError("returns <= -100% cannot be compounded into a wealth curve")
        idx_all = idx_all.insert(0, idx_all[0]) if len(idx_all) else idx_all
        notes.append("returns compounded into a wealth curve starting at 1 (the first point has the first date)")
    else:
        if np.any(v <= 0):
            raise InvalidInputError("drawdowns need strictly positive prices/levels")
        w = v
        notes.append("drawdown measured on the series itself (price / running maximum - 1)")
    _need(len(w), 10, "drawdown analytics")
    dd, peak = drawdown_path(w)
    if isinstance(idx_all, pd.DatetimeIndex):
        lab = [t.strftime("%Y-%m-%d") if (t.hour, t.minute, t.second) == (0, 0, 0) else t.isoformat() for t in idx_all]
    else:
        lab = None
    eps = sorted(drawdown_episodes(w), key=lambda e: e["depth"])[: p["top_n"]]

    def L(i: int | None) -> Any:
        return None if i is None else (lab[i] if lab else int(i))

    tab = _tab(f"Worst {len(eps)} drawdown episodes", ["peak", "trough", "recovery", "depth", "bars peak to trough",
                                                       "bars trough to recovery", "bars peak to recovery (or to the last bar)",
                                                       "recovered"],
               [[L(e["peak"]), L(e["trough"]), L(e["recovery"]), e["depth"], e["to_trough"], e["to_recover"], e["length"],
                 e["recovery"] is not None] for e in eps],
               "Durations are in bars of the dataset (not calendar time).  An episode without recovery is still open at the last bar.")
    allep = drawdown_episodes(w)
    summ = _kv("Drawdown summary", {
        "bars": len(w), "maximum drawdown": float(dd.min()), "mean drawdown (incl. zeros)": float(dd.mean()),
        "Ulcer index (percent)": ulcer_index(w), "pain index (mean |drawdown|)": float(-dd.mean()),
        "fraction of bars under water": float(np.mean(dd < 0)), "episodes": len(allep),
        "longest episode (bars)": max((e["length"] for e in allep), default=0),
        "currently under water": bool(dd[-1] < 0), "current drawdown": float(dd[-1])},
        "Ulcer index = sqrt(mean of squared percentage drawdowns) (Martin & McCann 1989).")
    ax = _ser2("Underwater curve (drawdown from running maximum)", {"drawdown": dd}, lab, len(dd))
    text = notes + ["Drawdowns are path-dependent and sample-dependent: the maximum drawdown of a finite sample understates what the "
                    "process can produce, and depends on the sampling frequency and on whether prices include dividends."]
    return {"tables": [summ, tab],
            "series": [ax, _ser2("Series and running maximum", {col: w, "running maximum": peak}, lab, len(w))],
            "text": text, "missing": {"n_missing": n_missing, "n_observations": int(len(s))}}


# --------------------------------------------------------------------------------------------------------------------
# A8. Autocorrelation and ARCH-LM
# --------------------------------------------------------------------------------------------------------------------
def acf(x: np.ndarray, lags: int) -> np.ndarray:
    xc = x - x.mean()
    d = float(xc @ xc)
    return np.array([float(xc[k:] @ xc[:-k]) / d for k in range(1, lags + 1)])


def ljung_box(x: np.ndarray, lags: int) -> tuple[float, float]:
    n = len(x)
    a = acf(x, lags)
    q = n * (n + 2) * float(np.sum(a**2 / (n - np.arange(1, lags + 1))))
    return q, float(stats.chi2.sf(q, lags))


def robust_portmanteau(x: np.ndarray, lags: int) -> tuple[float, float]:
    """Heteroskedasticity-robust Box-Pierce (Lobato, Nankervis & Savin 2001): sum_k [sum_t x_t x_{t-k}]^2 / sum_t x_t^2 x_{t-k}^2 ~ chi2_lags."""
    xc = x - x.mean()
    q = 0.0
    for k in range(1, lags + 1):
        q += float(np.dot(xc[k:], xc[:-k])) ** 2 / float(np.sum(xc[k:] ** 2 * xc[:-k] ** 2))
    return q, float(stats.chi2.sf(q, lags))


def arch_lm(x: np.ndarray, q: int) -> dict[str, float]:
    """Engle (1982) LM test: regress e_t^2 on a constant and q lags of e_t^2 (e = x - mean); LM = T R^2 ~ chi2_q under H0."""
    e2 = (x - x.mean()) ** 2
    y = e2[q:]
    X = np.column_stack([np.ones(len(y))] + [e2[q - k:-k] for k in range(1, q + 1)])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    r2 = 1.0 - float(res @ res) / float(np.sum((y - y.mean()) ** 2))
    T = len(y)
    lm = T * r2
    f = (r2 / q) / ((1 - r2) / (T - q - 1))
    return {"lm": lm, "p": float(stats.chi2.sf(lm, q)), "r2": r2, "f": f, "p_f": float(stats.f.sf(f, q, T - q - 1))}


def a_acf_arch(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    pr = prep_series(res, p["input_kind"])
    r = pr.values
    lags = p["lags"]
    _need(len(r), max(50, 4 * lags), "autocorrelation / ARCH diagnostics")
    n = len(r)
    a1, a2, a3 = acf(r, lags), acf(r**2, lags), acf(np.abs(r), lags)
    band = 1.96 / math.sqrt(n)
    q1, p1 = ljung_box(r, lags)
    qr, pr_ = robust_portmanteau(r, lags)
    q2, p2 = ljung_box(r**2, lags)
    lm = arch_lm(r, min(lags, p["arch_lags"]))
    tab = _tab("Autocorrelation function", ["lag", "ACF returns", "ACF squared returns", "ACF absolute returns"],
               [[k + 1, a1[k], a2[k], a3[k]] for k in range(lags)], f"Approximate 95% band under iid: +/- {band:.4f}.")
    tests = _kv("Portmanteau and ARCH tests", {
        "n": n, "lags": lags, f"Ljung-Box Q({lags}) returns": q1, "p-value": p1,
        f"heteroskedasticity-robust Q({lags}) returns": qr, "robust p-value": pr_,
        f"Ljung-Box Q({lags}) squared returns": q2, "p-value (squared)": p2,
        f"ARCH-LM({min(lags, p['arch_lags'])}) LM statistic": lm["lm"], "ARCH-LM p-value (chi-square)": lm["p"],
        "ARCH-LM F statistic": lm["f"], "ARCH-LM p-value (F)": lm["p_f"], "ARCH-LM regression R^2": lm["r2"]},
        "Ljung-Box H0: no autocorrelation; ARCH-LM H0: no conditional heteroskedasticity (squared residuals unpredictable).")
    text = pr.notes + [
        "Where it fails: Ljung-Box assumes iid-type errors and over-rejects under volatility clustering (use the robust Q, which keeps "
        "its size); ARCH-LM has power against GARCH-type clustering but also rejects for level shifts and outliers, and says nothing "
        "about the direction of future returns.  With many lags some bars exceed the band by chance (about 5%).",
    ]
    return {"tables": [tests, tab],
            "series": [_ser("ACF of returns", {"ACF returns": a1, "upper 95%": np.full(lags, band), "lower 95%": np.full(lags, -band)},
                            x=list(range(1, lags + 1)), x_label="lag"),
                       _ser("ACF of squared returns", {"ACF squared": a2, "upper 95%": np.full(lags, band),
                                                       "lower 95%": np.full(lags, -band)}, x=list(range(1, lags + 1)), x_label="lag")],
            "text": text, "missing": {"n_missing": pr.n_missing, "n_observations": pr.n_raw}}


# --------------------------------------------------------------------------------------------------------------------
# B. Correlation network (MST + hierarchical order + absorption/eigen summary)
# --------------------------------------------------------------------------------------------------------------------
def mst_edges(C: np.ndarray) -> list[tuple[int, int, float]]:
    """Minimum spanning tree of the distance d_ij = sqrt(2 (1 - rho_ij)) (Mantegna 1999); returns (i, j, rho) per edge."""
    D = np.sqrt(np.maximum(2.0 * (1.0 - C), 0.0))
    np.fill_diagonal(D, 0.0)
    T = minimum_spanning_tree(D + 1e-12 * (1 - np.eye(len(C)))).tocoo()  # tiny offset: exact zeros are not dropped
    return sorted((int(i), int(j), float(C[i, j])) for i, j in zip(T.row, T.col))


def a_corr_network(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    pr = prep_panel(res, p["input_kind"])
    R = pr.values
    T, N = R.shape
    if N < 3 or N > 200:
        raise InvalidInputError("the correlation network needs between 3 and 200 columns")
    _need(T, max(30, N), "correlation network")
    if np.any(R.std(0, ddof=1) == 0):
        raise InvalidInputError("a selected column is constant after cleaning")
    C = np.corrcoef(R, rowvar=False)
    names = pr.names
    edges = mst_edges(C)
    deg = np.zeros(N, int)
    for i, j, _ in edges:
        deg[i] += 1
        deg[j] += 1
    D = np.sqrt(np.maximum(2.0 * (1.0 - C), 0.0))
    np.fill_diagonal(D, 0.0)
    Z = hierarchy.linkage(squareform(D, checks=False), method=p["linkage"])
    order = [int(i) for i in hierarchy.leaves_list(Z)]
    w = np.sort(np.linalg.eigvalsh(C))[::-1]
    k = p["absorption_k"] if p["absorption_k"] > 0 else max(1, int(math.ceil(N / 5)))
    k = min(k, N)
    mp_hi = (1.0 + math.sqrt(N / T)) ** 2
    ev = _kv("Eigen / absorption summary", {
        "rows T": T, "columns N": N, "largest eigenvalue": float(w[0]), "share of variance in largest eigenvalue": float(w[0] / N),
        f"absorption ratio (top {k} eigenvectors)": float(w[:k].sum() / N), "eigenvalues above Marchenko-Pastur edge": int(np.sum(w > mp_hi)),
        "MP upper edge (iid, q = N/T)": mp_hi, "mean off-diagonal correlation": float((C.sum() - N) / (N * (N - 1))),
        "participation ratio (sum w)^2 / sum w^2": float(w.sum() ** 2 / np.sum(w**2))},
        "Absorption ratio (Kritzman et al. 2011) = share of total variance carried by the top k eigenvectors of the correlation matrix.")
    et = _tab("Minimum spanning tree edges", ["a", "b", "correlation", "distance sqrt(2(1-rho))"],
              [[names[i], names[j], c, math.sqrt(max(2 * (1 - c), 0))] for i, j, c in sorted(edges, key=lambda e: -e[2])],
              f"{len(edges)} edges for {N} nodes (N - 1).")
    dt = _tab("Node degree in the tree", ["column", "degree"], [[names[i], int(deg[i])] for i in np.argsort(-deg)])
    ot = _tab("Hierarchical clustering order (" + p["linkage"] + " linkage on the same distance)", ["position", "column"],
              [[i + 1, names[j]] for i, j in enumerate(order)])
    text = pr.notes + [
        "The MST keeps only N-1 of the N(N-1)/2 correlations: it is a filter, and it is unstable (small changes in the sample reorder "
        "edges).  Correlations here are Pearson on the stated transformation, are estimated with noise of order 1/sqrt(T), and move "
        "with volatility; the Marchenko-Pastur edge assumes iid data, so heavy tails and clustering push eigenvalues above it.",
        "Hubs and clusters describe this sample only; they are not evidence of causal links.",
    ]
    return {"tables": [ev, et, dt, ot], "series": [_ser("Eigenvalues of the correlation matrix (descending)",
                                                         {"eigenvalue": w, "MP upper edge": np.full(N, mp_hi)},
                                                         x=list(range(1, N + 1)), x_label="rank")],
            "text": text, "missing": {"n_missing": pr.n_missing, "n_observations": pr.n_raw}}


# --------------------------------------------------------------------------------------------------------------------
# B. Microstructure measures from trades / quotes
# --------------------------------------------------------------------------------------------------------------------
def roll_spread(price: np.ndarray) -> dict[str, float | None]:
    """Roll (1984): with p_t = m_t + (s/2) q_t, q_t iid +-1 and m a random walk, Cov(dp_t, dp_{t-1}) = -s^2/4 so s = 2 sqrt(-cov).
    Undefined (returned as None) when the sample covariance is >= 0."""
    d = np.diff(price)
    cov = float(np.mean((d[1:] - d.mean()) * (d[:-1] - d.mean())))
    n = len(d)
    s = 2.0 * math.sqrt(-cov) if cov < 0 else None
    return {"serial_cov": cov, "spread": s, "n": n, "se_cov": float(np.std((d[1:] - d.mean()) * (d[:-1] - d.mean()), ddof=1) / math.sqrt(n - 1))}


def amihud(price: np.ndarray, volume: np.ndarray) -> dict[str, float]:
    """Amihud (2002) illiquidity: mean over bars of |return| / dollar volume (price x volume), return = simple return."""
    r = np.abs(price[1:] / price[:-1] - 1.0)
    dv = price[1:] * volume[1:]
    ok = dv > 0
    return {"amihud": float(np.mean(r[ok] / dv[ok])), "bars": int(ok.sum())}


def _hac_se(X: np.ndarray, e: np.ndarray, lags: int) -> np.ndarray:
    XtXi = np.linalg.inv(X.T @ X)
    u = X * e[:, None]
    S = u.T @ u
    for k in range(1, lags + 1):
        w = 1.0 - k / (lags + 1.0)
        G = u[k:].T @ u[:-k]
        S += w * (G + G.T)
    return np.sqrt(np.diag(XtXi @ S @ XtXi))


def kyle_lambda(dp: np.ndarray, signed_volume: np.ndarray) -> dict[str, float]:
    """Kyle-lambda regression dp_t = a + lambda x_t + e_t on signed volume x_t (price impact per unit of signed volume), with
    Newey-West standard errors (floor(4 (n/100)^(2/9)) lags)."""
    n = len(dp)
    X = np.column_stack([np.ones(n), signed_volume])
    b, *_ = np.linalg.lstsq(X, dp, rcond=None)
    e = dp - X @ b
    se = _hac_se(X, e, int(4 * (n / 100) ** (2 / 9)))
    return {"lambda": float(b[1]), "se": float(se[1]), "alpha": float(b[0]), "r2": float(1 - e @ e / np.sum((dp - dp.mean()) ** 2)), "n": n}


def corwin_schultz(high: np.ndarray, low: np.ndarray) -> dict[str, Any]:
    """Corwin & Schultz (2012) high-low spread from two-bar windows:
    beta = sum_{j=0,1} ln(H_{t+j}/L_{t+j})^2, gamma = ln(max(H_t,H_{t+1}) / min(L_t,L_{t+1}))^2,
    alpha = (sqrt(2 beta) - sqrt(beta)) / (3 - 2 sqrt 2) - sqrt(gamma / (3 - 2 sqrt 2)), S = 2 (e^alpha - 1) / (1 + e^alpha).
    Returns the mean of the raw two-bar estimates and of the estimates floored at 0, plus the share of negative estimates."""
    hl = np.log(high / low) ** 2
    beta = hl[:-1] + hl[1:]
    gamma = np.log(np.maximum(high[:-1], high[1:]) / np.minimum(low[:-1], low[1:])) ** 2
    k = 3.0 - 2.0 * math.sqrt(2.0)
    alpha = (np.sqrt(2.0 * beta) - np.sqrt(beta)) / k - np.sqrt(gamma / k)
    s = 2.0 * (np.exp(alpha) - 1.0) / (1.0 + np.exp(alpha))
    return {"mean_raw": float(s.mean()), "mean_floored": float(np.maximum(s, 0).mean()), "share_negative": float(np.mean(s < 0)),
            "n": len(s), "se_raw": float(s.std(ddof=1) / math.sqrt(len(s)))}


def vpin(volume: np.ndarray, buy_fraction: np.ndarray, bucket_volume: float, window: int) -> dict[str, Any]:
    """VPIN (Easley, Lopez de Prado & O'Hara 2012).  Bars are cut into equal-VOLUME buckets of ``bucket_volume``: a bar spanning
    a bucket boundary is split proportionally (its buy fraction is kept); VPIN_t = sum_{last ``window`` buckets} |V_buy - V_sell|
    / (window x bucket_volume).  ``buy_fraction`` is the share of each bar's volume that is buyer-initiated."""
    cum = np.concatenate([[0.0], np.cumsum(volume)])
    nb = int(cum[-1] // bucket_volume)
    if nb < window:
        return {"vpin": np.array([]), "buckets": nb}
    edges = np.arange(nb + 1) * bucket_volume
    cbuy = np.concatenate([[0.0], np.cumsum(volume * buy_fraction)])
    buy_at = np.interp(edges, cum, cbuy)  # piecewise-linear: proportional split inside a bar
    bvol = np.diff(buy_at)
    imb = np.abs(2.0 * bvol - bucket_volume)
    cs = np.concatenate([[0.0], np.cumsum(imb)])
    v = (cs[window:] - cs[:-window]) / (window * bucket_volume)
    return {"vpin": v, "buckets": nb}


COLUMN_DOC = ("price (trade price or close), volume (size), side (+1 buyer-initiated / -1 seller-initiated, optional), "
              "signed_volume (optional, overrides side x volume), bid, ask (quotes at the time of each trade, optional), "
              "high, low (bar high/low for Corwin-Schultz)")


def _pick(names: list[str], key: str) -> int | None:
    low = [n.lower().split(":")[-1] for n in names]
    return low.index(key) if key in low else None


def a_microstructure(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    f = res.frame
    names = list(res.names)
    notes = list(res.notes)
    col = {k: _pick(names, k) for k in ("price", "volume", "side", "signed_volume", "bid", "ask", "high", "low")}
    if col["price"] is None and col["high"] is None:
        raise InvalidInputError(f"microstructure needs documented column names (case-insensitive): {COLUMN_DOC}; got {names}")
    used = {k: f.iloc[:, i].to_numpy(float) for k, i in col.items() if i is not None}
    ok = np.ones(len(f), bool)
    for v in used.values():
        ok &= np.isfinite(v)
    dropped = int((~ok).sum())
    if dropped:
        notes.append(f"{dropped} of {len(f)} rows have a missing value in a used column: dropped (adjacent rows become neighbours)")
    used = {k: v[ok] for k, v in used.items()}
    tabs: list[dict[str, Any]] = []
    done: list[str] = []
    skipped: list[str] = []
    px = used.get("price")
    vol = used.get("volume")
    n = len(next(iter(used.values())))
    if px is not None and np.any(px <= 0):
        raise InvalidInputError("price must be strictly positive")
    if vol is not None and np.any(vol < 0):
        raise InvalidInputError("volume must be non-negative")
    if px is not None and n >= 30:
        r = roll_spread(px)
        tabs.append(_kv("Roll (1984) effective spread", {
            "serial covariance of price changes": r["serial_cov"], "s.e. of the covariance": r["se_cov"],
            "Roll spread 2 sqrt(-cov) (price units)": r["spread"],
            "Roll spread / mean price": None if r["spread"] is None else r["spread"] / float(px.mean()),
            "observations": r["n"]}, "Undefined (blank) when the covariance is not negative: the model is then rejected for this sample."))
        done.append("Roll")
    else:
        skipped.append("Roll: needs 'price' and at least 30 rows")
    if px is not None and vol is not None and n >= 30:
        a = amihud(px, vol)
        tabs.append(_kv("Amihud (2002) illiquidity", {"mean |return| / dollar volume": a["amihud"],
                                                       "x 10^6 (per million currency units traded)": a["amihud"] * 1e6,
                                                       "bars used": a["bars"]},
                        "Dollar volume = price x volume in the dataset's own units; bars with zero volume are excluded."))
        done.append("Amihud")
    else:
        skipped.append("Amihud: needs 'price' and 'volume'")
    sv = used.get("signed_volume")
    if sv is None and "side" in used and vol is not None:
        sv = used["side"] * vol
    if px is not None and sv is not None and n >= 60:
        if "bid" in used and "ask" in used:
            dpk = np.diff(0.5 * (used["bid"] + used["ask"]))
            basis = ("the change of the quote midpoint (bid + ask) / 2 from one row to the next, which avoids the bid-ask bounce of "
                     "trade prices; the quotes must therefore describe the book AFTER each trade")
        else:
            dpk = np.diff(px)
            basis = ("the change of the TRADE price (no quotes given): the bid-ask bounce is correlated with trade direction and "
                     "biases lambda upwards; supply bid/ask columns to use the quote midpoint instead")
        k = kyle_lambda(dpk, sv[1:])
        tabs.append(_kv("Kyle-lambda regression  dp_t = a + lambda x_t + e_t", {
            "lambda (price change per unit signed volume)": k["lambda"], "Newey-West s.e.": k["se"],
            "t-statistic": k["lambda"] / k["se"] if k["se"] > 0 else None, "R^2": k["r2"], "observations": k["n"]},
            "x_t is the signed volume of trade t (the dataset's own sign convention); dp_t is " + basis + ".  It is a regression "
            "coefficient, not an identified causal impact: signs that are themselves reactions to price change bias it."))
        done.append("Kyle lambda")
    else:
        skipped.append("Kyle lambda: needs 'price' and ('side' with 'volume' or 'signed_volume')")
    if "high" in used and "low" in used and n >= 30:
        if np.any(used["low"] <= 0) or np.any(used["high"] < used["low"]):
            raise InvalidInputError("high/low must be positive with high >= low")
        c = corwin_schultz(used["high"], used["low"])
        tabs.append(_kv("Corwin-Schultz (2012) high-low spread", {
            "mean of two-bar estimates (raw, negatives kept)": c["mean_raw"], "mean with negatives set to 0": c["mean_floored"],
            "share of negative estimates": c["share_negative"], "s.e. of the raw mean (naive)": c["se_raw"], "two-bar windows": c["n"]},
            "Relative spread (fraction of price).  Assumes the bar covers a continuously traded period; overnight gaps inflate the "
            "estimate and the floored mean is biased upwards."))
        done.append("Corwin-Schultz")
    else:
        skipped.append("Corwin-Schultz: needs 'high' and 'low'")
    if vol is not None and (px is not None) and n >= 100 and (("side" in used) or ("signed_volume" in used)):
        if "signed_volume" in used and "side" not in used:
            bf = np.where(vol > 0, np.clip(0.5 + 0.5 * used["signed_volume"] / np.where(vol > 0, vol, 1), 0, 1), 0.5)
            how = "buy fraction = (1 + signed_volume / volume) / 2"
        else:
            bf = (used["side"] > 0).astype(float)
            how = "buy fraction from the 'side' column (+1 buy)"
    elif vol is not None and px is not None and n >= 100:
        dp = np.diff(px, prepend=px[0])
        sd = float(np.std(dp[1:], ddof=1))
        bf = stats.norm.cdf(dp / sd) if sd > 0 else np.full(n, 0.5)
        how = "no side given: bulk volume classification, buy fraction = Phi(dp / sd(dp)) (Easley et al. 2012)"
    else:
        bf = None
        how = ""
    if bf is not None and vol is not None:
        bv = p["bucket_volume"] if p["bucket_volume"] > 0 else float(vol.sum()) / p["n_buckets"]
        v = vpin(vol, bf, bv, p["vpin_window"])
        if len(v["vpin"]):
            tabs.append(_kv("VPIN (volume-synchronised probability of informed trading)", {
                "bucket volume": bv, "buckets formed": v["buckets"], "window (buckets)": p["vpin_window"],
                "mean VPIN": float(v["vpin"].mean()), "last VPIN": float(v["vpin"][-1]), "max VPIN": float(v["vpin"].max()),
                "classification": how}, "Bucketing: equal-volume buckets, bars split proportionally across boundaries."))
            done.append("VPIN")
        else:
            skipped.append(f"VPIN: only {v['buckets']} buckets formed, fewer than the window {p['vpin_window']}; lower bucket_volume")
    else:
        skipped.append("VPIN: needs 'price' and 'volume'")
    if "bid" in used and "ask" in used and px is not None:
        if np.any(used["ask"] < used["bid"]) or np.any(used["bid"] <= 0):
            raise InvalidInputError("quotes must satisfy 0 < bid <= ask")
        mid = 0.5 * (used["bid"] + used["ask"])
        q = {"mean quoted spread / mid": float(np.mean((used["ask"] - used["bid"]) / mid))}
        sgn = used.get("side")
        if sgn is not None:
            q["mean effective spread / mid  2 side (p - mid) / mid"] = float(np.mean(2.0 * sgn * (px - mid) / mid))
        tabs.append(_kv("Quoted and effective spread", q, "Effective spread needs the trade sign from your 'side' column."))
        done.append("quoted/effective spread")
    if not tabs:
        raise InvalidInputError("no measure could be computed. " + "; ".join(skipped) + f". Documented columns: {COLUMN_DOC}")
    text = notes + [f"Computed: {', '.join(done)}."] + [f"Not computed - {s}" for s in skipped] + [
        "Documented columns (case-insensitive): " + COLUMN_DOC + ".",
        "Where it fails: Roll assumes iid trade direction and no information in order flow (positive covariance is common in real "
        "data and then no spread is defined); Amihud mixes price moves and volume and depends on the bar length; Kyle lambda needs "
        "correct trade signs; Corwin-Schultz is biased by overnight gaps, discrete prices and low liquidity; VPIN depends on the "
        "bucket size and classification, and its predictive power for toxicity is contested in the literature (UNVERIFIED here).",
    ]
    return {"tables": tabs, "series": [], "text": text, "missing": {"n_missing": dropped, "n_observations": len(f)}}


# --------------------------------------------------------------------------------------------------------------------
# registry
# --------------------------------------------------------------------------------------------------------------------
ANALYSES_EXT: list[Analysis] = [
    Analysis("hurst", "Hurst exponent: R/S and DFA",
             "Long-memory exponent of the increments by rescaled range (raw and Anis-Lloyd corrected) and DFA-1, each next to an "
             "iid-shuffle null of the same estimator. Limits: R/S is upward biased in finite samples; short memory, volatility "
             "clustering, heavy tails and breaks inflate H; scale-range overlap makes the slope s.e. naive.",
             "series", 200, [INPUT_KIND, SEED, P("n_shuffles", "int", 50, 0, 500, description="iid-shuffle replicates for the null")],
             a_hurst),
    Analysis("variance_ratio", "Variance-ratio test (Lo-MacKinlay)",
             "Variance ratios VR(q) with iid and heteroskedasticity-robust z statistics and a Chow-Denning joint test. Limits: "
             "z over-rejects under volatility clustering, asymptotics are poor for large q/T, a rejection is not a tradable edge.",
             "series", 60, [INPUT_KIND, P("horizons", "str", "2,5,10,20", description="comma-separated q values (2..500)")],
             a_variance_ratio),
    Analysis("change_points", "Change points: CUSUM and Bayesian online",
             "Binary-segmentation CUSUM with a permutation threshold and Adams-MacKay Bayesian online change-point detection "
             "(mean and variance) on the robustly standardised series. Limits: the permutation null assumes exchangeable values so "
             "clustering and autocorrelation give false breaks; small shifts are missed; BOCPD depends on hazard and prior; at most "
             "the most recent 3000 observations are used.",
             "series", 100,
             [INPUT_KIND, SEED, P("target", "str", "mean", choices=["mean", "variance"], description="what CUSUM looks for"),
              P("alpha", "float", 0.05, 0.001, 0.5, description="permutation p-value threshold per split"),
              P("n_perm", "int", 199, 49, 2000), P("min_segment", "int", 20, 5, 500), P("max_changes", "int", 10, 1, 50),
              P("expected_run_length", "float", 250.0, 10.0, 5000.0, description="BOCPD: 1 / hazard rate")],
             a_change_points),
    Analysis("entropy", "Sample and permutation entropy",
             "Sample entropy and normalised permutation entropy with a shuffle-surrogate test. Limits: biased low in short samples, "
             "SampEn depends on r and m, ties (rounded prices) lower PE, clustering lowers SampEn without predictability; at most "
             "5000 observations are used.", "series", 100,
             [INPUT_KIND, SEED, P("se_m", "int", 2, 1, 5), P("se_r", "float", 0.2, 0.05, 1.0, description="tolerance as a fraction of sd"),
              P("pe_order", "int", 4, 3, 7), P("pe_delay", "int", 1, 1, 20), P("n_surrogates", "int", 100, 20, 1000)],
             a_entropy),
    Analysis("tail_diagnostics", "Return distribution: QQ and Hill tail index",
             "QQ plot against the normal and a fitted Student-t, moment/normality statistics, and Hill tail-index estimates with "
             "stability plots for both tails. Limits: Hill assumes a Pareto-type tail, is sensitive to k and has optimistic standard "
             "errors under dependence; t-fit describes the body as much as the tails.", "series", 200,
             [INPUT_KIND, P("tail_fraction", "float", 0.05, 0.01, 0.25, description="k as a fraction of the one-sided sample")],
             a_tail_diagnostics),
    Analysis("seasonality", "Calendar seasonality with permutation tests",
             "Day-of-week, month and (for intraday dates) hour effects in mean return or in absolute return, with permutation p-values, "
             "within-family max-|t| and Holm-adjusted p-values and an omnibus test. Limits: dozens of buckets are tested at once "
             "(multiplicity), permutation assumes exchangeability, no time-zone or holiday handling; calendar effects found this way "
             "need out-of-sample confirmation.", "series", 100,
             [INPUT_KIND, SEED, P("statistic", "str", "mean", choices=["mean", "abs_return"]),
              P("n_perm", "int", 999, 99, 9999)], a_seasonality),
    Analysis("drawdowns", "Drawdown analytics and Ulcer index",
             "Underwater curve, table of the worst drawdown episodes with peak/trough/recovery and durations, Ulcer and pain indices. "
             "Limits: path-dependent and sample-dependent; durations are in bars; maximum drawdown of a finite sample understates "
             "what the process can do. input_kind price/level uses the series itself, return compounds it.", "series", 10,
             [P("input_kind", "str", "price", choices=["price", "return", "level"]),
              P("top_n", "int", 5, 1, 50)], a_drawdowns),
    Analysis("acf_arch", "Autocorrelation and ARCH-LM diagnostics",
             "ACF of returns, squared and absolute returns with 95% bands, Ljung-Box, a heteroskedasticity-robust portmanteau and "
             "Engle's ARCH-LM test. Limits: Ljung-Box over-rejects under volatility clustering, ARCH-LM also rejects for outliers "
             "and level shifts, neither says anything about the direction of returns.", "series", 50,
             [INPUT_KIND, P("lags", "int", 20, 1, 100), P("arch_lags", "int", 5, 1, 50)], a_acf_arch),
    Analysis("corr_network", "Correlation network: MST, clustering and absorption",
             "Minimum spanning tree of the correlation distance, hierarchical-clustering order and eigen/absorption summary "
             "(Marchenko-Pastur edge) of 3 to 200 columns. Limits: the MST is an unstable filter, correlations are "
             "noisy (~1/sqrt(T)) and time-varying, the MP edge assumes iid data; structure is descriptive, not causal.", "panel", 30,
             [P("input_kind", "str", "price", choices=["price", "return"], description="price: simple returns are computed"),
              P("linkage", "str", "average", choices=["average", "single", "complete", "ward"]),
              P("absorption_k", "int", 0, 0, 100, description="0 = ceil(N/5)")], a_corr_network),
    Analysis("microstructure", "Microstructure: Roll, Amihud, Kyle, Corwin-Schultz, VPIN",
             "Liquidity and order-flow measures from trade/quote columns YOU uploaded (names case-insensitive): " + COLUMN_DOC
             + ". Select those columns as the panel. Measures whose columns are missing are listed as not computed. Limits: Roll needs "
             "negative serial covariance, Amihud depends on bar length, Kyle needs correct trade signs, Corwin-Schultz is biased by "
             "gaps, VPIN depends on bucketing/classification; nothing is inferred when a column is absent.", "panel", 30,
             [P("bucket_volume", "float", 0.0, 0.0, 1e15, description="VPIN bucket volume; 0 = total volume / n_buckets"),
              P("n_buckets", "int", 50, 5, 10000), P("vpin_window", "int", 10, 2, 1000)], a_microstructure),
]
