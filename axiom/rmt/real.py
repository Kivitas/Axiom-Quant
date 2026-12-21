"""Random-matrix diagnostics on real (or simulated) return panels: rolling spectra, drawdown labels, predictive AUC,
out-of-sample minimum-variance tests.

Reuses :mod:`axiom.rmt.core` (Marchenko-Pastur edges, sample correlation, Ledoit-Wolf, eigenvalue clipping, IPR,
absorption ratio, minimum-variance weights).

Conventions
-----------
* ``q = N/T`` and the Marchenko-Pastur upper edge is ``(1 + sqrt(q))^2`` for a correlation matrix of unit-variance noise.
* A finite-size (Tracy-Widom) edge is also reported: with Johnstone's centring/scaling
  ``mu = (sqrt(T-1)+sqrt(N))^2 / T``, ``sigma = (sqrt(T-1)+sqrt(N))/T * (1/sqrt(T-1)+1/sqrt(N))^(1/3)`` the largest noise
  eigenvalue is approximately ``mu + sigma * TW1``; the edge used is ``mu + TW95 * sigma`` with ``TW95 = 0.9793``
  (95% quantile of Tracy-Widom beta=1, a literature value from memory: UNVERIFIED as a constant, but the exceedance rate
  on pure Gaussian noise is checked by simulation in the tests and the benchmark).
* All "labels" (drawdown episodes, recessions) are computed from data by the functions below; no dates are typed in.
Limits: windows overlap, so rolling statistics are strongly autocorrelated; returns are heavy-tailed and heteroskedastic
(the iid-noise MP/TW laws are only a reference), and daily data from different portfolios are synchronous.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from axiom.rmt import core as C

TW95 = 0.9793  # UNVERIFIED literature constant (TW1 95% quantile); checked by simulation in tests/benchmark


# ----------------------------------------------------------------------------------------------- spectra
def tw_edge(N: int, T: int, z: float = TW95) -> float:
    """Finite-size upper edge for the largest noise eigenvalue (Johnstone scaling + Tracy-Widom quantile ``z``)."""
    a = np.sqrt(T - 1.0) + np.sqrt(N)
    mu = a**2 / T
    sig = a / T * (1.0 / np.sqrt(T - 1.0) + 1.0 / np.sqrt(N)) ** (1.0 / 3.0)
    return float(mu + z * sig)


def window_spectrum(X: np.ndarray, k: int | None = None) -> dict:
    """Spectral statistics of the sample correlation of X (T x N, no NaN). Returns also the sorted eigen-system."""
    T, N = X.shape
    if T <= N:
        raise ValueError("need T > N")
    k = max(1, N // 5) if k is None else k
    Cm = C.sample_corr(X)
    w, V = np.linalg.eigh(Cm)
    w, V = w[::-1], V[:, ::-1]
    q = N / T
    p = np.clip(w, 1e-15, None) / w.sum()
    ipr = C.inverse_participation_ratio(V)
    sd = X.std(0, ddof=1)
    var_ew = (Cm * np.outer(sd, sd)).sum() / N**2
    return {
        "N": N,
        "T": T,
        "lam1": float(w[0]),
        "share1": float(w[0] / w.sum()),
        "n_above_mp": int((w > (1 + np.sqrt(q)) ** 2).sum()),
        "n_above_tw": int((w > tw_edge(N, T)).sum()),
        "ipr1": float(ipr[0]),
        "ipr_top3": float(ipr[:3].mean()),
        "ipr_median": float(np.median(ipr)),
        "ar": C.absorption_ratio(w, k),
        "entropy": float(-(p * np.log(p)).sum() / np.log(N)) if N > 1 else float("nan"),
        "mean_corr": float((Cm.sum() - N) / (N * (N - 1))) if N > 1 else float("nan"),
        "div_ratio": float(sd.mean() / np.sqrt(var_ew)),
        "_w": w,
        "_v1": V[:, 0],
    }


SERIES_KEYS = ["lam1", "share1", "n_above_mp", "n_above_tw", "ipr1", "ipr_top3", "ipr_median", "ar", "entropy",
               "mean_corr", "div_ratio", "N", "overlap", "overlap_far"]


def rolling_rmt(R: np.ndarray | pd.DataFrame, window: int, step: int = 21, k: int | None = None,
                phase: int | None = None) -> pd.DataFrame:
    """Rolling-window spectral statistics, indexed by the integer position of the last observation of each window
    (or its date if ``R`` is a DataFrame).  Columns with any NaN inside a window are excluded for that window
    (``N`` records how many assets were used); ``overlap`` is |cos| between consecutive top eigenvectors on the
    common assets and ``overlap_far`` the same against the window ``window//step`` steps earlier (no shared data). If ``phase`` is given, only windows whose last position p satisfies p % step == phase are used, so
    that windows of different lengths share a common grid."""
    idx = R.index if isinstance(R, pd.DataFrame) else None
    A = np.asarray(R, dtype=float)
    T, Ntot = A.shape
    rows, ends = [], []
    prev = None
    hist: list[np.ndarray] = []
    lag = max(1, window // step)  # 'far' overlap compares with the window one full length earlier (no shared data)
    e0 = window
    if phase is not None:
        while (e0 - 1) % step != phase:
            e0 += 1
    for e in range(e0, T + 1, step):
        X = A[e - window : e]
        m = ~np.isnan(X).any(0)
        if m.sum() < 5 or window <= m.sum():
            continue
        s = window_spectrum(X[:, m], k)
        v = np.full(Ntot, np.nan)
        v[m] = s.pop("_v1")
        s.pop("_w")
        ov = np.nan
        if prev is not None:
            c = ~np.isnan(prev) & ~np.isnan(v)
            if c.sum() >= 5:
                a, b = prev[c], v[c]
                ov = float(abs(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)))
        s["overlap"] = ov
        s["overlap_far"] = np.nan
        if len(hist) >= lag:
            far = hist[-lag]
            c = ~np.isnan(far) & ~np.isnan(v)
            if c.sum() >= 5:
                s["overlap_far"] = float(abs(far[c] @ v[c]) / (np.linalg.norm(far[c]) * np.linalg.norm(v[c])))
        hist.append(v)
        hist = hist[-lag:]
        prev = v
        rows.append(s)
        ends.append(e - 1)
    if not rows:
        idx_name = "date" if idx is not None else "end"
        empty_idx = idx[:0].copy() if idx is not None else pd.Index([], dtype=int, name=idx_name)
        empty_idx.name = idx_name
        return pd.DataFrame(columns=SERIES_KEYS, index=empty_idx)
    df = pd.DataFrame(rows)[SERIES_KEYS]
    df.index = pd.Index(ends, name="end")
    if idx is not None:
        df.index = idx[np.asarray(ends)]
        df.index.name = "date"
    return df


# --------------------------------------------------------------------------------------- simulated structure
def simulate_step_panel(T: int, N: int, rho0: float, rho1: float, t0: int, seed: int) -> np.ndarray:
    """One-factor panel x_i = sqrt(rho_t) f + sqrt(1-rho_t) e_i with unit variances; rho_t = rho0 for t<t0 else rho1.
    The population correlation matrix has lambda_1 = 1 + (N-1) rho_t, all other eigenvalues 1 - rho_t."""
    rng = np.random.default_rng(seed)
    rho = np.where(np.arange(T) < t0, rho0, rho1)[:, None]
    f = rng.standard_normal((T, 1))
    e = rng.standard_normal((T, N))
    return np.sqrt(rho) * f + np.sqrt(1 - rho) * e


def detection_delay(df: pd.DataFrame, t0: int, col: str = "share1", nsig: float = 3.0, persist: int = 3) -> dict:
    """Days after the true change point t0 at which ``col`` first exceeds baseline mean + nsig*sd for ``persist``
    consecutive windows. The baseline is every window that ends at or before t0 (entirely pre-change)."""
    pre = df[df.index <= t0][col].to_numpy()
    thr = pre.mean() + nsig * pre.std(ddof=1)
    post = df[df.index > t0]
    hit = (post[col].to_numpy() > thr).astype(int)
    for i in range(len(hit) - persist + 1):
        if hit[i : i + persist].all():
            return {"delay": int(post.index[i] - t0), "threshold": float(thr), "baseline_mean": float(pre.mean())}
    return {"delay": None, "threshold": float(thr), "baseline_mean": float(pre.mean())}


# ----------------------------------------------------------------------------------------------- drawdowns
def drawdown_series(logwealth: np.ndarray) -> np.ndarray:
    """Drawdown from the running peak, as a (non-positive) simple return."""
    return np.exp(logwealth - np.maximum.accumulate(logwealth)) - 1.0


def drawdown_episodes(logwealth: np.ndarray, threshold: float) -> list[dict]:
    """Peak-to-recovery episodes whose maximum drawdown is at least ``threshold`` (e.g. 0.20).

    ``peak`` is the index of the running peak preceding the episode (the *onset*), ``breach`` the first index at which
    the drawdown reaches ``-threshold`` (the first date at which the episode is observable in real time),
    ``trough`` the index of the minimum and ``end`` the recovery index (or the last index, flagged ``open``)."""
    dd = drawdown_series(logwealth)
    out = []
    n = len(dd)
    i = 0
    while i < n:
        if dd[i] < 0:
            p = i - 1
            j = i
            while j < n and dd[j] < 0:
                j += 1
            seg = dd[i:j]
            if seg.min() <= -threshold:
                br = i + int(np.argmax(seg <= -threshold))
                out.append({"peak": p, "breach": br, "trough": i + int(seg.argmin()), "end": min(j, n - 1),
                            "depth": float(-seg.min()), "open": bool(j >= n)})
            i = j
        else:
            i += 1
    return out


def forward_breach_label(n: int, breaches: list[int], grid: np.ndarray, horizon: int) -> np.ndarray:
    """y[g] = 1 if some breach index lies in (grid[g], grid[g]+horizon]."""
    b = np.sort(np.asarray(breaches, dtype=int))
    if len(b) == 0:
        return np.zeros(len(grid), dtype=int)
    j = np.searchsorted(b, grid, side="right")
    nxt = np.where(j < len(b), b[np.minimum(j, len(b) - 1)], n + horizon + 1)
    return (nxt - grid <= horizon).astype(int)


# ------------------------------------------------------------------------------------------------ statistics
def auc(y: np.ndarray, score: np.ndarray) -> float:
    """Mann-Whitney AUC with mid-ranks (ties -> 0.5)."""
    y = np.asarray(y).astype(bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = stats.rankdata(score)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def block_indices(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    """Circular moving-block bootstrap indices."""
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n, nb)
    return ((starts[:, None] + np.arange(block)[None, :]) % n).ravel()[:n]


def block_bootstrap_auc(y: np.ndarray, scores: dict[str, np.ndarray], block: int, n_boot: int, seed: int) -> dict:
    """Paired block-bootstrap of AUCs for several scores on the same sample. Returns point estimates, 95% percentile
    CIs and, for each score, the CI of the AUC difference versus the first score."""
    rng = np.random.default_rng(seed)
    names = list(scores)
    pt = {k: auc(y, scores[k]) for k in names}
    draws = {k: [] for k in names}
    n = len(y)
    for _ in range(n_boot):
        ix = block_indices(n, block, rng)
        for k in names:
            draws[k].append(auc(y[ix], scores[k][ix]))
    D = {k: np.array(v) for k, v in draws.items()}
    out = {}
    for k in names:
        ok = ~np.isnan(D[k])
        lo, hi = np.nanpercentile(D[k], [2.5, 97.5]) if ok.any() else (np.nan, np.nan)
        e = {"auc": pt[k], "lo": float(lo), "hi": float(hi)}
        if k != names[0]:
            dd = D[k] - D[names[0]]
            e["diff_vs_base"] = pt[k] - pt[names[0]]
            e["diff_lo"], e["diff_hi"] = (float(x) for x in np.nanpercentile(dd, [2.5, 97.5]))
        out[k] = e
    return out


def expanding_rank(x: np.ndarray, min_hist: int) -> np.ndarray:
    """Percentile rank of x[t] within x[0..t] (uses only past and present). NaN for the first ``min_hist`` points."""
    n = len(x)
    out = np.full(n, np.nan)
    start = max(0, min_hist)
    for t in range(start, n):
        if t == 0:
            out[t] = 0.5
        else:
            h = x[: t + 1]
            out[t] = (h < x[t]).sum() / t + 0.5 * ((h == x[t]).sum() - 1) / t
    return out


def newey_west_var(d: np.ndarray, lags: int) -> float:
    """Bartlett-kernel long-run variance of the mean of d (returns var of sqrt(n)*mean)."""
    d = np.asarray(d, float) - np.mean(d)
    n = len(d)
    v = d @ d / n
    for L in range(1, lags + 1):
        g = d[L:] @ d[:-L] / n
        v += 2 * (1 - L / (lags + 1)) * g
    return float(v)


def dm_test(ra: np.ndarray, rb: np.ndarray, lags: int = 21) -> dict:
    """Diebold-Mariano-style test on squared out-of-sample returns, d_t = ra_t^2 - rb_t^2; H0: E d = 0 (two-sided,
    normal reference, Newey-West long-run variance). Negative statistic: A has the smaller second moment."""
    d = np.asarray(ra) ** 2 - np.asarray(rb) ** 2
    n = len(d)
    lv = newey_west_var(d, lags)
    t = float(d.mean() / np.sqrt(lv / n)) if lv > 0 else float("nan")
    return {"mean_diff": float(d.mean()), "stat": t, "p": float(2 * stats.norm.sf(abs(t))), "n": n}


# --------------------------------------------------------------------------------------- portfolio backtest
def cov_estimate(X: np.ndarray, kind: str) -> np.ndarray:
    """Covariance estimate from a window X (T x N, decimal returns)."""
    if kind == "sample":
        return np.atleast_2d(np.cov(X, rowvar=False))
    if kind == "lw":
        return C.ledoit_wolf(X)[0]
    if kind == "clip":
        sd = X.std(0, ddof=1)
        return C.clip_denoise(C.sample_corr(X), X.shape[0]) * np.outer(sd, sd)
    raise ValueError(kind)


@dataclass
class BacktestResult:
    returns: dict[str, pd.Series]  # gross daily portfolio returns
    turnover: dict[str, np.ndarray]  # one-way turnover (sum |dw|) per rebalance
    reb_dates: pd.DatetimeIndex
    gross_leverage: dict[str, float]
    n_assets: np.ndarray
    lw_delta: float
    n_nan_hold_flat: int = 0


def minvar_backtest(
    R: pd.DataFrame,
    window: int,
    hold: int = 21,
    kinds=("sample", "lw", "clip", "ew"),
    scale: float = 100.0,
) -> BacktestResult:
    """Rolling minimum-variance (fully invested, shorts allowed) backtest.

    Input returns ``R`` are assumed to be expressed in percentage points by default (``scale=100.0``,
    matching Fama-French / percent-unit panels) and are divided by ``scale`` to obtain decimal returns.
    Pass ``scale=1.0`` if ``R`` is already in decimal return units.

    At each rebalance index t (every ``hold`` days from ``window``), weights come from returns R[t-window:t] only and
    are held (buy-and-hold drift) over R[t:t+hold]. Assets with any NaN in the estimation window are excluded
    (weight 0); a NaN return in the holding period of a selected asset is treated as 0 for that day and counted in
    ``n_nan_hold_flat``. ``ew`` is 1/N over the same eligible assets."""
    if scale <= 0:
        raise ValueError("scale must be positive")
    A = np.asarray(R, dtype=float) / scale
    T, Ntot = A.shape
    if T <= window:
        raise ValueError(f"need T > window (got T={T}, window={window})")
    rets = {k: [] for k in kinds}
    turn = {k: [] for k in kinds}
    gross = {k: [] for k in kinds}
    wd = {k: np.zeros(Ntot) for k in kinds}
    dates, nas, deltas = [], [], []
    n_filled = 0
    for t in range(window, T, hold):
        X = A[t - window : t]
        m = ~np.isnan(X).any(0)
        H = A[t : t + hold]
        nan_h = int(np.isnan(H[:, m]).sum())
        if nan_h:  # unreported day for a held asset: price assumed flat that day (counted and reported, not silent)
            H = np.where(np.isnan(H), 0.0, H)
            n_filled += nan_h
        Xm = X[:, m]
        n = m.sum()
        nas.append(n)
        dates.append(R.index[t])
        for k in kinds:
            if k == "ew":
                w = np.full(n, 1.0 / n)
            else:
                if k == "lw":
                    S, dl = C.ledoit_wolf(Xm)
                    deltas.append(dl)
                else:
                    S = cov_estimate(Xm, k)
                w = C.min_variance_weights(S)
            wf = np.zeros(Ntot)
            wf[m] = w
            turn[k].append(float(np.abs(wf - wd[k]).sum()))
            gross[k].append(float(np.abs(wf).sum()))
            G = np.cumprod(1.0 + H[:, m], axis=0)
            V = (G * w).sum(1)
            Vprev = np.concatenate([[1.0], V[:-1]])
            with np.errstate(divide="ignore", invalid="ignore"):
                rets[k].append(np.where(Vprev != 0.0, V / Vprev - 1.0, np.nan))
            wnew = np.zeros(Ntot)
            if V[-1] != 0.0:
                wnew[m] = w * G[-1] / V[-1]
            wd[k] = wnew
    didx = R.index[window:]
    out = {k: pd.Series(np.concatenate(v), index=didx[: sum(len(x) for x in v)]) for k, v in rets.items()}
    return BacktestResult(out, {k: np.array(v) for k, v in turn.items()}, pd.DatetimeIndex(dates),
                          {k: float(np.mean(v)) for k, v in gross.items()}, np.array(nas),
                          float(np.mean(deltas)) if deltas else float("nan"), n_filled)


def net_returns(res: BacktestResult, kind: str, cost_bps: float, hold: int = 21) -> pd.Series:
    """Gross returns minus proportional cost (cost_bps per unit of one-way turnover), charged on the first day of each hold."""
    r = res.returns[kind].copy()
    pos = r.index.get_indexer(res.reb_dates)
    mask = pos >= 0
    r.iloc[pos[mask]] -= cost_bps * 1e-4 * res.turnover[kind][mask]
    return r


def perf(r: pd.Series, rf: pd.Series) -> dict:
    ex = r - rf.reindex(r.index).fillna(0.0)
    r_std = float(r.std(ddof=1)) if len(r) > 1 else float("nan")
    ex_std = float(ex.std(ddof=1)) if len(ex) > 1 else float("nan")
    sharpe = float(ex.mean() / ex_std * np.sqrt(252)) if (np.isfinite(ex_std) and ex_std > 0.0) else float("nan")
    return {"vol_ann": float(r_std * np.sqrt(252)), "mean_ann": float(r.mean() * 252),
            "sharpe": sharpe, "n": int(len(r))}
