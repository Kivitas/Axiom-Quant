"""Evaluation of quantile forecasts: proper scores, calibration, Diebold-Mariano tests and a rolling-origin harness.

Notation: ``y`` realised values, ``q`` quantile forecasts with shape (..., K) at levels ``tau`` (default the nine deciles
0.1..0.9 of :data:`axiom.forecasting.baselines.LEVELS`).

* Pinball (quantile) loss  rho_tau(y, q) = (tau - 1{y < q}) (y - q).  Its expectation is minimised by the true
  tau-quantile (verified by simulation in the tests). ``pinball_loss`` averages over the K levels.
* CRPS from quantiles: CRPS(F, y) = 2 * int_0^1 rho_u(y, F^{-1}(u)) du. With only K quantiles we use the midpoint rule,
  ``2 * sum_k w_k rho_{tau_k}``, with cell weights w_k = half the distance to each neighbouring level. The two outer
  cells either stop at the outer half-spacing (``tails="ignore"``; tail mass [0,0.05] and [0.95,1] dropped, biased low)
  or are extended to 0 and 1 (``tails="extend"``; assumes the outermost quantile is representative of the whole tail,
  biased high for heavy tails). The bias against the exact Gaussian CRPS is measured in the tests; this is an
  APPROXIMATION and is only used for model comparison on the same quantile grid.
* Winkler score of the central (1-alpha) interval [l,u]: (u-l) + (2/alpha)(l-y)_+ + (2/alpha)(y-u)_+ (alpha=0.2 here).
* MASE: mean|e| scaled by the in-sample mean |y_t - y_{t-m}| (m=1 non-seasonal).
* PIT with nine quantiles: the y-values fall into ten bins (-inf,q.1],(q.1,q.2],...,(q.9,inf); a calibrated forecaster
  puts 10% in each. This is the exact discrete PIT (no tail extrapolation). ``quantile_reliability`` gives the observed
  frequency of y <= q_tau for each level. Overlapping multi-step targets are dependent, so the chi-square p-value is
  indicative only (dependence inflates the rejection rate).
* Diebold-Mariano (1995) with HAC (rectangular, h-1 lags; Bartlett fallback if the estimate is non-positive) variance
  and the Harvey-Leybourne-Newbold (1997) small-sample correction with Student-t(n-1) reference.
* ``rolling_origin`` = expanding/rolling-window pseudo-out-of-sample harness: for every origin ``o`` the history
  ``y[o-ctx:o]`` is given to each forecaster, targets are ``y[o+h-1]``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy import stats

from .baselines import LEVELS, Forecaster


# ----------------------------------------------------------------------------------------------- proper scores
def pinball_each(y, q, levels=LEVELS) -> np.ndarray:
    """rho_tau(y, q_tau) per level: shape (..., K)."""
    y = np.asarray(y, float)[..., None]
    q = np.asarray(q, float)
    tau = np.asarray(levels, float)
    d = y - q
    return np.maximum(tau * d, (tau - 1.0) * d)


def pinball_loss(y, q, levels=LEVELS) -> np.ndarray:
    """Mean pinball loss over the levels (shape of ``y``)."""
    return pinball_each(y, q, levels).mean(axis=-1)


def _cell_weights(levels, tails: str) -> np.ndarray:
    t = np.asarray(levels, float)
    if len(t) == 1:
        return np.array([1.0]) if tails == "extend" else np.array([0.0])
    inner = (t[1:] + t[:-1]) / 2.0
    lo = 0.0 if tails == "extend" else t[0] - (t[1] - t[0]) / 2.0
    hi = 1.0 if tails == "extend" else t[-1] + (t[-1] - t[-2]) / 2.0
    edges = np.concatenate([[lo], inner, [hi]])
    return np.diff(edges)


def crps_from_quantiles(y, q, levels=LEVELS, tails: str = "ignore") -> np.ndarray:
    """Approximate CRPS = 2 * sum_k w_k rho_{tau_k}(y, q_k) (midpoint rule, see module docstring)."""
    if tails not in ("ignore", "extend"):
        raise ValueError("tails must be 'ignore' or 'extend'")
    w = _cell_weights(levels, tails)
    return 2.0 * (pinball_each(y, q, levels) * w).sum(axis=-1)


def gaussian_crps(y, mu, sigma) -> np.ndarray:
    """Exact CRPS of N(mu, sigma^2): sigma [ z (2 Phi(z) - 1) + 2 phi(z) - 1/sqrt(pi) ], z = (y-mu)/sigma."""
    z = (np.asarray(y, float) - mu) / sigma
    return sigma * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / np.sqrt(np.pi))


def interval_coverage(y, lo, hi) -> np.ndarray:
    y = np.asarray(y, float)
    return ((y >= lo) & (y <= hi)).astype(float)


def winkler_score(y, lo, hi, alpha: float = 0.2) -> np.ndarray:
    y = np.asarray(y, float)
    return (hi - lo) + (2.0 / alpha) * np.maximum(lo - y, 0.0) + (2.0 / alpha) * np.maximum(y - hi, 0.0)


def mase(y, point, insample, m: int = 1) -> float:
    insample = np.asarray(insample, float)
    scale = float(np.mean(np.abs(insample[m:] - insample[:-m])))
    err = float(np.mean(np.abs(np.asarray(y) - np.asarray(point))))
    if scale <= 0.0:
        return float("nan") if err > 0.0 else 0.0
    return float(err / scale)


# ----------------------------------------------------------------------------------------------- calibration
def pit_bin_counts(y, q) -> np.ndarray:
    """Counts of y in the K+1 bins cut by the K quantiles (y <= q_1, q_1 < y <= q_2, ..., y > q_K)."""
    y = np.asarray(y, float).ravel()
    q = np.asarray(q, float).reshape(len(y), -1)
    idx = (y[:, None] > q).sum(axis=1)  # number of quantiles strictly below y
    return np.bincount(idx, minlength=q.shape[1] + 1)


def quantile_reliability(y, q) -> np.ndarray:
    """Observed frequency of y <= q_tau for every level (should equal tau when calibrated)."""
    y = np.asarray(y, float).ravel()
    q = np.asarray(q, float).reshape(len(y), -1)
    return (y[:, None] <= q).mean(axis=0)


def pit_chi2(counts) -> tuple[float, float]:
    """Chi-square statistic and p-value of the bin counts against equal-probability bins (dependence ignored)."""
    c = np.asarray(counts, float)
    n = c.sum()
    if n == 0 or len(c) == 0:
        return float("nan"), float("nan")
    expected = n / len(c)
    chi2 = float(((c - expected) ** 2 / expected).sum())
    return chi2, float(stats.chi2.sf(chi2, len(c) - 1))


# ----------------------------------------------------------------------------------------------- Diebold-Mariano
def dm_test(loss_a, loss_b, h: int = 1, harvey: bool = True) -> dict:
    """Diebold-Mariano test of equal expected loss, ``d_t = loss_a - loss_b``; ``mean_diff > 0`` favours model B.

    ``h`` = forecast horizon in units of the sampling of the loss series (loss differentials of h-step forecasts are
    MA(h-1)). Variance: rectangular HAC with h-1 lags (DM 1995); if that estimate is <= 0, Bartlett weights are used
    (flagged in ``kernel``). Harvey et al. (1997): DM* = DM * sqrt((n+1-2h+h(h-1)/n)/n), compared with t(n-1).
    Two-sided p-value ``p`` and one-sided ``p_b_better`` (H1: B has lower expected loss).
    """
    a, b = np.asarray(loss_a, float), np.asarray(loss_b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    d = (a - b)[ok]
    n = len(d)
    h = int(max(h, 1))
    if n < max(8, 2 * h):
        return {"stat": float("nan"), "p": float("nan"), "p_b_better": float("nan"), "mean_diff": float("nan"), "n": n, "kernel": "n/a"}
    dbar = float(d.mean())
    dc = d - dbar
    gam = np.array([np.dot(dc[k:], dc[: n - k]) / n for k in range(h)])
    var = gam[0] + 2.0 * gam[1:].sum()
    kernel = "rectangular"
    if var <= 0:
        w = 1.0 - np.arange(1, h) / h
        var = gam[0] + 2.0 * (w * gam[1:]).sum()
        kernel = "bartlett"
    if var <= 0 or not np.isfinite(var):
        return {"stat": float("nan"), "p": float("nan"), "p_b_better": float("nan"), "mean_diff": dbar, "n": n, "kernel": "degenerate"}
    stat = dbar / np.sqrt(var / n)
    if harvey:
        corr = (n + 1 - 2 * h + h * (h - 1) / n) / n
        stat = stat * np.sqrt(max(corr, 1e-12))
        dist = stats.t(n - 1)
    else:
        dist = stats.norm
    return {
        "stat": float(stat),
        "p": float(2 * dist.sf(abs(stat))),
        "p_b_better": float(dist.sf(stat)),
        "mean_diff": dbar,
        "n": n,
        "kernel": kernel,
    }


def holm_adjust(pvals) -> np.ndarray:
    """Holm step-down adjusted p-values (NaN-safe: NaNs stay NaN and do not count as comparisons)."""
    p = np.asarray(pvals, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    pv = p[ok]
    m = len(pv)
    order = np.argsort(pv)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * pv[i])
        adj[i] = min(1.0, run)
    out[ok] = adj
    return out


# ----------------------------------------------------------------------------------------------- scoring bundle
def score_forecasts(y, point, q, levels=LEVELS, insample_scale=None) -> dict:
    """All metrics for one (model, horizon): arrays ``y`` (n,), ``point`` (n,), ``q`` (n, K). NaN targets are skipped.
    ``insample_scale`` (n,) = per-origin mean |y_t - y_{t-1}| of the history: MASE = mean(|e_i| / scale_i)."""
    y = np.asarray(y, float)
    ok = np.isfinite(y)
    scale = None if insample_scale is None else np.asarray(insample_scale, float)[ok]
    y, point, q = y[ok], np.asarray(point, float)[ok], np.asarray(q, float)[ok]
    n = len(y)
    if n == 0:
        return {"n": 0}
    lv = np.asarray(levels, float)
    lo, hi = q[:, 0], q[:, -1]
    alpha = float(1.0 - (lv[-1] - lv[0]))
    pct = int(round(100 * (lv[-1] - lv[0])))
    lo_pct = int(round(100 * lv[0]))
    hi_pct = int(round(100 * lv[-1]))
    pin = pinball_each(y, q, levels)
    out = {
        "n": int(n),
        "pinball": float(pin.mean()),
        "pinball_by_level": pin.mean(axis=0).tolist(),
        "crps": float(crps_from_quantiles(y, q, levels).mean()),
        "mae": float(np.mean(np.abs(y - point))),
        "pit_counts": pit_bin_counts(y, q).tolist(),
        "reliability": quantile_reliability(y, q).tolist(),
    }
    if len(lv) >= 2 and alpha > 0.0:
        cov_key = "cov80" if pct == 80 else f"cov{pct}"
        wink_key = "winkler80" if pct == 80 else f"winkler{pct}"
        lo_key = "below10" if pct == 80 and lo_pct == 10 else f"below{lo_pct}"
        hi_key = "above90" if pct == 80 and hi_pct == 90 else f"above{hi_pct}"
        out[cov_key] = float(interval_coverage(y, lo, hi).mean())
        out[wink_key] = float(winkler_score(y, lo, hi, alpha).mean())
        out[lo_key] = float((y < lo).mean())
        out[hi_key] = float((y > hi).mean())
    if scale is not None:
        errs = np.abs(y - point)
        ratios = np.where(scale > 0.0, errs / np.where(scale > 0.0, scale, 1.0), np.where(errs == 0.0, 0.0, np.nan))
        out["mase"] = float(np.nanmean(ratios)) if np.any(np.isfinite(ratios)) else float("nan")
    return out


# ----------------------------------------------------------------------------------------------- rolling origin
@dataclass
class RollingResult:
    origins: np.ndarray  # history lengths o: history = y[:o]
    H: int
    y: np.ndarray  # (n, H) realised targets y[o+h-1], NaN when unavailable
    point: dict = field(default_factory=dict)  # name -> (n, H)
    q: dict = field(default_factory=dict)  # name -> (n, H, 9)
    seconds: dict = field(default_factory=dict)  # name -> wall seconds
    n_fallback: dict = field(default_factory=dict)


def make_history(y: np.ndarray, o: int, context_len: int | None, drop_nan: bool = True) -> np.ndarray:
    """``y[o-context_len:o]`` with NaNs DROPPED (not filled; documented: the series is then irregular at the gap)."""
    seg = np.asarray(y[max(0, o - context_len) : o] if context_len else y[:o], float)
    return seg[np.isfinite(seg)] if drop_nan else seg


def target_matrix(y: np.ndarray, origins, H: int) -> np.ndarray:
    y = np.asarray(y, float)
    out = np.full((len(origins), H), np.nan)
    for i, o in enumerate(origins):
        for h in range(1, H + 1):
            if o + h - 1 < len(y):
                out[i, h - 1] = y[o + h - 1]
    return out


def rolling_origin(
    y: np.ndarray,
    origins,
    forecasters: dict[str, Forecaster],
    H: int,
    context_len: int | None = None,
    histories: list[np.ndarray] | None = None,
) -> RollingResult:
    """Run every forecaster at every origin. ``histories`` overrides ``y[:o]`` (e.g. real-time vintages); targets
    always come from ``y``. Cost is one ``forecast_batch`` call per model."""
    origins = np.asarray(origins, int)
    hist = histories if histories is not None else [make_history(y, int(o), context_len) for o in origins]
    res = RollingResult(origins=origins, H=H, y=target_matrix(y, origins, H))
    for name, fc in forecasters.items():
        t0 = time.perf_counter()
        outs = fc.forecast_batch(hist, H)
        res.seconds[name] = time.perf_counter() - t0
        res.point[name] = np.stack([o.point for o in outs])
        res.q[name] = np.stack([o.quantiles for o in outs])
        res.n_fallback[name] = int(getattr(fc, "n_fallback", 0))
    return res
