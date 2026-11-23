"""Conformal recalibration of quantile forecasts from ANY forecaster: split CQR and adaptive conformal inference (ACI).

Both wrap the quantile matrix ``q`` (n, K) a forecaster produced for targets ``y`` (n,); neither looks at the model.

Split conformalized quantile regression (Romano, Patterson, Candes 2019)
-----------------------------------------------------------------------
``mode="interval"``: for each symmetric pair (tau, 1-tau), with alpha = 2 tau and calibration scores
``E_i = max(q_lo,i - y_i, y_i - q_hi,i)``, set ``Qhat`` = the ``ceil((n+1)(1-alpha))/n`` empirical quantile of ``E`` and
widen the interval to ``[q_lo - Qhat, q_hi + Qhat]``. Under exchangeability, coverage >= 1-alpha and <= 1-alpha+1/(n+1).
The median is left unchanged. ``mode="level"``: one-sided repair of each level, ``q_tau + c_tau`` where ``c_tau`` is
the ``ceil(tau (n+1))/n`` empirical quantile of ``y_i - q_tau,i`` (this repairs the tails separately, the interval
mode only repairs their sum). Crossings after shifting are repaired by sorting.

*Expanding* use on time series (``expanding_cqr``): at origin i only calibration points whose target was ALREADY
OBSERVED at that origin are used (no look-ahead; see ``known_at``). Time series are not exchangeable, so the guarantee
is only approximate; it breaks down under distribution shift, which is what ACI addresses.

Adaptive conformal inference (Gibbs & Candes 2021)
--------------------------------------------------
For one interval, with working miscoverage ``a_t`` (a_1 = alpha) the interval at step t is
``[lo_t - Q_t, hi_t + Q_t]`` with ``Q_t`` the ``1-a_t`` quantile of the scores seen so far, and after the outcome of step t
is revealed ``a_{t+1} = a_t + gamma (alpha - err_t)``. For ANY data sequence (their Prop. 3.1, with no delay)
``|mean(err) - alpha| <= (max(a_1, 1-a_1) + gamma) / (gamma T)``: this is verified numerically in the tests. With a
delay (h-step targets are only known h steps later) the update is applied when the outcome becomes available.
``a_t <= 0`` gives an infinite interval and ``a_t >= 1`` an empty one; both are clipped (documented below) so that the
output stays finite and non-crossing.
"""

from __future__ import annotations

import math

import numpy as np

from .baselines import LEVELS


def conformal_quantile(scores: np.ndarray, p: float) -> float:
    """The ``ceil(p (n+1))``-th smallest score (+inf if that exceeds n, -inf if p <= 0)."""
    s = np.sort(np.asarray(scores, float))
    n = len(s)
    if p <= 0:
        return -np.inf
    k = math.ceil(p * (n + 1))
    if k > n:
        return np.inf
    return float(s[max(k, 1) - 1])


def _pairs(levels) -> list[tuple[int, int]]:
    K = len(levels)
    out = []
    for i in range(K // 2):
        j = K - 1 - i
        if abs(levels[i] + levels[j] - 1.0) > 1e-9:
            raise ValueError("levels must be symmetric around 0.5")
        out.append((i, j))
    return out


def cqr_shifts(y, q, levels=LEVELS, mode: str = "interval") -> np.ndarray:
    """Calibrated additive shifts per level (K,): ``q_adj[:, i] = q[:, i] + shift[i]``. Missing/NaN targets skipped.
    If the calibration set is too small for the requested level the shift is 0 (and the level is not repaired)."""
    y = np.asarray(y, float)
    q = np.asarray(q, float)
    ok = np.isfinite(y)
    y, q = y[ok], q[ok]
    K = len(levels)
    shift = np.zeros(K)
    if mode == "interval":
        for i, j in _pairs(levels):
            alpha = 2.0 * levels[i]
            e = np.maximum(q[:, i] - y, y - q[:, j])
            Q = conformal_quantile(e, 1.0 - alpha)
            if np.isfinite(Q):
                shift[i], shift[j] = -Q, +Q
    elif mode == "level":
        for i in range(K):
            r = y - q[:, i]
            c = conformal_quantile(r, float(levels[i]))
            if np.isfinite(c):
                shift[i] = c
    else:
        raise ValueError("mode must be 'interval' or 'level'")
    return shift


class SplitCQR:
    """Fit shifts on a calibration split, apply to new quantile forecasts. ``fit(y_cal, q_cal)`` then ``transform(q)``."""

    def __init__(self, levels=LEVELS, mode: str = "interval"):
        self.levels = np.asarray(levels, float)
        self.mode = mode
        self.shift_: np.ndarray | None = None
        self.n_cal_ = 0

    def fit(self, y_cal, q_cal) -> SplitCQR:
        self.shift_ = cqr_shifts(y_cal, q_cal, self.levels, self.mode)
        self.n_cal_ = int(np.isfinite(np.asarray(y_cal, float)).sum())
        return self

    def transform(self, q) -> np.ndarray:
        if self.shift_ is None:
            raise RuntimeError("fit first")
        return np.sort(np.asarray(q, float) + self.shift_, axis=-1)


def known_at(origins, target_pos) -> np.ndarray:
    """Sequence index at which the outcome of forecast i is revealed: the first origin j with ``origins[j] >=
    target_pos[i] + 1`` (the history at origin j contains positions < origins[j]). NaN/None targets -> len (never)."""
    origins = np.asarray(origins)
    tp = np.asarray(target_pos, float)
    out = np.full(len(tp), len(origins) + 1, dtype=int)
    ok = np.isfinite(tp)
    out[ok] = np.searchsorted(origins, tp[ok] + 1, side="left")
    return out


def expanding_cqr(y, q, known, levels=LEVELS, mode: str = "interval", n_min: int = 20, window: int | None = None):
    """Sequentially recalibrate: forecast i is adjusted with the shifts fit on all forecasts j<i whose outcome was
    already revealed (``known[j] <= i``) and finite. Returns (q_adj (N,K), n_cal (N,)). With fewer than ``n_min``
    calibration points the forecast is returned UNADJUSTED (n_cal tells which)."""
    y = np.asarray(y, float)
    q = np.asarray(q, float)
    N = len(y)
    out = q.copy()
    ncal = np.zeros(N, int)
    for i in range(N):
        idx = np.where((np.arange(N) < i) & (np.asarray(known) <= i) & np.isfinite(y))[0]
        if window:
            idx = idx[-window:]
        ncal[i] = len(idx)
        if len(idx) >= n_min:
            out[i] = np.sort(q[i] + cqr_shifts(y[idx], q[idx], levels, mode), axis=-1)
    return out, ncal


def aci_run(y, lo, hi, alpha: float = 0.2, gamma: float = 0.005, known=None, window: int | None = None) -> dict:
    """ACI around the interval ``[lo, hi]`` for outcomes ``y`` (one forecast per step).

    ``known[i]`` = step at which ``y[i]`` becomes available (default ``i+1``: revealed right after the step, the
    classical setting); NaN outcomes are never revealed. Returns arrays: ``Q`` (score quantile used), ``alpha_t``,
    ``err`` (NaN where y is NaN), ``lo_adj``/``hi_adj`` (finite: an infinite interval, a_t<=0, is clipped to
    ``Q = 10 x (max revealed score magnitude or interval width)`` and an empty one, a_t>=1, to Q = -width/2)."""
    y = np.asarray(y, float)
    lo = np.asarray(lo, float)
    hi = np.asarray(hi, float)
    N = len(y)
    known = np.arange(1, N + 1) if known is None else np.maximum(np.asarray(known), np.arange(1, N + 1))
    issued = np.full(N, np.nan)  # err of each interval at the time it was issued
    score = np.maximum(lo - y, y - hi)
    a = float(alpha)
    revealed: list[int] = []
    Qs, alphas, errs = np.zeros(N), np.zeros(N), np.full(N, np.nan)
    by_step: dict[int, list[int]] = {}
    for i in range(N):
        if np.isfinite(y[i]) and known[i] <= N:
            by_step.setdefault(int(known[i]), []).append(i)
    for t in range(N):
        for i in by_step.get(t, []):  # outcomes that become known now: update the working miscoverage level
            a += gamma * (alpha - issued[i])
            revealed.append(i)
        width = hi[t] - lo[t]
        use = revealed[-window:] if window else revealed
        if not use:
            Q = 0.0
        else:
            s = score[use]
            Q = conformal_quantile(s, 1.0 - a)
            if np.isposinf(Q):
                Q = 10.0 * max(float(np.max(np.abs(s))), width)
            elif np.isneginf(Q):
                Q = -width / 2.0
            Q = max(Q, -width / 2.0)
        Qs[t], alphas[t] = Q, a
        issued[t] = float(score[t] > Q) if np.isfinite(y[t]) else np.nan
        errs[t] = issued[t]
    return {"Q": Qs, "alpha_t": alphas, "err": errs, "lo_adj": lo - Qs, "hi_adj": hi + Qs}


def aci_quantiles(y, q, levels=LEVELS, gamma: float = 0.02, known=None, window: int | None = None):
    """Run ACI independently on each symmetric pair of levels; returns (q_adj (N,K), {pair level: aci dict})."""
    q = np.asarray(q, float)
    out = q.copy()
    info = {}
    for i, j in _pairs(levels):
        r = aci_run(y, q[:, i], q[:, j], alpha=2.0 * levels[i], gamma=gamma, known=known, window=window)
        out[:, i], out[:, j] = r["lo_adj"], r["hi_adj"]
        info[float(levels[i])] = r
    return np.sort(out, axis=1), info
