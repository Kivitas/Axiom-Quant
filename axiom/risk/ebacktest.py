"""Anytime-valid backtests of VaR and ES forecasts by betting (Wang, Wang and Ziegel, "E-backtesting", arXiv 2209.00991).

Losses are positive, ``level`` = p is the confidence level (0.975), ``r`` the forecast under test and ``z`` the VaR forecast.

    VaR:  e(x, r)    = 1{x > r} / (1 - p)                   null: P(x > r_t | past) <= 1 - p
    ES:   e(x, r, z) = (x - z)_+ / ((1 - p)(r - z)), z <= r   null: r_t >= ES_t and z_t = VaR_t

Under the null each e-value has conditional mean at most 1, so for any bets ``lam_t`` in [0, 1] fixed before loss t is seen

    M_t = M_{t-1} (1 - lam_t + lam_t e_t),  M_0 = 1,    P(sup_t M_t >= 1/a) <= a   (Ville).

The test can therefore be read after every observation, with no correction for looking. It is one-sided: forecasts that are
too high are never rejected. The ES test needs a correct VaR forecast; a rejection may come from either number.

Conventions when ES equals VaR (r = z): 0/0 = 1 and positive/0 = +inf, i.e. a loss beyond a forecast that says no such loss
exceeds the VaR is conclusive evidence. A bet of 0 on an infinite e-value leaves M unchanged. M = 0 (ruin, only possible with
lam = 1) and M = inf are both absorbing.
"""

from __future__ import annotations

import numpy as np

THRESHOLDS = (2, 5, 10)


def e_values(losses, var, es=None, level: float = 0.975) -> np.ndarray:
    """E-values of the VaR forecasts, or of the ES forecasts when ``es`` is given. Inputs broadcast; no validation."""
    x, z = np.asarray(losses, float), np.asarray(var, float)
    if es is None:
        return np.where(x > z, 1.0 / (1.0 - level), 0.0)
    exc = np.maximum(x - z, 0.0)
    gap = np.asarray(es, float) - z
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        e = exc / gap / (1.0 - level)
    return np.where((gap == 0.0) & (exc == 0.0), 1.0, e)


def _ratio(s1, s2, gamma: float):
    """clip(s1 / s2, 0, gamma) with 0 when there is no evidence to bet on, or the sums overflowed."""
    with np.errstate(divide="ignore", invalid="ignore"):
        lam = np.asarray(s1, float) / np.asarray(s2, float)
    return np.clip(np.where(np.isfinite(lam), lam, 0.0), 0.0, gamma)


def _bet(past: np.ndarray, gamma: float) -> float:
    """Approximate maximiser over [0, gamma] of the mean of log(1 - lam + lam e) on past e-values (second-order expansion).
    An infinite past e-value makes that mean infinite for every lam > 0; the bet is then ``gamma``."""
    if past.size == 0:
        return 0.0
    if np.isinf(past).any():
        return gamma
    d = past - 1.0
    with np.errstate(over="ignore"):
        return float(_ratio(d.sum(), d @ d, gamma))


def _forecast(v, n: int, name: str) -> np.ndarray:
    a = np.asarray(v, float)
    if a.ndim == 0:
        a = np.full(n, float(a))
    if a.shape != (n,):
        raise ValueError(f"{name} must be a scalar or have the length of losses ({n})")
    if not np.isfinite(a).all():
        raise ValueError(f"{name} must be finite")
    return a


def e_backtest(losses, var, es=None, level: float = 0.975, method: str = "gree", gamma: float = 0.5, lam: float = 0.01,
               window: int | None = None) -> dict:
    """E-process for VaR (``es=None``) or ES forecasts; ``var[t]`` and ``es[t]`` must be made before ``losses[t]`` is known.

    ``method`` sets the bets, all of which use only losses before t:

    * ``"gree"``: approximately maximises past average log growth of the realised e-values, capped at ``gamma``. O(T).
    * ``"grel"``: the same after recomputing the past e-values with the forecast for t. This adapts when the forecast level
      moves, but costs O(T^2) (O(T ``window``) with a window).
    * ``"fixed"``: the constant ``lam``. The default 0.01 is a convention of this code, not a recommendation of the paper.

    ``window`` restricts the betting rules to the last ``window`` observations; the bets stay predictable, so validity is
    unaffected and only power changes. ES < VaR raises ValueError.

    Returns ``e_process`` (overflows to inf above about 1e308; ``log_e_process`` does not), ``lambdas``, ``e_values``,
    ``max_e`` and ``max_log_e`` (over t >= 0, so at least 1 and 0), ``p_value`` = 1 / max_e (anytime-valid),
    ``first_crossing`` {2, 5, 10: 0-based observation index or None}, ``n_es_equal_var``, ``n_infinite`` (infinite e-values)
    and ``n_infinite_bet`` (those with a positive bet, each of which sends the process to infinity).
    """
    x = np.asarray(losses, float)
    if x.ndim != 1 or x.size == 0:
        raise ValueError("losses must be a non-empty 1-D array")
    if not np.isfinite(x).all():
        raise ValueError("losses must be finite")
    if not 0.0 < level < 1.0:
        raise ValueError("level must be in (0, 1)")
    if method not in ("gree", "grel", "fixed"):
        raise ValueError("method must be 'gree', 'grel' or 'fixed'")
    if not 0.0 < gamma <= 1.0:
        raise ValueError("gamma must be in (0, 1]")
    if not 0.0 <= lam <= 1.0:
        raise ValueError("lam must be in [0, 1]")
    if window is not None and (window != int(window) or window < 1):
        raise ValueError("window must be a positive integer")
    n = x.size
    z = _forecast(var, n, "var")
    r = None if es is None else _forecast(es, n, "es")
    if r is not None and np.any(r < z):
        raise ValueError(f"es must be >= var (violated at index {int(np.argmax(r < z))})")

    e = e_values(x, z, r, level)
    if method == "fixed":
        lams = np.full(n, float(lam))
    elif method == "gree" and window is None:
        inf = np.isinf(e)
        d = np.where(inf, 0.0, e - 1.0)
        with np.errstate(over="ignore", invalid="ignore"):
            after = _ratio(np.cumsum(d), np.cumsum(d * d), gamma)
        lams = np.concatenate([[0.0], np.where(np.cumsum(inf) > 0, gamma, after)[:-1]])
    else:
        lams = np.empty(n)
        for t in range(n):
            lo = 0 if window is None else max(0, t - int(window))
            past = e[lo:t] if method == "gree" else e_values(x[lo:t], z[t], None if r is None else r[t], level)
            lams[t] = _bet(past, gamma)

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        step = np.where(lams > 0.0, np.log((1.0 - lams) + lams * e), 0.0)
    # The first infinite log step (+inf: conclusive, -inf: ruin) absorbs; this also avoids inf - inf.
    hit = np.flatnonzero(np.isinf(step))
    logm = np.cumsum(np.where(np.isinf(step), 0.0, step))
    if hit.size:
        logm[hit[0]:] = step[hit[0]]
    with np.errstate(over="ignore"):
        m = np.exp(logm)
    top = max(0.0, float(logm.max()))
    crossing = {}
    for c in THRESHOLDS:
        i = np.flatnonzero(logm >= np.log(c))
        crossing[c] = int(i[0]) if i.size else None
    infinite = np.isinf(e)
    return {
        "e_process": m, "log_e_process": logm, "lambdas": lams, "e_values": e,
        "max_e": max(1.0, float(m.max())), "max_log_e": top, "p_value": float(np.exp(-top)), "first_crossing": crossing,
        "n_obs": int(n), "n_exceedances": int(np.sum(x > z)), "n_es_equal_var": 0 if r is None else int(np.sum(r == z)),
        "n_infinite": int(infinite.sum()), "n_infinite_bet": int(np.sum(infinite & (lams > 0.0))),
        "method": method, "target": "var" if r is None else "es", "level": float(level),
    }
