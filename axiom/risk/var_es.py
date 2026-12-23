r"""VaR / expected-shortfall estimators and their backtests.

Conventions: ``losses = -returns``; ``p`` is the TAIL probability (``p = 0.01`` is "99% VaR"); VaR and ES are reported as
POSITIVE loss numbers. ``VaR_p = inf{x: P(L > x) <= p}``, ``ES_p = E[L | L >= VaR_p]``.

Estimators (single sample): historical, parametric normal, parametric Student-t (MLE), EVT (see ``evt``).
Rolling one-day-ahead forecasts (``rolling_forecasts``) use only data strictly before the forecast day:

* ``hist``       historical simulation on a rolling window;
* ``normal``     rolling-window mean/std normal;
* ``garch_n``    GARCH(1,1)-normal (QML-fitted by :class:`Garch11`, refit every ``step`` days on the last ``window`` days);
* ``fhs``        filtered historical simulation: GARCH filter + empirical quantile/ES of the standardised residuals;
* ``garch_evt``  GARCH filter + peaks-over-threshold GPD fit to the upper tail of standardised loss residuals
                 (McNeil & Frey 2000 style, UNVERIFIED citation), threshold = 90th percentile of residuals.

``VaR_t = -mu_hat + sigma_t q_p(z)`` and ``ES_t = -mu_hat + sigma_t ES_p(z)`` where ``z`` are standardised LOSS residuals.
Filter parameters are held fixed between refits (variance recursion is updated daily with the new data).

Backtests: Kupiec (1995) proportion-of-failures LR test; Christoffersen (1998) independence LR test and conditional
coverage ``LR_cc = LR_pof + LR_ind`` (chi2(2)); Acerbi-Szekely (2014) ``Z2`` statistic
``Z2 = (1/T) sum_t L_t I_t / (p ES_t) - 1`` (``I_t`` = VaR violation) whose expectation is 0 under a correct model and
positive when risk is underestimated, with a ONE-SIDED Monte-Carlo p-value obtained by drawing the loss from each day's
forecast tail distribution (``Forecasts.tail_ppf``). This is the Z2 version only (not Z1, not the multi-day Z3).
Citations UNVERIFIED (from memory); the tests validate size and power by simulation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import optimize, signal, stats

from .evt import fit_pot

try:  # the C filter behind signal.lfilter without its per-call Python wrapper (the fit calls it ~1e5 times)
    from scipy.signal._sigtools import _linear_filter

    def _ar1(b: float, u: np.ndarray) -> np.ndarray:
        return _linear_filter(np.array([1.0]), np.array([1.0, -b]), u, -1)
except ImportError:  # pragma: no cover - private module moved
    def _ar1(b: float, u: np.ndarray) -> np.ndarray:
        return signal.lfilter([1.0], [1.0, -b], u)


# ----------------------------------------------------------------------------------- single-sample estimators
def hist_var_es(losses, p: float) -> tuple[float, float]:
    x = np.asarray(losses, dtype=float)
    v = float(np.quantile(x, 1 - p))
    return v, float(x[x >= v].mean())


def normal_var_es(mu: float, sigma: float, p: float) -> tuple[float, float]:
    """VaR/ES of a normal LOSS with mean ``mu`` and sd ``sigma``."""
    z = stats.norm.ppf(1 - p)
    return float(mu + sigma * z), float(mu + sigma * stats.norm.pdf(z) / p)


def t_var_es(df: float, loc: float, scale: float, p: float) -> tuple[float, float]:
    """VaR/ES of a location-scale Student-t loss (needs df > 1)."""
    q = stats.t.ppf(1 - p, df)
    es_std = stats.t.pdf(q, df) / p * (df + q**2) / (df - 1.0)
    return float(loc + scale * q), float(loc + scale * es_std)


def fit_t(losses) -> tuple[float, float, float]:
    df, loc, scale = stats.t.fit(np.asarray(losses, dtype=float))
    return float(df), float(loc), float(scale)


def evt_var_es(losses, p: float, quantile: float = 0.95) -> tuple[float, float]:
    f = fit_pot(losses, quantile=quantile)
    return f.var(p), f.es(p)


# ----------------------------------------------------------------------------------- GARCH(1,1)
class Garch11:
    """Minimal Gaussian-QML GARCH(1,1) with constant mean: ``r_t = mu + e_t``, ``s2_t = w + a e_{t-1}^2 + b s2_{t-1}``.

    Fitted on returns scaled to percent for numerical conditioning (outputs are rescaled back). The variance recursion is a
    linear filter, evaluated with ``scipy.signal.lfilter`` (no Python loop). Initial variance = sample variance.
    """

    def __init__(self):
        self.mu = self.omega = self.alpha = self.beta = None

    @staticmethod
    def _s2(e: np.ndarray, w: float, a: float, b: float, s20: float) -> np.ndarray:
        """Conditional variance for days 0..len(e) (the last entry is the one-step-ahead forecast)."""
        u = np.empty(len(e) + 1)
        u[0] = s20
        u[1:] = w + a * e**2
        return _ar1(b, u)

    def _nll(self, th: np.ndarray, r: np.ndarray, s20: float | None = None) -> float:
        mu, w, a, b = th
        if w <= 0 or a < 0 or b < 0 or a + b >= 0.9999:
            return 1e10
        e = r - mu
        e2 = e**2
        u = np.empty(len(e))  # the variances of days 0..len(e)-1 (no one-step-ahead entry)
        u[0] = r.var() if s20 is None else s20
        u[1:] = w + a * e2[:-1]
        s2 = _ar1(b, u)
        if s2.min() <= 0:
            return 1e10
        return 0.5 * float((np.log(s2) + e2 / s2).sum())

    def fit(self, returns) -> "Garch11":
        r = np.asarray(returns, dtype=float) * 100.0
        v = r.var()
        best = None
        for a0, b0 in [(0.08, 0.90), (0.15, 0.80), (0.05, 0.93)]:
            th0 = np.array([r.mean(), v * (1 - a0 - b0), a0, b0])
            res = optimize.minimize(self._nll, th0, args=(r, v), method="Nelder-Mead",
                                    options={"xatol": 1e-7, "fatol": 1e-9, "maxiter": 3000, "maxfev": 3000})
            if best is None or res.fun < best.fun:
                best = res
        mu, w, a, b = best.x
        self.mu, self.omega, self.alpha, self.beta = mu / 100.0, w / 1e4, a, b
        self.nll_, self.converged_ = float(best.fun), bool(best.success)
        return self

    def sigma2(self, returns, s20: float | None = None) -> np.ndarray:
        """Conditional variances (raw return units) for each day of ``returns`` plus one step ahead (length T+1)."""
        r = np.asarray(returns, dtype=float)
        s20 = r.var() if s20 is None else s20
        return self._s2(r - self.mu, self.omega, self.alpha, self.beta, s20)

    def params(self) -> dict:
        return {"mu": self.mu, "omega": self.omega, "alpha": self.alpha, "beta": self.beta}


def simulate_garch(n: int, mu: float, omega: float, alpha: float, beta: float, rng, innov: str = "normal", df: float = 5.0,
                   burn: int = 500) -> np.ndarray:
    """Simulate GARCH(1,1) returns with unit-variance normal or Student-t innovations (python loop; for tests/benchmarks)."""
    m = n + burn
    z = rng.standard_normal(m) if innov == "normal" else rng.standard_t(df, m) * np.sqrt((df - 2) / df)
    s2 = omega / (1 - alpha - beta)
    out = np.empty(m)
    for t in range(m):
        e = np.sqrt(s2) * z[t]
        out[t] = mu + e
        s2 = omega + alpha * e * e + beta * s2
    return out[burn:]


# ----------------------------------------------------------------------------------- rolling forecasts
@dataclass
class Forecasts:
    """One-day-ahead VaR/ES forecasts for positions ``pos`` of the return series (all in positive loss units)."""

    method: str
    p: float
    pos: np.ndarray
    var: np.ndarray
    es: np.ndarray
    tail_ppf: object = field(repr=False, default=None)  # callable(k, u_array) -> loss quantiles of day pos[k]
    meta: dict = field(default_factory=dict)


def _hist_window_forecasts(losses, p, window, pos):
    if not (0.0 < p < 1.0):
        raise ValueError("tail probability p must satisfy 0 < p < 1")
    from numpy.lib.stride_tricks import sliding_window_view

    W = sliding_window_view(losses, window)  # W[j] = losses[j: j+window]; forecast day = j+window
    S = np.sort(W[pos - window], axis=1)
    k = (1 - p) * (window - 1)
    lo = int(np.floor(k))
    var = S[:, lo] + (k - lo) * (S[:, lo + 1] - S[:, lo])
    es = np.where(S >= var[:, None], S, 0.0).sum(1) / (S >= var[:, None]).sum(1)

    def tail_ppf(i, u):
        return np.quantile(S[i], u)

    return var, es, tail_ppf


def rolling_forecasts(returns, p: float, method: str, window: int = 1000, step: int = 63, first: int | None = None,
                      cache: dict | None = None) -> Forecasts:
    """Rolling one-day-ahead forecasts. ``cache`` (a dict) lets several methods/levels share the GARCH fits."""
    r = np.asarray(returns, dtype=float)
    losses = -r
    n = len(r)
    first = window if first is None else max(first, window)
    pos = np.arange(first, n)
    if method == "hist":
        var, es, tp = _hist_window_forecasts(losses, p, window, pos)
        return Forecasts(method, p, pos, var, es, tp)
    if method == "normal":
        s = np.cumsum(np.concatenate([[0.0], losses]))
        s2 = np.cumsum(np.concatenate([[0.0], losses**2]))
        mean = (s[pos] - s[pos - window]) / window
        var_ = (s2[pos] - s2[pos - window] - window * mean**2) / (window - 1)
        sd = np.sqrt(var_)
        z = stats.norm.ppf(1 - p)
        v = mean + sd * z
        e = mean + sd * stats.norm.pdf(z) / p
        return Forecasts(method, p, pos, v, e, lambda i, u: mean[i] + sd[i] * stats.norm.ppf(u))
    if method not in ("garch_n", "fhs", "garch_evt"):
        raise ValueError(f"unknown method {method}")
    var = np.empty(len(pos)); es = np.empty(len(pos)); sig = np.empty(len(pos)); mus = np.empty(len(pos))
    block_of = np.empty(len(pos), dtype=int)
    blocks: list[dict] = []
    k0 = 0
    nonconv = 0
    while k0 < len(pos):
        t0 = pos[k0]
        k1 = min(k0 + step, len(pos))
        key = (t0, window)
        if cache is not None and key in cache:
            g = cache[key]
        else:
            g = Garch11().fit(r[t0 - window: t0])
            if cache is not None:
                cache[key] = g
        nonconv += int(not g.converged_)
        win = r[t0 - window: t0]
        s2_in = g.sigma2(win, s20=win.var())  # length window+1; last entry = forecast for day t0
        zres = -(win - g.mu) / np.sqrt(s2_in[:-1])  # standardised LOSS residuals
        # variance path over forecast days t0..t1-1 continuing the recursion with realised data
        seg = r[t0: pos[k1 - 1]] if k1 - k0 > 1 else r[t0:t0]
        path = g._s2(np.concatenate([win, seg]) - g.mu, g.omega, g.alpha, g.beta, win.var())[window:]
        sd = np.sqrt(path[: k1 - k0])
        blk = {"mu": g.mu, "params": g.params()}
        if method == "garch_n":
            z = stats.norm.ppf(1 - p)
            qz, ez = z, stats.norm.pdf(z) / p
            blk["ppf"] = stats.norm.ppf
        elif method == "fhs":
            qz = float(np.quantile(zres, 1 - p))
            ez = float(zres[zres >= qz].mean())
            zs = np.sort(zres)
            blk["ppf"] = lambda u, zs=zs: np.quantile(zs, u)
        else:
            f = fit_pot(zres, quantile=0.90)
            qz, ez = f.var(p), f.es(p)
            zs = np.sort(zres)

            def ppf(u, f=f, zs=zs):
                u = np.asarray(u, dtype=float)
                tail = u > 1 - f.zeta
                out = np.quantile(zs, np.clip(u, 0, 1))
                pp = np.maximum(1 - u[tail], 1e-300)
                if abs(f.xi) < 1e-8:
                    out[tail] = f.u - f.beta * np.log(pp / f.zeta)
                else:
                    out[tail] = f.u + f.beta / f.xi * ((pp / f.zeta) ** (-f.xi) - 1.0)
                return out

            blk["ppf"] = ppf
            blk["xi"] = f.xi
        var[k0:k1] = -g.mu + sd * qz
        es[k0:k1] = -g.mu + sd * ez
        sig[k0:k1] = sd
        mus[k0:k1] = g.mu
        block_of[k0:k1] = len(blocks)
        blocks.append(blk)
        k0 = k1

    def tail_ppf(i, u):
        b = blocks[block_of[i]]
        return -b["mu"] + sig[i] * b["ppf"](u)

    return Forecasts(method, p, pos, var, es, tail_ppf, {"n_refits": len(blocks), "n_nonconverged_fits": nonconv,
                                                         "last_params": blocks[-1]["params"]})


# ----------------------------------------------------------------------------------- backtests
def _xlogy(x, y):
    return 0.0 if x == 0 else x * np.log(y)


def kupiec_pof(hits, p: float) -> dict:
    """Kupiec proportion-of-failures LR test of ``P(violation) = p`` (chi2(1))."""
    h = np.asarray(hits, dtype=bool)
    n, x = len(h), int(h.sum())
    pi = x / n
    ll0 = _xlogy(n - x, 1 - p) + _xlogy(x, p)
    ll1 = _xlogy(n - x, 1 - pi) + _xlogy(x, pi)
    lr = max(-2.0 * (ll0 - ll1), 0.0)
    return {"n": n, "violations": x, "expected": n * p, "lr": float(lr), "pvalue": float(stats.chi2.sf(lr, 1))}


def christoffersen_ind(hits) -> dict:
    """Christoffersen independence LR test against a first-order Markov alternative (chi2(1))."""
    h = np.asarray(hits, dtype=int)
    a, b = h[:-1], h[1:]
    n00 = int(((a == 0) & (b == 0)).sum()); n01 = int(((a == 0) & (b == 1)).sum())
    n10 = int(((a == 1) & (b == 0)).sum()); n11 = int(((a == 1) & (b == 1)).sum())
    pi01 = n01 / max(n00 + n01, 1)
    pi11 = n11 / max(n10 + n11, 1)
    pi = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    ll0 = _xlogy(n00 + n10, 1 - pi) + _xlogy(n01 + n11, pi)
    ll1 = _xlogy(n00, 1 - pi01) + _xlogy(n01, pi01) + _xlogy(n10, 1 - pi11) + _xlogy(n11, pi11)
    lr = max(-2.0 * (ll0 - ll1), 0.0)
    return {"n00": n00, "n01": n01, "n10": n10, "n11": n11, "lr": float(lr), "pvalue": float(stats.chi2.sf(lr, 1))}


def christoffersen_cc(hits, p: float) -> dict:
    k, i = kupiec_pof(hits, p), christoffersen_ind(hits)
    lr = k["lr"] + i["lr"]
    return {"lr": float(lr), "pvalue": float(stats.chi2.sf(lr, 2)), "pof": k, "ind": i}


def acerbi_szekely_z2(losses, var, es, p: float) -> float:
    """Z2 = mean_t( L_t * 1[L_t > VaR_t] / (p ES_t) ) - 1. E[Z2] = 0 under a correct (VaR, ES) pair; > 0 = risk underestimated."""
    L, v, e = (np.asarray(a, dtype=float) for a in (losses, var, es))
    if np.any(e <= 0.0):
        raise ValueError("ES forecasts must be strictly positive for Acerbi-Szekely Z2")
    return float(np.mean(np.where(L > v, L, 0.0) / (p * e)) - 1.0)


def z2_pvalue_mc(fc: Forecasts, n_sim: int = 2000, seed: int = 0, losses=None) -> dict:
    """One-sided MC p-value of Z2 (H1: Z2 larger than under the forecast model). If ``losses`` (aligned to fc.pos) is given the
    observed Z2 is computed from it. Under H0 each day's loss is drawn from the forecast distribution: only the tail beyond
    ``1-p`` matters for Z2 so only ``tail_ppf`` on ``u > 1-p`` is evaluated."""
    if np.any(np.asarray(fc.es, dtype=float) <= 0.0):
        raise ValueError("ES forecasts must be strictly positive for Acerbi-Szekely Z2")
    rng = np.random.default_rng(seed)
    T = len(fc.pos)
    acc = np.zeros(n_sim)
    for k in range(T):
        u = rng.random(n_sim)
        m = u > 1 - fc.p
        if m.any():
            acc[m] += fc.tail_ppf(k, u[m]) / (fc.p * fc.es[k])
    z2_sim = acc / T - 1.0
    out = {"z2_sim_mean": float(z2_sim.mean()), "z2_sim_sd": float(z2_sim.std(ddof=1))}
    if losses is not None:
        z = acerbi_szekely_z2(losses, fc.var, fc.es, fc.p)
        out.update(z2=z, pvalue=float((1 + (z2_sim >= z).sum()) / (n_sim + 1)))
    return out


def backtest_summary(fc: Forecasts, returns, mask=None, z2_sims: int = 1000, seed: int = 0) -> dict:
    """Violation counts, Kupiec/Christoffersen p-values and Z2 for a forecast set (optionally restricted to ``mask`` on fc.pos)."""
    L = -np.asarray(returns, dtype=float)[fc.pos]
    sel = np.ones(len(fc.pos), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    hits = L[sel] > fc.var[sel]
    out = {"n": int(sel.sum()), "violations": int(hits.sum()), "expected": float(sel.sum() * fc.p)}
    if sel.sum() > 5:
        out["kupiec_p"] = kupiec_pof(hits, fc.p)["pvalue"]
        out["christoffersen_ind_p"] = christoffersen_ind(hits)["pvalue"] if hits.sum() > 1 else float("nan")
        out["christoffersen_cc_p"] = christoffersen_cc(hits, fc.p)["pvalue"] if hits.sum() > 1 else float("nan")
    out["mean_var"] = float(fc.var[sel].mean())
    out["z2"] = acerbi_szekely_z2(L[sel], fc.var[sel], fc.es[sel], fc.p)
    if mask is None and z2_sims:
        out.update({"z2_pvalue": z2_pvalue_mc(fc, z2_sims, seed, L)["pvalue"]})
    return out
