"""Advanced tail estimation and VaR/ES backtesting diagnostics.

Implements:
- Ferro & Segers (2003) intervals estimator for the extremal index.
- Runs declustering (Smith & Weissman 1994).
- Bounded L-BFGS-B GPD MLE with exact analytical gradient and expected Fisher information SEs.
- GEV block-maxima MLE.
- Engle & Manganelli (2004) CAViaR (SAV and AS) and Dynamic Quantile (DQ) test.
- Acerbi & Szekely (2014) Z1 ES backtest.
- Fissler & Ziegel (2016) exact FZ0 strictly consistent joint (VaR, ES) score & Diebold-Mariano comparison.
- Berkowitz (2001) PIT likelihood-ratio density test.
- Basel II/III traffic light zones.
"""

from __future__ import annotations

import numpy as np
from scipy import optimize, stats


def ferro_segers_extremal_index(exceedance_times) -> float:
    """Ferro & Segers (2003) intervals estimator of the extremal index ``theta in (0, 1]``."""
    t = np.sort(np.asarray(exceedance_times, dtype=float))
    if t.size < 2:
        return float("nan")
    T = np.diff(t)
    n_int = float(T.size)
    if np.max(T) <= 2.0:
        denom = n_int * float(np.sum(T * T))
        if denom <= 0.0:
            return 1.0
        est = 2.0 * (float(np.sum(T)) ** 2) / denom
    else:
        t1 = T - 1.0
        t2 = T - 2.0
        denom = n_int * float(np.sum(t1 * t2))
        if denom <= 0.0:
            return 1.0
        est = 2.0 * (float(np.sum(t1)) ** 2) / denom
    return float(np.clip(est, 1e-12, 1.0))


def decluster_runs(x, threshold: float, run_length: int) -> tuple[np.ndarray, np.ndarray]:
    """Runs declustering of exceedances above ``threshold``.

    Groups exceedances separated by fewer than ``run_length`` consecutive non-exceedances into clusters
    and returns ``(cluster_max_values, cluster_max_indices)``.
    """
    arr = np.asarray(x, dtype=float)
    if run_length < 1:
        raise ValueError("run_length must be >= 1")
    idx = np.flatnonzero(arr > threshold)
    if idx.size == 0:
        return np.array([], dtype=float), np.array([], dtype=int)

    vals = []
    locs = []
    start = 0
    for i in range(1, idx.size):
        # Number of non-exceedances between idx[i-1] and idx[i] is idx[i] - idx[i-1] - 1
        if idx[i] - idx[i - 1] - 1 >= run_length:
            c_idx = idx[start:i]
            j = c_idx[int(np.argmax(arr[c_idx]))]
            vals.append(float(arr[j]))
            locs.append(int(j))
            start = i
    c_idx = idx[start:]
    j = c_idx[int(np.argmax(arr[c_idx]))]
    vals.append(float(arr[j]))
    locs.append(int(j))
    return np.asarray(vals, dtype=float), np.asarray(locs, dtype=int)


def _gpd_nll_and_grad(params: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    """GPD negative log-likelihood and exact analytical gradient w.r.t. ``(xi, log beta)``."""
    xi = float(params[0])
    lb = float(params[1])
    if not np.isfinite(xi) or not np.isfinite(lb) or xi <= -0.5:
        return 1e30, np.array([0.0, 0.0], dtype=float)
    beta = float(np.exp(lb))
    n = float(y.size)
    t = y / beta

    if abs(xi) < 1e-6:
        # Smooth Taylor expansion around xi = 0
        nll = n * lb + (1.0 + xi) * float(np.sum(t)) - 0.5 * xi * float(np.sum(t * t))
        g_xi = float(np.sum(t - 0.5 * t * t + xi * (-t * t + (2.0 / 3.0) * t * t * t)))
        g_lb = n - (1.0 + xi) * float(np.sum(t / np.maximum(1.0 + xi * t, 1e-30)))
        return float(nll), np.array([g_xi, g_lb], dtype=float)

    z = 1.0 + xi * t
    if np.any(z <= 0.0):
        return 1e30, np.array([0.0, 0.0], dtype=float)
    log_z = np.log(z)
    nll = n * lb + (1.0 + 1.0 / xi) * float(np.sum(log_z))
    g_xi = -float(np.sum(log_z)) / (xi * xi) + (1.0 + 1.0 / xi) * float(np.sum(t / z))
    g_lb = n - (1.0 + xi) * float(np.sum(t / z))
    return float(nll), np.array([g_xi, g_lb], dtype=float)


def _gpd_pwm_start(y: np.ndarray) -> tuple[float, float]:
    ys = np.sort(y)
    n = ys.size
    a0 = float(ys.mean())
    a1 = float(np.mean(ys * (1.0 - (np.arange(1, n + 1) - 0.35) / n)))
    denom = a0 - 2.0 * a1
    if abs(denom) < 1e-12:
        return 0.1, max(a0, 1e-6)
    xi = 2.0 - a0 / denom
    beta = 2.0 * a0 * a1 / denom
    return float(np.clip(xi, -0.45, 0.95)), float(max(beta, 1e-6 * a0))


def fit_gpd_mle(excesses) -> dict:
    """Bounded L-BFGS-B MLE of GPD(xi, beta) with exact analytical gradient and expected Fisher SEs.

    The fit runs on ``y / mean(y)``, so bounds and tolerances do not depend on the units of the data.
    """
    y = np.asarray(excesses, dtype=float)
    if y.ndim != 1 or y.size < 10 or np.any(y <= 0.0):
        raise ValueError("Require 1D array of >= 10 strictly positive excesses")

    n = y.size
    scale = float(y.mean())
    y = y / scale
    xi0, b0 = _gpd_pwm_start(y)
    lb_mean = float(np.log(y.mean()))
    lb_min = float(np.log(max(y.min() * 1e-3, 1e-12)))
    lb_max = float(np.log(y.max() * 1e3))
    bounds = [(-0.499, 5.0), (lb_min, lb_max)]

    starts = [
        np.array([xi0, np.log(b0)]),
        np.array([0.1, lb_mean]),
        np.array([0.0, lb_mean]),
        np.array([-0.15, np.log(max(y.max() * 0.6, y.mean()))]),
    ]
    best = None
    for s in starts:
        s_clip = np.array([np.clip(val, lo + 1e-6, hi - 1e-6) for val, (lo, hi) in zip(s, bounds)])
        res = optimize.minimize(
            _gpd_nll_and_grad,
            s_clip,
            args=(y,),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"ftol": 1e-15, "gtol": 1e-10, "maxiter": 1000},
        )
        if best is None or res.fun < best.fun:
            best = res

    # near the support edge 1 + xi y_max / beta = 0 the line search stalls on the infeasible side: finish derivative-free
    polish = optimize.minimize(lambda th: _gpd_nll_and_grad(th, y)[0], best.x, method="Nelder-Mead", bounds=bounds,
                               options={"xatol": 1e-9, "fatol": 1e-10, "maxiter": 4000})
    if polish.fun <= best.fun:
        best = polish

    xi = float(best.x[0])
    beta = float(np.exp(best.x[1])) * scale

    # Exact expected Fisher information for (xi, beta), valid for xi > -0.5:
    # I(xi, beta) = n / ((1 + xi)(1 + 2 xi)) * [[2, 1/beta], [1/beta, (1 + xi)/beta^2]]
    c = n / ((1.0 + xi) * (1.0 + 2.0 * xi))
    fisher = c * np.array([[2.0, 1.0 / beta], [1.0 / beta, (1.0 + xi) / (beta * beta)]], dtype=float)
    var_xi = (1.0 + xi) ** 2 / n
    var_beta = 2.0 * beta * beta * (1.0 + xi) / n
    cov_xi_beta = -beta * (1.0 + xi) / n

    return {
        "xi": xi,
        "beta": beta,
        "se_xi": float(np.sqrt(max(var_xi, 0.0))),
        "se_beta": float(np.sqrt(max(var_beta, 0.0))),
        "cov_xi_beta": float(cov_xi_beta),
        "fisher_info": fisher,
        "loglik": float(-best.fun - n * np.log(scale)),
        "n": int(n),
        "converged": bool(best.success),
    }


def _gev_nll(params: np.ndarray, x: np.ndarray) -> float:
    mu, ls, xi = float(params[0]), float(params[1]), float(params[2])
    if xi <= -0.5 or not np.isfinite(mu) or not np.isfinite(ls):
        return np.inf
    sig = float(np.exp(ls))
    if sig <= 0.0 or not np.isfinite(sig):
        return np.inf
    z = (x - mu) / sig
    n = float(x.size)
    if abs(xi) < 1e-7:
        return float(n * ls + np.sum(z) + np.sum(np.exp(-z)))
    arg = 1.0 + xi * z
    if np.any(arg <= 0.0):
        return np.inf
    return float(n * ls + (1.0 + 1.0 / xi) * np.sum(np.log(arg)) + np.sum(arg ** (-1.0 / xi)))


def fit_gev(block_maxima) -> dict:
    """MLE of the Generalized Extreme Value distribution ``GEV(mu, sigma, xi)``."""
    x = np.asarray(block_maxima, dtype=float)
    if x.ndim != 1 or x.size < 10:
        raise ValueError("Require 1D array of >= 10 block maxima")

    sd = float(np.std(x, ddof=1))
    if sd <= 0.0:
        raise ValueError("block_maxima must not be constant")
    # Work on (x - median) / scale: starts, tolerances and Hessian steps then do not depend on the units of the data
    med = float(np.median(x))
    scale = float(np.subtract(*np.quantile(x, [0.75, 0.25]))) or sd
    z = (x - med) / scale

    # Starts match the sample median and IQR at each shape (moments are useless for heavy tails: infinite for xi >= 1/2)
    def quantile_factor(p: float, xi: float) -> float:
        g = -np.log(p)
        return float(-np.log(g) if xi == 0.0 else (g**-xi - 1.0) / xi)

    bounds = [(-np.inf, np.inf), (np.log(1e-6), np.log(1e6)), (-0.499, 5.0)]
    best = None
    for xi0 in (0.0, -0.25, 0.25, 0.75):
        s0 = 1.0 / (quantile_factor(0.75, xi0) - quantile_factor(0.25, xi0))
        start = np.array([-s0 * quantile_factor(0.5, xi0), np.log(s0), xi0])
        if not np.isfinite(_gev_nll(start, z)):  # xi0 = 0 is always feasible
            continue
        for _ in range(2):  # the restart guards against a collapsed simplex
            res = optimize.minimize(_gev_nll, start, args=(z,), method="Nelder-Mead", bounds=bounds,
                                    options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 4000})
            start = res.x
        if best is None or res.fun < best.fun:
            best = res

    mu = med + scale * float(best.x[0])
    sigma = scale * float(np.exp(best.x[1]))
    xi = float(best.x[2])

    # Numerical Hessian for SEs
    p0 = best.x.copy()
    H = np.zeros((3, 3), dtype=float)
    h = 1e-4 * np.maximum(1.0, np.abs(p0))
    for i in range(3):
        for j in range(i, 3):
            ei = np.zeros(3)
            ej = np.zeros(3)
            ei[i] = h[i]
            ej[j] = h[j]
            fpp = _gev_nll(p0 + ei + ej, z)
            fpm = _gev_nll(p0 + ei - ej, z)
            fmp = _gev_nll(p0 - ei + ej, z)
            fmm = _gev_nll(p0 - ei - ej, z)
            H[i, j] = H[j, i] = (fpp - fpm - fmp + fmm) / (4.0 * h[i] * h[j])
    se_mu = se_sigma = se_xi = float("nan")
    if np.all(np.isfinite(H)):
        try:
            cov = np.linalg.inv(H)
            se_mu = float(scale * np.sqrt(max(cov[0, 0], 0.0)))
            se_sigma = float(sigma * np.sqrt(max(cov[1, 1], 0.0)))
            se_xi = float(np.sqrt(max(cov[2, 2], 0.0)))
        except np.linalg.LinAlgError:
            pass

    return {
        "mu": mu,
        "sigma": sigma,
        "xi": xi,
        "se_mu": se_mu,
        "se_sigma": se_sigma,
        "se_xi": se_xi,
        "loglik": float(-best.fun - x.size * np.log(scale)),
        "n": int(x.size),
        "converged": bool(best.success),
    }


def fit_caviar(losses, p: float, spec: str = "sav") -> dict:
    """Engle & Manganelli (2004) CAViaR quantile regression for VaR_p (positive loss convention).

    ``spec`` in ``{"sav", "as"}``:
      - ``"sav"``: ``v_t = b0 + b1 * v_{t-1} + b2 * |L_{t-1}|``
      - ``"as"`` : ``v_t = b0 + b1 * v_{t-1} + b2 * max(L_{t-1}, 0) + b3 * max(-L_{t-1}, 0)``
    """
    sp = spec.lower()
    if sp not in ("sav", "as"):
        raise ValueError("spec must be 'sav' or 'as'")
    if not (0.0 < p < 1.0):
        raise ValueError("Require 0 < p < 1")
    L = np.asarray(losses, dtype=float)
    n = L.size
    if n < 50:
        raise ValueError("Need at least 50 observations for CAViaR")

    n_init = min(300, max(20, n // 5))
    v0 = float(np.quantile(L[:n_init], 1.0 - p))
    abs_L = np.abs(L)
    pos_L = np.maximum(L, 0.0)
    neg_L = np.maximum(-L, 0.0)

    def path_var(beta: np.ndarray) -> np.ndarray:
        v = np.empty(n, dtype=float)
        v[0] = v0
        b0, b1 = beta[0], beta[1]
        if sp == "sav":
            b2 = beta[2]
            for t in range(1, n):
                v[t] = b0 + b1 * v[t - 1] + b2 * abs_L[t - 1]
        else:
            b2, b3 = beta[2], beta[3]
            for t in range(1, n):
                v[t] = b0 + b1 * v[t - 1] + b2 * pos_L[t - 1] + b3 * neg_L[t - 1]
        return v

    def pinball_loss(beta: np.ndarray) -> float:
        if beta[1] < -0.5 or beta[1] >= 1.0:
            return 1e12
        v = path_var(beta)
        if not np.all(np.isfinite(v)):
            return 1e12
        hit = (L > v).astype(float)
        return float(np.mean((L - v) * (hit - p)))

    if sp == "sav":
        starts = [
            np.array([0.05 * max(v0, 1e-4), 0.90, 0.10]),
            np.array([0.10 * max(v0, 1e-4), 0.80, 0.20]),
            np.array([0.20 * max(v0, 1e-4), 0.50, 0.30]),
        ]
    else:
        starts = [
            np.array([0.05 * max(v0, 1e-4), 0.90, 0.20, 0.05]),
            np.array([0.10 * max(v0, 1e-4), 0.85, 0.25, 0.02]),
            np.array([0.15 * max(v0, 1e-4), 0.70, 0.30, 0.10]),
        ]
    best = None
    for s in starts:
        res = optimize.minimize(pinball_loss, s, method="Nelder-Mead", options={"maxiter": 2500, "xatol": 1e-6, "fatol": 1e-8})
        if best is None or res.fun < best.fun:
            best = res

    v_hat = path_var(best.x)
    return {
        "params": best.x.copy(),
        "var": v_hat,
        "loss": float(best.fun),
        "spec": sp,
        "p": float(p),
        "hit_rate": float(np.mean(L > v_hat)),
    }


def dynamic_quantile_test(losses, var, p: float, n_lags: int = 4) -> dict:
    """Engle & Manganelli (2004) Dynamic Quantile (DQ) backtest for VaR forecasts."""
    if not (0.0 < p < 1.0):
        raise ValueError("Require 0 < p < 1")
    L = np.asarray(losses, dtype=float)
    v = np.asarray(var, dtype=float)
    if L.ndim != 1 or v.shape != L.shape:
        raise ValueError("losses and var must be 1D arrays of equal length")
    if n_lags < 1 or L.size <= n_lags + 2:
        raise ValueError("Insufficient observations for requested n_lags")

    hits = (L > v).astype(float)
    H = hits - p
    y = H[n_lags:]
    cols = [np.ones_like(y)]
    for lag in range(1, n_lags + 1):
        cols.append(H[n_lags - lag : L.size - lag])
    cols.append(v[n_lags:])
    X = np.column_stack(cols)
    # Drop near-constant VaR column if collinear with intercept
    if np.std(X[:, -1]) < 1e-12:
        X = X[:, :-1]

    df = int(np.linalg.matrix_rank(X))
    xtx_pinv = np.linalg.pinv(X.T @ X)
    xty = X.T @ y
    dq = float((xty @ xtx_pinv @ xty) / (p * (1.0 - p)))
    return {
        "stat": dq,
        "df": df,
        "p_value": float(stats.chi2.sf(dq, df)),
        "hit_rate": float(hits.mean()),
    }


def acerbi_szekely_z1(losses, var, es, p: float) -> dict:
    """Acerbi & Szekely (2014) Z1 expected shortfall backtest statistic (positive loss convention).

    Z1 = (sum_t L_t I_t / ES_t) / (sum_t I_t) - 1, where I_t = 1{L_t > VaR_t}.
    Expected value is 0 under a correct model and positive when ES underestimates tail losses.
    """
    _ = p
    L = np.asarray(losses, dtype=float)
    v = np.asarray(var, dtype=float)
    e = np.asarray(es, dtype=float)
    if L.shape != v.shape or L.shape != e.shape:
        raise ValueError("losses, var, and es must have identical shapes")
    if np.any(e <= 0.0):
        raise ValueError("es must be strictly positive")
    exc = L > v
    n_exc = int(np.sum(exc))
    if n_exc == 0:
        return {"stat": float("nan"), "n_violations": 0, "mean_ratio": float("nan")}
    mean_ratio = float(np.mean(L[exc] / e[exc]))
    return {"stat": mean_ratio - 1.0, "n_violations": n_exc, "mean_ratio": mean_ratio}


def fz0_loss(losses, var, es, p: float) -> np.ndarray:
    """Exact Fissler-Ziegel FZ0 strictly consistent joint loss for (VaR_p, ES_p) (positive loss convention).

    FZ0(L, v, e; p) = (1 / (p * e)) * 1{L > v} * (L - v) + v / e + log(e) - 1.
    """
    if not (0.0 < p < 1.0):
        raise ValueError("Require 0 < p < 1")
    L = np.asarray(losses, dtype=float)
    v = np.asarray(var, dtype=float)
    e = np.asarray(es, dtype=float)
    if np.any(e <= 0.0):
        raise ValueError("FZ0 requires strictly positive ES forecasts (e > 0)")
    exc = (L > v).astype(float)
    return (1.0 / (p * e)) * exc * (L - v) + v / e + np.log(e) - 1.0


def fz0_compare_dm(
    losses,
    var1,
    es1,
    var2,
    es2,
    p: float,
    max_lag: int | None = None,
) -> dict:
    """Diebold-Mariano comparative backtest using exact FZ0 loss differentials and Newey-West HAC variance.

    Negative ``mean_diff`` favors model 1 over model 2.
    """
    d = fz0_loss(losses, var1, es1, p) - fz0_loss(losses, var2, es2, p)
    n = d.size
    if n < 10:
        raise ValueError("Need at least 10 observations for DM test")
    mean_d = float(np.mean(d))
    dc = d - mean_d
    if max_lag is None:
        L = max(0, int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))))
    else:
        L = int(max_lag)
    gamma0 = float(np.dot(dc, dc) / n)
    var_hac = gamma0
    for k in range(1, min(L, n - 1) + 1):
        w = 1.0 - k / (L + 1.0)
        cov = float(np.dot(dc[k:], dc[:-k]) / n)
        var_hac += 2.0 * w * cov
    se = float(np.sqrt(max(var_hac, 1e-30) / n))
    dm_stat = mean_d / se if se > 0.0 else float("nan")
    p_two = float(2.0 * stats.norm.sf(abs(dm_stat))) if np.isfinite(dm_stat) else float("nan")
    p_one = float(stats.norm.cdf(dm_stat)) if np.isfinite(dm_stat) else float("nan")
    return {
        "mean_diff": mean_d,
        "dm_stat": float(dm_stat),
        "p_value": p_two,
        "p_value_1_better": p_one,
        "se_hac": se,
        "n_lags": L,
    }


def berkowitz_test(pit) -> dict:
    """Berkowitz (2001) LR test of iid U(0, 1) probability integral transforms via inverse-normal AR(1)."""
    u = np.asarray(pit, dtype=float)
    if u.ndim != 1 or u.size < 10:
        raise ValueError("Require 1D array of >= 10 PIT observations")
    z = stats.norm.ppf(np.clip(u, 1e-8, 1.0 - 1e-8))
    n = z.size
    ll0 = float(-0.5 * n * np.log(2.0 * np.pi) - 0.5 * np.sum(z * z))

    def nll1(theta: np.ndarray) -> float:
        mu, ls, raw_rho = float(theta[0]), float(theta[1]), float(theta[2])
        rho = float(np.tanh(raw_rho))
        if abs(rho) >= 0.9999:
            return 1e12
        sig2 = float(np.exp(2.0 * ls))
        var0 = sig2 / (1.0 - rho * rho)
        ll_init = -0.5 * (np.log(2.0 * np.pi * var0) + (z[0] - mu) ** 2 / var0)
        res = (z[1:] - mu) - rho * (z[:-1] - mu)
        ll_cond = -0.5 * ((n - 1) * np.log(2.0 * np.pi * sig2) + float(np.sum(res * res)) / sig2)
        return float(-(ll_init + ll_cond))

    s0 = np.array([float(np.mean(z)), float(np.log(max(np.std(z, ddof=1), 1e-3))), 0.0])
    res = optimize.minimize(nll1, s0, method="BFGS", options={"gtol": 1e-8})
    mu_hat = float(res.x[0])
    sigma_hat = float(np.exp(res.x[1]))
    rho_hat = float(np.tanh(res.x[2]))
    ll1 = float(-res.fun)
    lr = float(max(0.0, 2.0 * (ll1 - ll0)))
    return {
        "lr_stat": lr,
        "p_value": float(stats.chi2.sf(lr, 3)),
        "mu": mu_hat,
        "sigma": sigma_hat,
        "rho": rho_hat,
        "df": 3,
    }


def basel_traffic_light(n_exceptions: int, n_obs: int = 250, p: float = 0.01) -> dict:
    """Basel II/III traffic light zone classification based on exact binomial cumulative probability.

    For the standard ``n_obs=250, p=0.01`` (99% VaR over 1 trading year):
    - green:  0..4 exceptions (cum_prob < 0.95)
    - yellow: 5..9 exceptions (0.95 <= cum_prob < 0.9999)
    - red:    10+ exceptions  (cum_prob >= 0.9999)
    """
    if n_exceptions < 0 or n_obs < 1 or not (0.0 < p < 1.0):
        raise ValueError("Require n_exceptions >= 0, n_obs >= 1, 0 < p < 1")
    cum_prob = float(stats.binom.cdf(n_exceptions, n_obs, p))
    if cum_prob < 0.95:
        zone = "green"
    elif cum_prob < 0.9999:
        zone = "yellow"
    else:
        zone = "red"
    return {
        "zone": zone,
        "n_exceptions": int(n_exceptions),
        "n_obs": int(n_obs),
        "p": float(p),
        "cum_prob": cum_prob,
    }
