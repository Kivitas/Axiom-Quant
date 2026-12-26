"""Panel data estimators, robust inference, structural breaks, quantile regression, and forecast evaluation.

Pure NumPy/SciPy implementations:
  - One-way Fixed Effects (within), Random Effects (Swamy-Arora FGLS), and Hausman test.
  - One-way and two-way (Cameron-Gelbach-Miller) cluster-robust OLS SEs.
  - Driscoll-Kraay (1998) panel HAC standard errors.
  - Andrews (1993) Sup-Wald structural break test and Bai-Perron (1998, 2003) multiple break DP.
  - Koenker-Bassett (1978) quantile regression via exact HiGHS linear programming.
  - Clark-West (2007) nested-model MSPE test and Hansen-Lunde-Nason (2011) Model Confidence Set.
"""

from __future__ import annotations

import numpy as np
from scipy import optimize, stats


def panel_fe_re(
    y: np.ndarray,
    X: np.ndarray,
    entity: np.ndarray,
    *,
    add_const_re: bool = True,
) -> dict:
    """One-way Fixed Effects (within), Random Effects (Swamy-Arora), and Hausman test."""
    y_a = np.asarray(y, dtype=float).ravel()
    X_a = np.asarray(X, dtype=float)
    if X_a.ndim == 1:
        X_a = X_a[:, None]
    ent = np.asarray(entity).ravel()
    n, k = X_a.shape
    if y_a.size != n or ent.size != n:
        raise ValueError("y, X, and entity must have matching first dimension")

    groups, g_idx = np.unique(ent, return_inverse=True)
    G = groups.size
    if G < 2:
        raise ValueError("Need at least 2 entities for panel estimation")

    # Group means
    counts = np.bincount(g_idx).astype(float)
    y_bar = np.bincount(g_idx, weights=y_a) / counts
    X_bar = np.vstack([np.bincount(g_idx, weights=X_a[:, j]) / counts for j in range(k)]).T

    # Fixed effects (within)
    yw = y_a - y_bar[g_idx]
    Xw = X_a - X_bar[g_idx]
    XtX_w = Xw.T @ Xw
    XtX_w_inv = np.linalg.pinv(XtX_w)
    b_fe = XtX_w_inv @ (Xw.T @ yw)
    r_fe = yw - Xw @ b_fe
    dof_w = max(n - G - k, 1)
    s2_u = float((r_fe @ r_fe) / dof_w)
    V_fe = s2_u * XtX_w_inv
    se_fe = np.sqrt(np.maximum(np.diag(V_fe), 0.0))

    # Between estimator for Swamy-Arora variance components
    Xb = np.column_stack([np.ones(G), X_bar]) if add_const_re else X_bar
    b_be = np.linalg.pinv(Xb.T @ Xb) @ (Xb.T @ y_bar)
    r_be = y_bar - Xb @ b_be
    dof_b = max(G - Xb.shape[1], 1)
    s2_b = float((r_be @ r_be) / dof_b)
    t_harm = float(G / np.sum(1.0 / counts))
    s2_a = max(s2_b - s2_u / t_harm, 0.0)

    # Quasi-demeaning parameter theta_i for each entity
    theta_i = 1.0 - np.sqrt(s2_u / (s2_u + counts * s2_a)) if s2_a > 0 else np.zeros(G)
    th = theta_i[g_idx]
    yr = y_a - th * y_bar[g_idx]
    Xr = X_a - th[:, None] * X_bar[g_idx]
    if add_const_re:
        Xr = np.column_stack([1.0 - th, Xr])

    XtX_r_inv = np.linalg.pinv(Xr.T @ Xr)
    b_re = XtX_r_inv @ (Xr.T @ yr)
    V_re = s2_u * XtX_r_inv
    se_re = np.sqrt(np.maximum(np.diag(V_re), 0.0))

    # Hausman test on slope coefficients
    sl = slice(1, None) if add_const_re else slice(None)
    diff = b_fe - b_re[sl]
    V_diff = V_fe - V_re[sl, sl]
    # Use generalized inverse restricted to positive eigenvalues (standard safeguard)
    # after scaling each slope by its FE standard error, so that the cut-off does not depend on units
    d_fe = np.sqrt(np.maximum(np.diag(V_fe), 0.0))
    d_fe = np.where(d_fe > 0, d_fe, 1.0)
    diff = diff / d_fe
    eigvals, eigvecs = np.linalg.eigh(0.5 * (V_diff + V_diff.T) / np.outer(d_fe, d_fe))
    pos = eigvals > 1e-10
    if np.any(pos):
        h_stat = float(diff @ (eigvecs[:, pos] @ ((eigvecs[:, pos].T @ diff) / eigvals[pos])))
        h_df = int(np.sum(pos))
        h_pval = float(stats.chi2.sf(max(h_stat, 0.0), df=h_df))
    else:
        h_stat, h_df, h_pval = np.nan, 0, np.nan

    return {
        "fe_params": b_fe,
        "fe_se": se_fe,
        "fe_cov": V_fe,
        "re_params": b_re,
        "re_se": se_re,
        "re_cov": V_re,
        "sigma2_u": s2_u,
        "sigma2_alpha": s2_a,
        "hausman_stat": h_stat,
        "hausman_df": h_df,
        "hausman_p_value": h_pval,
    }


def _cluster_meat(X: np.ndarray, resid: np.ndarray, clusters: np.ndarray) -> tuple[np.ndarray, int]:
    uniq = np.unique(clusters)
    k = X.shape[1]
    meat = np.zeros((k, k), dtype=float)
    for g in uniq:
        m = clusters == g
        s_g = X[m].T @ resid[m]
        meat += np.outer(s_g, s_g)
    return meat, int(uniq.size)


def clustered_se(
    X: np.ndarray,
    y: np.ndarray,
    cluster1: np.ndarray,
    cluster2: np.ndarray | None = None,
) -> dict:
    """One-way or two-way (Cameron-Gelbach-Miller) cluster-robust OLS standard errors."""
    X_a = np.asarray(X, dtype=float)
    y_a = np.asarray(y, dtype=float).ravel()
    c1 = np.asarray(cluster1).ravel()
    n, k = X_a.shape
    if n <= k or y_a.size != n or c1.size != n:
        raise ValueError("Invalid dimensions for clustered_se")

    XtX_inv = np.linalg.pinv(X_a.T @ X_a)
    beta = XtX_inv @ (X_a.T @ y_a)
    resid = y_a - X_a @ beta

    M1, G1 = _cluster_meat(X_a, resid, c1)
    if G1 < 2:
        raise ValueError("Need at least 2 clusters in cluster1")
    dof1 = (G1 / (G1 - 1.0)) * ((n - 1.0) / (n - k))
    V = dof1 * XtX_inv @ M1 @ XtX_inv

    if cluster2 is not None:
        c2 = np.asarray(cluster2).ravel()
        if c2.size != n:
            raise ValueError("cluster2 length must match y")
        M2, G2 = _cluster_meat(X_a, resid, c2)
        if G2 < 2:
            raise ValueError("Need at least 2 clusters in cluster2")
        # Pair identifier for intersection clusters
        c12 = np.array([f"{a}|{b}" for a, b in zip(c1, c2, strict=True)])
        M12, G12 = _cluster_meat(X_a, resid, c12)
        dof2 = (G2 / (G2 - 1.0)) * ((n - 1.0) / (n - k))
        dof12 = (G12 / max(G12 - 1.0, 1.0)) * ((n - 1.0) / (n - k))
        V2 = dof2 * XtX_inv @ M2 @ XtX_inv
        V12 = dof12 * XtX_inv @ M12 @ XtX_inv
        V_raw = V + V2 - V12
        # CGM PSD eigenvalue floor when finite-sample subtraction induces tiny negative eigenvalues
        vals, vecs = np.linalg.eigh(0.5 * (V_raw + V_raw.T))
        V = (vecs * np.maximum(vals, 0.0)) @ vecs.T

    se = np.sqrt(np.maximum(np.diag(V), 0.0))
    return {"params": beta, "se": se, "cov": V, "resid": resid}


def driscoll_kraay_se(
    X: np.ndarray,
    y: np.ndarray,
    time: np.ndarray,
    *,
    max_lags: int | None = None,
) -> dict:
    """Driscoll-Kraay (1998) cross-sectionally and serially correlated panel HAC standard errors."""
    X_a = np.asarray(X, dtype=float)
    y_a = np.asarray(y, dtype=float).ravel()
    t_a = np.asarray(time).ravel()
    n, k = X_a.shape
    if n <= k or y_a.size != n or t_a.size != n:
        raise ValueError("Invalid dimensions for driscoll_kraay_se")

    XtX_inv = np.linalg.pinv(X_a.T @ X_a)
    beta = XtX_inv @ (X_a.T @ y_a)
    resid = y_a - X_a @ beta

    times = np.sort(np.unique(t_a))
    T = times.size
    if T < 3:
        raise ValueError("Need at least 3 time periods for Driscoll-Kraay SEs")
    L = int(np.floor(4.0 * (T / 100.0) ** (2.0 / 9.0))) if max_lags is None else int(max_lags)
    L = max(0, min(L, T - 1))

    # Cross-sectional score sums h_t = sum_i x_it * e_it
    H = np.zeros((T, k), dtype=float)
    for ti, t in enumerate(times):
        m = t_a == t
        H[ti] = X_a[m].T @ resid[m]

    S = H.T @ H
    for lag in range(1, L + 1):
        w = 1.0 - lag / (L + 1.0)
        G = H[lag:].T @ H[:-lag]
        S += w * (G + G.T)

    V = XtX_inv @ S @ XtX_inv
    se = np.sqrt(np.maximum(np.diag(V), 0.0))
    return {"params": beta, "se": se, "cov": V, "max_lags": L, "resid": resid}


def _ssr(X: np.ndarray, y: np.ndarray) -> float:
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    r = y - X @ b
    return float(r @ r)


def andrews_sup_wald(y: np.ndarray, X: np.ndarray, trim: float = 0.15) -> dict:
    """Andrews (1993) Sup-Wald structural break test over trimmed candidate split dates."""
    y_a = np.asarray(y, dtype=float).ravel()
    X_a = np.asarray(X, dtype=float)
    if X_a.ndim == 1:
        X_a = X_a[:, None]
    n, k = X_a.shape
    if y_a.size != n:
        raise ValueError("y and X length mismatch")
    if not (0.05 <= trim <= 0.4):
        raise ValueError("trim must be in [0.05, 0.4]")

    lo = max(int(np.ceil(trim * n)), k + 1)
    hi = min(int(np.floor((1.0 - trim) * n)), n - k - 1)
    if hi <= lo:
        raise ValueError("Sample too short for Andrews Sup-Wald test with given trim")

    ssr_full = _ssr(X_a, y_a)
    wald_vals = np.empty(hi - lo + 1, dtype=float)
    for idx, tau in enumerate(range(lo, hi + 1)):
        ssr_split = _ssr(X_a[:tau], y_a[:tau]) + _ssr(X_a[tau:], y_a[tau:])
        sigma2 = max(ssr_split / max(n - 2 * k, 1), 1e-15)
        wald_vals[idx] = (ssr_full - ssr_split) / sigma2

    best_i = int(np.argmax(wald_vals))
    sup_w = float(wald_vals[best_i])
    break_idx = int(lo + best_i)
    # Approximate upper-tail p-value via Hansen (1997) / Bonferroni-corrected chi2 bound
    p_bonf = float(min(1.0, wald_vals.size * stats.chi2.sf(max(sup_w, 0.0), df=k)))
    return {
        "sup_wald": sup_w,
        "break_index": break_idx,
        "wald_series": wald_vals,
        "p_value_bound": p_bonf,
        "df": k,
        "trim": trim,
    }


def bai_perron_breaks(
    y: np.ndarray,
    X: np.ndarray,
    max_breaks: int = 3,
    min_seg: int | None = None,
) -> dict:
    """Bai & Perron (1998, 2003) optimal multiple structural breaks via dynamic programming.

    Selects break count ``m <= max_breaks`` minimizing BIC.
    """
    y_a = np.asarray(y, dtype=float).ravel()
    X_a = np.asarray(X, dtype=float)
    if X_a.ndim == 1:
        X_a = X_a[:, None]
    n, k = X_a.shape
    h = max(int(np.ceil(0.15 * n)), k + 2) if min_seg is None else int(min_seg)
    if h <= k:
        raise ValueError("min_seg must exceed number of regressors k")
    if max_breaks < 1 or (max_breaks + 1) * h > n:
        raise ValueError("Sample too short for requested max_breaks and min_seg")

    # Precompute segment SSRs for segments of length >= h
    seg_ssr = np.full((n, n + 1), np.inf, dtype=float)
    for i in range(n - h + 1):
        for j in range(i + h, n + 1):
            seg_ssr[i, j] = _ssr(X_a[i:j], y_a[i:j])

    dp = np.full((max_breaks + 1, n + 1), np.inf, dtype=float)
    prev = np.full((max_breaks + 1, n + 1), -1, dtype=int)
    for j in range(h, n + 1):
        dp[0, j] = seg_ssr[0, j]

    for m in range(1, max_breaks + 1):
        for j in range((m + 1) * h, n + 1):
            best_val = np.inf
            best_t = -1
            for t in range(m * h, j - h + 1):
                val = dp[m - 1, t] + seg_ssr[t, j]
                if val < best_val:
                    best_val = val
                    best_t = t
            dp[m, j] = best_val
            prev[m, j] = best_t

    bic = {}
    breaks_by_m: dict[int, list[int]] = {}
    for m in range(max_breaks + 1):
        ssr_m = float(dp[m, n])
        n_params = (m + 1) * k + m
        bic[m] = float(n * np.log(max(ssr_m / n, 1e-300)) + n_params * np.log(n))
        brks: list[int] = []
        cur = n
        for mm in range(m, 0, -1):
            t = int(prev[mm, cur])
            brks.append(t)
            cur = t
        breaks_by_m[m] = sorted(brks)

    best_m = int(min(bic, key=lambda mm: bic[mm]))
    return {
        "n_breaks": best_m,
        "breaks": breaks_by_m[best_m],
        "bic": bic,
        "ssr": {m: float(dp[m, n]) for m in range(max_breaks + 1)},
        "breaks_by_m": breaks_by_m,
    }


def quantile_regression(X: np.ndarray, y: np.ndarray, tau: float = 0.5) -> dict:
    """Koenker & Bassett (1978) quantile regression via exact HiGHS linear programming.

    Minimizes ``sum(tau * u_i + (1 - tau) * v_i)`` subject to ``X @ beta + u - v = y, u, v >= 0``.
    """
    if not (0.0 < tau < 1.0):
        raise ValueError("tau must be in (0, 1)")
    X_a = np.asarray(X, dtype=float)
    if X_a.ndim == 1:
        X_a = X_a[:, None]
    y_a = np.asarray(y, dtype=float).ravel()
    n, k = X_a.shape
    if y_a.size != n:
        raise ValueError("X and y row counts must match")

    # Variables: [beta_pos (k), beta_neg (k), u (n), v (n)]
    c = np.concatenate([np.zeros(2 * k), np.full(n, tau), np.full(n, 1.0 - tau)])
    I_n = np.eye(n)
    A_eq = np.hstack([X_a, -X_a, I_n, -I_n])
    res = optimize.linprog(c, A_eq=A_eq, b_eq=y_a, bounds=(0.0, None), method="highs")
    if not res.success:
        raise RuntimeError(f"Quantile regression LP failed: {res.message}")
    beta = res.x[:k] - res.x[k : 2 * k]
    resid = y_a - X_a @ beta
    pinball = float(np.mean(resid * (tau - (resid < 0).astype(float))))
    return {"params": beta, "resid": resid, "tau": float(tau), "loss": pinball}


def clark_west_test(y: np.ndarray, f_small: np.ndarray, f_large: np.ndarray) -> dict:
    """Clark & West (2007) MSPE-adjusted test for nested forecast models.

    H0: small and large (nesting) model have equal population MSPE; H1: large model beats small.
    """
    y_a = np.asarray(y, dtype=float).ravel()
    f1 = np.asarray(f_small, dtype=float).ravel()
    f2 = np.asarray(f_large, dtype=float).ravel()
    if not (y_a.size == f1.size == f2.size) or y_a.size < 5:
        raise ValueError("Inputs must have equal length >= 5")
    e1 = y_a - f1
    e2 = y_a - f2
    f_hat = e1**2 - (e2**2 - (f1 - f2) ** 2)
    mean_f = float(np.mean(f_hat))
    se_f = float(np.std(f_hat, ddof=1) / np.sqrt(f_hat.size))
    t_stat = float(mean_f / se_f) if se_f > 0 else np.nan
    p_val = float(stats.norm.sf(t_stat)) if np.isfinite(t_stat) else np.nan
    return {"stat": t_stat, "p_value": p_val, "mean_adj": mean_f, "se": se_f}


def model_confidence_set(
    losses: np.ndarray,
    *,
    alpha: float = 0.10,
    n_boot: int = 500,
    block_len: int = 5,
    seed: int = 0,
) -> dict:
    """Hansen, Lunde & Nason (2011) Model Confidence Set (MCS) using the T_max statistic."""
    L = np.asarray(losses, dtype=float)
    if L.ndim != 2:
        raise ValueError("losses must be 2-D (T, M)")
    T, M = L.shape
    if M < 2 or T < 10:
        raise ValueError("Need T >= 10 and M >= 2")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")

    rng = np.random.default_rng(seed)
    bl = max(1, min(int(block_len), T))
    # Pre-generate circular block bootstrap indices
    n_blocks = int(np.ceil(T / bl))
    starts = rng.integers(0, T, size=(n_boot, n_blocks))
    boot_idx = ((starts[:, :, None] + np.arange(bl)[None, None, :]) % T).reshape(n_boot, -1)[:, :T]

    alive = list(range(M))
    eliminated: list[int] = []
    p_values: dict[int, float] = {}
    mcs_p_running = 0.0
    included: list[int] | None = None  # the set at the first non-rejection; elimination continues only for p-values

    while len(alive) > 1:
        sub = L[:, alive]
        d_bar = sub.mean(axis=0) - sub.mean()  # (m,)
        # Bootstrap means for each model minus cross-model average
        b_sub = sub[boot_idx]  # (B, T, m)
        b_means = b_sub.mean(axis=1)  # (B, m)
        b_d = b_means - b_means.mean(axis=1, keepdims=True)
        se = np.std(b_d, axis=0, ddof=1)
        se = np.where(se > 1e-12, se, 1e-12)

        t_obs = d_bar / se
        t_max_obs = float(np.max(t_obs))
        t_max_boot = np.max((b_d - d_bar[None, :]) / se[None, :], axis=1)
        p_val = float(np.mean(t_max_boot >= t_max_obs))
        mcs_p_running = max(mcs_p_running, p_val)

        worst_local = int(np.argmax(t_obs))
        worst = alive[worst_local]
        p_values[worst] = mcs_p_running
        if p_val >= alpha and included is None:
            included = list(alive)
        if included is None:
            eliminated.append(worst)
        alive.pop(worst_local)

    p_values[alive[0]] = 1.0

    return {
        "included": sorted(alive if included is None else included),
        "eliminated": eliminated,
        "p_values": p_values,
        "alpha": float(alpha),
    }
