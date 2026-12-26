"""Causal inference estimators: DiD, Callaway-Sant'Anna, Sun-Abraham, RDD, and Synthetic Control.

All routines are pure NumPy/SciPy with explicit input validation and no fabricated defaults.
References:
  - Callaway & Sant'Anna (2021), Journal of Econometrics 225(2): 200-230.
  - Sun & Abraham (2021), Journal of Econometrics 225(2): 175-199.
  - Imbens & Kalyanaraman (2012), Review of Economic Studies 79(3): 933-959.
  - Abadie, Diamond & Hainmueller (2010), JASA 105(490): 493-505.
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy import optimize, stats


def _ols_cluster_cov(
    X: np.ndarray,
    y: np.ndarray,
    clusters: np.ndarray | None = None,
    n_nested: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(beta, V, resid)`` with the HC1 or one-way cluster-robust covariance.

    ``n_nested`` counts fixed-effect dummies nested within the clusters. They are left out of ``k`` in the cluster-robust
    small-sample factor (Cameron & Miller 2015).
    """
    n, k = X.shape
    if n <= k:
        raise ValueError(f"Need n > k for OLS inference, got n={n}, k={k}")
    XtX = X.T @ X
    try:
        XtX_inv = np.linalg.inv(XtX)
    except np.linalg.LinAlgError:
        XtX_inv = np.linalg.pinv(XtX)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta

    if clusters is None:
        # HC1 heteroskedasticity-robust covariance
        score = X * resid[:, None]
        meat = score.T @ score
        dof = n / (n - k)
        V = dof * XtX_inv @ meat @ XtX_inv
    else:
        cl = np.asarray(clusters)
        uniq = np.unique(cl)
        G = uniq.size
        if G < 2:
            raise ValueError("Need at least 2 clusters for cluster-robust SEs")
        meat = np.zeros((k, k), dtype=float)
        for g in uniq:
            m = cl == g
            s_g = X[m].T @ resid[m]
            meat += np.outer(s_g, s_g)
        dof = (G / (G - 1.0)) * ((n - 1.0) / (n - k + n_nested))
        V = dof * XtX_inv @ meat @ XtX_inv

    return beta, V, resid


def _ols_cluster_se(
    X: np.ndarray,
    y: np.ndarray,
    clusters: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(beta, se, resid)`` with HC1 or one-way cluster-robust SEs."""
    beta, V, resid = _ols_cluster_cov(X, y, clusters)
    return beta, np.sqrt(np.maximum(np.diag(V), 0.0)), resid


def diff_in_diff(
    y: np.ndarray,
    treated: np.ndarray,
    post: np.ndarray,
    *,
    clusters: np.ndarray | None = None,
    alpha: float = 0.05,
) -> dict:
    """Canonical 2x2 Difference-in-Differences estimator.

    Fits ``y = b0 + b1*treated + b2*post + att*(treated*post) + e``.
    Returns dict with ``att``, ``se``, ``t_stat``, ``p_value``, ``ci``, and cell means.
    """
    y_a = np.asarray(y, dtype=float).ravel()
    tr = np.asarray(treated, dtype=float).ravel()
    po = np.asarray(post, dtype=float).ravel()
    if not (y_a.size == tr.size == po.size):
        raise ValueError("y, treated, and post must have the same length")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")
    if not (np.all(np.isin(tr, [0.0, 1.0])) and np.all(np.isin(po, [0.0, 1.0]))):
        raise ValueError("treated and post must be binary (0/1)")

    X = np.column_stack([np.ones_like(y_a), tr, po, tr * po])
    beta, se, resid = _ols_cluster_se(X, y_a, clusters=clusters)
    att = float(beta[3])
    se_att = float(se[3])
    t_stat = float(att / se_att) if se_att > 0 else np.nan
    df = (np.unique(clusters).size - 1) if clusters is not None else (y_a.size - 4)
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df=max(df, 1))) if np.isfinite(t_stat) else np.nan
    crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=max(df, 1)))

    def _cell_mean(t_val: float, p_val_: float) -> float:
        m = (tr == t_val) & (po == p_val_)
        return float(np.mean(y_a[m])) if np.any(m) else np.nan

    return {
        "att": att,
        "se": se_att,
        "t_stat": t_stat,
        "p_value": p_val,
        "ci": (att - crit * se_att, att + crit * se_att),
        "params": beta,
        "se_all": se,
        "n": int(y_a.size),
        "df": int(df),
        "means": {
            "control_pre": _cell_mean(0.0, 0.0),
            "control_post": _cell_mean(0.0, 1.0),
            "treated_pre": _cell_mean(1.0, 0.0),
            "treated_post": _cell_mean(1.0, 1.0),
        },
        "resid": resid,
    }


def callaway_santanna(
    y: np.ndarray,
    unit: np.ndarray,
    time: np.ndarray,
    cohort: np.ndarray,
    *,
    control_group: str = "never_treated",
    anticipation: int = 0,
    n_boot: int = 0,
    seed: int = 0,
) -> dict:
    """Callaway & Sant'Anna (2021) group-time ATT(g, t) estimator (unconditional/DR-free).

    Parameters
    ----------
    y, unit, time, cohort : 1-D arrays of balanced or repeated panel observations.
        ``cohort`` is the first treatment period for each unit (``0`` or ``np.inf`` for never-treated).
    control_group : ``"never_treated"`` or ``"not_yet_treated"``.
    anticipation : number of pre-treatment anticipation periods (default 0).
    n_boot : optional multiplier/cluster bootstrap replications for SEs (0 skips bootstrap).
    """
    if control_group not in ("never_treated", "not_yet_treated"):
        raise ValueError("control_group must be 'never_treated' or 'not_yet_treated'")
    y_a = np.asarray(y, dtype=float).ravel()
    u_a = np.asarray(unit).ravel()
    t_a = np.asarray(time).ravel()
    g_a = np.asarray(cohort, dtype=float).ravel()
    if not (y_a.size == u_a.size == t_a.size == g_a.size):
        raise ValueError("y, unit, time, and cohort must have the same length")

    # Normalize never-treated marker to np.inf
    g_norm = np.where((g_a <= 0) | np.isnan(g_a), np.inf, g_a)
    times = np.sort(np.unique(t_a))
    groups = np.sort(np.unique(g_norm[np.isfinite(g_norm)]))
    if groups.size == 0:
        raise ValueError("No treated cohorts found")

    # Pivot to unit x time matrix (supports balanced panel cleanly; missing = nan)
    units, u_idx = np.unique(u_a, return_inverse=True)
    t_pos = {t: i for i, t in enumerate(times)}
    Y = np.full((units.size, times.size), np.nan, dtype=float)
    G_u = np.full(units.size, np.inf, dtype=float)
    for k in range(y_a.size):
        Y[u_idx[k], t_pos[t_a[k]]] = y_a[k]
        G_u[u_idx[k]] = g_norm[k]

    att_gt: dict[tuple[float, float], float] = {}
    se_gt: dict[tuple[float, float], float] = {}
    n_gt: dict[tuple[float, float], int] = {}
    w_gt: dict[tuple[float, float], int] = {}

    rng = np.random.default_rng(seed)
    event_vals: dict[int, list[tuple[float, int]]] = {}

    for g in groups:
        # Base period: g - 1 - anticipation for post-periods, t_prev for pre-periods
        g_idx_arr = np.flatnonzero(times == g)
        if g_idx_arr.size == 0:
            continue
        base_post_t = g - 1 - anticipation
        base_post_candidates = np.flatnonzero(times <= base_post_t)
        if base_post_candidates.size == 0:
            continue
        base_post_idx = int(base_post_candidates[-1])

        tr_mask = G_u == g
        n_g = int(np.sum(tr_mask))
        if n_g == 0:
            continue

        for ti, t in enumerate(times):
            if t >= g - anticipation:
                b_idx = base_post_idx
            else:
                if ti == 0:
                    continue
                b_idx = ti - 1
            if b_idx == ti:
                continue

            if control_group == "never_treated":
                ctrl_mask = ~np.isfinite(G_u)
            else:
                ctrl_mask = (~np.isfinite(G_u)) | ((G_u > max(t, times[b_idx]) + anticipation) & (G_u != g))

            dy = Y[:, ti] - Y[:, b_idx]
            tr_dy = dy[tr_mask]
            ctrl_dy = dy[ctrl_mask]
            tr_dy = tr_dy[np.isfinite(tr_dy)]
            ctrl_dy = ctrl_dy[np.isfinite(ctrl_dy)]
            if tr_dy.size == 0 or ctrl_dy.size == 0:
                continue

            att = float(np.mean(tr_dy) - np.mean(ctrl_dy))
            # Analytic two-sample variance (conservative when units independent); a group of one unit has no
            # estimable variance, so the SE is NaN
            v_tr = float(np.var(tr_dy, ddof=1) / tr_dy.size) if tr_dy.size > 1 else np.nan
            v_c = float(np.var(ctrl_dy, ddof=1) / ctrl_dy.size) if ctrl_dy.size > 1 else np.nan
            se = float(np.sqrt(v_tr + v_c))
            if n_boot > 0 and np.isfinite(se):
                boot = np.empty(n_boot, dtype=float)
                for b in range(n_boot):
                    bt = rng.choice(tr_dy, size=tr_dy.size, replace=True)
                    bc = rng.choice(ctrl_dy, size=ctrl_dy.size, replace=True)
                    boot[b] = np.mean(bt) - np.mean(bc)
                se = float(np.std(boot, ddof=1))

            key = (float(g), float(t))
            att_gt[key] = att
            se_gt[key] = se
            n_gt[key] = int(tr_dy.size)
            w_gt[key] = int(tr_dy.size)

            rel = int(round(float(t) - float(g)))
            event_vals.setdefault(rel, []).append((att, int(tr_dy.size)))

    # Simple overall ATT across post-treatment (t >= g) cells weighted by cohort size
    post_items = [(att, n_gt[k]) for k, att in att_gt.items() if k[1] >= k[0]]
    if post_items:
        ws = np.array([w for _, w in post_items], dtype=float)
        vals = np.array([v for v, _ in post_items], dtype=float)
        att_simple = float(np.sum(ws * vals) / np.sum(ws))
    else:
        att_simple = np.nan

    event_study: dict[int, float] = {}
    for rel in sorted(event_vals):
        pairs = event_vals[rel]
        ws = np.array([w for _, w in pairs], dtype=float)
        vals = np.array([v for v, _ in pairs], dtype=float)
        event_study[rel] = float(np.sum(ws * vals) / np.sum(ws))

    return {
        "att_gt": att_gt,
        "se_gt": se_gt,
        "n_gt": n_gt,
        "att_simple": att_simple,
        "event_study": event_study,
        "control_group": control_group,
        "groups": groups.tolist(),
        "times": times.tolist(),
    }


def sun_abraham(
    y: np.ndarray,
    unit: np.ndarray,
    time: np.ndarray,
    cohort: np.ndarray,
    *,
    ref_rel: int = -1,
) -> dict:
    """Sun & Abraham (2021) interaction-weighted (IW) event-study estimator.

    Saturates TWFE with cohort x relative-time indicators (omitting ``ref_rel``),
    then aggregates cohort-specific effects by sample cohort shares at each relative time.
    """
    y_a = np.asarray(y, dtype=float).ravel()
    u_a = np.asarray(unit).ravel()
    t_a = np.asarray(time).ravel()
    g_a = np.asarray(cohort, dtype=float).ravel()
    if not (y_a.size == u_a.size == t_a.size == g_a.size):
        raise ValueError("y, unit, time, and cohort must have the same length")

    g_norm = np.where((g_a <= 0) | np.isnan(g_a), np.inf, g_a)
    treated_mask = np.isfinite(g_norm)
    groups = np.sort(np.unique(g_norm[treated_mask]))
    if groups.size == 0:
        raise ValueError("No treated cohorts found")
    if treated_mask.all():
        raise ValueError("sun_abraham needs never-treated units as the control cohort (cohort <= 0 or NaN); all units are treated")

    rel_t = np.where(treated_mask, np.rint(t_a - g_norm), 0).astype(int)
    # Build cohort x relative-time cells (excluding reference period)
    cells: list[tuple[float, int]] = []
    for g in groups:
        rels = np.sort(np.unique(rel_t[g_norm == g]))
        for e in rels:
            if e != ref_rel:
                cells.append((float(g), int(e)))

    if not cells:
        raise ValueError("No non-reference cohort x relative-time cells found")

    # Demean within unit and time via dummy matrix (exact for small/medium panels)
    units, u_idx = np.unique(u_a, return_inverse=True)
    times, t_idx = np.unique(t_a, return_inverse=True)
    n_obs = y_a.size

    D_u = np.zeros((n_obs, units.size), dtype=float)
    D_u[np.arange(n_obs), u_idx] = 1.0
    D_t = np.zeros((n_obs, times.size - 1), dtype=float)
    keep_t = t_idx > 0
    D_t[keep_t, t_idx[keep_t] - 1] = 1.0

    D_c = np.zeros((n_obs, len(cells)), dtype=float)
    for j, (g, e) in enumerate(cells):
        D_c[(g_norm == g) & (rel_t == e), j] = 1.0

    X = np.hstack([D_c, D_u, D_t])
    if np.linalg.matrix_rank(X) < X.shape[1]:
        late = [float(g) for g in groups if g > t_a.max()]
        hint = (f"; cohort(s) {late} start after the last period, so code those units as never treated (0)" if late
                else ", e.g. a cohort treated in every period")
        raise ValueError(f"cohort x relative-time effects are not identified (collinear design{hint})")
    # the unit dummies are nested in the unit clusters; one of their columns stands for the constant and stays counted
    beta, V, _ = _ols_cluster_cov(X, y_a, clusters=u_idx, n_nested=units.size - 1)
    se = np.sqrt(np.maximum(np.diag(V), 0.0))

    catt: dict[tuple[float, int], float] = {}
    catt_se: dict[tuple[float, int], float] = {}
    for j, cell in enumerate(cells):
        catt[cell] = float(beta[j])
        catt_se[cell] = float(se[j])

    # Aggregate by cohort shares at each relative time
    all_rels = sorted({e for _, e in cells})
    iw_est: dict[int, float] = {}
    iw_se: dict[int, float] = {}
    for e in all_rels:
        e_cells = [(g, e) for (g, ee) in cells if ee == e]
        counts = np.array([np.sum((g_norm == g) & (rel_t == e)) for g, _ in e_cells], dtype=float)
        w = counts / np.sum(counts)
        vals = np.array([catt[c] for c in e_cells], dtype=float)
        idx = [cells.index(c) for c in e_cells]
        iw_est[e] = float(np.sum(w * vals))
        # w'Vw: cohort effects share the control units, so they are correlated (cohort shares taken as given)
        iw_se[e] = float(np.sqrt(max(w @ V[np.ix_(idx, idx)] @ w, 0.0)))

    return {
        "catt": catt,
        "catt_se": catt_se,
        "event_study": iw_est,
        "event_study_se": iw_se,
        "ref_rel": ref_rel,
    }


def _kernel_weights(u: np.ndarray, kernel: str) -> np.ndarray:
    if kernel == "triangular":
        return np.maximum(1.0 - np.abs(u), 0.0)
    if kernel == "uniform":
        return (np.abs(u) <= 1.0).astype(float)
    if kernel == "epanechnikov":
        return 0.75 * np.maximum(1.0 - u * u, 0.0)
    raise ValueError("kernel must be 'triangular', 'uniform', or 'epanechnikov'")


def ik_bandwidth(y: np.ndarray, x: np.ndarray, cutoff: float = 0.0, kernel: str = "triangular") -> float:
    """Imbens & Kalyanaraman (2012) MSE-optimal bandwidth for sharp RDD."""
    y_a = np.asarray(y, dtype=float).ravel()
    xc = np.asarray(x, dtype=float).ravel() - cutoff
    if y_a.size != xc.size:
        raise ValueError("y and x must have the same length")
    n = y_a.size
    if n < 20:
        raise ValueError("Need at least 20 observations for IK bandwidth selection")

    sd_x = float(np.std(xc, ddof=1))
    if sd_x <= 0:
        raise ValueError("Running variable has zero variance")
    # Pilot Silverman bandwidth for density at cutoff
    h1 = 1.84 * sd_x * n ** (-0.2)
    f_hat = float(np.mean(np.abs(xc) <= h1) / (2.0 * h1))
    f_hat = max(f_hat, 1e-8)

    left = xc < 0
    right = xc >= 0
    if np.sum(left) < 5 or np.sum(right) < 5:
        raise ValueError("Need observations on both sides of the cutoff")

    # Conditional variance estimates at cutoff
    l_band = left & (xc >= -h1)
    r_band = right & (xc <= h1)
    s2_l = float(np.var(y_a[l_band], ddof=1)) if np.sum(l_band) > 2 else float(np.var(y_a[left], ddof=1))
    s2_r = float(np.var(y_a[r_band], ddof=1)) if np.sum(r_band) > 2 else float(np.var(y_a[right], ddof=1))

    # Global cubic polynomial to estimate curvature m2
    def _m2(mask: np.ndarray) -> float:
        xm = xc[mask]
        ym = y_a[mask]
        if xm.size < 4:
            return 0.0
        X = np.column_stack([np.ones_like(xm), xm, xm**2, xm**3])
        b = np.linalg.lstsq(X, ym, rcond=None)[0]
        return float(2.0 * b[2])

    m2_l = _m2(left)
    m2_r = _m2(right)
    # Regularized curvature term (prevents denominator collapse when linear)
    m2_diff = max((m2_r - m2_l) ** 2, 1e-6 * (np.var(y_a) / max(sd_x**4, 1e-12)))

    ck = {"triangular": 3.4375, "uniform": 2.702, "epanechnikov": 3.1999}.get(kernel)
    if ck is None:
        raise ValueError("kernel must be 'triangular', 'uniform', or 'epanechnikov'")

    h_opt = ck * ((s2_l + s2_r) / (f_hat * m2_diff)) ** 0.2 * n ** (-0.2)
    return float(np.clip(h_opt, 1e-6 * sd_x, 5.0 * sd_x))


def sharp_rdd(
    y: np.ndarray,
    x: np.ndarray,
    cutoff: float = 0.0,
    *,
    bandwidth: float | None = None,
    kernel: str = "triangular",
    alpha: float = 0.05,
) -> dict:
    """Sharp Regression Discontinuity via local linear regression on both sides of ``cutoff``."""
    y_a = np.asarray(y, dtype=float).ravel()
    xc = np.asarray(x, dtype=float).ravel() - cutoff
    if y_a.size != xc.size:
        raise ValueError("y and x must have the same length")
    h = ik_bandwidth(y_a, x, cutoff=cutoff, kernel=kernel) if bandwidth is None else float(bandwidth)
    if h <= 0:
        raise ValueError("bandwidth must be positive")

    w = _kernel_weights(xc / h, kernel=kernel)
    in_bw = w > 0
    if np.sum(in_bw & (xc < 0)) < 3 or np.sum(in_bw & (xc >= 0)) < 3:
        raise ValueError("Insufficient observations inside bandwidth on at least one side of cutoff")

    D = (xc >= 0).astype(float)
    X = np.column_stack([np.ones_like(xc), D, xc, D * xc])[in_bw]
    yi = y_a[in_bw]
    wi = w[in_bw]
    sw = np.sqrt(wi)
    Xw = X * sw[:, None]
    yw = yi * sw

    XtWX = Xw.T @ Xw
    XtWX_inv = np.linalg.pinv(XtWX)
    beta = XtWX_inv @ (Xw.T @ yw)
    resid = yi - X @ beta

    # HC1-weighted sandwich variance
    n_eff = int(np.sum(in_bw))
    score = X * (wi * resid)[:, None]
    meat = score.T @ score
    V = (n_eff / max(n_eff - 4, 1)) * XtWX_inv @ meat @ XtWX_inv
    se = float(np.sqrt(max(V[1, 1], 0.0)))
    tau = float(beta[1])
    t_stat = float(tau / se) if se > 0 else np.nan
    df = max(n_eff - 4, 1)
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df=df)) if np.isfinite(t_stat) else np.nan
    crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=df))

    return {
        "tau": tau,
        "se": se,
        "t_stat": t_stat,
        "p_value": p_val,
        "ci": (tau - crit * se, tau + crit * se),
        "bandwidth": h,
        "kernel": kernel,
        "n_left": int(np.sum(in_bw & (xc < 0))),
        "n_right": int(np.sum(in_bw & (xc >= 0))),
    }


def fuzzy_rdd(
    y: np.ndarray,
    d: np.ndarray,
    x: np.ndarray,
    cutoff: float = 0.0,
    *,
    bandwidth: float | None = None,
    kernel: str = "triangular",
    alpha: float = 0.05,
) -> dict:
    """Fuzzy Regression Discontinuity via local-linear Wald (reduced form / first stage) ratio.

    Computes delta-method standard errors for ``tau = tau_Y / tau_D`` using HC1-weighted
    scores from both local-linear regressions.
    """
    y_a = np.asarray(y, dtype=float).ravel()
    d_a = np.asarray(d, dtype=float).ravel()
    xc = np.asarray(x, dtype=float).ravel() - cutoff
    if not (y_a.size == d_a.size == xc.size):
        raise ValueError("y, d, and x must have the same length")
    h = ik_bandwidth(y_a, x, cutoff=cutoff, kernel=kernel) if bandwidth is None else float(bandwidth)
    if h <= 0:
        raise ValueError("bandwidth must be positive")

    w = _kernel_weights(xc / h, kernel=kernel)
    in_bw = w > 0
    if np.sum(in_bw & (xc < 0)) < 3 or np.sum(in_bw & (xc >= 0)) < 3:
        raise ValueError("Insufficient observations inside bandwidth on at least one side of cutoff")

    Z = (xc >= 0).astype(float)
    X = np.column_stack([np.ones_like(xc), Z, xc, Z * xc])[in_bw]
    yi = y_a[in_bw]
    di = d_a[in_bw]
    wi = w[in_bw]
    sw = np.sqrt(wi)
    Xw = X * sw[:, None]
    XtWX_inv = np.linalg.pinv(Xw.T @ Xw)

    b_y = XtWX_inv @ (Xw.T @ (yi * sw))
    b_d = XtWX_inv @ (Xw.T @ (di * sw))
    tau_y = float(b_y[1])
    tau_d = float(b_d[1])
    if abs(tau_d) < 1e-10:
        raise ValueError("First-stage discontinuity tau_d is numerically zero; fuzzy RDD is unidentified")

    r_y = yi - X @ b_y
    r_d = di - X @ b_d
    n_eff = int(np.sum(in_bw))
    dof = n_eff / max(n_eff - 4, 1)

    # Influence function for Wald ratio tau = tau_y / tau_d
    e1 = XtWX_inv[1]  # row 1 picks out jump coefficient
    s_y = X * (wi * r_y)[:, None]
    s_d = X * (wi * r_d)[:, None]
    psi_y = s_y @ e1
    psi_d = s_d @ e1
    psi_tau = (psi_y - (tau_y / tau_d) * psi_d) / tau_d

    se_tau = float(np.sqrt(max(dof * float(psi_tau @ psi_tau), 0.0)))
    se_d = float(np.sqrt(max(dof * float(psi_d @ psi_d), 0.0)))
    se_y = float(np.sqrt(max(dof * float(psi_y @ psi_y), 0.0)))
    tau = float(tau_y / tau_d)
    t_stat = float(tau / se_tau) if se_tau > 0 else np.nan
    df = max(n_eff - 4, 1)
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df=df)) if np.isfinite(t_stat) else np.nan
    crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=df))
    first_stage_f = float((tau_d / se_d) ** 2) if se_d > 0 else np.inf

    return {
        "tau": tau,
        "se": se_tau,
        "t_stat": t_stat,
        "p_value": p_val,
        "ci": (tau - crit * se_tau, tau + crit * se_tau),
        "reduced_form": tau_y,
        "reduced_form_se": se_y,
        "first_stage": tau_d,
        "first_stage_se": se_d,
        "first_stage_f": first_stage_f,
        "bandwidth": h,
        "kernel": kernel,
        "n_left": int(np.sum(in_bw & (xc < 0))),
        "n_right": int(np.sum(in_bw & (xc >= 0))),
    }


def mccrary_density_test(x: np.ndarray, cutoff: float = 0.0, n_bins: int | None = None) -> dict:
    """McCrary (2008) test for a density discontinuity of the running variable at ``cutoff``.

    Histogram with no bin straddling the cutoff (width 2*sd/sqrt(n), or range/``n_bins``), then a triangular-kernel local
    linear fit of the bin heights on each side (empty bins enter as zeros), bandwidth by McCrary's rule of thumb, and the
    asymptotic s.e. of theta = ln f(c+) - ln f(c-).  The rule-of-thumb bandwidth does not undersmooth, so small samples can
    be somewhat over-sized.  Discrete running variables are refused.  Under strong skew (for example lognormal data with
    the cutoff at the median) the rule-of-thumb bandwidth is far too wide and the test can reject almost always with no
    manipulation: transform such a variable (e.g. take logs, and of the cutoff) first.
    """
    xc = np.asarray(x, dtype=float).ravel() - cutoff
    n = xc.size
    if n < 40:
        raise ValueError("Need at least 40 observations for density discontinuity test")
    lo, hi = float(np.min(xc)), float(np.max(xc))
    if not (lo < 0 < hi):
        raise ValueError("Observations must fall strictly on both sides of the cutoff")
    bw = float(2.0 * np.std(xc, ddof=1) / np.sqrt(n)) if n_bins is None else (hi - lo) / max(int(n_bins), 8)
    values = np.unique(xc)
    if values.size < 0.5 * n:  # heavy ties: the data sit on a grid
        grid = float(np.median(np.diff(values)))
        if bw < 10.0 * grid:
            if np.std(xc, ddof=1) < 20.0 * grid:
                raise ValueError("The running variable is discrete at the histogram's resolution (heavy ties); the McCrary "
                                 "test assumes a continuous variable")
            # Rounded continuous data: give every bin the same number of grid points, with the boundary between the last
            # value below the cutoff and the first at or above it.
            bw = max(np.ceil(bw / grid - 1e-6), 2.0) * grid
            first = values[values >= -1e-6 * grid][0]
            xc = (np.round((xc - first) / grid) + 0.5) * grid
            lo, hi = float(np.min(xc)), float(np.max(xc))
    edges = bw * np.arange(np.floor(lo / bw), np.floor(hi / bw) + 2)
    counts, _ = np.histogram(xc, bins=edges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    dens = counts / (n * bw)
    sides = (centers < 0, centers > 0)

    h_side = []
    for m in sides:
        xm, ym = centers[m], dens[m]
        if xm.size < 6:
            raise ValueError("Too few histogram bins on one side of the cutoff for bandwidth selection")
        poly = np.polynomial.Polynomial.fit(xm, ym, 4)
        mse = float(np.sum((ym - poly(xm)) ** 2) / (xm.size - 5))
        curv = float(np.sum(poly.deriv(2)(xm) ** 2))
        width = xm.size * bw
        h_side.append(3.348 * (mse * width / curv) ** 0.2 if curv > 0 else width)
    h = float(np.mean(h_side))

    f = []
    for m in sides:
        xm, ym = centers[m], dens[m]
        w = np.maximum(1.0 - np.abs(xm) / h, 0.0)
        if np.count_nonzero(w) < 2:
            raise ValueError("Bandwidth covers fewer than two bins on one side of the cutoff")
        X = np.column_stack([np.ones_like(xm), xm]) * np.sqrt(w)[:, None]
        f.append(float(np.linalg.lstsq(X, ym * np.sqrt(w), rcond=None)[0][0]))
    if min(f) <= 0:
        raise ValueError("Estimated density at the cutoff is not positive on one side; the log discontinuity is undefined")
    theta = float(np.log(f[1]) - np.log(f[0]))
    se = float(np.sqrt(24.0 / 5.0 * (1.0 / f[0] + 1.0 / f[1]) / (n * h)))
    z = theta / se
    return {
        "theta": theta,
        "se": se,
        "z_stat": float(z),
        "p_value": float(2.0 * stats.norm.sf(abs(z))),
        "bin_width": float(bw),
        "bandwidth": h,
    }


def synthetic_control(
    y_treated: np.ndarray,
    Y_donors: np.ndarray,
    pre_periods: int,
    *,
    placebo_test: bool = False,
) -> dict:
    """Abadie, Diamond & Hainmueller (2010) Synthetic Control estimator.

    Solves ``min_w ||y_treated[:T0] - Y_donors[:T0] @ w||^2`` subject to ``w >= 0, sum(w) = 1``.
    """
    yt = np.asarray(y_treated, dtype=float).ravel()
    Yd = np.asarray(Y_donors, dtype=float)
    if Yd.ndim != 2:
        raise ValueError("Y_donors must be 2-D (T, J)")
    T, J = Yd.shape
    if yt.size != T:
        raise ValueError("y_treated length must equal Y_donors rows")
    if not (1 <= pre_periods < T):
        raise ValueError("Require 1 <= pre_periods < T")
    if J < 2:
        raise ValueError("Need at least 2 donor units")

    def _fit_simplex(target: np.ndarray, donors: np.ndarray) -> np.ndarray:
        # With sum(w) = 1 the residual is unchanged by subtracting the donor mean of each period; dividing by a
        # common scale leaves the argmin unchanged and makes the optimiser's tolerances unit-free.
        m = donors.mean(axis=1)
        target, donors = target - m, donors - m[:, None]
        scale = float(np.sqrt(np.mean(donors**2) + np.mean(target**2)))
        if scale > 0:
            target, donors = target / scale, donors / scale

        def obj(w: np.ndarray) -> float:
            diff = target - donors @ w
            return float(diff @ diff)

        def grad(w: np.ndarray) -> np.ndarray:
            return -2.0 * donors.T @ (target - donors @ w)

        w0 = np.full(donors.shape[1], 1.0 / donors.shape[1])
        cons = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones_like(w)}
        bounds = [(0.0, 1.0)] * donors.shape[1]
        res = optimize.minimize(obj, w0, jac=grad, method="SLSQP", bounds=bounds, constraints=cons, options={"ftol": 1e-12, "maxiter": 500})
        if not res.success:
            warnings.warn(f"synthetic control weights: optimiser did not converge ({res.message})", RuntimeWarning, stacklevel=3)
        w = np.clip(res.x, 0.0, 1.0)
        return w / np.sum(w)

    w = _fit_simplex(yt[:pre_periods], Yd[:pre_periods])
    synth = Yd @ w
    gap = yt - synth
    pre_rmspe = float(np.sqrt(np.mean(gap[:pre_periods] ** 2)))
    post_rmspe = float(np.sqrt(np.mean(gap[pre_periods:] ** 2)))
    ratio = float(post_rmspe / pre_rmspe) if pre_rmspe > 1e-12 else np.inf

    out: dict = {
        "weights": w,
        "synthetic": synth,
        "gap": gap,
        "pre_rmspe": pre_rmspe,
        "post_rmspe": post_rmspe,
        "rmspe_ratio": ratio,
        "att_post": float(np.mean(gap[pre_periods:])),
    }

    if placebo_test:
        ratios = [ratio]
        for j in range(J):
            t_j = Yd[:, j]
            D_j = np.delete(Yd, j, axis=1)
            w_j = _fit_simplex(t_j[:pre_periods], D_j[:pre_periods])
            g_j = t_j - D_j @ w_j
            pre_j = float(np.sqrt(np.mean(g_j[:pre_periods] ** 2)))
            post_j = float(np.sqrt(np.mean(g_j[pre_periods:] ** 2)))
            ratios.append(float(post_j / pre_j) if pre_j > 1e-12 else np.inf)
        out["placebo_ratios"] = np.asarray(ratios[1:], dtype=float)
        out["placebo_p_value"] = float(np.mean(np.asarray(ratios) >= ratio))

    return out
