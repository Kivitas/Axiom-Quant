"""Structural VAR identification: Cholesky, Blanchard-Quah long-run restrictions, sign restrictions (RWZ).

Reduced form  y_t = c + sum_l A_l y_{t-l} + u_t,  Var(u) = Sigma.  Structural shocks e_t ~ (0, I), u_t = B e_t, B B' = Sigma.
All identification schemes choose B; they differ in what they assume (everything beyond Sigma is an *assumption*, not data):

* Cholesky: B = chol(Sigma). Assumes a recursive contemporaneous ordering (variable j does not react within the period
  to shocks to variables ordered after it).
* Blanchard-Quah: B = C(1)^{-1} chol(C(1) Sigma C(1)'), C(1) = (I - sum A_l)^{-1}. The cumulative long-run response matrix
  C(1)B is lower triangular: shock j has no long-run effect on variables ordered before j. Needs the first variable in
  first differences (or otherwise a variable whose level is driven by the 'permanent' shock) and a well-conditioned C(1);
  it is known to be imprecise when the VAR is close to non-stationary (small-sample bias of C(1)).
* Sign restrictions (Rubio-Ramirez, Waggoner, Zha 2010 algorithm): draw Q from the Haar measure on O(n) via the QR
  decomposition of an n x n standard normal matrix (with diag(R) > 0), set B_cand = P Q (P = chol Sigma), keep the draw if the
  implied impulse responses of the targeted shocks have the required signs over the required horizons (the column may be
  multiplied by -1 to meet a sign normalisation), otherwise reject. The identified object is a SET: any accepted rotation is
  observationally equivalent given Sigma. Bands from pooled accepted draws mix the likelihood (via the posterior of A, Sigma)
  with the *uniform-Haar prior over rotations*; the Baumeister-Hamilton (2015) critique is exactly that this prior is not
  innocuous: it is informative about the structural parameters (e.g. implies particular prior beliefs about impact elasticities),
  and the set bands do not shrink with sample size to a point. We therefore report (i) the acceptance rate, (ii) the width of the
  set at the point estimate (pure identification width) and (iii) posterior bands (identification width plus sampling uncertainty).

IRF array convention: (H+1, n_vars, n_shocks).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .var import cholesky_impact, ma_coefficients


# ---------------------------------------------------------------------------------------------- Cholesky / BQ
def cholesky_identify(sigma: np.ndarray) -> np.ndarray:
    return cholesky_impact(sigma)


def blanchard_quah(coefs: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Impact matrix B with C(1) B lower-triangular with positive diagonal (Blanchard-Quah long-run restrictions)."""
    n = sigma.shape[0]
    C1 = np.linalg.inv(np.eye(n) - coefs.sum(axis=0))
    L = np.linalg.cholesky(C1 @ sigma @ C1.T)
    return np.linalg.solve(C1, L)


def long_run_response(coefs: np.ndarray, impact: np.ndarray) -> np.ndarray:
    n = impact.shape[0]
    return np.linalg.inv(np.eye(n) - coefs.sum(axis=0)) @ impact


# ---------------------------------------------------------------------------------------------- sign restrictions
@dataclass(frozen=True)
class SignRestriction:
    """Shock ``shock``'s response of variable ``var`` has sign ``sign`` (+1/-1) at every horizon in ``horizons``."""

    shock: int
    var: int
    sign: int
    horizons: tuple[int, ...]

    def __post_init__(self):
        if self.sign not in (-1, 1):
            raise ValueError("sign must be +1 or -1")


def haar_orthogonal(n: int, size: int, rng: np.random.Generator) -> np.ndarray:
    """``size`` independent Haar-distributed orthogonal matrices, shape (size, n, n) (QR of Gaussian, diag(R)>0)."""
    Z = rng.standard_normal((size, n, n))
    Q, R = np.linalg.qr(Z)
    d = np.sign(np.diagonal(R, axis1=1, axis2=2))
    d[d == 0] = 1.0
    return Q * d[:, None, :]


def _check(Th: np.ndarray, restr: list[SignRestriction]):
    """Th: (b, H+1, n, n) candidate IRFs. Returns (ok (b,), flip (b, n_restricted_shocks), shocks list)."""
    shocks = sorted({r.shock for r in restr})
    b = Th.shape[0]
    ok = np.ones(b, bool)
    flip = np.zeros((b, len(shocks)), bool)
    for si, s in enumerate(shocks):
        okp = np.ones(b, bool)
        okn = np.ones(b, bool)
        for r in (x for x in restr if x.shock == s):
            v = Th[:, list(r.horizons), r.var, s] * r.sign
            okp &= np.all(v >= 0, axis=1)
            okn &= np.all(v <= 0, axis=1)
        flip[:, si] = ~okp & okn
        ok &= okp | okn
    return ok, flip, shocks


def sign_restricted_irfs(
    coefs: np.ndarray,
    sigma: np.ndarray,
    restrictions: list[SignRestriction],
    horizon: int,
    n_accept: int,
    rng: np.random.Generator,
    max_tries: int = 200000,
    batch: int = 500,
) -> dict:
    """RWZ accept/reject at FIXED reduced-form parameters: the identified set of IRFs (sampled).

    Restricted shocks must be labelled 0..m-1 (they are assigned to the first m columns of the Haar draw; other
    columns, if any, are left unrestricted). Returns dict(irfs (m, H+1, n, n), accept_rate, tries, accepted).
    """
    n = sigma.shape[0]
    shocks = sorted({r.shock for r in restrictions})
    if shocks != list(range(len(shocks))):
        raise ValueError("restricted shocks must be 0..m-1")
    P = np.linalg.cholesky(sigma)
    Phi = ma_coefficients(coefs, horizon)  # (H+1, n, n)
    Th0 = Phi @ P
    kept: list[np.ndarray] = []
    tries = acc = 0
    while acc < n_accept and tries < max_tries:
        Q = haar_orthogonal(n, batch, rng)
        Th = np.einsum("hij,bjk->bhik", Th0, Q)
        ok, flip, sh = _check(Th, restrictions)
        tries += batch
        if ok.any():
            Qa = Q[ok].copy()
            for si, s in enumerate(sh):
                Qa[flip[ok][:, si], :, s] *= -1.0
            kept.append(np.einsum("hij,bjk->bhik", Th0, Qa))
            acc += int(ok.sum())
    irfs = np.concatenate(kept)[:n_accept] if kept else np.zeros((0, horizon + 1, n, n))
    return {"irfs": irfs, "accept_rate": acc / max(tries, 1), "tries": tries, "accepted": acc}


def sign_restricted_posterior(
    coefs_draws: np.ndarray,
    sigma_draws: np.ndarray,
    restrictions: list[SignRestriction],
    horizon: int,
    rng: np.random.Generator,
    rot_per_draw: int = 1,
    tries_per_draw: int = 2000,
    batch: int = 250,
) -> dict:
    """For each reduced-form posterior draw, search for ``rot_per_draw`` admissible rotations (<= tries_per_draw).

    Draws with no admissible rotation are dropped (and counted): this is part of what the sign restrictions say about the
    data (an empty set at some draws means the restrictions are in tension with those parameter values).
    Returns pooled accepted IRFs, the overall rotation acceptance rate and the share of parameter draws with a non-empty set.
    """
    m = coefs_draws.shape[0]
    n = sigma_draws.shape[1]
    out, tot_tries, tot_acc, nonempty = [], 0, 0, 0
    for i in range(m):
        r = sign_restricted_irfs(
            coefs_draws[i], sigma_draws[i], restrictions, horizon, rot_per_draw, rng, max_tries=tries_per_draw, batch=batch
        )
        tot_tries += r["tries"]
        # whole batches are evaluated, so accepted/tries is a consistent acceptance-rate estimate (the stopping rule
        # at batch granularity makes it slightly conservative for draws that stop early)
        tot_acc += r["accepted"]
        if r["irfs"].shape[0] > 0:
            out.append(r["irfs"])
            nonempty += 1
    pooled = np.concatenate(out) if out else np.zeros((0, horizon + 1, n, n))
    return {
        "irfs": pooled,
        "accept_rate": tot_acc / max(tot_tries, 1),
        "frac_draws_nonempty": nonempty / m,
        "n_param_draws": m,
        "tries": tot_tries,
    }


def band_summary(irfs: np.ndarray, level: float = 0.68) -> dict:
    """Pointwise median and (level) quantile band of pooled draws (n_draws, H+1, n, n), plus min/max (set range)."""
    a = (1 - level) / 2
    lo, md, hi = np.quantile(irfs, [a, 0.5, 1 - a], axis=0)
    return {"lo": lo, "median": md, "hi": hi, "min": irfs.min(0), "max": irfs.max(0)}


def fry_pagan_median_target(irfs: np.ndarray, shock: int, variables: list[int] | None = None) -> int:
    """Index of the single accepted draw closest (standardised squared distance) to the pointwise median response of
    ``shock`` (Fry-Pagan 2011): a coherent structural model that represents the 'median' rather than a mix of models."""
    x = irfs[:, :, :, shock]
    if variables is not None:
        x = x[:, :, variables]
    med = np.median(x, axis=0)
    sd = x.std(0)
    sd[sd == 0] = 1.0
    d = (((x - med) / sd) ** 2).sum(axis=(1, 2))
    return int(np.argmin(d))


# ------------------------------------------------------------------------------- simulated systems (known truth)
def recursive_system() -> dict:
    """3-variable [activity, inflation, policy rate] SVAR(1) whose true impact matrix is lower triangular, so a Cholesky
    scheme with this ordering is correctly specified. A model ANALOGY (New-Keynesian-like signs), not an estimated economy."""
    A1 = np.array([[0.70, 0.00, -0.15], [0.10, 0.60, -0.10], [0.10, 0.30, 0.80]])
    B = np.array([[1.0, 0.0, 0.0], [0.3, 0.8, 0.0], [0.4, 0.2, 0.6]])
    return {"coefs": A1[None], "impact": B, "names": ["activity", "inflation", "rate"], "intercept": np.zeros(3)}


def sign_system() -> dict:
    """3-variable SVAR(1) with a NON-recursive true impact matrix and the sign pattern of demand / supply / monetary shocks
    (columns): demand (+,+,+), supply (+,-,-), monetary (-,-,+) on [activity, inflation, rate]. Truth lies in the sign-identified set."""
    A1 = np.array([[0.60, 0.00, -0.10], [0.10, 0.50, -0.05], [0.10, 0.20, 0.70]])
    B = np.array([[1.0, 0.6, -0.3], [0.5, -0.7, -0.2], [0.4, -0.2, 0.6]])
    return {"coefs": A1[None], "impact": B, "names": ["activity", "inflation", "rate"], "intercept": np.zeros(3)}


def sign_restrictions_demand_supply_monetary() -> list[SignRestriction]:
    """Shocks 0=demand, 1=supply, 2=monetary; restrictions on impact and the next period (horizons 0 and 1)."""
    h = (0, 1)
    return [
        SignRestriction(0, 0, +1, h), SignRestriction(0, 1, +1, h), SignRestriction(0, 2, +1, h),
        SignRestriction(1, 0, +1, h), SignRestriction(1, 1, -1, h),
        SignRestriction(2, 0, -1, h), SignRestriction(2, 1, -1, h), SignRestriction(2, 2, +1, h),
    ]


def bq_system() -> dict:
    """Bivariate [output growth, unemployment] SVAR(1) built so that the long-run matrix C(1)B is exactly lower triangular:
    shock 0 = 'supply' (permanent effect on the output LEVEL), shock 1 = 'demand' (zero long-run effect on the output level)."""
    A1 = np.array([[0.30, -0.15], [0.10, 0.55]])
    n = 2
    C1 = np.linalg.inv(np.eye(n) - A1)
    L = np.array([[1.0, 0.0], [-0.6, 0.8]])  # long-run responses (lower triangular)
    B = np.linalg.solve(C1, L)
    return {"coefs": A1[None], "impact": B, "names": ["dy", "u"], "intercept": np.zeros(2), "long_run": L}


# ------------------------------------------------------------------------------- HD & Proxy SVAR (SVAR-IV)
def historical_decomposition(res, impact: np.ndarray) -> dict:
    """Exact structural historical decomposition of a fitted VAR(p) given impact matrix ``impact`` (B).

    Satisfies the exact additivity identity ``y[t] == base[t] + hd[t].sum(axis=1)`` for every
    effective sample observation ``t = 0..T_eff - 1``.
    Returns dict(hd (T_eff, n, n), base (T_eff, n), y (T_eff, n), shocks (T_eff, n), impact, max_abs_error).
    """
    B = np.asarray(impact, dtype=float)
    n, p, T_eff = res.n, res.p, res.nobs
    if B.shape != (n, n):
        raise ValueError(f"impact must have shape ({n}, {n}), got {B.shape}")
    if np.linalg.matrix_rank(B) < n:
        raise ValueError("impact matrix must be invertible")

    # Structural shocks: u_t = B e_t => e_t = B^{-1} u_t
    shocks = np.linalg.solve(B, res.resid.T).T  # (T_eff, n)
    Phi = ma_coefficients(res.coefs, T_eff - 1)  # (T_eff, n, n)
    Theta = Phi @ B  # (T_eff, n, n)

    # hd[t, i, j] = sum_{s=0}^{t} Theta[s, i, j] * shocks[t - s, j]
    hd = np.zeros((T_eff, n, n), dtype=float)
    for t in range(T_eff):
        # Vectorized inner sum over lag s = 0..t
        hd[t] = np.einsum("sij,sj->ij", Theta[: t + 1], shocks[t::-1])

    # Baseline (deterministic intercept + initial-condition forecast with zero shocks)
    t0 = res.Y.shape[0] - T_eff
    y_actual = np.asarray(res.Y[t0:], dtype=float)
    base = np.zeros((T_eff, n), dtype=float)
    hist = list(res.Y[t0 - p : t0][::-1])  # most recent first
    c = res.intercept if res.trend == "c" else np.zeros(n)
    for t in range(T_eff):
        yt = c.copy()
        for l in range(p):
            yt = yt + res.coefs[l] @ hist[l]
        base[t] = yt
        hist = [yt] + hist[:-1]

    max_err = float(np.max(np.abs(y_actual - (base + hd.sum(axis=2)))))
    return {
        "hd": hd,
        "base": base,
        "y": y_actual,
        "shocks": shocks,
        "impact": B,
        "max_abs_error": max_err,
    }


def svar_iv(var_res, z: np.ndarray, target_shock: int = 0, horizon: int = 20) -> dict:
    """Mertens-Ravn (2013) / Stock-Watson (2012, 2018) proxy SVAR (external instrument identification).

    Identifies the structural impact column of ``target_shock`` using external instrument ``z``
    (aligned with either ``var_res.resid`` of length ``T_eff`` or ``var_res.Y`` of length ``T``).
    NaN entries in ``z`` are dropped to support shorter proxy samples; infinite values raise.
    Returns dict with ``b_unit``, ``b_1sd``, ``rel_impact``, ``irf_unit``, ``irf_1sd``,
    ``first_stage_f``, ``first_stage_r2``, ``weak_instrument``, and ``n_valid``.
    """
    n, T_eff = var_res.n, var_res.nobs
    if not (0 <= target_shock < n):
        raise ValueError(f"target_shock must be in [0, {n - 1}]")
    if horizon < 0:
        raise ValueError("horizon must be >= 0")
    zv = np.asarray(z, dtype=float).ravel()
    if len(zv) == var_res.Y.shape[0]:
        t0 = var_res.Y.shape[0] - T_eff
        zv = zv[t0:]
    elif len(zv) != T_eff:
        raise ValueError(f"z length ({len(zv)}) must match T_eff ({T_eff}) or T ({var_res.Y.shape[0]})")
    if np.any(np.isinf(zv)):
        raise ValueError("z must not contain infinite values")

    valid = np.isfinite(zv)
    m = int(valid.sum())
    if m < 10:
        raise ValueError(f"Need at least 10 valid instrument observations, got {m}")
    z_v = zv[valid]
    u_v = np.asarray(var_res.resid[valid], dtype=float)
    zc = z_v - z_v.mean()
    if float(zc @ zc) <= 1e-24:
        raise ValueError("Instrument z has zero variance on the valid sample")

    others = [j for j in range(n) if j != target_shock]
    up = u_v[:, target_shock]
    uq = u_v[:, others]

    # First stage: regress target reduced-form residual u_p on [1, z]
    X_fs = np.column_stack([np.ones(m), z_v])
    b_fs, _, _, _ = np.linalg.lstsq(X_fs, up, rcond=None)
    e_fs = up - X_fs @ b_fs
    rss = float(e_fs @ e_fs)
    tss = float(np.sum((up - up.mean()) ** 2))
    r2_fs = 1.0 - rss / tss if tss > 0 else 0.0
    s2_fs = rss / max(m - 2, 1)
    se_pi = float(np.sqrt(s2_fs / float(zc @ zc)))
    t_fs = float(b_fs[1] / se_pi) if se_pi > 0 else float("inf")
    f_fs = float(t_fs * t_fs)

    # Covariance moments s = (1/m) sum z_c * u_t
    sp = float((zc @ up) / m)
    if abs(sp) <= 1e-14:
        raise ValueError("Instrument is uncorrelated with target residual")
    sq = (zc @ uq) / m
    delta = sq / sp  # (n-1,)

    b_unit = np.zeros(n, dtype=float)
    b_unit[target_shock] = 1.0
    if others:
        b_unit[others] = delta

    # Mertens-Ravn (2013) closed-form 1-SD structural shock scale b_p^2
    Sigma = np.asarray(var_res.sigma, dtype=float)
    s_pp = float(Sigma[target_shock, target_shock])
    if others:
        s_qp = Sigma[np.ix_(others, [target_shock])].ravel()  # (n-1,)
        s_qq = Sigma[np.ix_(others, others)]  # (n-1, n-1)
        diff = s_qp - delta * s_pp
        mid = s_qq - np.outer(delta, s_qp) - np.outer(s_qp, delta) + s_pp * np.outer(delta, delta)
        mid = 0.5 * (mid + mid.T)
        b_p_sq = s_pp - float(diff @ np.linalg.solve(mid, diff))
        b_p = float(np.sqrt(max(b_p_sq, 0.0)))
    else:
        b_p = float(np.sqrt(max(s_pp, 0.0)))
    b_1sd = b_p * b_unit

    Phi = ma_coefficients(var_res.coefs, horizon)  # (H+1, n, n)
    irf_unit = np.einsum("hij,j->hi", Phi, b_unit)
    irf_1sd = np.einsum("hij,j->hi", Phi, b_1sd)
    return {
        "b_unit": b_unit,
        "b_1sd": b_1sd,
        "rel_impact": delta,
        "irf_unit": irf_unit,
        "irf_1sd": irf_1sd,
        "first_stage_f": f_fs,
        "first_stage_r2": float(r2_fs),
        "weak_instrument": bool(f_fs < 10.0),
        "n_valid": m,
    }
