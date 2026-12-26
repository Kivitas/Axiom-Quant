"""GARCH(1,1), GJR-GARCH(1,1,1) and EGARCH(1,1,1) with Gaussian or Student-t innovations (quasi-ML).

Model: ``y_t = mu + e_t``, ``e_t = sigma_t z_t``, ``z_t`` iid, mean 0, variance 1.

* GARCH:   sigma2_t = omega + alpha e_{t-1}^2 + beta sigma2_{t-1}
* GJR:     sigma2_t = omega + (alpha + gamma 1[e_{t-1}<0]) e_{t-1}^2 + beta sigma2_{t-1}
* EGARCH:  ln sigma2_t = omega + alpha (|z_{t-1}| - sqrt(2/pi)) + gamma z_{t-1} + beta ln sigma2_{t-1}
  (the centring constant sqrt(2/pi) is E|z| for a Gaussian; for Student-t innovations it merely shifts omega, and
  is kept so that the parametrisation coincides with the ``arch`` package for cross-checking).

Initialisation: ``sigma2_0`` and the pre-sample squared residual are set to the same exponentially weighted
"backcast" as the ``arch`` package (weights 0.94^i over the first min(75, T) squared residuals; the pre-sample
asymmetric term uses half the backcast). Likelihood: Gaussian or standardised Student-t (``nu > 2``).

Estimation is quasi-maximum likelihood (SLSQP with the stationarity constraints, several starting points).
Standard errors: the *robust (sandwich)* ``A^{-1} B A^{-1}`` with ``A`` the numerical Hessian and ``B`` the outer
product of numerical scores, and the plain inverse-Hessian ones. Under Gaussian QML the sandwich is the valid choice
when the innovations are not Gaussian; for the t-likelihood it is valid when the t is the true law or when the
conditional-variance model is correct and the usual regularity conditions hold (UNVERIFIED in general).

Known limits:
* Boundary solutions (alpha = 0, gamma at its bound) make the Wald standard errors invalid there.
* EGARCH with Student-t innovations has *infinite* unconditional variance E[sigma2] and infinite multi-step
  variance forecasts for h >= 2 (E exp(s|z|) diverges for heavy-tailed z). This module returns ``inf`` and says so
  rather than a finite Monte Carlo number; one-step forecasts are always finite.
* GARCH-t with nu <= 4 has an infinite fourth moment: the sandwich covariance is then not consistent.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import integrate, optimize, signal, special, stats

SQRT_2_PI = math.sqrt(2.0 / math.pi)
KINDS = ("garch", "gjr", "egarch")
DISTS = ("normal", "t")


# --------------------------------------------------------------------------------------------------------------
# Recursions and likelihood
# --------------------------------------------------------------------------------------------------------------


def backcast(e: np.ndarray, tau: int = 75, decay: float = 0.94) -> float:
    tau = min(tau, e.shape[0])
    w = decay ** np.arange(tau)
    w = w / w.sum()
    return float(np.sum(w * e[:tau] ** 2))


def _sigma2_garch_like(e2, neg, omega, alpha, gamma, beta, bc):
    n = e2.shape[0]
    lag_e2 = np.empty(n)
    lag_e2[0] = bc
    lag_e2[1:] = e2[:-1]
    lag_neg_e2 = np.empty(n)
    lag_neg_e2[0] = 0.5 * bc
    lag_neg_e2[1:] = (neg * e2)[:-1]
    x = omega + alpha * lag_e2 + gamma * lag_neg_e2
    s2, _ = signal.lfilter([1.0], [1.0, -beta], x, zi=[beta * bc])
    return s2


def _sigma2_egarch(e, omega, alpha, gamma, beta, bc_log):
    n = e.shape[0]
    s2 = np.empty(n)
    lnp = bc_log
    zp = 0.0
    first = True
    el = e.tolist()
    for t in range(n):
        if first:
            ln = omega + beta * lnp
            first = False
        else:
            ln = omega + alpha * (abs(zp) - SQRT_2_PI) + gamma * zp + beta * lnp
        if ln > 80.0:
            ln = 80.0
        elif ln < -80.0:
            ln = -80.0
        sd = math.exp(0.5 * ln)
        s2[t] = sd * sd
        zp = el[t] / sd
        lnp = ln
    return s2


def conditional_variance(kind: str, theta: dict, y: np.ndarray) -> np.ndarray:
    """sigma2_t for t = 0..n-1 (sigma2_t uses data up to t-1 only)."""
    e = np.asarray(y, float) - theta.get("mu", 0.0)
    if kind == "egarch":
        return _sigma2_egarch(e, theta["omega"], theta["alpha"], theta["gamma"], theta["beta"], math.log(backcast(e)))
    return _sigma2_garch_like(
        e * e, (e < 0).astype(float), theta["omega"], theta["alpha"], theta.get("gamma", 0.0), theta["beta"], backcast(e)
    )


def _loglik_t(e: np.ndarray, s2: np.ndarray, dist: str, nu: float | None) -> np.ndarray:
    if dist == "normal":
        return -0.5 * (math.log(2 * math.pi) + np.log(s2) + e * e / s2)
    c = special.gammaln((nu + 1) / 2) - special.gammaln(nu / 2) - 0.5 * math.log(math.pi * (nu - 2))
    return c - 0.5 * np.log(s2) - 0.5 * (nu + 1) * np.log1p(e * e / (s2 * (nu - 2)))


def names_for(kind: str, dist: str) -> list[str]:
    nm = ["mu", "omega", "alpha"] + (["gamma"] if kind in ("gjr", "egarch") else []) + ["beta"]
    return nm + (["nu"] if dist == "t" else [])


# --------------------------------------------------------------------------------------------------------------
# Moments of the innovation functional (EGARCH) and model-implied quantities
# --------------------------------------------------------------------------------------------------------------


def egarch_mgf(s: float, alpha: float, gamma: float, dist: str, nu: float | None = None) -> float:
    """E exp(s * [alpha (|z| - sqrt(2/pi)) + gamma z]) for unit-variance Gaussian / Student-t z.
    For the Student-t this is +inf whenever s*alpha != 0 or s*gamma != 0 (heavy tails) - returned as inf."""
    a, g = s * alpha, s * gamma
    if dist == "normal":
        return float(
            math.exp(-a * SQRT_2_PI)
            * (math.exp((a + g) ** 2 / 2) * stats.norm.cdf(a + g) + math.exp((a - g) ** 2 / 2) * stats.norm.cdf(a - g))
        )
    return 1.0 if (a == 0.0 and g == 0.0) else math.inf


def persistence(kind: str, theta: dict) -> float:
    """alpha + gamma/2 + beta (GARCH/GJR; second-moment persistence for symmetric z); |beta| for EGARCH."""
    if kind == "egarch":
        return abs(theta["beta"])
    return theta["alpha"] + 0.5 * theta.get("gamma", 0.0) + theta["beta"]


def unconditional_variance(kind: str, theta: dict, dist: str = "normal") -> float:
    """E[sigma2_t] implied by the parameters (inf if it does not exist)."""
    if kind != "egarch":
        p = persistence(kind, theta)
        return theta["omega"] / (1.0 - p) if p < 1.0 else math.inf
    b = theta["beta"]
    if abs(b) >= 1:
        return math.inf
    if dist != "normal":
        return math.inf
    lg = theta["omega"] / (1.0 - b)
    i = 0
    while abs(b) ** i > 1e-14 and i < 20000:  # product converges geometrically since M(s) = 1 + O(s^2)
        lg += math.log(egarch_mgf(b**i, theta["alpha"], theta["gamma"], "normal"))
        i += 1
    return math.exp(lg)


def news_impact_curve(kind: str, theta: dict, e_grid: np.ndarray, sigma2_ref: float) -> np.ndarray:
    """sigma2_{t+1} as a function of the shock e_t (relative to the mean), holding sigma2_t = ``sigma2_ref``."""
    e = np.asarray(e_grid, float)
    if kind == "egarch":
        z = e / math.sqrt(sigma2_ref)
        ln = theta["omega"] + theta["alpha"] * (np.abs(z) - SQRT_2_PI) + theta["gamma"] * z + theta["beta"] * math.log(sigma2_ref)
        return np.exp(ln)
    g = theta.get("gamma", 0.0)
    return theta["omega"] + (theta["alpha"] + g * (e < 0)) * e * e + theta["beta"] * sigma2_ref


def simulate_garch(
    kind: str, theta: dict, n: int, rng: np.random.Generator, dist: str = "normal", burn: int = 1000
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate (y, sigma2) of length n from the model. Starts from the unconditional variance (or its log
    mean when it does not exist) and discards ``burn`` observations."""
    N = n + burn
    nu = theta.get("nu")
    if dist == "t":
        z = rng.standard_t(nu, size=N) * math.sqrt((nu - 2.0) / nu)
    else:
        z = rng.standard_normal(N)
    mu, om, al, be = theta.get("mu", 0.0), theta["omega"], theta["alpha"], theta["beta"]
    ga = theta.get("gamma", 0.0)
    s2 = np.empty(N)
    e = np.empty(N)
    if kind == "egarch":
        ln = om / (1 - be)
        zl = z.tolist()
        zp = 0.0
        for t in range(N):
            if t:
                ln = om + al * (abs(zp) - SQRT_2_PI) + ga * zp + be * ln
            ln = min(max(ln, -80.0), 80.0)
            sd = math.exp(0.5 * ln)
            s2[t] = sd * sd
            e[t] = sd * zl[t]
            zp = zl[t]
    else:
        p = al + 0.5 * ga + be
        v = om / (1 - p) if p < 1 else om
        zl = z.tolist()
        el = 0.0
        for t in range(N):
            v = v if t == 0 else om + (al + (ga if el < 0 else 0.0)) * el * el + be * v
            s2[t] = v
            el = math.sqrt(v) * zl[t]
            e[t] = el
    return mu + e[burn:], s2[burn:]


# --------------------------------------------------------------------------------------------------------------
# Estimation
# --------------------------------------------------------------------------------------------------------------


@dataclass
class GarchResult:
    kind: str
    dist: str
    names: list[str]
    theta: np.ndarray
    se_robust: np.ndarray
    se_hessian: np.ndarray
    loglik: float
    n: int
    converged: bool
    boundary: list[str]
    sigma2: np.ndarray = field(repr=False)
    y: np.ndarray = field(repr=False)

    @property
    def params(self) -> dict:
        return dict(zip(self.names, [float(x) for x in self.theta], strict=True))

    @property
    def aic(self) -> float:
        return -2 * self.loglik + 2 * len(self.theta)

    @property
    def bic(self) -> float:
        return -2 * self.loglik + len(self.theta) * math.log(self.n)

    @property
    def std_resid(self) -> np.ndarray:
        return (self.y - self.params["mu"]) / np.sqrt(self.sigma2)

    @property
    def persistence(self) -> float:
        return persistence(self.kind, self.params)

    @property
    def uncond_var(self) -> float:
        return unconditional_variance(self.kind, self.params, self.dist)

    def t_robust(self) -> np.ndarray:
        return self.theta / self.se_robust

    def next_variance(self) -> float:
        """One-step-ahead sigma2_{n+1} given the sample."""
        return float(_one_step(self.kind, self.params, self.y, self.sigma2))

    def forecast_variance(self, horizon: int) -> np.ndarray:
        return forecast_variance(self.kind, self.params, self.dist, self.next_variance(), horizon)

    def nic(self, e_grid: np.ndarray, sigma2_ref: float | None = None) -> np.ndarray:
        ref = float(np.mean(self.sigma2)) if sigma2_ref is None else sigma2_ref
        return news_impact_curve(self.kind, self.params, e_grid, ref)


def _one_step(kind: str, p: dict, y: np.ndarray, s2: np.ndarray) -> float:
    e = y[-1] - p["mu"]
    if kind == "egarch":
        z = e / math.sqrt(s2[-1])
        ln = p["omega"] + p["alpha"] * (abs(z) - SQRT_2_PI) + p["gamma"] * z + p["beta"] * math.log(s2[-1])
        return math.exp(min(ln, 80.0))
    return p["omega"] + (p["alpha"] + (p.get("gamma", 0.0) if e < 0 else 0.0)) * e * e + p["beta"] * s2[-1]


def forecast_variance(kind: str, p: dict, dist: str, s2_next: float, horizon: int) -> np.ndarray:
    """E[sigma2_{n+h} | F_n] for h = 1..horizon given sigma2_{n+1} = ``s2_next`` (closed form).

    GARCH/GJR: s_h = omega + (alpha + gamma/2 + beta) s_{h-1}. EGARCH (Gaussian): exp(omega sum beta^i +
    beta^{h-1} ln s_1) prod_{i<=h-2} M(beta^i). EGARCH-t: inf for h >= 2 (see module docstring)."""
    out = np.empty(horizon)
    out[0] = s2_next
    if kind != "egarch":
        pers = persistence(kind, p)
        for h in range(1, horizon):
            out[h] = p["omega"] + pers * out[h - 1]
        return out
    b, ls = p["beta"], math.log(s2_next)
    for h in range(2, horizon + 1):
        ln = p["omega"] * sum(b**i for i in range(h - 1)) + b ** (h - 1) * ls
        for i in range(h - 1):
            ln += math.log(egarch_mgf(b**i, p["alpha"], p["gamma"], dist)) if dist == "normal" else math.inf
        out[h - 1] = math.exp(ln) if np.isfinite(ln) else math.inf
    return out


def forecast_variance_sim(
    kind: str, p: dict, dist: str, s2_next: float, horizon: int, n_sim: int, rng: np.random.Generator
) -> np.ndarray:
    """Monte Carlo mean of sigma2_{n+h}, h=1..horizon (independent check of the closed forms)."""
    nu = p.get("nu")
    ga = p.get("gamma", 0.0)
    out = np.zeros(horizon)
    cur = np.full(n_sim, s2_next)
    for h in range(horizon):
        out[h] = cur.mean()
        z = rng.standard_t(nu, n_sim) * math.sqrt((nu - 2) / nu) if dist == "t" else rng.standard_normal(n_sim)
        if kind == "egarch":
            cur = np.exp(p["omega"] + p["alpha"] * (np.abs(z) - SQRT_2_PI) + ga * z + p["beta"] * np.log(cur))
        else:
            e = np.sqrt(cur) * z
            cur = p["omega"] + (p["alpha"] + ga * (e < 0)) * e * e + p["beta"] * cur
    return out


def _unpack(kind: str, dist: str, th: np.ndarray) -> dict:
    return dict(zip(names_for(kind, dist), th.tolist(), strict=True))


def _total_ll(kind, dist, th, y):
    p = _unpack(kind, dist, th)
    s2 = conditional_variance(kind, p, y)
    if not np.all(np.isfinite(s2)) or np.any(s2 <= 0):
        return -1e12
    return float(np.sum(_loglik_t(y - p["mu"], s2, dist, p.get("nu"))))


def _obs_ll(kind, dist, th, y):
    p = _unpack(kind, dist, th)
    s2 = conditional_variance(kind, p, y)
    return _loglik_t(y - p["mu"], s2, dist, p.get("nu"))


def _bounds_constraints(kind: str, dist: str, var: float):
    nm = names_for(kind, dist)
    bnd = []
    for k in nm:
        if k == "mu":
            bnd.append((-10 * math.sqrt(var), 10 * math.sqrt(var)))
        elif k == "omega":
            bnd.append((-30.0, 30.0) if kind == "egarch" else (1e-10 * var, 100 * var))
        elif k == "alpha":
            bnd.append((-2.0, 2.0) if kind == "egarch" else (0.0, 1.0))
        elif k == "gamma":
            bnd.append((-2.0, 2.0) if kind == "egarch" else (-1.0, 1.0))
        elif k == "beta":
            bnd.append((-0.9999, 0.9999) if kind == "egarch" else (0.0, 0.9999))
        elif k == "nu":
            bnd.append((2.05, 300.0))
    idx = {k: i for i, k in enumerate(nm)}
    cons = []
    if kind != "egarch":
        ia, ib = idx["alpha"], idx["beta"]
        ig = idx.get("gamma")
        if ig is None:
            cons.append({"type": "ineq", "fun": lambda x: 0.9999 - x[ia] - x[ib]})
        else:
            cons.append({"type": "ineq", "fun": lambda x: 0.9999 - x[ia] - 0.5 * x[ig] - x[ib]})
            cons.append({"type": "ineq", "fun": lambda x: x[ia] + x[ig]})  # nonnegative variance for e<0
    return bnd, cons


def _starts(kind: str, dist: str, y: np.ndarray, var: float) -> list[np.ndarray]:
    mu = float(np.mean(y))
    out = []
    grids = [(0.05, 0.9), (0.1, 0.85), (0.03, 0.95), (0.08, 0.7)]
    for a, b in grids:
        if kind == "egarch":
            th = [mu, (1 - b) * math.log(var) - 0.1 * (1 - b), a, -0.05, b]
        elif kind == "gjr":
            th = [mu, var * (1 - a - b), a * 0.5, a, b]  # gamma = a, alpha = a/2: persistence a/2 + a/2 + b
            th[1] = var * (1 - (th[2] + 0.5 * th[3] + th[4]))
        else:
            th = [mu, var * (1 - a - b), a, b]
        if dist == "t":
            th.append(8.0)
        out.append(np.array(th))
    return out


def _rescale(kind: str, dist: str, th: np.ndarray, s: float) -> tuple[np.ndarray, np.ndarray]:
    """(theta, Jacobian) of the model for s * y given ``th`` for y: mu -> s mu; omega -> s^2 omega, or for EGARCH
    omega + (1 - beta) log s^2.  alpha, gamma, beta, nu are unit-free."""
    nm = names_for(kind, dist)
    out, J = np.array(th, float), np.eye(len(nm))
    im, io, ib = nm.index("mu"), nm.index("omega"), nm.index("beta")
    out[im] *= s
    J[im, im] = s
    if kind == "egarch":
        ls2 = 2.0 * math.log(s)
        out[io] += (1.0 - out[ib]) * ls2
        J[io, ib] = -ls2
    else:
        out[io] *= s * s
        J[io, io] = s * s
    return out, J


def fit_garch(
    y,
    kind: str = "garch",
    dist: str = "normal",
    start: np.ndarray | None = None,
    n_best: int = 2,
    compute_se: bool = True,
) -> GarchResult:
    """Quasi-maximum-likelihood fit. ``start`` (e.g. previous estimate) skips the multi-start grid.

    The likelihood is maximised on y / sd(y), so that the optimiser's tolerances do not depend on the units of y
    (decimal or percent returns); estimates, log-likelihood and variances are reported in the units of y."""
    if kind not in KINDS or dist not in DISTS:
        raise ValueError(f"kind must be in {KINDS} and dist in {DISTS}")
    y = np.asarray(y, float).ravel()
    if np.any(~np.isfinite(y)):
        raise ValueError("y must be finite (drop or handle missing values before fitting)")
    if y.size < 100:
        raise ValueError("need at least 100 observations")
    var = float(np.var(y))
    if var <= 0.0:
        raise ValueError("y must have positive variance")
    sd = math.sqrt(var)
    x = y / sd
    bnd, cons = _bounds_constraints(kind, dist, 1.0)
    n = y.size

    def f(th):
        return -_total_ll(kind, dist, th, x) / n

    starts = [_rescale(kind, dist, start, 1.0 / sd)[0]] if start is not None else _starts(kind, dist, x, 1.0)
    if start is None:
        starts = sorted(starts, key=f)[:n_best]
    best = None
    for s0 in starts:
        s0 = np.clip(s0, [b[0] for b in bnd], [b[1] for b in bnd])
        r = optimize.minimize(f, s0, method="SLSQP", bounds=bnd, constraints=cons, options={"maxiter": 300, "ftol": 1e-11})
        if best is None or r.fun < best.fun:
            best = r
    th = _rescale(kind, dist, best.x, sd)[0]
    p = _unpack(kind, dist, th)
    s2 = conditional_variance(kind, p, y)
    ll = _total_ll(kind, dist, th, y)
    boundary = []
    for (lo, hi), v, nmk in zip(bnd, th, names_for(kind, dist), strict=True):
        if nmk in ("mu", "omega"):
            continue
        if v - lo < 1e-3 * max(1.0, abs(lo)) or hi - v < 1e-3 * max(1.0, abs(hi)):
            boundary.append(nmk)
    se_r = np.full(th.size, np.nan)
    se_h = np.full(th.size, np.nan)
    if compute_se:
        se_r, se_h = robust_se(kind, dist, th, y)
    return GarchResult(kind, dist, names_for(kind, dist), th, se_r, se_h, ll, n, bool(best.success), boundary, s2, y)


def robust_se(kind: str, dist: str, th: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(sandwich, inverse-Hessian) standard errors at ``th`` by finite differences (one-sided near bounds).

    Differences are taken on y / sd(y), where the step sizes suit every parameter, and mapped back linearly."""
    sd = math.sqrt(max(float(np.var(y)), 1e-300))
    y = np.asarray(y, float) / sd
    th = _rescale(kind, dist, th, 1.0 / sd)[0]
    J = _rescale(kind, dist, th, sd)[1]
    k = th.size
    bnd, _ = _bounds_constraints(kind, dist, 1.0)
    lo = np.array([b[0] for b in bnd], float)
    hi = np.array([b[1] for b in bnd], float)
    h = 1e-5 * np.maximum(np.abs(th), 1e-2)
    G = np.zeros((y.size, k))
    g0 = _obs_ll(kind, dist, th, y)
    for j in range(k):
        e = np.zeros(k)
        e[j] = h[j]
        can_p = th[j] + h[j] <= hi[j]
        can_m = th[j] - h[j] >= lo[j]
        if can_p and can_m:
            G[:, j] = (_obs_ll(kind, dist, th + e, y) - _obs_ll(kind, dist, th - e, y)) / (2 * h[j])
        elif can_p:
            G[:, j] = (_obs_ll(kind, dist, th + e, y) - g0) / h[j]
        elif can_m:
            G[:, j] = (g0 - _obs_ll(kind, dist, th - e, y)) / h[j]
    hh = 1e-4 * np.maximum(np.abs(th), 1e-2)
    H = np.zeros((k, k))
    f0 = _total_ll(kind, dist, th, y)

    def _safe_step(i: int) -> tuple[bool, bool]:
        return th[i] + hh[i] <= hi[i], th[i] - hh[i] >= lo[i]

    for i in range(k):
        pi, mi = _safe_step(i)
        ei = np.zeros(k)
        ei[i] = hh[i]
        for j in range(i, k):
            pj, mj = _safe_step(j)
            ej = np.zeros(k)
            ej[j] = hh[j]
            if i == j:
                if pi and mi:
                    H[i, i] = (_total_ll(kind, dist, th + ei, y) - 2 * f0 + _total_ll(kind, dist, th - ei, y)) / hh[i] ** 2
                elif th[i] + 2 * hh[i] <= hi[i]:
                    H[i, i] = (_total_ll(kind, dist, th + 2 * ei, y) - 2 * _total_ll(kind, dist, th + ei, y) + f0) / hh[i] ** 2
                elif th[i] - 2 * hh[i] >= lo[i]:
                    H[i, i] = (f0 - 2 * _total_ll(kind, dist, th - ei, y) + _total_ll(kind, dist, th - 2 * ei, y)) / hh[i] ** 2
            elif pi and mi and pj and mj:
                H[i, j] = H[j, i] = (
                    _total_ll(kind, dist, th + ei + ej, y)
                    - _total_ll(kind, dist, th + ei - ej, y)
                    - _total_ll(kind, dist, th - ei + ej, y)
                    + _total_ll(kind, dist, th - ei - ej, y)
                ) / (4 * hh[i] * hh[j])
            elif (pi or mi) and (pj or mj):
                si = 1.0 if pi else -1.0
                sj = 1.0 if pj else -1.0
                di, dj = si * ei, sj * ej
                H[i, j] = H[j, i] = (
                    _total_ll(kind, dist, th + di + dj, y)
                    - _total_ll(kind, dist, th + di, y)
                    - _total_ll(kind, dist, th + dj, y)
                    + f0
                ) / (si * hh[i] * sj * hh[j])
    A = -H
    B = G.T @ G
    try:
        Ainv = np.linalg.inv(A)
        cov_r = J @ Ainv @ B @ Ainv @ J.T
        Ainv = J @ Ainv @ J.T
        dr, dh = np.diag(cov_r), np.diag(Ainv)
        return np.sqrt(np.where(dr > 0, dr, np.nan)), np.sqrt(np.where(dh > 0, dh, np.nan))
    except np.linalg.LinAlgError:
        return np.full(k, np.nan), np.full(k, np.nan)


# --------------------------------------------------------------------------------------------------------------
# Forecast evaluation
# --------------------------------------------------------------------------------------------------------------


def qlike(proxy: np.ndarray, h: np.ndarray) -> np.ndarray:
    """QLIKE loss  proxy/h - log(proxy/h) - 1  (robust to a noisy proxy; Patton 2011, UNVERIFIED here).
    Zero proxies are handled via the equivalent shifted form  log h + proxy/h  (same differences between models)."""
    return np.log(h) + proxy / h


def mse_loss(proxy: np.ndarray, h: np.ndarray) -> np.ndarray:
    return (proxy - h) ** 2


def diebold_mariano(
    loss_a: np.ndarray,
    loss_b: np.ndarray,
    lags: int | None = None,
    hln: bool = False,
    h: int = 1,
) -> tuple[float, float, float]:
    """Diebold-Mariano test of equal expected loss, H0: E[loss_a - loss_b] = 0, Bartlett/Newey-West long-run
    variance. Returns (mean differential, DM statistic, two-sided p-value). Negative mean/statistic
    means model A has the lower loss.

    If ``hln=True``, applies the Harvey-Leybourne-Newbold (1997) finite-sample modification for forecast
    horizon ``h`` and evaluates the two-sided p-value against Student-t(df = n - 1).
    """
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    n = d.size
    if n < 2:
        raise ValueError("need at least 2 observations for Diebold-Mariano test")
    L = int(math.floor(4 * (n / 100.0) ** (2.0 / 9.0))) if lags is None else int(lags)
    L = max(0, min(L, n - 1))
    dc = d - d.mean()
    lrv = float(dc @ dc) / n
    for k in range(1, L + 1):
        lrv += 2.0 * (1 - k / (L + 1.0)) * float(dc[k:] @ dc[:-k]) / n
    se = math.sqrt(max(lrv, 1e-300) / n)
    stat = float(d.mean() / se)
    if hln:
        if h < 1:
            raise ValueError("forecast horizon h must be >= 1")
        factor_sq = (n + 1.0 - 2.0 * h + h * (h - 1.0) / n) / n
        if factor_sq <= 0.0:
            raise ValueError(f"HLN adjustment undefined for n={n} and h={h}")
        stat = float(stat * math.sqrt(factor_sq))
        pval = float(2.0 * stats.t.sf(abs(stat), df=n - 1))
        return float(d.mean()), stat, pval
    return float(d.mean()), stat, float(2 * stats.norm.sf(abs(stat)))


def rolling_one_step(
    y: np.ndarray, kind: str, dist: str, first_oos: int, refit_every: int, warm: bool = True, cold_check: bool = False
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Pseudo-out-of-sample sigma2 forecasts for t = first_oos..n-1 using only data before t.
    Parameters are re-estimated on y[:t0] (expanding window) every ``refit_every`` observations, the variance
    filter is then run forward with those parameters. Returns (forecasts, list of parameter vectors)."""
    y = np.asarray(y, float)
    n = y.size
    out = np.full(n - first_oos, np.nan)
    thetas: list[np.ndarray] = []
    prev = None
    t0 = first_oos
    while t0 < n:
        t1 = min(n, t0 + refit_every)
        res = fit_garch(y[:t0], kind, dist, start=prev if warm else None, compute_se=False)
        if cold_check and warm and prev is not None:  # warm starts can sit in a worse local optimum
            cold = fit_garch(y[:t0], kind, dist, compute_se=False)
            res = cold if cold.loglik > res.loglik else res
        prev = res.theta
        thetas.append(res.theta)
        s2 = conditional_variance(kind, res.params, y[:t1])
        out[t0 - first_oos : t1 - first_oos] = s2[t0:t1]
        t0 = t1
    return out, thetas


def ewma_variance(y: np.ndarray, lam: float = 0.94) -> np.ndarray:
    """RiskMetrics-style EWMA sigma2_t (uses data up to t-1), initialised at the first 75-obs backcast."""
    y = np.asarray(y, float)
    bc = backcast(y)
    s2, _ = signal.lfilter([1.0 - lam], [1.0, -lam], np.concatenate([[bc], y[:-1] ** 2]), zi=[lam * bc])
    return s2


def integrate_check_egarch_mgf(s: float, alpha: float, gamma: float) -> float:
    """Numerical-integration version of :func:`egarch_mgf` (Gaussian) for tests."""
    f = lambda z: math.exp(s * (alpha * (abs(z) - SQRT_2_PI) + gamma * z)) * stats.norm.pdf(z)  # noqa: E731
    return float(integrate.quad(f, -12, 12, limit=200)[0])
