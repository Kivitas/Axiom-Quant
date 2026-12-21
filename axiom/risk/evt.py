r"""Extreme value theory: peaks-over-threshold with the generalised Pareto distribution (GPD), Hill estimator.

Model. For a loss ``X`` and a high threshold ``u`` the excesses ``Y = X - u | X > u`` are modelled as
``GPD(xi, beta)`` with survival ``(1 + xi y / beta)^(-1/xi)`` (``exp(-y/beta)`` if ``xi = 0``). With
``zeta = P(X > u)`` estimated by ``n_u / n``, the tail is ``P(X > x) = zeta (1 + xi (x-u)/beta)^(-1/xi)`` for ``x > u`` and

* ``VaR_p = u + beta/xi ( (p/zeta)^(-xi) - 1 )``  (``p`` = tail probability, ``p < zeta``)
* ``ES_p  = VaR_p/(1-xi) + (beta - xi u)/(1-xi)``  (requires ``xi < 1``)
* ``m``-observation return level ``x_m = u + beta/xi ( (m zeta)^xi - 1 )``  (level exceeded once per ``m`` observations on average).

Estimation is by maximum likelihood on the excesses (Nelder-Mead on ``(xi, log beta)``, started from probability-weighted
moments), with standard errors from a numerical Hessian of the negative log-likelihood. Assumptions: iid (or weakly
dependent) exceedances above a threshold high enough for the GPD approximation; threshold choice is NOT automatic (use
:func:`mean_excess` and :func:`threshold_stability`). ``xi > -1/2`` is needed for regular MLE asymptotics. Not valid
for clustered exceedances without declustering (volatility clustering: filter first, see ``var_es``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize, stats


def gpd_nll(params: np.ndarray, y: np.ndarray) -> float:
    """Negative log-likelihood of GPD(xi, beta) for excesses ``y > 0``; params = (xi, log beta)."""
    xi, lb = params
    if not np.isfinite(xi) or not np.isfinite(lb) or xi <= -0.5:
        return np.inf
    beta = np.exp(lb)
    if beta <= 0.0 or not np.isfinite(beta):
        return np.inf
    n = len(y)
    if abs(xi) < 1e-8:
        return float(n * lb + y.sum() / beta)
    z = 1.0 + xi * y / beta
    if np.any(z <= 0):
        return np.inf
    return float(n * lb + (1.0 + 1.0 / xi) * np.log(z).sum())


def _pwm_start(y: np.ndarray) -> tuple[float, float]:
    # Hosking & Wallis (1987) probability-weighted-moment estimates (UNVERIFIED citation) as a starting value
    ys = np.sort(y)
    n = len(ys)
    a0 = ys.mean()
    a1 = np.mean(ys * (1 - (np.arange(1, n + 1) - 0.35) / n))
    xi = 2.0 - a0 / (a0 - 2.0 * a1) if a0 != 2.0 * a1 else 0.1
    beta = 2.0 * a0 * a1 / (a0 - 2.0 * a1) if a0 != 2.0 * a1 else a0
    return float(np.clip(xi, -0.45, 0.95)), float(max(beta, 1e-6 * a0))


def _num_hessian(f, x: np.ndarray, h=(1e-3, 1e-3)) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    H = np.zeros((2, 2))
    hh = np.array(h) * np.maximum(1.0, np.abs(x))
    for i in range(2):
        for j in range(i, 2):
            ei, ej = np.zeros(2), np.zeros(2)
            ei[i], ej[j] = hh[i], hh[j]
            H[i, j] = H[j, i] = (f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)) / (4 * hh[i] * hh[j])
    return H


def fit_gpd(excesses) -> dict:
    """MLE of the GPD from excesses. Returns xi, beta, standard errors (observed information), log-likelihood."""
    y = np.asarray(excesses, dtype=float)
    if len(y) < 10 or np.any(y <= 0):
        raise ValueError("need >= 10 strictly positive excesses")
    xi0, b0 = _pwm_start(y)
    starts = [np.array([xi0, np.log(b0)]), np.array([0.1, np.log(y.mean())]), np.array([0.0, np.log(y.mean())])]
    best = None
    for s in starts:
        r = optimize.minimize(gpd_nll, s, args=(y,), method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-12, "maxiter": 4000})
        if best is None or r.fun < best.fun:
            best = r
    xi, lb = best.x
    beta = float(np.exp(lb))
    H = _num_hessian(lambda p: gpd_nll(p, y), best.x)
    if not np.all(np.isfinite(H)):
        H = _num_hessian(lambda p: gpd_nll(p, y), best.x, h=(1e-5, 1e-5))
    if np.all(np.isfinite(H)):
        try:
            cov = np.linalg.inv(H)
            se_xi = float(np.sqrt(max(cov[0, 0], 0)))
            se_lb = float(np.sqrt(max(cov[1, 1], 0)))
            cov_xi_b = float(cov[0, 1] * beta)
        except np.linalg.LinAlgError:
            se_xi = se_lb = cov_xi_b = float("nan")
    else:
        se_xi = se_lb = cov_xi_b = float("nan")
    return {
        "xi": float(xi), "beta": beta, "se_xi": se_xi, "se_beta": float(beta * se_lb), "cov_xi_beta": cov_xi_b,
        "loglik": float(-best.fun), "n": len(y), "converged": bool(best.success),
    }


@dataclass
class PotFit:
    """Peaks-over-threshold fit of the upper tail of ``losses``."""

    u: float
    n: int
    n_u: int
    xi: float
    beta: float
    se_xi: float
    se_beta: float
    cov_xi_beta: float

    @property
    def zeta(self) -> float:
        return self.n_u / self.n

    def var(self, p: float) -> float:
        """VaR at tail probability ``p`` (i.e. the (1-p) quantile of the loss); needs p < zeta."""
        if p >= self.zeta:
            raise ValueError("p must be smaller than the exceedance probability zeta; lower the threshold")
        if abs(self.xi) < 1e-8:
            return float(self.u - self.beta * np.log(p / self.zeta))
        return float(self.u + self.beta / self.xi * ((p / self.zeta) ** (-self.xi) - 1.0))

    def es(self, p: float) -> float:
        if self.xi >= 1:
            return float("inf")
        return float(self.var(p) / (1.0 - self.xi) + (self.beta - self.xi * self.u) / (1.0 - self.xi))

    def return_level(self, m: float) -> float:
        """Level exceeded on average once every ``m`` observations."""
        return self.var(1.0 / m)

    def var_ci(self, p: float, level: float = 0.95) -> tuple[float, float]:
        """Delta-method CI for VaR_p (uses the MLE covariance of (xi, beta) and the binomial variance of zeta)."""
        if not (0.0 < p < self.zeta):
            raise ValueError(f"p must satisfy 0 < p < zeta ({self.zeta})")

        def f(xi, beta, zeta):
            if abs(xi) < 1e-8:
                return self.u - beta * np.log(p / zeta)
            return self.u + beta / xi * ((p / zeta) ** (-xi) - 1.0)

        x0 = np.array([self.xi, self.beta, self.zeta])
        g = np.zeros(3)
        for i in range(3):
            h = 1e-5 * max(1.0, abs(x0[i]))
            if i == 2:
                h = min(h, 0.25 * self.zeta, 0.25 * (1.0 - self.zeta))
                if h <= 0:
                    continue
            a, b = x0.copy(), x0.copy()
            a[i] += h
            b[i] -= h
            g[i] = (f(*a) - f(*b)) / (2 * h)
        cov = np.zeros((3, 3))
        cov[0, 0], cov[1, 1], cov[0, 1] = self.se_xi**2, self.se_beta**2, self.cov_xi_beta
        cov[1, 0] = cov[0, 1]
        cov[2, 2] = self.zeta * (1 - self.zeta) / self.n
        se = float(np.sqrt(max(g @ cov @ g, 0.0)))
        v = self.var(p)
        z = stats.norm.ppf(0.5 + level / 2)
        return v - z * se, v + z * se

    def es_ci(self, p: float, level: float = 0.95) -> tuple[float, float]:
        """Delta-method CI for ES_p (requires 0 < p < zeta and xi < 1)."""
        if not (0.0 < p < self.zeta):
            raise ValueError(f"p must satisfy 0 < p < zeta ({self.zeta})")
        if self.xi >= 1.0:
            raise ValueError("ES_p is infinite for xi >= 1; cannot form a finite confidence interval")

        def f(xi, beta, zeta):
            if abs(xi) < 1e-8:
                v_ = self.u - beta * np.log(p / zeta)
            else:
                v_ = self.u + beta / xi * ((p / zeta) ** (-xi) - 1.0)
            return v_ / (1.0 - xi) + (beta - xi * self.u) / (1.0 - xi)

        x0 = np.array([self.xi, self.beta, self.zeta])
        g = np.zeros(3)
        for i in range(3):
            h = 1e-5 * max(1.0, abs(x0[i]))
            if i == 0:
                h = min(h, 0.25 * (1.0 - self.xi), 0.25 * max(self.xi + 0.5, 1e-6))
            elif i == 2:
                h = min(h, 0.25 * self.zeta, 0.25 * (1.0 - self.zeta))
                if h <= 0:
                    continue
            a, b = x0.copy(), x0.copy()
            a[i] += h
            b[i] -= h
            g[i] = (f(*a) - f(*b)) / (2 * h)
        cov = np.zeros((3, 3))
        cov[0, 0], cov[1, 1], cov[0, 1] = self.se_xi**2, self.se_beta**2, self.cov_xi_beta
        cov[1, 0] = cov[0, 1]
        cov[2, 2] = self.zeta * (1 - self.zeta) / self.n
        se = float(np.sqrt(max(g @ cov @ g, 0.0)))
        e = self.es(p)
        z = stats.norm.ppf(0.5 + level / 2)
        return e - z * se, e + z * se

    def to_dict(self) -> dict:
        return {"u": self.u, "n": self.n, "n_u": self.n_u, "zeta": self.zeta, "xi": self.xi, "beta": self.beta,
                "se_xi": self.se_xi, "se_beta": self.se_beta}


def fit_pot(losses, threshold: float | None = None, quantile: float = 0.95) -> PotFit:
    x = np.asarray(losses, dtype=float)
    u = float(np.quantile(x, quantile)) if threshold is None else float(threshold)
    exc = x[x > u] - u
    g = fit_gpd(exc)
    return PotFit(u, len(x), len(exc), g["xi"], g["beta"], g["se_xi"], g["se_beta"], g["cov_xi_beta"])


def hill_estimator(losses, k: int) -> tuple[float, float]:
    """Hill estimator of the tail index xi = 1/alpha from the k largest observations, with SE ``xi/sqrt(k)``.

    ``xi_k = (1/k) sum_{i<=k} ln X_(i) - ln X_(k+1)`` for the order statistics ``X_(1) >= X_(2) >= ...``. Valid for
    regularly varying (Pareto-type, xi > 0) tails of positive data only; biased for xi <= 0 and for small k vs second-order terms.
    """
    x = np.sort(np.asarray(losses, dtype=float))[::-1]
    if k < 2 or k >= len(x) or x[k] <= 0:
        raise ValueError("need 2 <= k < n and a positive (k+1)-th order statistic")
    xi = float(np.mean(np.log(x[:k])) - np.log(x[k]))
    return xi, xi / np.sqrt(k)


def hill_curve(losses, ks) -> np.ndarray:
    return np.array([[k, *hill_estimator(losses, int(k))] for k in ks])


def mean_excess(losses, thresholds=None, n_grid: int = 40, min_exceed: int = 20) -> dict:
    """Empirical mean excess function e(u) = E[X-u | X>u] with +-1.96 se bands over a grid of thresholds."""
    x = np.asarray(losses, dtype=float)
    if thresholds is None:
        thresholds = np.quantile(x, np.linspace(0.5, 1 - min_exceed / len(x) - 1e-9, n_grid))
    out = {"u": [], "e": [], "lo": [], "hi": [], "n_u": []}
    for u in thresholds:
        e = x[x > u] - u
        if len(e) < min_exceed:
            continue
        se = e.std(ddof=1) / np.sqrt(len(e))
        out["u"].append(float(u)); out["e"].append(float(e.mean()))
        out["lo"].append(float(e.mean() - 1.96 * se)); out["hi"].append(float(e.mean() + 1.96 * se)); out["n_u"].append(len(e))
    return out


def threshold_stability(losses, quantiles=None, min_exceed: int = 25) -> dict:
    """GPD fits over a grid of thresholds: xi(u) with 95% Wald bands and the modified scale beta - xi u (should be flat if GPD holds)."""
    x = np.asarray(losses, dtype=float)
    if quantiles is None:
        quantiles = np.linspace(0.80, 0.995, 30)
    out = {"q": [], "u": [], "xi": [], "xi_lo": [], "xi_hi": [], "beta_mod": [], "n_u": []}
    for q in quantiles:
        u = float(np.quantile(x, q))
        e = x[x > u] - u
        if len(e) < min_exceed:
            continue
        g = fit_gpd(e)
        out["q"].append(float(q)); out["u"].append(u); out["xi"].append(g["xi"])
        out["xi_lo"].append(g["xi"] - 1.96 * g["se_xi"]); out["xi_hi"].append(g["xi"] + 1.96 * g["se_xi"])
        out["beta_mod"].append(g["beta"] - g["xi"] * u); out["n_u"].append(len(e))
    return out


def gpd_qq(excesses, xi: float, beta: float) -> tuple[np.ndarray, np.ndarray]:
    """(model quantile, empirical excess) pairs using plotting positions (i-0.5)/n."""
    y = np.sort(np.asarray(excesses, dtype=float))
    p = (np.arange(1, len(y) + 1) - 0.5) / len(y)
    q = stats.genpareto.ppf(p, c=xi, scale=beta)
    return q, y
