r"""Bivariate copulas: Gaussian, Student-t, Clayton. Pseudo-MLE, simulation, tail dependence.

Pseudo-observations ``u_i = rank(x_i)/(n+1)`` remove the marginals (semi-parametric "canonical ML"). Everything here is
BIVARIATE (the d-dimensional extension is not implemented).

* Gaussian: ``c(u,v) = phi2(z1, z2; rho)/(phi(z1) phi(z2))``, ``z = Phi^-1(u)``. Pseudo-MLE: ``rho`` = correlation of the
  normal scores (exact maximiser with a free correlation, here evaluated numerically by 1-D optimisation). Tail dependence 0.
* Student-t: density of the bivariate t(nu, rho) at ``t_nu^-1(u)`` divided by the t_nu marginals; ``(rho, nu)`` by maximising
  the pseudo-likelihood from a Kendall-tau start. Tail dependence (both tails)
  ``lambda = 2 t_{nu+1}( -sqrt((nu+1)(1-rho)/(1+rho)) )``.
* Clayton: ``C(u,v) = (u^-th + v^-th - 1)^(-1/th)``, ``th > 0``; lower-tail dependence ``lambda_L = 2^(-1/th)``, ``lambda_U = 0``;
  Kendall's tau ``th/(th+2)``. Simulated by the gamma-frailty (Marshall-Olkin) construction.

Empirical tail dependence: ``lambda_L(q) = P(U <= q, V <= q)/q`` and ``lambda_U(q) = P(U > 1-q, V > 1-q)/q`` from the
pseudo-observations. These are finite-q (biased for the limit) and noisy for small ``q``; the limit ``q -> 0`` cannot be
read from finite data, only compared with the model-implied curve at the same ``q`` (``model_tail_curve``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize, stats

EPS = 1e-10


def pseudo_obs(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    n = x.shape[0]
    return np.column_stack([stats.rankdata(x[:, j]) / (n + 1.0) for j in range(x.shape[1])])


# ------------------------------------------------------------------------------------------- log densities
def gauss_logc(u: np.ndarray, rho: float) -> np.ndarray:
    z = stats.norm.ppf(np.clip(u, EPS, 1 - EPS))
    a, b = z[:, 0], z[:, 1]
    return -0.5 * np.log(1 - rho**2) - (rho**2 * (a**2 + b**2) - 2 * rho * a * b) / (2 * (1 - rho**2))


def t_logc(u: np.ndarray, rho: float, nu: float) -> np.ndarray:
    x = stats.t.ppf(np.clip(u, EPS, 1 - EPS), nu)
    a, b = x[:, 0], x[:, 1]
    q = (a**2 - 2 * rho * a * b + b**2) / (1 - rho**2)
    from scipy.special import gammaln

    logf2 = gammaln((nu + 2) / 2) - gammaln(nu / 2) - np.log(nu * np.pi) - 0.5 * np.log(1 - rho**2) - (nu + 2) / 2 * np.log1p(q / nu)
    return logf2 - stats.t.logpdf(a, nu) - stats.t.logpdf(b, nu)


def clayton_logc(u: np.ndarray, theta: float) -> np.ndarray:
    a, b = np.clip(u[:, 0], EPS, 1.0), np.clip(u[:, 1], EPS, 1.0)
    log_a, log_b = np.log(a), np.log(b)
    la, lb = -theta * log_a, -theta * log_b
    mx = np.maximum(la, lb)
    mn = np.minimum(la, lb)
    # a^-th + b^-th - 1 = exp(mx) * (1 + exp(mn - mx) * (1 - exp(-mn)))
    log_s = mx + np.log1p(np.exp(mn - mx) * (-np.expm1(-mn)))
    return np.log1p(theta) - (1.0 + theta) * (log_a + log_b) - (2.0 + 1.0 / theta) * log_s


# ------------------------------------------------------------------------------------------- fitting
@dataclass
class CopulaFit:
    family: str
    params: dict
    loglik: float
    n: int

    @property
    def k(self) -> int:
        return {"gaussian": 1, "t": 2, "clayton": 1}[self.family]

    @property
    def aic(self) -> float:
        return float(-2 * self.loglik + 2 * self.k)

    @property
    def bic(self) -> float:
        return float(-2 * self.loglik + self.k * np.log(self.n))

    def tail_dependence(self) -> tuple[float, float]:
        return tail_dependence(self.family, **self.params)

    def to_dict(self) -> dict:
        lo, up = self.tail_dependence()
        return {"family": self.family, "params": self.params, "loglik": self.loglik, "aic": self.aic, "bic": self.bic,
                "lambda_L": lo, "lambda_U": up}


def fit_gaussian(u: np.ndarray) -> CopulaFit:
    r = optimize.minimize_scalar(lambda rho: -gauss_logc(u, rho).sum(), bounds=(-0.995, 0.995), method="bounded", options={"xatol": 1e-8})
    return CopulaFit("gaussian", {"rho": float(r.x)}, float(-r.fun), len(u))


def fit_t(u: np.ndarray) -> CopulaFit:
    tau = stats.kendalltau(u[:, 0], u[:, 1])[0]
    rho0 = float(np.clip(np.sin(np.pi * tau / 2), -0.95, 0.95))

    def nll(th):
        rho = np.tanh(th[0])
        nu = 2.05 + np.exp(min(th[1], np.log(500.0)))
        return -t_logc(u, rho, nu).sum()

    best = None
    for nu0 in (4.0, 15.0):
        r = optimize.minimize(nll, [np.arctanh(rho0), np.log(nu0 - 2.05)], method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-8})
        if best is None or r.fun < best.fun:
            best = r
    return CopulaFit("t", {"rho": float(np.tanh(best.x[0])), "nu": float(2.05 + np.exp(min(best.x[1], np.log(500.0))))}, float(-best.fun), len(u))


def fit_clayton(u: np.ndarray) -> CopulaFit:
    r = optimize.minimize_scalar(lambda lt: -clayton_logc(u, np.exp(lt)).sum(), bounds=(np.log(1e-3), np.log(50.0)), method="bounded",
                                 options={"xatol": 1e-8})
    return CopulaFit("clayton", {"theta": float(np.exp(r.x))}, float(-r.fun), len(u))


FITTERS = {"gaussian": fit_gaussian, "t": fit_t, "clayton": fit_clayton}


# ------------------------------------------------------------------------------------------- simulation
def simulate(family: str, n: int, rng: np.random.Generator, **p) -> np.ndarray:
    if family == "gaussian":
        rho = p["rho"]
        z = rng.standard_normal((n, 2))
        z[:, 1] = rho * z[:, 0] + np.sqrt(1 - rho**2) * z[:, 1]
        return stats.norm.cdf(z)
    if family == "t":
        rho, nu = p["rho"], p["nu"]
        z = rng.standard_normal((n, 2))
        z[:, 1] = rho * z[:, 0] + np.sqrt(1 - rho**2) * z[:, 1]
        w = rng.chisquare(nu, n) / nu
        return stats.t.cdf(z / np.sqrt(w)[:, None], nu)
    if family == "clayton":
        th = p["theta"]
        v = rng.gamma(1.0 / th, 1.0, n)
        e = rng.exponential(1.0, (n, 2))
        return (1.0 + e / v[:, None]) ** (-1.0 / th)
    raise ValueError(family)


# ------------------------------------------------------------------------------------------- tail dependence
def tail_dependence(family: str, **p) -> tuple[float, float]:
    """Theoretical (lambda_L, lambda_U)."""
    if family == "gaussian":
        return 0.0, 0.0
    if family == "t":
        rho, nu = p["rho"], p["nu"]
        lam = 2.0 * stats.t.cdf(-np.sqrt((nu + 1.0) * (1.0 - rho) / (1.0 + rho)), nu + 1.0)
        return float(lam), float(lam)
    if family == "clayton":
        return float(2.0 ** (-1.0 / p["theta"])), 0.0
    raise ValueError(family)


def empirical_tail_dependence(u: np.ndarray, qs) -> dict:
    """Finite-q lower/upper tail dependence P(U<=q, V<=q)/q and P(U>1-q, V>1-q)/q."""
    qs = np.asarray(qs, dtype=float)
    lo = np.array([np.mean((u[:, 0] <= q) & (u[:, 1] <= q)) / q for q in qs])
    up = np.array([np.mean((u[:, 0] > 1 - q) & (u[:, 1] > 1 - q)) / q for q in qs])
    return {"q": qs, "lower": lo, "upper": up}


def model_tail_curve(fit: CopulaFit, qs, n_sim: int = 400_000, seed: int = 0) -> dict:
    """Finite-q tail curve implied by a fitted copula (Monte-Carlo with a large sample; MC se ~ sqrt(lam/(q n_sim)))."""
    u = simulate(fit.family, n_sim, np.random.default_rng(seed), **fit.params)
    return empirical_tail_dependence(u, qs)


def lr_test_gaussian_vs_t(u: np.ndarray) -> dict:
    """LR test of the Gaussian copula (nu = inf) against the t copula. Null distribution is a boundary problem; the
    0.5*chi2(0)+0.5*chi2(1) mixture is used (p = 0.5*P(chi2_1 > LR)), a standard but approximate choice."""
    g, t = fit_gaussian(u), fit_t(u)
    lr = max(2 * (t.loglik - g.loglik), 0.0)
    return {"lr": float(lr), "pvalue": float(0.5 * stats.chi2.sf(lr, 1)) if lr > 0 else 1.0, "nu_hat": t.params["nu"]}


def compare_fits(x: np.ndarray) -> dict:
    """Fit all three copulas to raw data columns ``x`` (n x 2): pseudo-observations, fits, AIC ranking."""
    u = pseudo_obs(x)
    fits = {k: f(u) for k, f in FITTERS.items()}
    return {"u": u, "fits": fits, "best_aic": min(fits, key=lambda k: fits[k].aic)}
