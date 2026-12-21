"""Bayesian VAR with a Minnesota Normal-inverse-Wishart (conjugate) prior.

Model   Y = X B + U,   rows u_t ~ N(0, Sigma),   X_t = [y_{t-1}', ..., y_{t-p}', 1]   (k = n p + 1 regressors).
Prior   Sigma ~ IW(Psi, d),   vec(B) | Sigma ~ N(vec(b0), Sigma (x) Omega).
        b0   : random-walk mean (A_1 = delta I, other lags 0, constant 0),
        Omega: diagonal, Omega[(lag l, var j)] = lambda^2 / (l^(2 alpha) * sigma_j^2),   Omega[const] = c_var,
        Psi  : diag(psi_j),  psi_j = sigma_j^2 (d - n - 1)  with sigma_j^2 the AR(1)-residual variance of variable j
               over the *first part of the sample used for scaling* (data-dependent scale only, as in Minnesota practice).
So the marginal prior variance E[Sigma_ii] * Omega[(l,j)] of the lag-l coefficient on variable j in equation i is
(sigma_i / sigma_j)^2 lambda^2 / l^(2 alpha) for any d > n + 1: the classical Minnesota shape.  ``lam`` (lambda) is the overall tightness.

Posterior (exact, conjugate)
    Omega_post^{-1} = X'X + Omega^{-1},   B_post = Omega_post (X'Y + Omega^{-1} b0),
    S_post = Psi + (Y - X B_post)'(Y - X B_post) + (B_post - b0)' Omega^{-1} (B_post - b0),   d_post = d + T,
    Sigma | Y ~ IW(S_post, d_post),   B | Sigma, Y ~ MN(B_post, Sigma, Omega_post).
Log marginal likelihood of Y given the first p observations (closed form, Giannone-Lenza-Primiceri 2015 notation)
    ln p(Y) = -(nT/2) ln pi + ln Gamma_n((d+T)/2) - ln Gamma_n(d/2) + (n/2) ln|Omega^{-1}| - (n/2) ln|Omega_post^{-1}|
              + (d/2) ln|Psi| - ((d+T)/2) ln|S_post|.
One-step predictive density is multivariate Student-t with nu = d_post - n + 1, location x'B_post and scale
(1 + x' Omega_post x) S_post / nu. The chain rule identity  ln p(Y) = sum_t ln p(y_t | y_<t)  is tested exactly.

Limits: the prior is only informative about lag structure and the unit-root/random-walk anchor; it assumes
homoskedastic Gaussian errors (monthly macro data with the 1970s and 2008/2020 episodes violate this, which makes
posterior bands too narrow in volatile periods); no cross-variable (theta) tightness and no sum-of-coefficients or
dummy-initial-observation prior (so the prior does not encode cointegration); lambda is chosen by empirical Bayes
(maximising the marginal likelihood or an out-of-sample log score), which ignores hyper-parameter uncertainty.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats
from scipy.special import multigammaln

from .var import cholesky_impact, fit_var, irf, lag_matrices


def _scale_variances(Y: np.ndarray, p: int) -> np.ndarray:
    """AR(1) residual variance of each series (univariate OLS with constant) on the given data."""
    if len(Y) <= 3:
        raise ValueError("need at least 4 observations to estimate AR(1) scale variances")
    s2 = np.zeros(Y.shape[1])
    for j in range(Y.shape[1]):
        y = Y[:, j]
        X = np.column_stack([np.ones(len(y) - 1), y[:-1]])
        b = np.linalg.lstsq(X, y[1:], rcond=None)[0]
        e = y[1:] - X @ b
        s2[j] = e @ e / (len(e) - 2)
    return s2


@dataclass
class MinnesotaPrior:
    """Minnesota NIW prior in the form (b0, Omega_diag, Psi, d) for a given (p, n)."""

    b0: np.ndarray  # (k, n)
    omega_diag: np.ndarray  # (k,)
    psi: np.ndarray  # (n, n)
    d: float
    lam: float
    alpha: float
    p: int
    n: int


def minnesota_prior(
    sigma2: np.ndarray,
    p: int,
    lam: float,
    alpha: float = 2.0,
    d: float | None = None,
    delta: float | np.ndarray = 1.0,
    const_var: float = 100.0,
) -> MinnesotaPrior:
    """Build the prior. ``sigma2``: scale (residual variance) of each variable; ``delta``: random-walk coefficient
    (1 for levels, 0 for stationary/growth-rate series). ``const_var``: prior variance multiplier of the intercept
    (Sigma_ii * const_var, i.e. sd = 10 residual sd for the default: weakly informative)."""
    n = len(sigma2)
    d = float(n + 2) if d is None else float(d)
    if d <= n + 1:
        raise ValueError(f"d must be > n + 1 ({n + 1}) so the inverse-Wishart prior mean exists")
    k = n * p + 1
    b0 = np.zeros((k, n))
    b0[:n, :] = np.diag(np.broadcast_to(np.asarray(delta, float), (n,)))
    om = np.zeros(k)
    for l in range(1, p + 1):
        # E[Sigma_ii] = sigma2_i => marginal prior variance E[Sigma_ii] * Omega[(l,j)] = (sigma_i/sigma_j)^2 lam^2 / l^(2 alpha)
        om[(l - 1) * n : l * n] = lam**2 / (l ** (2 * alpha) * sigma2)
    om[-1] = const_var
    psi = np.diag(sigma2 * (d - n - 1))
    return MinnesotaPrior(b0, om, psi, d, lam, alpha, p, n)


def _design(Y: np.ndarray, p: int):
    """Regressors in BVAR layout [lag1, ..., lagp, 1] and the dependent block."""
    Yt, X = lag_matrices(Y, p, "c")  # X = [1, lags]
    Xb = np.hstack([X[:, 1:], X[:, :1]])
    return Yt, Xb


@dataclass
class BVARPosterior:
    B: np.ndarray  # (k, n) posterior mean, layout [lag1..lagp, const]
    Omega_post: np.ndarray  # (k, k)
    S: np.ndarray  # (n, n)
    d_post: float
    p: int
    n: int
    T: int
    log_ml: float
    prior: MinnesotaPrior
    Y: np.ndarray

    # ---- helpers
    def posterior_mean_sigma(self) -> np.ndarray:
        return self.S / (self.d_post - self.n - 1)

    def coefs_from(self, B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n, p = self.n, self.p
        coefs = np.stack([B[l * n : (l + 1) * n].T for l in range(p)])
        return coefs, B[-1]

    def mean_coefs(self) -> tuple[np.ndarray, np.ndarray]:
        return self.coefs_from(self.B)

    def draw(self, n_draws: int, rng: np.random.Generator):
        """Exact posterior draws: Sigma ~ IW, B | Sigma ~ MN. Returns coefs (m,p,n,n), intercept (m,n), sigma (m,n,n)."""
        n, k = self.n, self.B.shape[0]
        sig = stats.invwishart.rvs(df=self.d_post, scale=self.S, size=n_draws, random_state=rng)
        sig = np.asarray(sig).reshape(n_draws, n, n)
        Lo = np.linalg.cholesky(self.Omega_post)
        Z = rng.standard_normal((n_draws, k, n))
        coefs = np.zeros((n_draws, self.p, n, n))
        cons = np.zeros((n_draws, n))
        for i in range(n_draws):
            Ls = np.linalg.cholesky(sig[i])
            Bi = self.B + Lo @ Z[i] @ Ls.T  # MN(B, Omega_post, Sigma)
            coefs[i], cons[i] = self.coefs_from(Bi)
        return coefs, cons, sig

    def predictive_logpdf(self, y_new: np.ndarray, x_new: np.ndarray) -> float:
        """Log density of the exact one-step predictive Student-t."""
        nu = self.d_post - self.n + 1
        scale = (1.0 + x_new @ self.Omega_post @ x_new) * self.S / nu
        return float(stats.multivariate_t.logpdf(y_new, loc=x_new @ self.B, shape=scale, df=nu))


def _log_ml(prior: MinnesotaPrior, T: int, logdet_om_inv_prior: float, logdet_om_inv_post: float, S: np.ndarray) -> float:
    n, d = prior.n, prior.d
    _, ldpsi = np.linalg.slogdet(prior.psi)
    _, ldS = np.linalg.slogdet(S)
    return float(
        -0.5 * n * T * np.log(np.pi)
        + multigammaln(0.5 * (d + T), n)
        - multigammaln(0.5 * d, n)
        + 0.5 * n * logdet_om_inv_prior
        - 0.5 * n * logdet_om_inv_post
        + 0.5 * d * ldpsi
        - 0.5 * (d + T) * ldS
    )


def posterior(Y: np.ndarray, p: int, prior: MinnesotaPrior) -> BVARPosterior:
    """Exact conjugate posterior for the sample Y (conditioning on the first p observations)."""
    Y = np.asarray(Y, float)
    Yt, X = _design(Y, p)
    T, k = X.shape
    n = Y.shape[1]
    om_inv = np.diag(1.0 / prior.omega_diag)
    P = X.T @ X + om_inv
    Op = np.linalg.inv(P)
    Bp = Op @ (X.T @ Yt + om_inv @ prior.b0)
    R = Yt - X @ Bp
    D = Bp - prior.b0
    S = prior.psi + R.T @ R + D.T @ om_inv @ D
    ld_prior = float(np.sum(-np.log(prior.omega_diag)))
    ld_post = float(np.linalg.slogdet(P)[1])
    lml = _log_ml(prior, T, ld_prior, ld_post, S)
    return BVARPosterior(Bp, Op, S, prior.d + T, p, n, T, lml, prior, Y)


def fit_bvar(
    Y: np.ndarray,
    p: int,
    lam: float,
    alpha: float = 2.0,
    d: float | None = None,
    delta: float | np.ndarray = 1.0,
    const_var: float = 100.0,
    sigma2: np.ndarray | None = None,
) -> BVARPosterior:
    s2 = _scale_variances(Y, p) if sigma2 is None else np.asarray(sigma2, float)
    return posterior(Y, p, minnesota_prior(s2, p, lam, alpha, d, delta, const_var))


def choose_lambda_ml(Y: np.ndarray, p: int, grid: np.ndarray | None = None, **kw) -> dict:
    """Empirical-Bayes choice of the overall tightness: maximise the marginal likelihood on a log grid."""
    grid = np.exp(np.linspace(np.log(0.01), np.log(20.0), 40)) if grid is None else np.asarray(grid, float)
    s2 = _scale_variances(Y, p)
    lml = np.array([fit_bvar(Y, p, g, sigma2=s2, **kw).log_ml for g in grid])
    j = int(np.argmax(lml))
    return {"grid": grid, "log_ml": lml, "best": float(grid[j]), "at_boundary": bool(j in (0, len(grid) - 1))}


def oos_logscore(Y: np.ndarray, p: int, lam: float, t_start: int, sigma2: np.ndarray | None = None, **kw) -> dict:
    """Expanding-window one-step-ahead predictive log score (exact Student-t) and RMSFE from origin ``t_start``.

    The scale vector ``sigma2`` is computed once from Y[:t_start] (no look-ahead) unless supplied.
    """
    s2 = _scale_variances(Y[:t_start], p) if sigma2 is None else sigma2
    ls, se = [], []
    for t in range(t_start, Y.shape[0]):
        post = fit_bvar(Y[:t], p, lam, sigma2=s2, **kw)
        x = np.concatenate([Y[t - p : t][::-1].reshape(-1), [1.0]])
        ls.append(post.predictive_logpdf(Y[t], x))
        se.append((Y[t] - x @ post.B) ** 2)
    se = np.array(se)
    return {"logscore": float(np.mean(ls)), "rmse": np.sqrt(se.mean(0)), "n_eval": len(ls)}


def choose_lambda_oos(Y: np.ndarray, p: int, grid: np.ndarray, t_start: int, **kw) -> dict:
    """Grid search of the tightness by pseudo out-of-sample mean log score on Y[t_start:] (training only on the past)."""
    s2 = _scale_variances(Y[:t_start], p)
    sc = np.array([oos_logscore(Y, p, g, t_start, sigma2=s2, **kw)["logscore"] for g in grid])
    j = int(np.argmax(sc))
    return {"grid": np.asarray(grid), "logscore": sc, "best": float(grid[j])}


# ------------------------------------------------------------------------------------- forecasts and IRFs
def simulate_paths(
    post: BVARPosterior, y_hist: np.ndarray, horizon: int, n_paths: int, rng: np.random.Generator
) -> np.ndarray:
    """Predictive simulation with parameter uncertainty: one posterior draw per path. Shape (n_paths, H, n)."""
    n, p = post.n, post.p
    coefs, cons, sig = post.draw(n_paths, rng)
    L = np.linalg.cholesky(sig)  # (m, n, n)
    out = np.zeros((n_paths, horizon, n))
    buf = np.repeat(y_hist[-p:][::-1][None], n_paths, axis=0)  # (m, p, n) most recent first
    for h in range(horizon):
        mean = cons + np.einsum("mlij,mlj->mi", coefs, buf)
        y = mean + np.einsum("mij,mj->mi", L, rng.standard_normal((n_paths, n)))
        out[:, h] = y
        buf = np.concatenate([y[:, None, :], buf[:, :-1, :]], axis=1)
    return out


def posterior_irf(
    post: BVARPosterior,
    horizon: int,
    n_draws: int,
    rng: np.random.Generator,
    identify=cholesky_impact,
    level: float = 0.68,
) -> dict:
    """Posterior IRF bands under an identification map Sigma -> impact matrix (columns sign-normalised to a positive
    diagonal, as ``identify`` = Cholesky delivers). Returns point (at the posterior mean), median, lo, hi, draws."""
    coefs, cons, sig = post.draw(n_draws, rng)
    draws = np.zeros((n_draws, horizon + 1, post.n, post.n))
    for i in range(n_draws):
        draws[i] = irf(coefs[i], horizon, identify(sig[i]))
    a = (1 - level) / 2
    lo, hi = np.quantile(draws, [a, 1 - a], axis=0)
    c, _ = post.mean_coefs()
    return {
        "point": irf(c, horizon, identify(post.posterior_mean_sigma())),
        "median": np.median(draws, axis=0),
        "lo": lo,
        "hi": hi,
        "draws": draws,
        "level": level,
    }


def ols_forecast_rmse(Y: np.ndarray, p: int, t_start: int, h: int = 1) -> np.ndarray:
    """Expanding-window OLS VAR(p) h-step iterated forecast RMSE from origin t_start (benchmark for the BVAR)."""
    from .var import forecast_mean

    errs = []
    for t in range(t_start, Y.shape[0] - h + 1):
        r = fit_var(Y[:t], p)
        errs.append(Y[t + h - 1] - forecast_mean(r, h)[-1])
    return np.sqrt(np.mean(np.square(errs), axis=0))
