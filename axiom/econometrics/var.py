"""Vector autoregressions estimated by OLS (own implementation, numpy only).

Model.  y_t = c + A_1 y_{t-1} + ... + A_p y_{t-p} + u_t,  u_t ~ (0, Sigma),  y_t in R^n.
Equation-by-equation OLS is the Gaussian MLE (identical regressors) and is consistent for stable VARs.

Conventions (kept identical to the usual textbook / statsmodels layout so that the code can be cross-checked):

* ``coefs`` has shape (p, n, n); ``coefs[l-1][i, j]`` is the effect of y_{j,t-l} on y_{i,t}.
* ``sigma`` is the degrees-of-freedom adjusted residual covariance  U'U / (T_eff - k),  k = n p + 1;
  ``sigma_mle`` divides by T_eff. Information criteria use sigma_mle (ln|Sigma_mle| + penalty * k n / T_eff).
* IRF arrays have shape (H+1, n, n): ``irf[h, i, j]`` = response of variable i at horizon h to shock j.

Limits.  Stationarity is assumed (``is_stable`` reports the companion eigenvalues); levels VARs with unit
roots are still consistent but the bootstrap bands are then only approximate. Forecast intervals ignore
parameter uncertainty (as the textbook formula does); use the BVAR module for predictive densities that include it.
Identification of structural shocks is *not* done here beyond the recursive (Cholesky) default.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats


# ------------------------------------------------------------------------------------------------ data
def lag_matrices(Y: np.ndarray, p: int, trend: str = "c", t0: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return (Yt, X) with Yt = y_t for t = t0..T-1 and X = [1, y_{t-1}, ..., y_{t-p}] (t0 defaults to p)."""
    Y = np.asarray(Y, float)
    T, n = Y.shape
    t0 = p if t0 is None else t0
    if t0 < p:
        raise ValueError("t0 must be >= p")
    cols = [np.ones((T - t0, 1))] if trend == "c" else []
    for l in range(1, p + 1):
        cols.append(Y[t0 - l : T - l])
    return Y[t0:], np.hstack(cols)


@dataclass
class VARResult:
    """OLS VAR(p) fit."""

    coefs: np.ndarray  # (p, n, n)
    intercept: np.ndarray  # (n,)
    sigma: np.ndarray  # dof-adjusted residual covariance
    sigma_mle: np.ndarray
    resid: np.ndarray  # (T_eff, n)
    p: int
    n: int
    nobs: int  # T_eff
    XtX_inv: np.ndarray  # ((np+1), (np+1)) for the regressor layout [1, lag1, ..., lagp]
    Y: np.ndarray = field(repr=False, default=None)  # type: ignore[assignment]
    trend: str = "c"

    # ---- fit quality
    @property
    def k(self) -> int:
        return self.n * self.p + (1 if self.trend == "c" else 0)

    def loglik(self) -> float:
        n, T = self.n, self.nobs
        _, ld = np.linalg.slogdet(self.sigma_mle)
        return float(-0.5 * T * (n * np.log(2 * np.pi) + ld + n))

    def info(self, T_eff: int | None = None) -> dict[str, float]:
        T = self.nobs if T_eff is None else T_eff
        _, ld = np.linalg.slogdet(self.sigma_mle)
        npar = self.k * self.n
        return {
            "aic": float(ld + 2 * npar / T),
            "bic": float(ld + np.log(T) * npar / T),
            "hq": float(ld + 2 * np.log(np.log(T)) * npar / T),
        }

    # ---- structure
    def companion(self) -> np.ndarray:
        n, p = self.n, self.p
        F = np.zeros((n * p, n * p))
        F[:n, :] = np.hstack(list(self.coefs))
        if p > 1:
            F[n:, :-n] = np.eye(n * (p - 1))
        return F

    def eigenvalues(self) -> np.ndarray:
        return np.linalg.eigvals(self.companion())

    def is_stable(self) -> bool:
        """True iff all companion eigenvalues lie strictly inside the unit circle."""
        return bool(np.max(np.abs(self.eigenvalues())) < 1.0)

    def coef_se(self) -> np.ndarray:
        """OLS standard errors laid out as (k, n) like the coefficient matrix [c; A1'; ...; Ap']."""
        d = np.sqrt(np.diag(self.XtX_inv))[:, None] * np.sqrt(np.diag(self.sigma))[None, :]
        return d

    def stacked(self) -> np.ndarray:
        """Coefficient matrix B (k, n) with y_t' = x_t' B + u_t', x_t = [1, y_{t-1}', ...]."""
        parts = [self.intercept[None, :]] if self.trend == "c" else []
        parts += [self.coefs[l].T for l in range(self.p)]
        return np.vstack(parts)


def fit_var(Y: np.ndarray, p: int, trend: str = "c", t0: int | None = None) -> VARResult:
    """OLS estimate of a VAR(p). ``t0`` (>= p) fixes the first dependent observation (common samples for IC)."""
    Y = np.asarray(Y, float)
    if Y.ndim != 2:
        raise ValueError("Y must be (T, n)")
    if np.isnan(Y).any():
        raise ValueError("Y contains NaN; trim to a complete block first (missing data are never filled)")
    T, n = Y.shape
    if p < 1:
        raise ValueError("p must be >= 1")
    Yt, X = lag_matrices(Y, p, trend, t0)
    Te, k = X.shape
    if Te <= k:
        raise ValueError(f"not enough observations: T_eff={Te} <= regressors per equation={k}")
    XtX_inv = np.linalg.inv(X.T @ X)
    B = XtX_inv @ X.T @ Yt
    U = Yt - X @ B
    sig_mle = U.T @ U / Te
    sig = U.T @ U / (Te - k)
    off = 1 if trend == "c" else 0
    coefs = np.stack([B[off + l * n : off + (l + 1) * n].T for l in range(p)])
    c = B[0] if trend == "c" else np.zeros(n)
    return VARResult(coefs, c, sig, sig_mle, U, p, n, Te, XtX_inv, Y, trend)


def select_lag(Y: np.ndarray, maxlag: int, trend: str = "c") -> dict:
    """Information-criterion lag selection on the common sample t = maxlag..T-1.

    Returns {"aic":{p:value}, ..., "best": {"aic": p, "bic": p, "hq": p}}.
    """
    out: dict[str, dict[int, float]] = {"aic": {}, "bic": {}, "hq": {}}
    for p in range(1, maxlag + 1):
        r = fit_var(Y, p, trend, t0=maxlag)
        for key, v in r.info().items():
            out[key][p] = v
    best = {key: min(d, key=d.get) for key, d in out.items()}
    return {**out, "best": best}


# ---------------------------------------------------------------------------------------- MA / IRF / FEVD
def ma_coefficients(coefs: np.ndarray, horizon: int) -> np.ndarray:
    """Phi_0 = I, Phi_h = sum_{l=1..min(h,p)} A_l Phi_{h-l}. Shape (H+1, n, n)."""
    p, n, _ = coefs.shape
    Phi = np.zeros((horizon + 1, n, n))
    Phi[0] = np.eye(n)
    for h in range(1, horizon + 1):
        for l in range(1, min(h, p) + 1):
            Phi[h] += coefs[l - 1] @ Phi[h - l]
    return Phi


def cholesky_impact(sigma: np.ndarray) -> np.ndarray:
    """Lower-triangular P with P P' = Sigma (recursive identification; ordering = column order of Y)."""
    return np.linalg.cholesky(sigma)


def irf(coefs: np.ndarray, horizon: int, impact: np.ndarray | None = None) -> np.ndarray:
    """Impulse responses Theta_h = Phi_h @ impact. ``impact=None`` returns the (non-orthogonal) MA matrices."""
    Phi = ma_coefficients(coefs, horizon)
    return Phi if impact is None else Phi @ impact


def cumulative(irfs: np.ndarray) -> np.ndarray:
    return np.cumsum(irfs, axis=0)


def fevd(coefs: np.ndarray, impact: np.ndarray, horizon: int) -> np.ndarray:
    """Forecast error variance decomposition. Returns (H+1, n, n): share of variable i's h-step forecast error
    variance due to shock j (rows i sum to one for h >= 0 given the horizon-h cumulative sum of squared IRFs)."""
    th = irf(coefs, horizon, impact)
    cs = np.cumsum(th**2, axis=0)  # (H+1, n, n): contribution of shock j to variable i up to h
    tot = cs.sum(axis=2, keepdims=True)
    return cs / tot


def long_run_matrix(coefs: np.ndarray) -> np.ndarray:
    """C(1) = (I - A_1 - ... - A_p)^{-1} (cumulative long-run multiplier of reduced-form shocks)."""
    n = coefs.shape[1]
    return np.linalg.inv(np.eye(n) - coefs.sum(axis=0))


# ---------------------------------------------------------------------------------------------- forecasts
def forecast_mean(res: VARResult, steps: int, y_hist: np.ndarray | None = None) -> np.ndarray:
    """Iterated point forecasts from the last p rows of ``y_hist`` (default: the estimation sample)."""
    Yh = res.Y if y_hist is None else np.asarray(y_hist, float)
    if Yh.shape[0] < res.p:
        raise ValueError("need at least p observations of history")
    buf = list(Yh[-res.p :][::-1])  # most recent first
    out = np.zeros((steps, res.n))
    for s in range(steps):
        y = res.intercept.copy()
        for l in range(res.p):
            y = y + res.coefs[l] @ buf[l]
        out[s] = y
        buf = [y] + buf[: res.p - 1]
    return out


def forecast_mse(res: VARResult, steps: int) -> np.ndarray:
    """Textbook forecast error covariances  Sigma_h = sum_{i<h} Phi_i Sigma Phi_i'  (no parameter uncertainty)."""
    Phi = ma_coefficients(res.coefs, steps - 1)
    out = np.zeros((steps, res.n, res.n))
    acc = np.zeros((res.n, res.n))
    for h in range(steps):
        acc = acc + Phi[h] @ res.sigma @ Phi[h].T
        out[h] = acc
    return out


def forecast(res: VARResult, steps: int, alpha: float = 0.05, y_hist: np.ndarray | None = None):
    """Point forecast with (1-alpha) Gaussian intervals. Returns (mean, lower, upper), each (steps, n)."""
    mu = forecast_mean(res, steps, y_hist)
    sd = np.sqrt(np.stack([np.diag(m) for m in forecast_mse(res, steps)]))
    z = stats.norm.ppf(1 - alpha / 2)
    return mu, mu - z * sd, mu + z * sd


def simulate_var(
    coefs: np.ndarray,
    intercept: np.ndarray,
    T: int,
    rng: np.random.Generator,
    impact: np.ndarray | None = None,
    sigma: np.ndarray | None = None,
    burn: int = 200,
    return_shocks: bool = False,
    shocks: np.ndarray | None = None,
):
    """Simulate y_t = c + sum A_l y_{t-l} + B e_t with e_t ~ N(0, I) (B = ``impact``, or chol(sigma)).

    ``shocks`` may supply the structural shocks e (T+burn, n) to be used instead of drawing them.
    """
    p, n, _ = coefs.shape
    if impact is None:
        if sigma is None:
            raise ValueError("give impact or sigma")
        impact = np.linalg.cholesky(sigma)
    TT = T + burn
    e = rng.standard_normal((TT, n)) if shocks is None else np.asarray(shocks, float)
    y = np.zeros((TT + p, n))
    for t in range(TT):
        m = intercept + impact @ e[t]
        for l in range(p):
            m = m + coefs[l] @ y[p + t - 1 - l]
        y[p + t] = m
    y = y[p + burn :]
    return (y, e[burn:]) if return_shocks else y


# -------------------------------------------------------------------------------------------- bootstrap IRF
def _recursive_bootstrap_sample(res: VARResult, rng: np.random.Generator, resid: np.ndarray) -> np.ndarray:
    T = res.Y.shape[0]
    p, n = res.p, res.n
    idx = rng.integers(0, resid.shape[0], size=T - p)
    u = resid[idx]
    y = np.zeros((T, n))
    y[:p] = res.Y[:p]  # fixed initial conditions (standard recursive-design bootstrap)
    for t in range(p, T):
        m = res.intercept + u[t - p]
        for l in range(p):
            m = m + res.coefs[l] @ y[t - 1 - l]
        y[t] = m
    return y


def bootstrap_irf(
    res: VARResult,
    horizon: int,
    n_boot: int,
    rng: np.random.Generator,
    identify=cholesky_impact,
    level: float = 0.68,
    bias_correct: bool = False,
    stable_only: bool = True,
) -> dict:
    """Recursive-design residual bootstrap for IRFs (Efron percentile bands).

    Residuals are re-centred and rescaled by sqrt(T_eff/(T_eff-k)); each replicate re-estimates the VAR and the
    structural impact matrix via ``identify(sigma)``. Column signs are normalised to the point-estimate's
    impact diagonal so that sign flips of Cholesky-like factors cannot contaminate the bands.
    ``bias_correct`` shifts the bootstrap distribution by ``2 * (point - mean(boot))`` so its mean equals ``2*point - mean(boot)``.
    When ``stable_only=True``, unstable VAR draws are rejected and redrawn up to ``5 * n_boot`` total attempts (any remaining slots
    after the cap are filled without rejection and counted in ``n_unstable``).
    Returns dict with point (H+1,n,n), lo, hi, median, draws (n_boot,H+1,n,n), level, n_unstable.
    """
    T, k = res.nobs, res.k
    resid = res.resid - res.resid.mean(0)
    resid = resid * np.sqrt(T / (T - k))
    B0 = identify(res.sigma)
    point = irf(res.coefs, horizon, B0)
    draws = np.zeros((n_boot, horizon + 1, res.n, res.n))
    n_unstable = 0
    sgn0 = np.sign(np.diag(B0))
    sgn0[sgn0 == 0] = 1.0
    max_attempts = 5 * n_boot
    attempts = 0
    b = 0
    while b < n_boot:
        attempts += 1
        yb = _recursive_bootstrap_sample(res, rng, resid)
        rb = fit_var(yb, res.p, res.trend)
        if not rb.is_stable():
            n_unstable += 1
            if stable_only and attempts < max_attempts:
                continue
        Bb = identify(rb.sigma)
        sg = np.sign(np.diag(Bb))
        sg[sg == 0] = 1.0
        Bb = Bb * (sg * sgn0)[None, :]
        draws[b] = irf(rb.coefs, horizon, Bb)
        b += 1
    if bias_correct:
        # E[theta*] = theta_hat + b => bias-corrected estimator is theta_hat - b = 2*theta_hat - E[theta*];
        # shifting draws by 2*(point - draws.mean(0)) centers the bootstrap distribution at 2*point - draws.mean(0).
        shift = 2.0 * (point - draws.mean(0))
        draws = draws + shift[None]
    a = (1 - level) / 2
    lo, hi = np.quantile(draws, [a, 1 - a], axis=0)
    return {
        "point": point,
        "lo": lo,
        "hi": hi,
        "median": np.median(draws, axis=0),
        "draws": draws,
        "level": level,
        "n_unstable": n_unstable,
    }


# ------------------------------------------------------------------------------------------ Granger causality
def granger_wald(res: VARResult, caused: int | list[int], causing: int | list[int]) -> dict:
    """Wald test of H0: all lags of ``causing`` have zero coefficients in the equation(s) of ``caused``.

    W = (R b)' [R (Sigma (x) (X'X)^-1) R']^{-1} (R b) ~ chi2(q) asymptotically, q = p * |caused| * |causing|.
    Also reports the small-sample F = W/q with reference F(q, |caused| * (T_eff - k)), reducing to F(q, T_eff - k)
    for a single equation.
    """
    caused = [caused] if isinstance(caused, int) else list(caused)
    causing = [causing] if isinstance(causing, int) else list(causing)
    n, p = res.n, res.p
    off = 1 if res.trend == "c" else 0
    k = res.k
    # vec(B), B is (k, n): index of coefficient (row r, column i) in column-major vec = i*k + r
    idx = [i * k + off + l * n + j for i in caused for j in causing for l in range(p)]
    b = res.stacked().reshape(-1, order="F")
    V = np.kron(res.sigma, res.XtX_inv)
    Rb = b[idx]
    Vs = V[np.ix_(idx, idx)]
    W = float(Rb @ np.linalg.solve(Vs, Rb))
    q = len(idx)
    dof = len(caused) * (res.nobs - k)
    return {
        "wald": W,
        "df": q,
        "p_chi2": float(stats.chi2.sf(W, q)),
        "F": W / q,
        "p_F": float(stats.f.sf(W / q, q, dof)),
    }
