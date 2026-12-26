"""Linear Gaussian state-space models: Kalman filter, smoothers, forecasting, simulation smoother, MLE.

Model (Durbin-Koopman notation, all matrices may be time-varying by giving an array with a leading time axis)::

    y_t     = Z_t a_t + d_t + eps_t,           eps_t ~ N(0, H_t)          (p observations)
    a_{t+1} = T_t a_t + c_t + R_t eta_t,       eta_t ~ N(0, Q_t)          (m states, r shocks)
    a_1 ~ N(a1, P1)

``a_pred[t]`` is E[a_t | y_{1:t-1}] and ``a_filt[t]`` is E[a_t | y_{1:t}] (0-based ``t``).

Algorithms (all implemented here from the recursions, no statsmodels):

* Filter: standard prediction-error decomposition with the Joseph-form covariance update. Missing observations
  (NaN, possibly only some of the p entries) are *skipped*: that row of the update is dropped, nothing is filled.
* Log-likelihood: ``-0.5 * sum_t [ p_t log 2 pi + log|F_t| + v_t' F_t^{-1} v_t ]`` over observed entries.
* Diffuse initialisation: *large-variance* (``kappa`` added to the diagonal of P1) and the first ``n_diffuse``
  observed time points are dropped from the likelihood. This is an approximation to the exact diffuse filter
  of Koopman (1997); the error is O(1/kappa) and is measured against statsmodels' exact diffuse filter in the tests.
* Smoother: backward (r, N) recursion of Durbin-Koopman (inversion-free) and the classical RTS recursion
  (uses pinv of the predicted covariance; for cross-checking and non-diffuse models).
* Forecasts with Gaussian intervals; Durbin-Koopman (2002) mean-correction simulation smoother.

Limits: dense numpy Python loop (O(n m^3)), intended for n up to a few thousand and small m. The diffuse
approximation is not exact when the diffuse states are not observed in the first ``n_diffuse`` periods.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy import linalg, optimize, stats

LOG2PI = math.log(2.0 * math.pi)


def _at(M: np.ndarray, t: int, nd: int) -> np.ndarray:
    return M[t] if M.ndim == nd + 1 else M


def _psd_sqrt(S: np.ndarray) -> np.ndarray:
    """Symmetric PSD square root via eigendecomposition (works for singular S)."""
    w, V = np.linalg.eigh((S + S.T) / 2)
    return V * np.sqrt(np.clip(w, 0.0, None))


@dataclass
class StateSpace:
    """Linear Gaussian state-space system (see module docstring)."""

    Z: np.ndarray
    H: np.ndarray
    T: np.ndarray
    Q: np.ndarray
    a1: np.ndarray
    P1: np.ndarray
    R: np.ndarray | None = None
    c: np.ndarray | None = None
    d: np.ndarray | None = None
    n_diffuse: int = 0

    def __post_init__(self):
        self.Z = np.asarray(self.Z, float)
        if self.Z.ndim == 1:
            self.Z = self.Z[None, :]
        self.T = np.asarray(self.T, float)
        if self.T.ndim == 0:
            self.T = self.T.reshape(1, 1)
        self.H = np.atleast_2d(np.asarray(self.H, float))
        self.Q = np.atleast_2d(np.asarray(self.Q, float))
        self.a1 = np.atleast_1d(np.asarray(self.a1, float))
        self.P1 = np.atleast_2d(np.asarray(self.P1, float))
        m = self.a1.shape[0]
        p = self.Z.shape[-2]
        self.R = np.eye(m) if self.R is None else np.atleast_2d(np.asarray(self.R, float))
        self.c = np.zeros(m) if self.c is None else np.atleast_1d(np.asarray(self.c, float))
        self.d = np.zeros(p) if self.d is None else np.atleast_1d(np.asarray(self.d, float))
        self.validate()

    @property
    def m(self) -> int:
        return self.a1.shape[0]

    @property
    def p(self) -> int:
        return self.Z.shape[-2]

    def validate(self) -> None:
        m, p = self.m, self.p
        if self.Z.shape[-1] != m or self.T.shape[-2:] != (m, m) or self.P1.shape != (m, m):
            raise ValueError("inconsistent state dimension among Z, T, P1, a1")
        if self.H.shape[-2:] != (p, p):
            raise ValueError("H must be p x p")
        if self.R.shape[-2] != m or self.Q.shape[-2:] != (self.R.shape[-1],) * 2:
            raise ValueError("R must be m x r and Q r x r")
        for name, S in (("H", self.H), ("Q", self.Q), ("P1", self.P1)):
            S2 = S.reshape(-1, *S.shape[-2:])
            for s in S2:
                if np.linalg.eigvalsh((s + s.T) / 2).min() < -1e-9 * max(1.0, np.abs(s).max()):
                    raise ValueError(f"{name} is not positive semi-definite")
        for name, M in (("Z", self.Z), ("T", self.T), ("H", self.H), ("Q", self.Q), ("R", self.R)):
            if not np.all(np.isfinite(M)):
                raise ValueError(f"{name} has non-finite entries")

    def with_diffuse(self, idx, kappa: float = 1e6) -> StateSpace:
        """Return a copy with large-variance (approximately diffuse) prior on states ``idx``."""
        idx = list(np.atleast_1d(idx))
        P1 = self.P1.copy()
        for i in idx:
            P1[i, :] = 0.0
            P1[:, i] = 0.0
            P1[i, i] = kappa
        out = StateSpace(self.Z, self.H, self.T, self.Q, self.a1, P1, self.R, self.c, self.d, n_diffuse=len(idx))
        return out

    def _check_len(self, n: int) -> None:
        for name, M, nd in (
            ("Z", self.Z, 2), ("H", self.H, 2), ("T", self.T, 2), ("Q", self.Q, 2),
            ("R", self.R, 2), ("c", self.c, 1), ("d", self.d, 1),
        ):  # fmt: skip
            if M.ndim == nd + 1 and M.shape[0] < n:
                raise ValueError(f"time-varying {name} has {M.shape[0]} < {n} entries")


@dataclass
class FilterResult:
    a_pred: np.ndarray  # (n+1, m)
    P_pred: np.ndarray  # (n+1, m, m)
    a_filt: np.ndarray  # (n, m)
    P_filt: np.ndarray  # (n, m, m)
    v: np.ndarray  # (n, p) prediction errors, NaN where missing
    Finv: np.ndarray  # (n, p, p) inverse prediction-error covariance, zero rows/cols where missing
    K: np.ndarray  # (n, m, p) gain T P Z' F^{-1}
    std_resid: np.ndarray  # (n, p) standardised innovations (Cholesky), NaN where missing
    loglik_t: np.ndarray  # (n,) contribution of each time point (0 if missing)
    loglik: float
    n_obs: int
    burn_steps: int


def _prep_y(y, p: int) -> np.ndarray:
    y = np.asarray(y, float)
    if y.ndim == 1:
        y = y[:, None]
    if y.shape[1] != p:
        raise ValueError(f"y has {y.shape[1]} columns but the model has p={p}")
    if np.any(np.isinf(y)):
        raise ValueError("y contains inf")
    return y


def kalman_filter(model: StateSpace, y, loglik_burn: int | None = None) -> FilterResult:
    """Run the Kalman filter. ``loglik_burn`` observed time points are excluded from the likelihood
    (default ``model.n_diffuse``)."""
    y = _prep_y(y, model.p)
    n, p, m = y.shape[0], model.p, model.m
    model._check_len(n)
    burn = model.n_diffuse if loglik_burn is None else loglik_burn
    a_pred = np.zeros((n + 1, m))
    P_pred = np.zeros((n + 1, m, m))
    a_filt = np.zeros((n, m))
    P_filt = np.zeros((n, m, m))
    v_out = np.full((n, p), np.nan)
    Finv_out = np.zeros((n, p, p))
    K_out = np.zeros((n, m, p))
    z_out = np.full((n, p), np.nan)
    ll_t = np.zeros(n)
    a_pred[0], P_pred[0] = model.a1, model.P1
    seen = 0
    eye = np.eye(m)
    for t in range(n):
        a, P = a_pred[t], P_pred[t]
        Zt, Ht, Tt = _at(model.Z, t, 2), _at(model.H, t, 2), _at(model.T, t, 2)
        Rt, Qt = _at(model.R, t, 2), _at(model.Q, t, 2)
        ct, dt = _at(model.c, t, 1), _at(model.d, t, 1)
        obs = ~np.isnan(y[t])
        if obs.any():
            Zo = Zt[obs]
            Ho = Ht[np.ix_(obs, obs)]
            vo = y[t, obs] - Zo @ a - dt[obs]
            PZt = P @ Zo.T
            F = Zo @ PZt + Ho
            F = (F + F.T) / 2
            try:
                cf = linalg.cho_factor(F, lower=True)
            except linalg.LinAlgError as e:
                raise ValueError(f"prediction-error covariance not positive definite at t={t}") from e
            Finv_o = linalg.cho_solve(cf, np.eye(F.shape[0]))
            logdet = 2.0 * np.log(np.diag(cf[0])).sum()
            Kf = PZt @ Finv_o
            a_f = a + Kf @ vo
            IKZ = eye - Kf @ Zo
            P_f = IKZ @ P @ IKZ.T + Kf @ Ho @ Kf.T
            P_f = (P_f + P_f.T) / 2
            v_out[t, obs] = vo
            Finv_out[t][np.ix_(obs, obs)] = Finv_o
            z_out[t, obs] = linalg.solve_triangular(np.tril(cf[0]), vo, lower=True)
            if seen >= burn:
                ll_t[t] = -0.5 * (obs.sum() * LOG2PI + logdet + vo @ Finv_o @ vo)
            seen += 1
            Kfull = np.zeros((m, p))
            Kfull[:, obs] = Tt @ PZt @ Finv_o
            K_out[t] = Kfull
        else:
            a_f, P_f = a, P
        a_filt[t], P_filt[t] = a_f, P_f
        a_pred[t + 1] = Tt @ a_f + ct
        Pn = Tt @ P_f @ Tt.T + Rt @ Qt @ Rt.T
        P_pred[t + 1] = (Pn + Pn.T) / 2
    return FilterResult(
        a_pred, P_pred, a_filt, P_filt, v_out, Finv_out, K_out, z_out, ll_t, float(ll_t.sum()),
        int((~np.isnan(y)).sum()), min(burn, seen),
    )  # fmt: skip


@dataclass
class SmootherResult:
    a: np.ndarray  # (n, m) smoothed means E[a_t | y_{1:n}]
    V: np.ndarray  # (n, m, m) smoothed covariances
    r: np.ndarray = field(default=None)  # (n, m) r_{t-1}


def kalman_smoother(model: StateSpace, y, fr: FilterResult | None = None) -> SmootherResult:
    """Fixed-interval smoother, Durbin-Koopman backward (r, N) recursion (no matrix inversions of P)."""
    y = _prep_y(y, model.p)
    fr = fr or kalman_filter(model, y)
    n, m = y.shape[0], model.m
    r = np.zeros(m)
    N = np.zeros((m, m))
    a_s = np.zeros((n, m))
    V_s = np.zeros((n, m, m))
    r_hist = np.zeros((n, m))
    for t in range(n - 1, -1, -1):
        Zt, Tt = _at(model.Z, t, 2), _at(model.T, t, 2)
        Fi = fr.Finv[t]
        v = np.nan_to_num(fr.v[t], nan=0.0)
        L = Tt - fr.K[t] @ Zt
        r = Zt.T @ Fi @ v + L.T @ r
        N = Zt.T @ Fi @ Zt + L.T @ N @ L
        N = (N + N.T) / 2
        P = fr.P_pred[t]
        a_s[t] = fr.a_pred[t] + P @ r
        Vt = P - P @ N @ P
        V_s[t] = (Vt + Vt.T) / 2
        r_hist[t] = r
    return SmootherResult(a_s, V_s, r_hist)


def rts_smoother(model: StateSpace, y, fr: FilterResult | None = None) -> SmootherResult:
    """Classical Rauch-Tung-Striebel smoother (uses a pseudo-inverse of the predicted covariance)."""
    y = _prep_y(y, model.p)
    fr = fr or kalman_filter(model, y)
    n, m = y.shape[0], model.m
    a_s = np.zeros((n, m))
    V_s = np.zeros((n, m, m))
    a_s[-1], V_s[-1] = fr.a_filt[-1], fr.P_filt[-1]
    for t in range(n - 2, -1, -1):
        Tt = _at(model.T, t, 2)
        Pn = fr.P_pred[t + 1]
        J = fr.P_filt[t] @ Tt.T @ np.linalg.pinv(Pn, hermitian=True)
        a_s[t] = fr.a_filt[t] + J @ (a_s[t + 1] - fr.a_pred[t + 1])
        Vt = fr.P_filt[t] + J @ (V_s[t + 1] - Pn) @ J.T
        V_s[t] = (Vt + Vt.T) / 2
    return SmootherResult(a_s, V_s)


def loglik(model: StateSpace, y, loglik_burn: int | None = None) -> float:
    return kalman_filter(model, y, loglik_burn).loglik


def loglik_fast(model: StateSpace, y, loglik_burn: int | None = None) -> float:
    """Likelihood only, lean loop for time-invariant systems with a scalar observation (same value as
    :func:`loglik` up to rounding; falls back to the full filter otherwise)."""
    tv = any(M.ndim == nd + 1 for M, nd in ((model.Z, 2), (model.H, 2), (model.T, 2), (model.Q, 2), (model.R, 2), (model.c, 1), (model.d, 1)))
    if tv or model.p != 1:
        return kalman_filter(model, y, loglik_burn).loglik
    burn = model.n_diffuse if loglik_burn is None else loglik_burn
    z, h, d0 = model.Z[0], float(model.H[0, 0]), float(model.d[0])
    T, c, RQR = model.T, model.c, model.R @ model.Q @ model.R.T
    a, P, ll, seen = model.a1.copy(), model.P1.copy(), 0.0, 0
    for yt in np.asarray(y, float).ravel().tolist():
        if yt == yt:
            PZ = P @ z
            f = float(z @ PZ) + h
            if f <= 0.0:
                return -1e10
            v = yt - float(z @ a) - d0
            if seen >= burn:
                ll -= 0.5 * (LOG2PI + math.log(f) + v * v / f)
            seen += 1
            Kg = PZ / f
            a = a + Kg * v
            IKZ = np.eye(P.shape[0]) - np.outer(Kg, z)
            P = IKZ @ P @ IKZ.T + h * np.outer(Kg, Kg)
            P = 0.5 * (P + P.T)
        a = T @ a + c
        P = T @ P @ T.T + RQR
        P = 0.5 * (P + P.T)
    return ll


def forecast(model: StateSpace, fr: FilterResult, steps: int, level: float = 0.95) -> dict:
    """h-step-ahead forecasts of y beyond the sample, with Gaussian prediction intervals.

    The system matrices must be time-invariant (or provided for the forecast horizon)."""
    n = fr.a_filt.shape[0]
    model._check_len(n + steps)
    a, P = fr.a_pred[n].copy(), fr.P_pred[n].copy()
    mean = np.zeros((steps, model.p))
    var = np.zeros((steps, model.p))
    am = np.zeros((steps, model.m))
    for h in range(steps):
        t = n + h
        Zt, Ht, Tt = _at(model.Z, t, 2), _at(model.H, t, 2), _at(model.T, t, 2)
        Rt, Qt = _at(model.R, t, 2), _at(model.Q, t, 2)
        mean[h] = Zt @ a + _at(model.d, t, 1)
        var[h] = np.diag(Zt @ P @ Zt.T + Ht)
        am[h] = a
        a = Tt @ a + _at(model.c, t, 1)
        P = Tt @ P @ Tt.T + Rt @ Qt @ Rt.T
    z = stats.norm.ppf(0.5 + level / 2)
    sd = np.sqrt(var)
    return {"mean": mean, "var": var, "lower": mean - z * sd, "upper": mean + z * sd, "state": am}


def simulate(model: StateSpace, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Simulate (y, a) of length n from the model (initial state drawn from N(a1, P1))."""
    model._check_len(n)
    m, p = model.m, model.p
    a = model.a1 + _psd_sqrt(model.P1) @ rng.standard_normal(m)
    y = np.zeros((n, p))
    A = np.zeros((n, m))
    for t in range(n):
        Zt, Ht, Tt = _at(model.Z, t, 2), _at(model.H, t, 2), _at(model.T, t, 2)
        Rt, Qt = _at(model.R, t, 2), _at(model.Q, t, 2)
        A[t] = a
        y[t] = Zt @ a + _at(model.d, t, 1) + _psd_sqrt(Ht) @ rng.standard_normal(p)
        a = Tt @ a + _at(model.c, t, 1) + Rt @ (_psd_sqrt(Qt) @ rng.standard_normal(Qt.shape[0]))
    return y, A


def simulation_smoother(model: StateSpace, y, nsim: int, rng: np.random.Generator) -> np.ndarray:
    """Draws from p(a_{1:n} | y) by the Durbin-Koopman (2002) mean-correction method. Returns (nsim, n, m).

    a~ = a+ - E[a | y+] + E[a | y], where (a+, y+) is an unconditional draw given the same missing pattern."""
    y = _prep_y(y, model.p)
    mask = np.isnan(y)
    a_hat = kalman_smoother(model, y).a
    out = np.zeros((nsim, y.shape[0], model.m))
    for i in range(nsim):
        yp, ap = simulate(model, y.shape[0], rng)
        yp[mask] = np.nan
        out[i] = ap - kalman_smoother(model, yp).a + a_hat
    return out


def ljung_box(x, lags: int, ddof: int = 0) -> tuple[float, float]:
    """Ljung-Box Q(lags) statistic and chi-square p-value (df = lags - ddof); NaNs are dropped."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    n = x.size
    if lags <= ddof:
        raise ValueError(f"lags ({lags}) must be > ddof ({ddof})")
    if lags >= n:
        raise ValueError(f"lags ({lags}) must be < number of finite observations ({n})")
    x = x - x.mean()
    denom = float(x @ x)
    if denom <= 0.0:
        return float("nan"), float("nan")
    acf = np.array([x[k:] @ x[:-k] / denom for k in range(1, lags + 1)])
    q = n * (n + 2) * float(np.sum(acf**2 / (n - np.arange(1, lags + 1))))
    return q, float(stats.chi2.sf(q, lags - ddof))


# --------------------------------------------------------------------------------------------------------------
# Parametric models and maximum likelihood
# --------------------------------------------------------------------------------------------------------------


def pacf_to_ar(u: np.ndarray) -> np.ndarray:
    """Map unconstrained u to stationary AR coefficients (Monahan 1984): partial autocorrelations tanh(u)."""
    k = np.tanh(np.asarray(u, float))
    phi = np.zeros(0)
    for j, kj in enumerate(k):
        phi = np.concatenate([phi - kj * phi[::-1], [kj]]) if j else np.array([kj])
    return phi


def ar_to_pacf(phi: np.ndarray) -> np.ndarray:
    """Inverse of :func:`pacf_to_ar` (arctanh of the partial autocorrelations, Levinson backward recursion)."""
    phi = np.array(phi, float)
    p = phi.size
    k = np.zeros(p)
    for j in range(p - 1, -1, -1):
        k[j] = phi[j]
        if abs(k[j]) >= 1:
            raise ValueError("AR polynomial is not stationary")
        if j:
            phi = (phi[:j] + k[j] * phi[:j][::-1]) / (1 - k[j] ** 2)
    return np.arctanh(k)


def _scalar_loglik(y, phi: float, c: float, d: float, h: float, q: float, a1: float, p1: float, burn: int) -> float:
    """Fast univariate-state Kalman likelihood (pure-float loop): a' = phi a + c + eta, y = a + d + eps."""
    a, p, ll, seen = a1, p1, 0.0, 0
    for yt in y:
        if yt == yt:
            v = yt - a - d
            f = p + h
            if f <= 0.0:
                return -1e10
            if seen >= burn:
                ll -= 0.5 * (LOG2PI + math.log(f) + v * v / f)
            seen += 1
            af = a + p / f * v
            pf = p * h / f
        else:
            af, pf = a, p
        a = phi * af + c
        p = phi * phi * pf + q
    return ll


class ParametricSSM:
    """Base: a state-space family indexed by natural parameters, with an unconstrained reparametrisation."""

    names: tuple[str, ...] = ()
    kappa = 1e6

    def build(self, theta: np.ndarray) -> StateSpace:  # pragma: no cover
        raise NotImplementedError

    def constrain(self, u: np.ndarray) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def unconstrain(self, theta: np.ndarray) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def start_values(self, y: np.ndarray) -> list[np.ndarray]:  # pragma: no cover
        raise NotImplementedError

    def loglik(self, theta: np.ndarray, y: np.ndarray) -> float:
        return loglik_fast(self.build(theta), y)


class LocalLevel(ParametricSSM):
    """y_t = mu_t + eps, mu_{t+1} = mu_t + eta. theta = (sigma2_eps, sigma2_eta). Diffuse initial level."""

    names = ("sigma2_eps", "sigma2_eta")

    def build(self, theta):
        return StateSpace([[1.0]], [[theta[0]]], [[1.0]], [[theta[1]]], [0.0], [[self.kappa]], n_diffuse=1)

    def constrain(self, u):
        return np.exp(u)

    def unconstrain(self, theta):
        return np.log(theta)

    def start_values(self, y):
        y = np.asarray(y, float).ravel()
        v = np.nanvar(np.diff(y))
        return [np.array([v / 2, v / 4]), np.array([v / 4, v / 2]), np.array([v / 3, v / 10])]

    def loglik(self, theta, y):
        return _scalar_loglik(np.asarray(y, float).ravel().tolist(), 1.0, 0.0, 0.0, theta[0], theta[1], 0.0, self.kappa, 1)


class AR1Noise(ParametricSSM):
    """y_t = x_t + eps_t, x_{t+1} - mu = phi (x_t - mu) + eta. theta = (phi, sigma2_eta, sigma2_eps, mu).
    Stationary initial state N(mu, sigma2_eta/(1-phi^2))."""

    names = ("phi", "sigma2_eta", "sigma2_eps", "mu")

    def build(self, theta):
        phi, s2e, s2n, mu = theta
        return StateSpace(
            [[1.0]], [[s2n]], [[phi]], [[s2e]], [mu], [[s2e / (1 - phi**2)]], c=[mu * (1 - phi)]
        )

    def constrain(self, u):
        return np.array([np.tanh(u[0]), np.exp(u[1]), np.exp(u[2]), u[3]])

    def unconstrain(self, theta):
        return np.array([np.arctanh(theta[0]), np.log(theta[1]), np.log(theta[2]), theta[3]])

    def start_values(self, y):
        y = np.asarray(y, float).ravel()
        v, mu = np.nanvar(y), np.nanmean(y)
        return [np.array([0.7, v * 0.3, v * 0.3, mu]), np.array([0.3, v * 0.5, v * 0.2, mu]), np.array([0.9, v * 0.1, v * 0.5, mu])]

    def loglik(self, theta, y):
        phi, s2e, s2n, mu = theta
        return _scalar_loglik(np.asarray(y, float).ravel().tolist(), phi, mu * (1 - phi), 0.0, s2n, s2e, mu, s2e / (1 - phi**2), 0)


class LocalLinearTrend(ParametricSSM):
    """y = mu + eps; mu' = mu + beta + eta; beta' = beta + zeta. theta = (s2_eps, s2_level, s2_slope)."""

    names = ("sigma2_eps", "sigma2_level", "sigma2_slope")

    def build(self, theta):
        T = np.array([[1.0, 1.0], [0.0, 1.0]])
        return StateSpace(
            [[1.0, 0.0]], [[theta[0]]], T, np.diag([theta[1], theta[2]]), [0.0, 0.0], np.zeros((2, 2)), n_diffuse=2
        ).with_diffuse([0, 1], self.kappa)

    def constrain(self, u):
        return np.exp(u)

    def unconstrain(self, theta):
        return np.log(np.maximum(theta, 1e-10))

    def start_values(self, y):
        y = np.asarray(y, float).ravel()
        if y.size < 3:
            raise ValueError("LocalLinearTrend requires at least 3 observations")
        d2 = np.diff(y, 2)
        if not np.any(np.isfinite(d2)):
            raise ValueError("LocalLinearTrend requires at least one finite second difference")
        v = float(np.nanvar(d2))
        return [np.array([v / 3, v / 3, v / 30]), np.array([v / 10, v / 2, v / 100])]


class ARMA(ParametricSSM):
    """ARMA(p, q) with mean, exact Gaussian likelihood via Harvey's state-space form.
    theta = (phi_1..phi_p, theta_1..theta_q, sigma2, mu). Stationary and invertible via PACF maps."""

    def __init__(self, p: int, q: int):
        self.p, self.q = p, q
        self.names = tuple([f"ar{i + 1}" for i in range(p)] + [f"ma{i + 1}" for i in range(q)] + ["sigma2", "mean"])

    def build(self, theta):
        p, q = self.p, self.q
        phi, th, s2, mu = theta[:p], theta[p : p + q], theta[p + q], theta[p + q + 1]
        r = max(p, q + 1)
        T = np.zeros((r, r))
        T[:p, 0] = phi
        if r > 1:
            T[np.arange(r - 1), np.arange(1, r)] = 1.0
        R = np.zeros((r, 1))
        R[0, 0] = 1.0
        R[1 : q + 1, 0] = th
        Q = np.array([[s2]])
        P1 = linalg.solve_discrete_lyapunov(T, R @ Q @ R.T)
        Z = np.zeros((1, r))
        Z[0, 0] = 1.0
        return StateSpace(Z, [[0.0]], T, Q, np.zeros(r), P1, R=R, d=[mu])

    def constrain(self, u):
        p, q = self.p, self.q
        phi = pacf_to_ar(u[:p]) if p else np.zeros(0)
        th = -pacf_to_ar(u[p : p + q]) if q else np.zeros(0)  # invertible MA: roots of 1 + th(z) outside unit circle
        return np.concatenate([phi, th, [np.exp(u[p + q])], [u[p + q + 1]]])

    def unconstrain(self, theta):
        p, q = self.p, self.q
        a = ar_to_pacf(theta[:p]) if p else np.zeros(0)
        b = ar_to_pacf(-np.asarray(theta[p : p + q])) if q else np.zeros(0)
        return np.concatenate([a, b, [np.log(theta[p + q])], [theta[p + q + 1]]])

    def start_values(self, y):
        y = np.asarray(y, float).ravel()
        v, mu = np.nanvar(y), np.nanmean(y)
        p, q = self.p, self.q
        return [
            np.concatenate([np.full(p, 0.3 / max(p, 1)), np.full(q, 0.1), [v * 0.7], [mu]]),
            np.concatenate([np.full(p, 0.6 / max(p, 1)), np.full(q, -0.2), [v * 0.5], [mu]]),
        ]


class TrendCycle(ParametricSSM):
    """Unobserved-components trend + AR(2) cycle: y = mu + c.
    mu' = mu + beta + eta; beta' = beta + zeta (``slope_var=False`` fixes sigma_zeta = 0: random walk with drift);
    c' = phi1 c + phi2 c_{-1} + kappa. theta = (s_eta, [s_zeta], phi1, phi2, s_kappa) as *variances* for s_*.
    The cycle is stationary; level and slope are diffuse. Known to be weakly identified (see module notes)."""

    def __init__(self, slope_var: bool = True, irregular: bool = False):
        self.slope_var, self.irregular = slope_var, irregular
        nm = ["s2_level"] + (["s2_slope"] if slope_var else []) + ["phi1", "phi2", "s2_cycle"] + (["s2_irregular"] if irregular else [])
        self.names = tuple(nm)

    def _unpack(self, th):
        i = 0
        s_lev = th[i]
        i += 1
        s_sl = 0.0
        if self.slope_var:
            s_sl = th[i]
            i += 1
        phi = th[i : i + 2]
        s_cy = th[i + 2]
        s_irr = th[i + 3] if self.irregular else 0.0
        return s_lev, s_sl, phi, s_cy, s_irr

    def build(self, theta):
        s_lev, s_sl, phi, s_cy, s_irr = self._unpack(theta)
        T = np.zeros((4, 4))
        T[0, 0] = T[0, 1] = T[1, 1] = 1.0
        T[2, 2], T[2, 3], T[3, 2] = phi[0], phi[1], 1.0
        R = np.zeros((4, 3))
        R[0, 0], R[1, 1], R[2, 2] = 1.0, 1.0, 1.0
        Q = np.diag([s_lev, s_sl, s_cy])
        Tc = T[2:, 2:]
        Rc = np.array([[1.0], [0.0]])
        Pc = linalg.solve_discrete_lyapunov(Tc, Rc @ np.array([[s_cy]]) @ Rc.T)
        P1 = np.zeros((4, 4))
        P1[2:, 2:] = Pc
        ss = StateSpace([[1.0, 0.0, 1.0, 0.0]], [[s_irr]], T, Q, np.zeros(4), P1, R=R)
        return ss.with_diffuse([0, 1], self.kappa)

    def constrain(self, u):
        k = 1 + int(self.slope_var)
        out = list(np.exp(u[:k]))
        out += list(pacf_to_ar(u[k : k + 2]))
        out.append(np.exp(u[k + 2]))
        if self.irregular:
            out.append(np.exp(u[k + 3]))
        return np.array(out)

    def unconstrain(self, theta):
        k = 1 + int(self.slope_var)
        out = list(np.log(np.maximum(theta[:k], 1e-10)))
        out += list(ar_to_pacf(theta[k : k + 2]))
        out.append(np.log(theta[k + 2]))
        if self.irregular:
            out.append(np.log(theta[k + 3]))
        return np.array(out)

    def start_values(self, y):
        y = np.asarray(y, float).ravel()
        v = np.nanvar(np.diff(y))
        base = []
        for lev, cyc, ph in ((0.2, 0.5, (1.3, -0.45)), (0.05, 0.8, (0.8, -0.1)), (0.5, 0.3, (1.0, -0.2))):
            th = [v * lev] + ([v * lev * 0.01] if self.slope_var else []) + list(ph) + [v * cyc]
            if self.irregular:
                th.append(v * 0.05)
            base.append(np.array(th))
        return base


@dataclass
class MLEResult:
    model: ParametricSSM
    theta: np.ndarray
    se: np.ndarray
    loglik: float
    converged: bool
    n_obs: int
    hessian_ok: bool

    @property
    def params(self) -> dict:
        return dict(zip(self.model.names, self.theta.tolist(), strict=True))

    @property
    def ssm(self) -> StateSpace:
        return self.model.build(self.theta)

    @property
    def aic(self) -> float:
        return -2 * self.loglik + 2 * len(self.theta)

    @property
    def bic(self) -> float:
        return -2 * self.loglik + len(self.theta) * math.log(self.n_obs)


def _num_hessian(f: Callable[[np.ndarray], float], x: np.ndarray, h: float = 1e-4) -> np.ndarray:
    k = x.size
    H = np.zeros((k, k))
    hs = h * np.maximum(np.abs(x), 1.0)
    f0 = f(x)
    for i in range(k):
        for j in range(i, k):
            ei = np.zeros(k)
            ej = np.zeros(k)
            ei[i], ej[j] = hs[i], hs[j]
            if i == j:
                H[i, i] = (f(x + ei) - 2 * f0 + f(x - ei)) / hs[i] ** 2
            else:
                H[i, j] = H[j, i] = (f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)) / (4 * hs[i] * hs[j])
    return H


def fit_mle(model: ParametricSSM, y, starts: list[np.ndarray] | None = None, se: bool = True, maxiter: int = 200) -> MLEResult:
    """Maximum likelihood over several starting points (BFGS on the unconstrained scale, central
    differences). Standard errors: inverse numerical Hessian of the log-likelihood in the unconstrained parametrisation,
    mapped to natural parameters by the delta method (numerical Jacobian). Multiple starts guard against local optima
    but do not prove a global optimum.

    The variance ``kappa`` of diffuse initial states is relative to the data: it is multiplied by
    max(s^2, s max|y|), s^2 = var(diff y), so that a high level or large units do not make the prior informative.
    The returned ``model`` carries that value."""
    y = np.asarray(y, float)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y[:, 0]
    starts = starts if starts is not None else model.start_values(y)
    if y.ndim == 1 and np.sum(np.isfinite(np.diff(y))) > 1:
        s = float(np.nanstd(np.diff(y)))
        if s > 0:
            model = copy.copy(model)
            model.kappa = model.kappa * max(s * s, s * float(np.nanmax(np.abs(y))))

    def nll(u):
        try:
            th = model.constrain(u)
            val = -model.loglik(th, y)
        except (ValueError, np.linalg.LinAlgError, OverflowError, FloatingPointError):
            return 1e10
        return val if np.isfinite(val) else 1e10

    def grad(u):
        # Rounding noise in the log-likelihood grows with kappa (about 1e-7 at 1e9): the default forward step of 1e-8 then
        # returns noise and BFGS stops early. Central differences with a wide step keep the error near 1e-4.
        g = np.zeros(u.size)
        for i in range(u.size):
            e = np.zeros(u.size)
            e[i] = 1e-3 * max(1.0, abs(u[i]))
            g[i] = (nll(u + e) - nll(u - e)) / (2 * e[i])
        return g

    best = None
    for s in starts:
        try:
            u0 = model.unconstrain(np.asarray(s, float))
        except ValueError:
            continue
        r = optimize.minimize(nll, u0, jac=grad, method="BFGS", options={"maxiter": maxiter, "gtol": 1e-4})
        if best is None or r.fun < best.fun:
            best = r
    if best is None:
        raise ValueError("no valid starting values")
    u = best.x
    theta = model.constrain(u)
    ses = np.full(theta.size, np.nan)
    ok = False
    if se:
        try:
            Hs = _num_hessian(nll, u)
            Hs_sym = 0.5 * (Hs + Hs.T)
            if np.all(np.isfinite(Hs_sym)) and np.linalg.eigvalsh(Hs_sym).min() > 0.0:
                cov_u = np.linalg.inv(Hs_sym)
                J = np.zeros((theta.size, u.size))
                for i in range(u.size):
                    e = np.zeros(u.size)
                    e[i] = 1e-6 * max(1.0, abs(u[i]))
                    J[:, i] = (model.constrain(u + e) - model.constrain(u - e)) / (2 * e[i])
                cov = J @ cov_u @ J.T
                d = np.diag(cov)
                if np.all(d > 0) and np.all(np.isfinite(d)):
                    ses = np.sqrt(d)
                    ok = True
        except (np.linalg.LinAlgError, ValueError):
            pass
    n_obs = int(np.sum(~np.isnan(y)))
    return MLEResult(model, theta, ses, -float(best.fun), bool(best.success), n_obs, ok)
