"""SABR stochastic volatility model: Hagan (2002) implied volatility, shifted SABR, calibration, and MC.

Model (under forward measure):
    dF_t = alpha_t * (F_t + s)^beta * dW_1,t
    dalpha_t = nu * alpha_t * dW_2,t,   d<W_1, W_2>_t = rho * dt

Implements:
- Hagan et al. (2002) lognormal implied volatility formula (with exact ATM limit and shift s >= 0).
- Hagan et al. (2002) normal (Bachelier) implied volatility formula (safe for zero/negative forwards).
- Nonlinear least-squares calibration of (alpha, rho, nu) for fixed beta (and optional ATM-vol pinning).
- Correlated log-Euler / Euler Monte Carlo simulator for smile cross-validation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr


@dataclass(frozen=True)
class SABRParams:
    alpha: float
    beta: float
    rho: float
    nu: float
    shift: float = 0.0

    def __post_init__(self) -> None:
        if not self.alpha > 0:
            raise ValueError("alpha must be > 0")
        if not (0.0 <= self.beta <= 1.0):
            raise ValueError("beta must be in [0, 1]")
        if not (-1.0 < self.rho < 1.0):
            raise ValueError("rho must be strictly in (-1, 1)")
        if not self.nu >= 0:
            raise ValueError("nu must be >= 0")
        if self.shift < 0:
            raise ValueError("shift must be >= 0")


def _x_of_z(z: np.ndarray, rho: float) -> np.ndarray:
    """log((sqrt(1 - 2 rho z + z^2) + z - rho) / (1 - rho)), stable as z -> 0."""
    # For |z| < 1e-5, z / x(z) = 1 - 0.5*rho*z + (2 - 3*rho^2)/12 * z^2 + ...
    rad = np.sqrt(np.maximum(1.0 - 2.0 * rho * z + z * z, 0.0))
    num = rad + z - rho
    den = 1.0 - rho
    return np.log(np.maximum(num / den, 1e-300))


def _z_over_x(z: np.ndarray, rho: float) -> np.ndarray:
    small = np.abs(z) < 1e-5
    z_safe = np.where(small, 1.0, z)
    x = _x_of_z(z_safe, rho)
    series = 1.0 - 0.5 * rho * z + (2.0 - 3.0 * rho * rho) / 12.0 * z * z
    return np.where(small, series, z_safe / x)


def implied_vol_lognormal(F: float, K: np.ndarray | float, T: float, p: SABRParams) -> np.ndarray | float:
    """Hagan (2002) Black (lognormal) implied volatility for shifted SABR."""
    scalar = np.ndim(K) == 0
    K_arr = np.asarray(K, dtype=float)
    f = float(F) + p.shift
    k = K_arr + p.shift
    if T <= 0:
        raise ValueError("T must be > 0")
    if f <= 0 or np.any(k <= 0):
        raise ValueError("Shifted forward F + shift and strikes K + shift must be > 0")

    a, b, r, v = p.alpha, p.beta, p.rho, p.nu
    om_b = 1.0 - b
    fk = f * k
    fk_pow = fk ** (0.5 * om_b)
    log_fk = np.log(f / k)

    # Exact ATM limit (also used when |log(F/K)| is tiny to prevent 0/0)
    f_om = f**om_b
    atm_corr = 1.0 + (
        (om_b**2 / 24.0) * (a**2 / (f_om**2))
        + 0.25 * (r * b * v * a) / f_om
        + ((2.0 - 3.0 * r**2) / 24.0) * v**2
    ) * T
    vol_atm = (a / f_om) * atm_corr

    if v == 0.0:
        z_x = np.ones_like(k)
    else:
        z = (v / a) * fk_pow * log_fk
        z_x = _z_over_x(z, r)

    denom = fk_pow * (1.0 + (om_b**2 / 24.0) * log_fk**2 + (om_b**4 / 1920.0) * log_fk**4)
    corr = 1.0 + (
        (om_b**2 / 24.0) * (a**2 / (fk**om_b))
        + 0.25 * (r * b * v * a) / fk_pow
        + ((2.0 - 3.0 * r**2) / 24.0) * v**2
    ) * T
    vol = (a / denom) * z_x * corr
    out = np.where(np.abs(log_fk) < 1e-8, vol_atm, vol)
    _require_positive_vol(out)
    return float(out) if scalar else out


def _require_positive_vol(vol: np.ndarray) -> None:
    if not np.all(np.isfinite(vol) & (vol > 0.0)):
        raise ValueError("Hagan expansion gives a non-positive or non-finite volatility (outside its range: large nu^2 T)")


def implied_vol_normal(F: float, K: np.ndarray | float, T: float, p: SABRParams) -> np.ndarray | float:
    """Hagan (2002) normal (Bachelier) implied volatility for shifted SABR."""
    scalar = np.ndim(K) == 0
    K_arr = np.asarray(K, dtype=float)
    f = float(F) + p.shift
    k = K_arr + p.shift
    if T <= 0:
        raise ValueError("T must be > 0")
    if p.beta > 0 and (f <= 0 or np.any(k <= 0)):
        raise ValueError("Shifted forward and strikes must be > 0 when beta > 0")

    a, b, r, v = p.alpha, p.beta, p.rho, p.nu
    f_mid = 0.5 * (f + k)
    diff = f - k

    if b == 0.0:
        lead = np.full_like(k, a)
        zeta = diff
        corr = 1.0 + ((2.0 - 3.0 * r**2) / 24.0) * v**2 * T
    else:
        log_fk = np.log(f / k)
        zeta = log_fk if b == 1.0 else (f ** (1.0 - b) - k ** (1.0 - b)) / (1.0 - b)
        small = np.abs(diff) < 1e-8 * np.maximum(f, 1.0)
        zeta_safe = np.where(small, 1.0, zeta)
        # Exact Hagan (2002) leading term: alpha * (f - k) / int_k^f x^{-beta} dx
        lead = np.where(small, a * (f**b), a * diff / zeta_safe)
        g_pp = -b * (2.0 - b) / np.maximum(f_mid ** (2.0 - 2.0 * b), 1e-300)
        corr = 1.0 + (
            (g_pp / 24.0) * a**2 + 0.25 * (r * a * b * v) / (f_mid ** (1.0 - b)) + ((2.0 - 3.0 * r**2) / 24.0) * v**2
        ) * T

    if v == 0.0:
        z_x = np.ones_like(k)
    else:
        z = (v / a) * zeta
        z_x = _z_over_x(z, r)

    out = lead * z_x * corr
    _require_positive_vol(out)
    return float(out) if scalar else out


def bachelier_call(F: float, K: np.ndarray | float, T: float, sigma_n: np.ndarray | float, df: float = 1.0):
    """Undiscounted/discounted Bachelier (normal) call option price."""
    scalar = np.ndim(K) == 0 and np.ndim(sigma_n) == 0
    if T <= 0:
        val = df * np.maximum(F - np.asarray(K, float), 0.0)
        return float(val) if scalar else val
    sd = np.asarray(sigma_n, float) * np.sqrt(T)
    d = (F - np.asarray(K, float)) / np.where(sd > 0, sd, 1.0)
    pdf = np.exp(-0.5 * d * d) / np.sqrt(2.0 * np.pi)
    val = df * np.where(sd > 0, (F - np.asarray(K, float)) * ndtr(d) + sd * pdf, np.maximum(F - np.asarray(K, float), 0.0))
    return float(val) if scalar else val


def black76_call(F: float, K: np.ndarray | float, T: float, sigma: np.ndarray | float, df: float = 1.0):
    """Black-76 call price on forward F with discount factor df."""
    scalar = np.ndim(K) == 0 and np.ndim(sigma) == 0
    K_arr = np.asarray(K, float)
    s_arr = np.asarray(sigma, float)
    if T <= 0:
        val = df * np.maximum(F - K_arr, 0.0)
        return float(val) if scalar else val
    sd = s_arr * np.sqrt(T)
    sd_safe = np.where(sd > 0, sd, 1.0)
    d1 = (np.log(F / K_arr) + 0.5 * sd**2) / sd_safe
    d2 = d1 - sd_safe
    val = df * np.where(sd > 0, F * ndtr(d1) - K_arr * ndtr(d2), np.maximum(F - K_arr, 0.0))
    return float(val) if scalar else val


@dataclass(frozen=True)
class SABRCalibration:
    params: SABRParams
    rmse: float
    max_abs_error: float
    residuals: np.ndarray
    success: bool


def calibrate(
    F: float,
    strikes: np.ndarray,
    market_vols: np.ndarray,
    T: float,
    beta: float = 0.5,
    shift: float = 0.0,
    vol_type: str = "lognormal",
    weights: np.ndarray | None = None,
    x0: tuple[float, float, float] | None = None,
) -> SABRCalibration:
    """Calibrate (alpha, rho, nu) for fixed (beta, shift) to market implied volatilities."""
    K = np.asarray(strikes, dtype=float)
    mv = np.asarray(market_vols, dtype=float)
    if K.shape != mv.shape or K.size < 3:
        raise ValueError("strikes and market_vols must have identical shape with at least 3 points")
    if not (np.all(np.isfinite(K)) and np.all(np.isfinite(mv)) and np.all(mv > 0)):
        raise ValueError("strikes must be finite and market_vols must be finite and strictly positive")
    if vol_type not in ("lognormal", "normal"):
        raise ValueError("vol_type must be 'lognormal' or 'normal'")
    w = np.ones_like(mv) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != mv.shape or np.any(w < 0):
        raise ValueError("weights must match market_vols shape and be non-negative")
    sw = np.sqrt(w)

    fn = implied_vol_lognormal if vol_type == "lognormal" else implied_vol_normal
    if x0 is None:
        atm_idx = int(np.argmin(np.abs(K - F)))
        atm_v = max(float(mv[atm_idx]), 1e-4)
        f_sh = max(float(F) + shift, 1e-8)
        a0 = atm_v * (f_sh ** (1.0 - beta)) if vol_type == "lognormal" else atm_v / max(f_sh**beta, 1e-8)
        x0 = (max(a0, 1e-5), 0.0, 0.3)

    def resid(u):
        p = SABRParams(alpha=float(np.exp(u[0])), beta=beta, rho=float(np.tanh(u[1])), nu=float(np.exp(u[2])), shift=shift)
        try:
            model = np.asarray(fn(F, K, T, p), dtype=float)
        except Exception:
            return np.full_like(mv, 1e3)
        return sw * (model - mv)

    u0 = np.array([np.log(max(x0[0], 1e-8)), np.arctanh(np.clip(x0[1], -0.95, 0.95)), np.log(max(x0[2], 1e-6))])
    lo = np.array([-16.0, -3.0, -12.0])
    hi = np.array([8.0, 3.0, 4.0])
    res = least_squares(resid, np.clip(u0, lo + 1e-6, hi - 1e-6), bounds=(lo, hi), method="trf", ftol=1e-12, xtol=1e-12)
    p_hat = SABRParams(
        alpha=float(np.exp(res.x[0])),
        beta=beta,
        rho=float(np.tanh(res.x[1])),
        nu=float(np.exp(res.x[2])),
        shift=shift,
    )
    err = np.asarray(fn(F, K, T, p_hat), dtype=float) - mv
    return SABRCalibration(
        params=p_hat,
        rmse=float(np.sqrt(np.mean(err**2))),
        max_abs_error=float(np.max(np.abs(err))),
        residuals=err,
        success=bool(res.success),
    )


def mc_simulate_terminal(
    F0: float,
    T: float,
    p: SABRParams,
    n_paths: int,
    n_steps: int,
    rng: np.random.Generator,
    antithetic: bool = True,
) -> np.ndarray:
    """Euler-Maruyama (with exact lognormal vol step) simulation of terminal shifted SABR forward F_T."""
    if n_paths < 2 or n_steps < 1 or T <= 0:
        raise ValueError("Require n_paths >= 2, n_steps >= 1, T > 0")
    half = n_paths // 2 if antithetic else n_paths
    dt = T / n_steps
    sq = np.sqrt(dt)
    r_comp = np.sqrt(1.0 - p.rho**2)

    m = half * 2 if antithetic else half
    x = np.full(m, float(F0) + p.shift)
    alpha = np.full(m, p.alpha)
    drift_a = -0.5 * p.nu**2 * dt

    for _ in range(n_steps):
        z1 = rng.standard_normal(half)
        z2 = rng.standard_normal(half)
        if antithetic:
            z1 = np.concatenate([z1, -z1])
            z2 = np.concatenate([z2, -z2])
        w1 = z1
        w2 = p.rho * z1 + r_comp * z2
        if p.beta == 0.0:
            x = x + alpha * sq * w1
        elif p.beta == 1.0:
            x = x * np.exp(-0.5 * (alpha**2) * dt + alpha * sq * w1)
        else:
            xp = np.maximum(x, 0.0)
            x = np.maximum(xp + alpha * (xp**p.beta) * sq * w1, 0.0)
        alpha = alpha * np.exp(drift_a + p.nu * sq * w2)

    return x - p.shift
