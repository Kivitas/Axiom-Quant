"""Black-Scholes closed forms used as validation references."""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr

_SQ2PI = np.sqrt(2.0 * np.pi)


def _phi(x):
    return np.exp(-0.5 * x * x) / _SQ2PI


def _validate(S, K, sigma, T):
    S_a, K_a, sig_a, T_a = np.asarray(S, float), np.asarray(K, float), np.asarray(sigma, float), np.asarray(T, float)
    if np.any(S_a <= 0) or np.any(K_a <= 0) or np.any(sig_a < 0) or np.any(T_a < 0):
        raise ValueError("require S > 0, K > 0, sigma >= 0, T >= 0")


def _maybe_scalar(val, is_scalar: bool):
    return float(val) if is_scalar else val


def _check_kind(kind: str) -> str:
    k = kind.lower()
    if k not in ("call", "put"):
        raise ValueError("kind must be 'call' or 'put'")
    return k


def d1d2(S, K, r, sigma, T, q: float = 0.0):
    _validate(S, K, sigma, T)
    is_sc = all(np.ndim(v) == 0 for v in (S, K, r, sigma, T, q))
    S_a, K_a, r_a, sig_a, T_a, q_a = np.broadcast_arrays(
        np.asarray(S, float),
        np.asarray(K, float),
        np.asarray(r, float),
        np.asarray(sigma, float),
        np.asarray(T, float),
        np.asarray(q, float),
    )
    sd = sig_a * np.sqrt(T_a)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(S_a / K_a) + (r_a - q_a + 0.5 * sig_a**2) * T_a) / sd
    d2 = d1 - sd
    deg = sd == 0.0
    if np.any(deg):
        log_m = np.log(S_a / K_a) + (r_a - q_a) * T_a
        lim = np.where(log_m > 0.0, np.inf, np.where(log_m < 0.0, -np.inf, 0.0))
        d1 = np.where(deg, lim, d1)
        d2 = np.where(deg, lim, d2)
    if is_sc:
        return float(d1), float(d2)
    return d1, d2


def call(S, K, r, sigma, T, q: float = 0.0):
    _validate(S, K, sigma, T)
    is_sc = all(np.ndim(v) == 0 for v in (S, K, r, sigma, T, q))
    S_a, K_a, r_a, sig_a, T_a, q_a = np.broadcast_arrays(
        np.asarray(S, float),
        np.asarray(K, float),
        np.asarray(r, float),
        np.asarray(sigma, float),
        np.asarray(T, float),
        np.asarray(q, float),
    )
    sd = sig_a * np.sqrt(T_a)
    disc_r = np.exp(-r_a * T_a)
    disc_q = np.exp(-q_a * T_a)
    out = np.array(np.maximum(S_a * disc_q - K_a * disc_r, 0.0), dtype=float, copy=True)
    pos = sd > 0.0
    if np.any(pos):
        d1, d2 = d1d2(S_a[pos], K_a[pos], r_a[pos], sig_a[pos], T_a[pos], q=q_a[pos])
        out[pos] = S_a[pos] * disc_q[pos] * ndtr(d1) - K_a[pos] * disc_r[pos] * ndtr(d2)
    return _maybe_scalar(out, is_sc)


def put(S, K, r, sigma, T, q: float = 0.0):
    is_sc = all(np.ndim(v) == 0 for v in (S, K, r, sigma, T, q))
    r_a, T_a, q_a = np.asarray(r, float), np.asarray(T, float), np.asarray(q, float)
    out = call(S, K, r, sigma, T, q=q) - S * np.exp(-q_a * T_a) + K * np.exp(-r_a * T_a)
    return _maybe_scalar(out, is_sc)


def call_delta(S, K, r, sigma, T, q: float = 0.0):
    is_sc = all(np.ndim(v) == 0 for v in (S, K, r, sigma, T, q))
    d1 = d1d2(S, K, r, sigma, T, q=q)[0]
    disc_q = np.exp(-np.asarray(q, float) * np.asarray(T, float))
    return _maybe_scalar(disc_q * ndtr(d1), is_sc)


def put_delta(S, K, r, sigma, T, q: float = 0.0):
    is_sc = all(np.ndim(v) == 0 for v in (S, K, r, sigma, T, q))
    d1 = d1d2(S, K, r, sigma, T, q=q)[0]
    disc_q = np.exp(-np.asarray(q, float) * np.asarray(T, float))
    return _maybe_scalar(-disc_q * ndtr(-d1), is_sc)


def call_gamma(S, K, r, sigma, T, q: float = 0.0):
    _validate(S, K, sigma, T)
    is_sc = all(np.ndim(v) == 0 for v in (S, K, r, sigma, T, q))
    S_a, K_a, r_a, sig_a, T_a, q_a = np.broadcast_arrays(
        np.asarray(S, float),
        np.asarray(K, float),
        np.asarray(r, float),
        np.asarray(sigma, float),
        np.asarray(T, float),
        np.asarray(q, float),
    )
    sd = sig_a * np.sqrt(T_a)
    k_eff = K_a * np.exp(-(r_a - q_a) * T_a)
    out = np.array(np.where(np.isclose(S_a, k_eff, rtol=0.0, atol=0.0), np.inf, 0.0), dtype=float, copy=True)
    pos = sd > 0.0
    if np.any(pos):
        d1 = d1d2(S_a[pos], K_a[pos], r_a[pos], sig_a[pos], T_a[pos], q=q_a[pos])[0]
        out[pos] = np.exp(-q_a[pos] * T_a[pos]) * _phi(d1) / (S_a[pos] * sd[pos])
    return _maybe_scalar(out, is_sc)


def call_vega(S, K, r, sigma, T, q: float = 0.0):
    _validate(S, K, sigma, T)
    is_sc = all(np.ndim(v) == 0 for v in (S, K, r, sigma, T, q))
    S_a, K_a, r_a, sig_a, T_a, q_a = np.broadcast_arrays(
        np.asarray(S, float),
        np.asarray(K, float),
        np.asarray(r, float),
        np.asarray(sigma, float),
        np.asarray(T, float),
        np.asarray(q, float),
    )
    sd = sig_a * np.sqrt(T_a)
    out = np.zeros(S_a.shape, dtype=float)
    pos = sd > 0.0
    if np.any(pos):
        d1 = d1d2(S_a[pos], K_a[pos], r_a[pos], sig_a[pos], T_a[pos], q=q_a[pos])[0]
        out[pos] = S_a[pos] * np.exp(-q_a[pos] * T_a[pos]) * _phi(d1) * np.sqrt(T_a[pos])
    return _maybe_scalar(out, is_sc)


def theta(S, K, r, sigma, T, kind: str = "call", q: float = 0.0):
    """Calendar theta dV/dt = -dV/dT (per unit year)."""
    k = _check_kind(kind)
    _validate(S, K, sigma, T)
    is_sc = all(np.ndim(v) == 0 for v in (S, K, r, sigma, T, q))
    S_a, K_a, r_a, sig_a, T_a, q_a = np.broadcast_arrays(
        np.asarray(S, float),
        np.asarray(K, float),
        np.asarray(r, float),
        np.asarray(sigma, float),
        np.asarray(T, float),
        np.asarray(q, float),
    )
    disc_r = np.exp(-r_a * T_a)
    disc_q = np.exp(-q_a * T_a)
    sd = sig_a * np.sqrt(T_a)
    out = np.zeros(S_a.shape, dtype=float)
    pos = sd > 0.0
    if np.any(pos):
        d1, d2 = d1d2(S_a[pos], K_a[pos], r_a[pos], sig_a[pos], T_a[pos], q=q_a[pos])
        decay = -S_a[pos] * disc_q[pos] * _phi(d1) * sig_a[pos] / (2.0 * np.sqrt(T_a[pos]))
        if k == "call":
            out[pos] = decay + q_a[pos] * S_a[pos] * disc_q[pos] * ndtr(d1) - r_a[pos] * K_a[pos] * disc_r[pos] * ndtr(d2)
        else:
            out[pos] = decay - q_a[pos] * S_a[pos] * disc_q[pos] * ndtr(-d1) + r_a[pos] * K_a[pos] * disc_r[pos] * ndtr(-d2)
    deg = ~pos
    if np.any(deg):
        log_m = np.log(S_a[deg] / K_a[deg]) + (r_a[deg] - q_a[deg]) * T_a[deg]
        if k == "call":
            out[deg] = np.where(log_m > 0.0, q_a[deg] * S_a[deg] * disc_q[deg] - r_a[deg] * K_a[deg] * disc_r[deg], 0.0)
        else:
            out[deg] = np.where(log_m < 0.0, r_a[deg] * K_a[deg] * disc_r[deg] - q_a[deg] * S_a[deg] * disc_q[deg], 0.0)
    return _maybe_scalar(out, is_sc)


def rho(S, K, r, sigma, T, kind: str = "call", q: float = 0.0):
    """Interest-rate sensitivity dV/dr."""
    k = _check_kind(kind)
    _validate(S, K, sigma, T)
    is_sc = all(np.ndim(v) == 0 for v in (S, K, r, sigma, T, q))
    S_a, K_a, r_a, sig_a, T_a, q_a = np.broadcast_arrays(
        np.asarray(S, float),
        np.asarray(K, float),
        np.asarray(r, float),
        np.asarray(sigma, float),
        np.asarray(T, float),
        np.asarray(q, float),
    )
    d2 = d1d2(S_a, K_a, r_a, sig_a, T_a, q=q_a)[1]
    disc_r = np.exp(-r_a * T_a)
    if k == "call":
        out = K_a * T_a * disc_r * ndtr(d2)
    else:
        out = -K_a * T_a * disc_r * ndtr(-d2)
    return _maybe_scalar(out, is_sc)


def vanna(S, K, r, sigma, T, q: float = 0.0):
    """Cross-sensitivity d^2 V / (dS dsigma) = dDelta/dsigma = dVega/dS (same for call and put)."""
    _validate(S, K, sigma, T)
    is_sc = all(np.ndim(v) == 0 for v in (S, K, r, sigma, T, q))
    S_a, K_a, r_a, sig_a, T_a, q_a = np.broadcast_arrays(
        np.asarray(S, float),
        np.asarray(K, float),
        np.asarray(r, float),
        np.asarray(sigma, float),
        np.asarray(T, float),
        np.asarray(q, float),
    )
    sd = sig_a * np.sqrt(T_a)
    out = np.zeros(S_a.shape, dtype=float)
    pos = sd > 0.0
    if np.any(pos):
        d1, d2 = d1d2(S_a[pos], K_a[pos], r_a[pos], sig_a[pos], T_a[pos], q=q_a[pos])
        out[pos] = -np.exp(-q_a[pos] * T_a[pos]) * _phi(d1) * d2 / sig_a[pos]
    return _maybe_scalar(out, is_sc)


def volga(S, K, r, sigma, T, q: float = 0.0):
    """Vega convexity (vomma) d^2 V / dsigma^2 (same for call and put)."""
    _validate(S, K, sigma, T)
    is_sc = all(np.ndim(v) == 0 for v in (S, K, r, sigma, T, q))
    S_a, K_a, r_a, sig_a, T_a, q_a = np.broadcast_arrays(
        np.asarray(S, float),
        np.asarray(K, float),
        np.asarray(r, float),
        np.asarray(sigma, float),
        np.asarray(T, float),
        np.asarray(q, float),
    )
    sd = sig_a * np.sqrt(T_a)
    out = np.zeros(S_a.shape, dtype=float)
    pos = sd > 0.0
    if np.any(pos):
        d1, d2 = d1d2(S_a[pos], K_a[pos], r_a[pos], sig_a[pos], T_a[pos], q=q_a[pos])
        v = S_a[pos] * np.exp(-q_a[pos] * T_a[pos]) * _phi(d1) * np.sqrt(T_a[pos])
        out[pos] = v * d1 * d2 / sig_a[pos]
    return _maybe_scalar(out, is_sc)


def charm(S, K, r, sigma, T, kind: str = "call", q: float = 0.0):
    """Delta decay dDelta/dt = -dDelta/dT (per unit year)."""
    k = _check_kind(kind)
    _validate(S, K, sigma, T)
    is_sc = all(np.ndim(v) == 0 for v in (S, K, r, sigma, T, q))
    S_a, K_a, r_a, sig_a, T_a, q_a = np.broadcast_arrays(
        np.asarray(S, float),
        np.asarray(K, float),
        np.asarray(r, float),
        np.asarray(sigma, float),
        np.asarray(T, float),
        np.asarray(q, float),
    )
    sd = sig_a * np.sqrt(T_a)
    disc_q = np.exp(-q_a * T_a)
    out = np.zeros(S_a.shape, dtype=float)
    pos = sd > 0.0
    if np.any(pos):
        d1, d2 = d1d2(S_a[pos], K_a[pos], r_a[pos], sig_a[pos], T_a[pos], q=q_a[pos])
        common = -disc_q[pos] * _phi(d1) * (2.0 * (r_a[pos] - q_a[pos]) * T_a[pos] - d2 * sd[pos]) / (2.0 * T_a[pos] * sd[pos])
        if k == "call":
            out[pos] = q_a[pos] * disc_q[pos] * ndtr(d1) + common
        else:
            out[pos] = -q_a[pos] * disc_q[pos] * ndtr(-d1) + common
    deg = ~pos
    if np.any(deg):
        log_m = np.log(S_a[deg] / K_a[deg]) + (r_a[deg] - q_a[deg]) * T_a[deg]
        if k == "call":
            out[deg] = np.where(log_m > 0.0, q_a[deg] * disc_q[deg], 0.0)
        else:
            out[deg] = np.where(log_m < 0.0, -q_a[deg] * disc_q[deg], 0.0)
    return _maybe_scalar(out, is_sc)


def implied_vol(
    price: float,
    S: float,
    K: float,
    r: float,
    T: float,
    kind: str = "call",
    q: float = 0.0,
    tol: float = 1e-12,
    max_iter: int = 200,
) -> float:
    """Black-Scholes implied volatility via Brent's method with a Brenner-Subrahmanyam seed."""
    k = _check_kind(kind)
    price = float(price)
    S, K, r, T, q = float(S), float(K), float(r), float(T), float(q)
    if S <= 0.0 or K <= 0.0 or T < 0.0:
        raise ValueError("require S > 0, K > 0, T >= 0")
    disc_q = float(np.exp(-q * T))
    disc_r = float(np.exp(-r * T))
    if k == "call":
        lb = max(0.0, S * disc_q - K * disc_r)
        ub = S * disc_q
    else:
        lb = max(0.0, K * disc_r - S * disc_q)
        ub = K * disc_r
    if price < lb - 1e-12 or price >= ub - 1e-12:
        raise ValueError(f"price {price} violates no-arbitrage bounds [{lb}, {ub})")
    if abs(price - lb) <= 1e-14:
        return 0.0
    if T == 0.0:
        raise ValueError("cannot invert positive time value at T = 0")

    pricer = call if k == "call" else put

    def obj(sig: float) -> float:
        return float(pricer(S, K, r, sig, T, q=q)) - price

    # Brenner-Subrahmanyam (1988) initial guess (clamped to a positive, moderate range)
    bs_seed = float(np.sqrt(2.0 * np.pi / T) * price / (S * disc_q))
    seed = float(np.clip(bs_seed, 1e-4, 5.0))
    f_seed = obj(seed)
    if abs(f_seed) <= tol:
        return seed

    if f_seed > 0.0:
        hi = seed
        lo = seed * 0.5
        while lo > 1e-12 and obj(lo) > 0.0:
            hi = lo
            lo *= 0.25
        if obj(lo) > 0.0:
            lo = 0.0
    else:
        lo = seed
        hi = seed * 2.0
        while hi < 1e3 and obj(hi) < 0.0:
            lo = hi
            hi *= 2.0
        if obj(hi) < 0.0:
            raise ValueError("failed to bracket implied volatility below sigma=1000")

    return float(brentq(obj, lo, hi, xtol=tol, maxiter=max_iter))


# Cash-or-nothing digital call: pays 1 if S_T > K.
def digital_price(S, K, r, sigma, T, q: float = 0.0):
    _validate(S, K, sigma, T)
    is_sc = all(np.ndim(v) == 0 for v in (S, K, r, sigma, T, q))
    d2 = d1d2(S, K, r, sigma, T, q=q)[1]
    out = np.exp(-np.asarray(r, float) * np.asarray(T, float)) * ndtr(d2)
    return _maybe_scalar(out, is_sc)


def digital_delta(S, K, r, sigma, T, q: float = 0.0):
    _validate(S, K, sigma, T)
    is_sc = all(np.ndim(v) == 0 for v in (S, K, r, sigma, T, q))
    S_a, K_a, r_a, sig_a, T_a, q_a = np.broadcast_arrays(
        np.asarray(S, float),
        np.asarray(K, float),
        np.asarray(r, float),
        np.asarray(sigma, float),
        np.asarray(T, float),
        np.asarray(q, float),
    )
    sd = sig_a * np.sqrt(T_a)
    k_eff = K_a * np.exp(-(r_a - q_a) * T_a)
    out = np.array(np.where(np.isclose(S_a, k_eff, rtol=0.0, atol=0.0), np.inf, 0.0), dtype=float, copy=True)
    pos = sd > 0.0
    if np.any(pos):
        d2 = d1d2(S_a[pos], K_a[pos], r_a[pos], sig_a[pos], T_a[pos], q=q_a[pos])[1]
        out[pos] = np.exp(-r_a[pos] * T_a[pos]) * _phi(d2) / (S_a[pos] * sd[pos])
    return _maybe_scalar(out, is_sc)


def digital_gamma(S, K, r, sigma, T, q: float = 0.0):
    _validate(S, K, sigma, T)
    is_sc = all(np.ndim(v) == 0 for v in (S, K, r, sigma, T, q))
    S_a, K_a, r_a, sig_a, T_a, q_a = np.broadcast_arrays(
        np.asarray(S, float),
        np.asarray(K, float),
        np.asarray(r, float),
        np.asarray(sigma, float),
        np.asarray(T, float),
        np.asarray(q, float),
    )
    sd = sig_a * np.sqrt(T_a)
    k_eff = K_a * np.exp(-(r_a - q_a) * T_a)
    out = np.array(np.where(np.isclose(S_a, k_eff, rtol=0.0, atol=0.0), np.nan, 0.0), dtype=float, copy=True)
    pos = sd > 0.0
    if np.any(pos):
        d2 = d1d2(S_a[pos], K_a[pos], r_a[pos], sig_a[pos], T_a[pos], q=q_a[pos])[1]
        st = sd[pos]
        out[pos] = np.exp(-r_a[pos] * T_a[pos]) * _phi(d2) / (S_a[pos] * S_a[pos] * st) * (-d2 / st - 1.0)
    return _maybe_scalar(out, is_sc)


def digital_vega(S, K, r, sigma, T, q: float = 0.0):
    _validate(S, K, sigma, T)
    is_sc = all(np.ndim(v) == 0 for v in (S, K, r, sigma, T, q))
    S_a, K_a, r_a, sig_a, T_a, q_a = np.broadcast_arrays(
        np.asarray(S, float),
        np.asarray(K, float),
        np.asarray(r, float),
        np.asarray(sigma, float),
        np.asarray(T, float),
        np.asarray(q, float),
    )
    sd = sig_a * np.sqrt(T_a)
    out = np.zeros(S_a.shape, dtype=float)
    pos = sd > 0.0
    if np.any(pos):
        d2 = d1d2(S_a[pos], K_a[pos], r_a[pos], sig_a[pos], T_a[pos], q=q_a[pos])[1]
        out[pos] = -np.exp(-r_a[pos] * T_a[pos]) * _phi(d2) * (d2 / sig_a[pos] + np.sqrt(T_a[pos]))
    return _maybe_scalar(out, is_sc)
