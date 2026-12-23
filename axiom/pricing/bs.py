"""Black-Scholes closed forms used as validation references."""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr

_SQ2PI = np.sqrt(2.0 * np.pi)


def _phi(x):
    return np.exp(-0.5 * x * x) / _SQ2PI


def _validate(S, K, sigma, T, r=0.0, q=0.0):
    if not all(np.all(np.isfinite(np.asarray(v, float))) for v in (S, K, sigma, T, r, q)):
        raise ValueError("S, K, r, sigma, T, q must be finite")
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
    _validate(S, K, sigma, T, r, q)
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
    _validate(S, K, sigma, T, r, q)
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
    _validate(S, K, sigma, T, r, q)
    is_sc = all(np.ndim(v) == 0 for v in (S, K, r, sigma, T, q))
    S_a, K_a, r_a, sig_a, T_a, q_a = np.broadcast_arrays(*(np.asarray(v, float) for v in (S, K, r, sigma, T, q)))
    sd = sig_a * np.sqrt(T_a)
    disc_r = np.exp(-r_a * T_a)
    disc_q = np.exp(-q_a * T_a)
    out = np.array(np.maximum(K_a * disc_r - S_a * disc_q, 0.0), dtype=float, copy=True)
    pos = sd > 0.0
    if np.any(pos):  # direct formula: parity from the call loses all precision out of the money
        d1, d2 = d1d2(S_a[pos], K_a[pos], r_a[pos], sig_a[pos], T_a[pos], q=q_a[pos])
        out[pos] = K_a[pos] * disc_r[pos] * ndtr(-d2) - S_a[pos] * disc_q[pos] * ndtr(-d1)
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
    _validate(S, K, sigma, T, r, q)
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
    _validate(S, K, sigma, T, r, q)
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
    _validate(S, K, sigma, T, r, q)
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
    _validate(S, K, sigma, T, r, q)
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
    _validate(S, K, sigma, T, r, q)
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
    _validate(S, K, sigma, T, r, q)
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
    _validate(S, K, sigma, T, r, q)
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
    """Black-Scholes implied volatility (Brent on the out-of-the-money value).

    Raises ``ValueError`` when the price does not determine sigma to about 1e-7: it sits on a no-arbitrage bound, or the
    floating-point resolution of its time value divided by vega is too large.
    """
    k = _check_kind(kind)
    price = float(price)
    S, K, r, T, q = float(S), float(K), float(r), float(T), float(q)
    if not all(np.isfinite(v) for v in (price, S, K, r, T, q)):
        raise ValueError("price, S, K, r, T, q must be finite")
    if S <= 0.0 or K <= 0.0 or T < 0.0:
        raise ValueError("require S > 0, K > 0, T >= 0")
    fwd_s = S * float(np.exp(-q * T))
    pv_k = K * float(np.exp(-r * T))
    phi = 1.0 if k == "call" else -1.0
    lb = max(0.0, phi * (fwd_s - pv_k))
    ub = fwd_s if k == "call" else pv_k
    if price < lb - 1e-12 or price >= ub - 1e-12:
        raise ValueError(f"price {price} violates no-arbitrage bounds [{lb}, {ub})")
    target = price - lb  # parity: time value of an ITM option = price of the OTM one
    eps = float(np.finfo(float).eps)
    noise = 4.0 * eps * (price + (max(fwd_s, pv_k) if lb > 0.0 else 0.0))
    if target <= noise:
        raise ValueError(f"implied volatility is not identifiable: time value {target:.3g} is below float resolution")
    if T == 0.0:
        raise ValueError("cannot invert positive time value at T = 0")
    otm = -1.0 if fwd_s > pv_k else 1.0  # +1 call, -1 put
    log_m = float(np.log(S / K)) + (r - q) * T

    def value(sig: float) -> float:
        sd = sig * np.sqrt(T)
        d1 = log_m / sd + 0.5 * sd
        return float(otm * (fwd_s * ndtr(otm * d1) - pv_k * ndtr(otm * (d1 - sd))))

    def obj(sig: float) -> float:
        return float(np.log(max(value(sig), 1e-320)) - np.log(target))

    lo, hi = 1e-8, 1.0
    while hi < 1e3 and obj(hi) < 0.0:
        lo, hi = hi, hi * 2.0
    if obj(hi) < 0.0:
        raise ValueError("failed to bracket implied volatility below sigma=1000")
    if obj(lo) > 0.0:
        raise ValueError("implied volatility is below 1e-8 and cannot be resolved")
    sig = float(brentq(obj, lo, hi, xtol=min(tol, 1e-12), maxiter=max_iter))
    d1 = log_m / (sig * np.sqrt(T)) + 0.5 * sig * np.sqrt(T)
    vega = fwd_s * float(_phi(d1)) * np.sqrt(T)
    if not (abs(value(sig) - target) <= max(1e-6 * target, noise) and noise <= 1e-7 * vega):
        raise ValueError("implied volatility is not identifiable from this price at float precision")
    return sig


# Cash-or-nothing digital call: pays 1 if S_T > K.
def digital_price(S, K, r, sigma, T, q: float = 0.0):
    _validate(S, K, sigma, T, r, q)
    is_sc = all(np.ndim(v) == 0 for v in (S, K, r, sigma, T, q))
    d2 = d1d2(S, K, r, sigma, T, q=q)[1]
    out = np.exp(-np.asarray(r, float) * np.asarray(T, float)) * ndtr(d2)
    return _maybe_scalar(out, is_sc)


def digital_delta(S, K, r, sigma, T, q: float = 0.0):
    _validate(S, K, sigma, T, r, q)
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
    _validate(S, K, sigma, T, r, q)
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
    _validate(S, K, sigma, T, r, q)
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
