"""Black-Scholes closed forms used as validation references."""

from __future__ import annotations

import numpy as np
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


def d1d2(S, K, r, sigma, T):
    _validate(S, K, sigma, T)
    is_sc = all(np.ndim(v) == 0 for v in (S, K, r, sigma, T))
    S_a, K_a, r_a, sig_a, T_a = np.broadcast_arrays(
        np.asarray(S, float), np.asarray(K, float), np.asarray(r, float), np.asarray(sigma, float), np.asarray(T, float)
    )
    sd = sig_a * np.sqrt(T_a)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(S_a / K_a) + (r_a + 0.5 * sig_a**2) * T_a) / sd
    d2 = d1 - sd
    deg = sd == 0.0
    if np.any(deg):
        log_m = np.log(S_a / K_a) + r_a * T_a
        lim = np.where(log_m > 0.0, np.inf, np.where(log_m < 0.0, -np.inf, 0.0))
        d1 = np.where(deg, lim, d1)
        d2 = np.where(deg, lim, d2)
    if is_sc:
        return float(d1), float(d2)
    return d1, d2


def call(S, K, r, sigma, T):
    _validate(S, K, sigma, T)
    is_sc = all(np.ndim(v) == 0 for v in (S, K, r, sigma, T))
    S_a, K_a, r_a, sig_a, T_a = np.broadcast_arrays(
        np.asarray(S, float), np.asarray(K, float), np.asarray(r, float), np.asarray(sigma, float), np.asarray(T, float)
    )
    sd = sig_a * np.sqrt(T_a)
    disc = np.exp(-r_a * T_a)
    out = np.array(np.maximum(S_a - K_a * disc, 0.0), dtype=float, copy=True)
    pos = sd > 0.0
    if np.any(pos):
        d1, d2 = d1d2(S_a[pos], K_a[pos], r_a[pos], sig_a[pos], T_a[pos])
        out[pos] = S_a[pos] * ndtr(d1) - K_a[pos] * disc[pos] * ndtr(d2)
    return _maybe_scalar(out, is_sc)


def put(S, K, r, sigma, T):
    is_sc = all(np.ndim(v) == 0 for v in (S, K, r, sigma, T))
    out = call(S, K, r, sigma, T) - S + K * np.exp(-np.asarray(r, float) * np.asarray(T, float))
    return _maybe_scalar(out, is_sc)


def call_delta(S, K, r, sigma, T):
    d1 = d1d2(S, K, r, sigma, T)[0]
    return _maybe_scalar(ndtr(d1), np.ndim(d1) == 0)


def call_gamma(S, K, r, sigma, T):
    _validate(S, K, sigma, T)
    is_sc = all(np.ndim(v) == 0 for v in (S, K, r, sigma, T))
    S_a, K_a, r_a, sig_a, T_a = np.broadcast_arrays(
        np.asarray(S, float), np.asarray(K, float), np.asarray(r, float), np.asarray(sigma, float), np.asarray(T, float)
    )
    sd = sig_a * np.sqrt(T_a)
    k_eff = K_a * np.exp(-r_a * T_a)
    out = np.array(np.where(np.isclose(S_a, k_eff, rtol=0.0, atol=0.0), np.inf, 0.0), dtype=float, copy=True)
    pos = sd > 0.0
    if np.any(pos):
        d1 = d1d2(S_a[pos], K_a[pos], r_a[pos], sig_a[pos], T_a[pos])[0]
        out[pos] = _phi(d1) / (S_a[pos] * sd[pos])
    return _maybe_scalar(out, is_sc)


def call_vega(S, K, r, sigma, T):
    _validate(S, K, sigma, T)
    is_sc = all(np.ndim(v) == 0 for v in (S, K, r, sigma, T))
    S_a, K_a, r_a, sig_a, T_a = np.broadcast_arrays(
        np.asarray(S, float), np.asarray(K, float), np.asarray(r, float), np.asarray(sigma, float), np.asarray(T, float)
    )
    sd = sig_a * np.sqrt(T_a)
    out = np.zeros(S_a.shape, dtype=float)
    pos = sd > 0.0
    if np.any(pos):
        d1 = d1d2(S_a[pos], K_a[pos], r_a[pos], sig_a[pos], T_a[pos])[0]
        out[pos] = S_a[pos] * _phi(d1) * np.sqrt(T_a[pos])
    return _maybe_scalar(out, is_sc)


# Cash-or-nothing digital call: pays 1 if S_T > K.
def digital_price(S, K, r, sigma, T):
    _validate(S, K, sigma, T)
    is_sc = all(np.ndim(v) == 0 for v in (S, K, r, sigma, T))
    d2 = d1d2(S, K, r, sigma, T)[1]
    out = np.exp(-np.asarray(r, float) * np.asarray(T, float)) * ndtr(d2)
    return _maybe_scalar(out, is_sc)


def digital_delta(S, K, r, sigma, T):
    _validate(S, K, sigma, T)
    is_sc = all(np.ndim(v) == 0 for v in (S, K, r, sigma, T))
    S_a, K_a, r_a, sig_a, T_a = np.broadcast_arrays(
        np.asarray(S, float), np.asarray(K, float), np.asarray(r, float), np.asarray(sigma, float), np.asarray(T, float)
    )
    sd = sig_a * np.sqrt(T_a)
    k_eff = K_a * np.exp(-r_a * T_a)
    out = np.array(np.where(np.isclose(S_a, k_eff, rtol=0.0, atol=0.0), np.inf, 0.0), dtype=float, copy=True)
    pos = sd > 0.0
    if np.any(pos):
        d2 = d1d2(S_a[pos], K_a[pos], r_a[pos], sig_a[pos], T_a[pos])[1]
        out[pos] = np.exp(-r_a[pos] * T_a[pos]) * _phi(d2) / (S_a[pos] * sd[pos])
    return _maybe_scalar(out, is_sc)


def digital_gamma(S, K, r, sigma, T):
    _validate(S, K, sigma, T)
    is_sc = all(np.ndim(v) == 0 for v in (S, K, r, sigma, T))
    S_a, K_a, r_a, sig_a, T_a = np.broadcast_arrays(
        np.asarray(S, float), np.asarray(K, float), np.asarray(r, float), np.asarray(sigma, float), np.asarray(T, float)
    )
    sd = sig_a * np.sqrt(T_a)
    k_eff = K_a * np.exp(-r_a * T_a)
    out = np.array(np.where(np.isclose(S_a, k_eff, rtol=0.0, atol=0.0), np.nan, 0.0), dtype=float, copy=True)
    pos = sd > 0.0
    if np.any(pos):
        d2 = d1d2(S_a[pos], K_a[pos], r_a[pos], sig_a[pos], T_a[pos])[1]
        st = sd[pos]
        out[pos] = np.exp(-r_a[pos] * T_a[pos]) * _phi(d2) / (S_a[pos] * S_a[pos] * st) * (-d2 / st - 1.0)
    return _maybe_scalar(out, is_sc)


def digital_vega(S, K, r, sigma, T):
    _validate(S, K, sigma, T)
    is_sc = all(np.ndim(v) == 0 for v in (S, K, r, sigma, T))
    S_a, K_a, r_a, sig_a, T_a = np.broadcast_arrays(
        np.asarray(S, float), np.asarray(K, float), np.asarray(r, float), np.asarray(sigma, float), np.asarray(T, float)
    )
    sd = sig_a * np.sqrt(T_a)
    out = np.zeros(S_a.shape, dtype=float)
    pos = sd > 0.0
    if np.any(pos):
        d2 = d1d2(S_a[pos], K_a[pos], r_a[pos], sig_a[pos], T_a[pos])[1]
        out[pos] = -np.exp(-r_a[pos] * T_a[pos]) * _phi(d2) * (d2 / sig_a[pos] + np.sqrt(T_a[pos]))
    return _maybe_scalar(out, is_sc)
