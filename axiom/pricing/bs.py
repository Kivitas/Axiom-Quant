"""Black-Scholes closed forms used as validation references."""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr

_SQ2PI = np.sqrt(2.0 * np.pi)


def _phi(x):
    return np.exp(-0.5 * x * x) / _SQ2PI


def d1d2(S, K, r, sigma, T):
    sd = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / sd
    return d1, d1 - sd


def call(S, K, r, sigma, T):
    d1, d2 = d1d2(S, K, r, sigma, T)
    return S * ndtr(d1) - K * np.exp(-r * T) * ndtr(d2)


def put(S, K, r, sigma, T):
    return call(S, K, r, sigma, T) - S + K * np.exp(-r * T)


def call_delta(S, K, r, sigma, T):
    return ndtr(d1d2(S, K, r, sigma, T)[0])


def call_gamma(S, K, r, sigma, T):
    return _phi(d1d2(S, K, r, sigma, T)[0]) / (S * sigma * np.sqrt(T))


def call_vega(S, K, r, sigma, T):
    return S * _phi(d1d2(S, K, r, sigma, T)[0]) * np.sqrt(T)


# Cash-or-nothing digital call: pays 1 if S_T > K.
def digital_price(S, K, r, sigma, T):
    return np.exp(-r * T) * ndtr(d1d2(S, K, r, sigma, T)[1])


def digital_delta(S, K, r, sigma, T):
    d2 = d1d2(S, K, r, sigma, T)[1]
    return np.exp(-r * T) * _phi(d2) / (S * sigma * np.sqrt(T))


def digital_gamma(S, K, r, sigma, T):
    d2 = d1d2(S, K, r, sigma, T)[1]
    st = sigma * np.sqrt(T)
    return np.exp(-r * T) * _phi(d2) / (S * S * st) * (-d2 / st - 1.0)


def digital_vega(S, K, r, sigma, T):
    d2 = d1d2(S, K, r, sigma, T)[1]
    return -np.exp(-r * T) * _phi(d2) * (d2 / sigma + np.sqrt(T))
