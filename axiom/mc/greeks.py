"""Monte Carlo Greeks for payoffs that are discontinuous in the spot.

Estimators (all return PER-SAMPLE values so callers can compute means and standard errors):

* ``lr_*``  - Malliavin / likelihood-ratio weights. Payoff is never differentiated.
* ``fd_*``  - central finite differences with common random numbers (the noisy baseline).

Honest note: for a single-asset Black-Scholes model the Malliavin integration-by-parts weights
coincide with the likelihood-ratio weights. The general Malliavin machinery matters for models
where the density is not available; this module implements and validates the BS case and the
path-dependent first-step trick. Local-volatility/Heston weights are not implemented here.

Weights for Z ~ N(0,1) driving log S_T = log S0 + (r - s^2/2) T + s sqrt(T) Z (effective step dt):
  delta : Z / (S0 s sqrt(dt))
  gamma : (Z^2 - 1 - s sqrt(dt) Z) / (S0^2 s^2 dt)
  vega  : sum_i [ (Z_i^2 - 1)/s - sqrt(dt) Z_i ]
"""

from __future__ import annotations

import numpy as np


def terminal_spot(z, S0, r, sigma, T):
    return S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * z)


def digital_payoff(ST, K):
    return (ST > K).astype(float)


# ---------------------------------------------------------------- digital (single step)
def lr_digital(z, S0, K, r, sigma, T):
    """Per-sample Malliavin/LR estimates of (delta, gamma, vega) of the cash-or-nothing call."""
    disc = np.exp(-r * T)
    pay = digital_payoff(terminal_spot(z, S0, r, sigma, T), K)
    st = sigma * np.sqrt(T)
    w_delta = z / (S0 * st)
    w_gamma = (z * z - 1.0 - st * z) / (S0 * S0 * st * st)
    w_vega = (z * z - 1.0) / sigma - np.sqrt(T) * z
    return disc * pay * w_delta, disc * pay * w_gamma, disc * pay * w_vega


def fd_digital(z, S0, K, r, sigma, T, h_rel=0.01):
    """Per-sample central finite-difference estimates (CRN) of (delta, gamma, vega)."""
    disc = np.exp(-r * T)
    h = h_rel * S0
    hs = h_rel * sigma

    def pay(S0_=S0, s_=sigma):
        return disc * digital_payoff(terminal_spot(z, S0_, r, s_, T), K)

    up, dn, mid = pay(S0 + h), pay(S0 - h), pay()
    delta = (up - dn) / (2 * h)
    gamma = (up - 2 * mid + dn) / (h * h)
    vega = (pay(s_=sigma + hs) - pay(s_=sigma - hs)) / (2 * hs)
    return delta, gamma, vega


# ---------------------------------------------------------------- path-dependent (barrier)
def _paths(z, S0, r, sigma, T, n):
    dt = T / n
    inc = (r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z
    return S0 * np.exp(np.cumsum(inc, axis=1))


def up_out_call_payoff(S_paths, K, B, disc):
    alive = S_paths.max(axis=1) < B
    return disc * np.where(alive, np.maximum(S_paths[:, -1] - K, 0.0), 0.0)


def lr_barrier(z, S0, K, B, r, sigma, T):
    """Per-sample LR (delta, gamma, vega) of a discretely monitored up-and-out call, z is N x n.

    The path law depends on S0 only through the first transition density, so the delta/gamma
    weights use the first increment with dt = T/n. The vega weight sums over all steps.
    """
    n = z.shape[1]
    dt = T / n
    disc = np.exp(-r * T)
    pay = up_out_call_payoff(_paths(z, S0, r, sigma, T, n), K, B, disc)
    z1 = z[:, 0]
    sd = sigma * np.sqrt(dt)
    w_delta = z1 / (S0 * sd)
    w_gamma = (z1 * z1 - 1.0 - sd * z1) / (S0 * S0 * sd * sd)
    w_vega = ((z * z - 1.0) / sigma - np.sqrt(dt) * z).sum(axis=1)
    return pay * w_delta, pay * w_gamma, pay * w_vega


def fd_barrier(z, S0, K, B, r, sigma, T, h_rel=0.01):
    n = z.shape[1]
    disc = np.exp(-r * T)
    h = h_rel * S0
    hs = h_rel * sigma

    def pay(S0_=S0, s_=sigma):
        return up_out_call_payoff(_paths(z, S0_, r, s_, T, n), K, B, disc)

    up, dn, mid = pay(S0 + h), pay(S0 - h), pay()
    delta = (up - dn) / (2 * h)
    gamma = (up - 2 * mid + dn) / (h * h)
    vega = (pay(s_=sigma + hs) - pay(s_=sigma - hs)) / (2 * hs)
    return delta, gamma, vega


def mean_se(x: np.ndarray) -> tuple[float, float]:
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))
