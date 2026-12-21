"""Fractional/rough volatility: exact Gaussian simulation of the Riemann-Liouville process and a
rough Bergomi (rBergomi) Monte Carlo.

Volterra process  W^H_t = sqrt(2H) * int_0^t (t-s)^(H-1/2) dW_s,   Var(W^H_t) = t^(2H).
rBergomi:         V_t = xi0 * exp( eta W^H_t - eta^2 t^(2H) / 2 ),  dS/S = sqrt(V) dB,  corr(B, W) = rho.

The joint law of (W^H at grid times, W at grid times) is Gaussian with an explicit covariance, so the
Volterra process is sampled EXACTLY on the grid by Cholesky (O(n^3), fine for n <= ~512). The spot
uses a left-point Euler step for log S, which is the only approximation.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import quad


def volterra_joint_cov(n: int, T: float, H: float) -> np.ndarray:
    """Covariance of (W^H_{t_1..t_n}, W_{t_1..t_n}), t_i = iT/n. Shape (2n, 2n)."""
    if not 0 < H < 1:
        raise ValueError("H must be in (0,1)")
    t = np.arange(1, n + 1) * T / n
    a = H - 0.5
    C = np.zeros((2 * n, 2 * n))
    for i in range(n):
        for j in range(i, n):
            ti, tj = t[i], t[j]
            if i == j:
                c = ti ** (2 * H)
            else:
                # int_0^ti (ti-s)^a (tj-s)^a ds, substitute u = ti - s, algebraic endpoint weight u^a
                val = quad(
                    lambda u, ti=ti, tj=tj: (tj - ti + u) ** a,
                    0.0,
                    ti,
                    weight="alg",
                    wvar=(a, 0.0),
                    epsabs=1e-13,
                    epsrel=1e-12,
                )[0]
                c = 2 * H * val
            C[i, j] = C[j, i] = c
    # Cov(W^H_ti, W_tj) = sqrt(2H) int_0^{min} (ti-s)^a ds
    for i in range(n):
        for j in range(n):
            m = min(t[i], t[j])
            C[i, n + j] = np.sqrt(2 * H) * (t[i] ** (a + 1) - (t[i] - m) ** (a + 1)) / (a + 1)
            C[n + j, i] = C[i, n + j]
    # Cov(W_ti, W_tj) = min(ti, tj)
    C[n:, n:] = np.minimum.outer(t, t)
    return C


class RoughBergomi:
    def __init__(self, n_steps: int, T: float, H: float, eta: float, rho: float, xi0: float):
        if n_steps < 1:
            raise ValueError("n_steps must be >= 1")
        if T <= 0:
            raise ValueError("T must be > 0")
        if not (-1.0 <= rho <= 1.0):
            raise ValueError("rho must be in [-1, 1]")
        if eta < 0:
            raise ValueError("eta must be >= 0")
        if xi0 <= 0:
            raise ValueError("xi0 must be > 0")
        self.n, self.T, self.H, self.eta, self.rho, self.xi0 = n_steps, T, H, eta, rho, xi0
        self.t = np.arange(1, n_steps + 1) * T / n_steps
        C = volterra_joint_cov(n_steps, T, H)
        # tiny jitter scaled to covariance magnitude for numerical positive-definiteness
        jitter = 1e-12 * max(float(np.max(np.diag(C))), 1.0)
        self._L = np.linalg.cholesky(C + jitter * np.eye(2 * n_steps))

    def sample_gaussians(self, n_paths: int, rng: np.random.Generator):
        g = rng.standard_normal((n_paths, 2 * self.n)) @ self._L.T
        return g[:, : self.n], g[:, self.n :]  # W^H(t_i), W(t_i)

    def variance_paths(self, WH: np.ndarray) -> np.ndarray:
        return self.xi0 * np.exp(self.eta * WH - 0.5 * self.eta**2 * self.t ** (2 * self.H))

    def simulate(self, n_paths: int, S0: float, r: float, rng: np.random.Generator):
        """Returns (S paths at t_1..t_n, V paths at t_1..t_n)."""
        WH, W = self.sample_gaussians(n_paths, rng)
        V = self.variance_paths(WH)
        dt = self.T / self.n
        dW = np.diff(np.concatenate([np.zeros((n_paths, 1)), W], axis=1), axis=1)
        z_perp = rng.standard_normal((n_paths, self.n)) * np.sqrt(dt)
        dB = self.rho * dW + np.sqrt(1 - self.rho**2) * z_perp
        Vleft = np.concatenate([np.full((n_paths, 1), self.xi0), V[:, :-1]], axis=1)
        logS = np.log(S0) + np.cumsum((r - 0.5 * Vleft) * dt + np.sqrt(Vleft) * dB, axis=1)
        return np.exp(logS), V


def simulate_fbm_increments_var_scaling_H(log_paths: np.ndarray, dt: float, lags=(1, 2, 4, 8, 16)) -> float:
    """Estimate H from E|X_{t+k dt} - X_t|^2 ~ (k dt)^(2H) by log-log regression, X = log V paths."""
    m = []
    for k in lags:
        d = log_paths[:, k:] - log_paths[:, :-k]
        m.append(np.mean(d**2))
    slope = np.polyfit(np.log(np.array(lags) * dt), np.log(m), 1)[0]
    return float(slope / 2.0)
