"""Synthetic processes with a KNOWN (or Monte-Carlo-exact) h-step predictive distribution.

Used to score forecasters against the TRUE predictive distribution, not just against one realised path:

* ``AR1Gaussian``: y_t = c + phi y_{t-1} + sigma eps_t, eps ~ N(0,1). The h-step law is exactly
  N(mu + phi^h (y_n - mu), sigma^2 (1 - phi^{2h}) / (1 - phi^2)), mu = c/(1-phi).
* ``ArGarchT``: y_t = phi y_{t-1} + e_t, e_t = s_t z_t, s_t^2 = omega + a e_{t-1}^2 + b s_{t-1}^2, z standardised Student-t(nu)
  (unit variance). Volatility clustering and heavy tails; s_{n+1}^2 is a deterministic function of the past (the model is
  known), so the predictive law given the history is obtained by Monte Carlo continuation of M paths from the known state
  (``SampleTrue``). Monte-Carlo error of a coverage probability is <= 0.5/sqrt(M).

``expected_pinball(true, h, q, tau)`` integrates the pinball loss over the true law by quantile-grid quadrature,
E rho_tau(Y, q) = int_0^1 rho_tau(F^{-1}(u), q) du, so no realised-path noise enters the comparison.

These are SIMULATIONS (synthetic=True); they say nothing about real markets. Only AR/GARCH-type dynamics are covered:
a hidden-regime-switching process (whose predictive law is a filtered mixture) is NOT implemented here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


class TrueDist:
    """h-step predictive law at one origin. ``ppf(h, u)`` and ``cdf(h, x)`` with h = 1..H."""

    def ppf(self, h: int, u):  # pragma: no cover - interface
        raise NotImplementedError

    def cdf(self, h: int, x):  # pragma: no cover - interface
        raise NotImplementedError


@dataclass
class GaussianTrue(TrueDist):
    mean: np.ndarray  # (H,)
    sd: np.ndarray  # (H,)

    def ppf(self, h, u):
        return self.mean[h - 1] + self.sd[h - 1] * stats.norm.ppf(u)

    def cdf(self, h, x):
        return stats.norm.cdf((np.asarray(x, float) - self.mean[h - 1]) / self.sd[h - 1])


class SampleTrue(TrueDist):
    """Predictive law represented by M Monte Carlo draws per horizon (``draws`` shape (M, H))."""

    def __init__(self, draws: np.ndarray):
        self.sorted = np.sort(np.asarray(draws, float), axis=0)
        self.M = self.sorted.shape[0]

    def ppf(self, h, u):
        return np.quantile(self.sorted[:, h - 1], u, method="linear")

    def cdf(self, h, x):
        return np.searchsorted(self.sorted[:, h - 1], np.asarray(x, float), side="right") / self.M


def expected_pinball(true: TrueDist, h: int, q: float, tau: float, grid: int = 4000) -> float:
    """E_{Y~F_h} rho_tau(Y, q) by midpoint quadrature in u = F(y)."""
    u = (np.arange(grid) + 0.5) / grid
    y = true.ppf(h, u)
    d = y - q
    return float(np.mean(np.maximum(tau * d, (tau - 1) * d)))


class AR1Gaussian:
    name = "ar1_gauss"

    def __init__(self, c: float = 0.0, phi: float = 0.9, sigma: float = 1.0):
        if abs(phi) >= 1.0:
            raise ValueError("AR1Gaussian requires |phi| < 1 for stationarity")
        self.c, self.phi, self.sigma = c, phi, sigma

    def simulate(self, n: int, rng: np.random.Generator, burn: int = 300) -> dict:
        e = rng.standard_normal(n + burn) * self.sigma
        y = np.empty(n + burn)
        y[0] = self.c / (1 - self.phi) + e[0] / np.sqrt(1 - self.phi**2)
        for t in range(1, n + burn):
            y[t] = self.c + self.phi * y[t - 1] + e[t]
        return {"y": y[burn:]}

    def true_dist(self, sim: dict, o: int, H: int, rng=None, M: int = 0) -> GaussianTrue:
        """Law of y[o+h-1], h=1..H, given the history y[:o] (exact)."""
        mu = self.c / (1 - self.phi)
        h = np.arange(1, H + 1)
        mean = mu + self.phi**h * (sim["y"][o - 1] - mu)
        sd = self.sigma * np.sqrt((1 - self.phi ** (2 * h)) / (1 - self.phi**2))
        return GaussianTrue(mean, sd)


class ArGarchT:
    name = "ar_garch_t"

    def __init__(self, phi: float = 0.2, omega: float = 0.02, a: float = 0.10, b: float = 0.88, nu: float = 5.0):
        if a + b >= 1:
            raise ValueError("need a+b<1")
        if nu <= 2.0:
            raise ValueError("need nu>2")
        self.phi, self.omega, self.a, self.b, self.nu = phi, omega, a, b, nu

    def _z(self, rng, size):
        return rng.standard_t(self.nu, size=size) * np.sqrt((self.nu - 2.0) / self.nu)  # unit variance

    def simulate(self, n: int, rng: np.random.Generator, burn: int = 500) -> dict:
        T = n + burn
        z = self._z(rng, T)
        y, s2, e = np.empty(T), np.empty(T + 1), np.empty(T)
        s2[0] = self.omega / (1 - self.a - self.b)
        e_prev, y_prev = 0.0, 0.0
        for t in range(T):
            if t > 0:
                s2[t] = self.omega + self.a * e_prev**2 + self.b * s2[t - 1]
            e[t] = np.sqrt(s2[t]) * z[t]
            y[t] = self.phi * y_prev + e[t]
            e_prev, y_prev = e[t], y[t]
        s2[T] = self.omega + self.a * e_prev**2 + self.b * s2[T - 1]
        return {"y": y[burn:], "s2": s2[burn:], "e": e[burn:]}  # s2[t] = variance of e[t]; s2[n] = next variance

    def true_dist(self, sim: dict, o: int, H: int, rng: np.random.Generator, M: int = 20000) -> SampleTrue:
        """Monte Carlo law of y[o+h-1] given history y[:o] (state: y[o-1] and the known s2[o])."""
        y_prev = np.full(M, sim["y"][o - 1])
        s2 = np.full(M, sim["s2"][o])
        draws = np.empty((M, H))
        for h in range(H):
            e = np.sqrt(s2) * self._z(rng, M)
            y_prev = self.phi * y_prev + e
            draws[:, h] = y_prev
            s2 = self.omega + self.a * e**2 + self.b * s2
        return SampleTrue(draws)
