"""Jump-diffusion and stochastic-volatility-with-jumps models: Merton, Kou, and Bates (SVJ).

Includes characteristic functions (matching ``E[exp(i * u * ln S_T)]``), closed-form / COS pricing,
Monte Carlo simulation, and fast COS-based calibration for Heston and Bates.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.special import gammaln
from scipy.stats import poisson

from axiom.pricing import bs
from axiom.pricing.fourier_and_surfaces import cos_price
from axiom.stochastic.heston import HestonParams
from axiom.stochastic.heston import _cf as _heston_cf
from axiom.stochastic.heston_qe import qe_simulate


# --------------------------------------------------------------------------------------------- Merton Jump-Diffusion
@dataclass(frozen=True)
class MertonParams:
    """Merton (1976) log-normal jump-diffusion parameters."""

    sigma: float
    lam: float
    mu_j: float
    sigma_j: float

    def __post_init__(self):
        if not all(np.isfinite(x) for x in (self.sigma, self.lam, self.mu_j, self.sigma_j)):
            raise ValueError("MertonParams must be finite")
        if self.sigma < 0.0 or self.lam < 0.0 or self.sigma_j < 0.0:
            raise ValueError("Require sigma >= 0, lam >= 0, sigma_j >= 0")

    @property
    def kappa_j(self) -> float:
        return float(np.exp(self.mu_j + 0.5 * self.sigma_j * self.sigma_j) - 1.0)


def merton_cf(u, T: float, r: float, p: MertonParams, S0: float, q: float = 0.0):
    """Risk-neutral characteristic function E[exp(i * u * ln S_T)] for Merton jump-diffusion."""
    i = 1j
    drift = r - q - 0.5 * p.sigma * p.sigma - p.lam * p.kappa_j
    jump_exp = np.exp(i * u * p.mu_j - 0.5 * p.sigma_j * p.sigma_j * u * u) - 1.0
    return np.exp(i * u * (np.log(S0) + drift * T) - 0.5 * p.sigma * p.sigma * u * u * T + p.lam * T * jump_exp)


def merton_call(
    S0: float,
    K: float | np.ndarray,
    r: float,
    T: float,
    p: MertonParams,
    q: float = 0.0,
    n_terms: int | None = None,
):
    """Exact Merton (1976) Poisson-weighted Black-Scholes series for a European call."""
    is_scalar = np.ndim(K) == 0
    K_arr = np.atleast_1d(np.asarray(K, dtype=float))
    if S0 <= 0.0 or np.any(K_arr <= 0.0) or T < 0.0:
        raise ValueError("Require S0 > 0, K > 0, T >= 0")
    if T == 0.0:
        out = np.maximum(S0 - K_arr, 0.0)
        return float(out[0]) if is_scalar else out

    kj = p.kappa_j
    lam_p = p.lam * (1.0 + kj)
    lt = lam_p * T
    total = np.zeros_like(K_arr, dtype=float)
    log_1pk = np.log1p(kj)
    if n_terms is None:
        n_terms = int(np.ceil(lt + 10.0 * np.sqrt(lt) + 20.0))
    elif lt > 0.0 and float(poisson.sf(n_terms, lt)) > 1e-10:
        raise ValueError(f"n_terms={n_terms} drops Poisson mass {float(poisson.sf(n_terms, lt)):.3g} (mean {lt:.3g})")
    for n in range(n_terms + 1):
        if lt == 0.0:
            w = 1.0 if n == 0 else 0.0
        else:
            w = float(np.exp(-lt + n * np.log(lt) - gammaln(n + 1.0)))
        if w < 1e-18 and n > lt:
            break
        sig_n = float(np.sqrt(p.sigma * p.sigma + n * p.sigma_j * p.sigma_j / T))
        r_n = r - p.lam * kj + n * log_1pk / T
        total += w * np.asarray(bs.call(S0, K_arr, r_n, sig_n, T, q=q), dtype=float)
    return float(total[0]) if is_scalar else total


def merton_simulate(
    S0: float,
    r: float,
    T: float,
    p: MertonParams,
    n_paths: int,
    n_steps: int,
    rng: np.random.Generator,
    q: float = 0.0,
    return_paths: bool = False,
) -> np.ndarray:
    """Exact log-Euler simulation of Merton jump-diffusion.

    Returns terminal spots ``S_T`` of shape ``(n_paths,)`` when ``return_paths=False``,
    or full paths of shape ``(n_paths, n_steps + 1)`` when ``return_paths=True``.
    """
    if not (S0 > 0.0 and T > 0.0 and n_paths >= 1 and n_steps >= 1):
        raise ValueError("Invalid simulation parameters")
    dt = T / n_steps
    drift = (r - q - 0.5 * p.sigma * p.sigma - p.lam * p.kappa_j) * dt
    sd = p.sigma * np.sqrt(dt)
    lam_dt = p.lam * dt

    x = np.full(n_paths, np.log(S0), dtype=float)
    if return_paths:
        paths = np.empty((n_paths, n_steps + 1), dtype=float)
        paths[:, 0] = S0

    for step in range(n_steps):
        z = rng.standard_normal(n_paths)
        nj = rng.poisson(lam_dt, n_paths)
        jump = np.zeros(n_paths, dtype=float)
        pos = nj > 0
        if np.any(pos):
            nj_p = nj[pos]
            jump[pos] = p.mu_j * nj_p + p.sigma_j * np.sqrt(nj_p) * rng.standard_normal(nj_p.size)
        x = x + drift + sd * z + jump
        if return_paths:
            paths[:, step + 1] = np.exp(x)
    return paths if return_paths else np.exp(x)


# --------------------------------------------------------------------------------------------- Kou Double-Exponential
@dataclass(frozen=True)
class KouParams:
    """Kou (2002) asymmetric double-exponential jump-diffusion parameters."""

    sigma: float
    lam: float
    p_up: float
    eta1: float
    eta2: float

    def __post_init__(self):
        if not all(np.isfinite(x) for x in (self.sigma, self.lam, self.p_up, self.eta1, self.eta2)):
            raise ValueError("KouParams must be finite")
        if self.sigma < 0.0 or self.lam < 0.0 or not (0.0 <= self.p_up <= 1.0):
            raise ValueError("Require sigma >= 0, lam >= 0, 0 <= p_up <= 1")
        if self.eta1 <= 1.0 or self.eta2 <= 0.0:
            raise ValueError("Require eta1 > 1 (finite jump mean) and eta2 > 0")

    @property
    def kappa_j(self) -> float:
        return float(self.p_up * self.eta1 / (self.eta1 - 1.0) + (1.0 - self.p_up) * self.eta2 / (self.eta2 + 1.0) - 1.0)


def kou_cf(u, T: float, r: float, p: KouParams, S0: float, q: float = 0.0):
    """Risk-neutral characteristic function E[exp(i * u * ln S_T)] for Kou jump-diffusion."""
    i = 1j
    drift = r - q - 0.5 * p.sigma * p.sigma - p.lam * p.kappa_j
    phi_j = p.p_up * p.eta1 / (p.eta1 - i * u) + (1.0 - p.p_up) * p.eta2 / (p.eta2 + i * u) - 1.0
    return np.exp(i * u * (np.log(S0) + drift * T) - 0.5 * p.sigma * p.sigma * u * u * T + p.lam * T * phi_j)


def kou_call_cos(
    S0: float,
    K: float | np.ndarray,
    r: float,
    T: float,
    p: KouParams,
    q: float = 0.0,
    N: int | None = None,
    L: float = 12.0,
):
    """European call price under Kou (2002) via Fang-Oosterlee COS inversion (``N=None``: terms doubled until settled)."""
    # Exact cumulants of ln(S_T / S_0)
    mu_j = p.p_up / p.eta1 - (1.0 - p.p_up) / p.eta2
    c1 = (r - q - 0.5 * p.sigma * p.sigma - p.lam * p.kappa_j + p.lam * mu_j) * T
    c2 = (p.sigma * p.sigma + 2.0 * p.lam * (p.p_up / p.eta1**2 + (1.0 - p.p_up) / p.eta2**2)) * T
    c4 = 24.0 * p.lam * (p.p_up / p.eta1**4 + (1.0 - p.p_up) / p.eta2**4) * T
    return cos_price(
        lambda u: kou_cf(u, T, r, p, S0, q=q),
        S0,
        K,
        r,
        T,
        kind="call",
        q=q,
        N=N,
        L=L,
        c1=c1,
        c2=c2,
        c4=c4,
    )


def kou_simulate(
    S0: float,
    r: float,
    T: float,
    p: KouParams,
    n_paths: int,
    n_steps: int,
    rng: np.random.Generator,
    q: float = 0.0,
    return_paths: bool = False,
) -> np.ndarray:
    """Exact log-Euler simulation of Kou (2002) double-exponential jump-diffusion."""
    if not (S0 > 0.0 and T > 0.0 and n_paths >= 1 and n_steps >= 1):
        raise ValueError("Invalid simulation parameters")
    dt = T / n_steps
    drift = (r - q - 0.5 * p.sigma * p.sigma - p.lam * p.kappa_j) * dt
    sd = p.sigma * np.sqrt(dt)
    lam_dt = p.lam * dt

    x = np.full(n_paths, np.log(S0), dtype=float)
    if return_paths:
        paths = np.empty((n_paths, n_steps + 1), dtype=float)
        paths[:, 0] = S0

    for step in range(n_steps):
        z = rng.standard_normal(n_paths)
        nj = rng.poisson(lam_dt, n_paths)
        jump = np.zeros(n_paths, dtype=float)
        pos = np.flatnonzero(nj > 0)
        if pos.size > 0:
            counts = nj[pos]
            total_j = int(counts.sum())
            is_up = rng.random(total_j) < p.p_up
            j_sizes = np.where(
                is_up,
                rng.exponential(1.0 / p.eta1, total_j),
                -rng.exponential(1.0 / p.eta2, total_j),
            )
            path_ids = np.repeat(pos, counts)
            np.add.at(jump, path_ids, j_sizes)
        x = x + drift + sd * z + jump
        if return_paths:
            paths[:, step + 1] = np.exp(x)
    return paths if return_paths else np.exp(x)


# --------------------------------------------------------------------------------------------- Bates (SVJ)
@dataclass(frozen=True)
class BatesParams:
    """Bates (1996) stochastic volatility + log-normal jumps (SVJ) parameters."""

    kappa: float
    theta: float
    xi: float
    rho: float
    v0: float
    lam: float
    mu_j: float
    sigma_j: float

    def __post_init__(self):
        HestonParams(self.kappa, self.theta, self.xi, self.rho, self.v0)
        MertonParams(0.0, self.lam, self.mu_j, self.sigma_j)

    @property
    def heston(self) -> HestonParams:
        return HestonParams(self.kappa, self.theta, self.xi, self.rho, self.v0)

    @property
    def kappa_j(self) -> float:
        return float(np.exp(self.mu_j + 0.5 * self.sigma_j * self.sigma_j) - 1.0)

    def feller(self) -> bool:
        return self.heston.feller()


def bates_cf(u, T: float, r: float, p: BatesParams, S0: float, q: float = 0.0):
    """Risk-neutral characteristic function E[exp(i * u * ln S_T)] for Bates (1996) SVJ."""
    i = 1j
    h_cf = _heston_cf(u, T, r, p.heston, S0, q=q)
    jump_exp = np.exp(i * u * p.mu_j - 0.5 * p.sigma_j * p.sigma_j * u * u) - 1.0
    j_cf = np.exp(-i * u * p.lam * p.kappa_j * T + p.lam * T * jump_exp)
    return h_cf * j_cf


def _heston_cumulants(T: float, r: float, q: float, p: HestonParams) -> tuple[float, float]:
    """First two cumulants (c1, c2) of ln(S_T / S_0) under Heston, exact for every kappa >= 0.

    From dv = kappa (theta - v) dt + xi sqrt(v) dW2: c2 = int_0^T E[v_u] (1 - rho xi B + xi^2 B^2 / 4) du with
    B = (1 - exp(-kappa (T - u))) / kappa.  The xi^2 bracket is theta (4 e - 5); the often quoted (6 e - 7) is wrong.
    """
    k, th, xi, rho, v0 = p.kappa, p.theta, p.xi, p.rho, p.v0
    if k * T < 0.5:  # the closed form cancels like 1/kappa^3; the integrands are smooth, so 20 nodes are exact here
        x, w = np.polynomial.legendre.leggauss(20)
        u, w = 0.5 * T * (x + 1.0), 0.5 * T * w
        ev = th + (v0 - th) * np.exp(-k * u)
        B = (T - u) if k == 0.0 else -np.expm1(-k * (T - u)) / k
        c2 = float(w @ (ev * (1.0 - rho * xi * B + 0.25 * xi * xi * B * B)))
        return float((r - q) * T - 0.5 * (w @ ev)), max(c2, 1e-10)
    ek = np.exp(-k * T)
    c1 = (r - q) * T + (1.0 - ek) * (th - v0) / (2.0 * k) - 0.5 * th * T
    c2 = (
        1.0
        / (8.0 * k**3)
        * (
            xi * T * k * ek * (v0 - th) * (8.0 * k * rho - 4.0 * xi)
            + k * rho * xi * (1.0 - ek) * (16.0 * th - 8.0 * v0)
            + 2.0 * th * k * T * (-4.0 * k * rho * xi + xi * xi + 4.0 * k * k)
            + xi * xi * ((th - 2.0 * v0) * np.exp(-2.0 * k * T) + th * (4.0 * ek - 5.0) + 2.0 * v0)
            + 8.0 * k * k * (v0 - th) * (1.0 - ek)
        )
    )
    return float(c1), float(max(c2, 1e-10))


def bates_call(
    S0: float,
    K: float | np.ndarray,
    r: float,
    T: float,
    p: BatesParams,
    q: float = 0.0,
    N: int | None = None,
    L: float = 12.0,
):
    """European call price under Bates (1996) SVJ via Fang-Oosterlee COS inversion (``N=None``: doubled until settled)."""
    # cos_price takes c1, c2 and c4 from the cf: leaving out the Heston part of c4 truncates the tails (1e-3 for xi ~ 1)
    return cos_price(
        lambda u: bates_cf(u, T, r, p, S0, q=q),
        S0,
        K,
        r,
        T,
        kind="call",
        q=q,
        N=N,
        L=L,
    )


def bates_qe_simulate(
    S0: float,
    r: float,
    T: float,
    p: BatesParams,
    n_paths: int,
    n_steps: int,
    rng: np.random.Generator,
    q: float = 0.0,
    return_paths: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate Bates (SVJ) using Andersen QE-M for variance/diffusion plus independent compound Poisson jumps."""
    q_eff = q + p.lam * p.kappa_j
    S_out, v_out = qe_simulate(S0, r, T, p.heston, n_paths, n_steps, rng, q=q_eff, return_paths=return_paths)
    if p.lam == 0.0:
        return S_out, v_out

    if return_paths:
        dt = T / n_steps
        lam_dt = p.lam * dt
        cum_jump = np.zeros(n_paths, dtype=float)
        for step in range(n_steps):
            nj = rng.poisson(lam_dt, n_paths)
            pos = nj > 0
            if np.any(pos):
                nj_p = nj[pos]
                cum_jump[pos] += p.mu_j * nj_p + p.sigma_j * np.sqrt(nj_p) * rng.standard_normal(nj_p.size)
            S_out[:, step + 1] *= np.exp(cum_jump)
        return S_out, v_out

    nj = rng.poisson(p.lam * T, n_paths)
    jump = np.zeros(n_paths, dtype=float)
    pos = nj > 0
    if np.any(pos):
        nj_p = nj[pos]
        jump[pos] = p.mu_j * nj_p + p.sigma_j * np.sqrt(nj_p) * rng.standard_normal(nj_p.size)
    return S_out * np.exp(jump), v_out


# --------------------------------------------------------------------------------------------- COS-Based Calibration
def calibrate_heston(
    strikes: np.ndarray,
    maturities: np.ndarray,
    market_prices: np.ndarray,
    S0: float,
    r: float,
    q: float = 0.0,
    kind: str = "call",
    weights: np.ndarray | None = None,
    x0: HestonParams | None = None,
    N: int = 128,
    L: float = 10.0,
) -> tuple[HestonParams, dict]:
    """Fast COS-based least-squares calibration of Heston parameters to option quotes."""
    K = np.asarray(strikes, dtype=float)
    T = np.asarray(maturities, dtype=float)
    mkt = np.asarray(market_prices, dtype=float)
    if K.ndim != 1 or T.shape != K.shape or mkt.shape != K.shape or K.size < 5:
        raise ValueError("Need 1D arrays strikes, maturities, market_prices of equal length >= 5")
    wt = np.ones_like(mkt) if weights is None else np.asarray(weights, dtype=float)
    sw = np.sqrt(np.maximum(wt, 0.0))

    uniq_T = np.unique(T)
    groups = [(float(tv), np.flatnonzero(T == tv)) for tv in uniq_T]

    def model_prices(theta: np.ndarray) -> np.ndarray:
        hp = HestonParams(float(theta[0]), float(theta[1]), float(theta[2]), float(theta[3]), float(theta[4]))
        pred = np.empty_like(mkt)
        for tv, idx in groups:
            c1, c2 = _heston_cumulants(tv, r, q, hp)
            pred[idx] = cos_price(
                lambda u, _tv=tv, _hp=hp: _heston_cf(u, _tv, r, _hp, S0, q=q),
                S0,
                K[idx],
                r,
                tv,
                kind=kind,
                q=q,
                N=N,
                L=L,
                c1=c1,
                c2=c2,
                c4=0.0,
            )
        return pred

    def resid(theta: np.ndarray) -> np.ndarray:
        return sw * (model_prices(theta) - mkt)

    lb = np.array([0.05, 1e-4, 1e-4, -0.99, 1e-4])
    ub = np.array([15.0, 1.5, 5.0, 0.99, 1.5])
    if x0 is None:
        theta0 = np.array([2.0, 0.04, 0.4, -0.5, 0.04])
    else:
        theta0 = np.array([x0.kappa, x0.theta, x0.xi, x0.rho, x0.v0], dtype=float)
    theta0 = np.clip(theta0, lb + 1e-6, ub - 1e-6)

    res = least_squares(resid, theta0, bounds=(lb, ub), method="trf", ftol=1e-10, xtol=1e-10, max_nfev=400)
    bp = HestonParams(float(res.x[0]), float(res.x[1]), float(res.x[2]), float(res.x[3]), float(res.x[4]))
    err = model_prices(res.x) - mkt
    return bp, {
        "rmse": float(np.sqrt(np.mean(err * err))),
        "max_abs_error": float(np.max(np.abs(err))),
        "residuals": err,
        "success": bool(res.success),
        "nfev": int(res.nfev),
    }


def calibrate_bates(
    strikes: np.ndarray,
    maturities: np.ndarray,
    market_prices: np.ndarray,
    S0: float,
    r: float,
    q: float = 0.0,
    kind: str = "call",
    weights: np.ndarray | None = None,
    x0: BatesParams | None = None,
    N: int = 128,
    L: float = 12.0,
) -> tuple[BatesParams, dict]:
    """Fast COS-based least-squares calibration of Bates (SVJ) parameters to option quotes."""
    K = np.asarray(strikes, dtype=float)
    T = np.asarray(maturities, dtype=float)
    mkt = np.asarray(market_prices, dtype=float)
    if K.ndim != 1 or T.shape != K.shape or mkt.shape != K.shape or K.size < 8:
        raise ValueError("Need 1D arrays strikes, maturities, market_prices of equal length >= 8")
    wt = np.ones_like(mkt) if weights is None else np.asarray(weights, dtype=float)
    sw = np.sqrt(np.maximum(wt, 0.0))

    uniq_T = np.unique(T)
    groups = [(float(tv), np.flatnonzero(T == tv)) for tv in uniq_T]

    def model_prices(theta: np.ndarray) -> np.ndarray:
        bp = BatesParams(
            float(theta[0]),
            float(theta[1]),
            float(theta[2]),
            float(theta[3]),
            float(theta[4]),
            float(theta[5]),
            float(theta[6]),
            float(theta[7]),
        )
        pred = np.empty_like(mkt)
        for tv, idx in groups:
            c1_h, c2_h = _heston_cumulants(tv, r, q, bp.heston)
            c1 = c1_h + bp.lam * (bp.mu_j - bp.kappa_j) * tv
            c2 = c2_h + bp.lam * (bp.mu_j * bp.mu_j + bp.sigma_j * bp.sigma_j) * tv
            c4 = bp.lam * tv * (bp.mu_j**4 + 6.0 * bp.mu_j**2 * bp.sigma_j**2 + 3.0 * bp.sigma_j**4)
            pred[idx] = cos_price(
                lambda u, _tv=tv, _bp=bp: bates_cf(u, _tv, r, _bp, S0, q=q),
                S0,
                K[idx],
                r,
                tv,
                kind=kind,
                q=q,
                N=N,
                L=L,
                c1=c1,
                c2=c2,
                c4=c4,
            )
        return pred

    def resid(theta: np.ndarray) -> np.ndarray:
        return sw * (model_prices(theta) - mkt)

    lb = np.array([0.05, 1e-4, 1e-4, -0.99, 1e-4, 0.0, -0.8, 0.0])
    ub = np.array([15.0, 1.5, 5.0, 0.99, 1.5, 5.0, 0.5, 1.0])
    if x0 is None:
        theta0 = np.array([2.0, 0.04, 0.4, -0.5, 0.04, 0.3, -0.08, 0.12])
    else:
        theta0 = np.array([x0.kappa, x0.theta, x0.xi, x0.rho, x0.v0, x0.lam, x0.mu_j, x0.sigma_j], dtype=float)
    theta0 = np.clip(theta0, lb + 1e-6, ub - 1e-6)

    res = least_squares(resid, theta0, bounds=(lb, ub), method="trf", ftol=1e-10, xtol=1e-10, max_nfev=500)
    bp = BatesParams(
        float(res.x[0]),
        float(res.x[1]),
        float(res.x[2]),
        float(res.x[3]),
        float(res.x[4]),
        float(res.x[5]),
        float(res.x[6]),
        float(res.x[7]),
    )
    err = model_prices(res.x) - mkt
    return bp, {
        "rmse": float(np.sqrt(np.mean(err * err))),
        "max_abs_error": float(np.max(np.abs(err))),
        "residuals": err,
        "success": bool(res.success),
        "nfev": int(res.nfev),
    }
