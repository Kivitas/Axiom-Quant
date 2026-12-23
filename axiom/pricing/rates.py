"""Short-rate interest-rate models, Nelson-Siegel-Svensson yield curves, and bond analytics.

Implements:
- Vasicek (1977) zero-coupon bond pricing, yield curve, and European bond option (Jamshidian closed form).
- CIR (1985) zero-coupon bond pricing, Feller condition, yield curve, and European bond option.
- Nelson-Siegel (1987) and Nelson-Siegel-Svensson (1994) parametric curves (zero, forward, discount) + calibration.
- Fixed-income bond pricing, yield-to-maturity, Macaulay & modified duration, convexity, DV01, and key-rate durations.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.special import ndtr
from scipy.stats import ncx2


# --------------------------------------------------------------------------------------------------- Vasicek (1977)
@dataclass(frozen=True)
class VasicekParams:
    kappa: float  # mean-reversion speed (> 0)
    theta: float  # long-run short rate
    sigma: float  # short-rate volatility (>= 0)

    def __post_init__(self) -> None:
        if not self.kappa > 0:
            raise ValueError("kappa must be > 0")
        if not self.sigma >= 0:
            raise ValueError("sigma must be >= 0")


def vasicek_ab(tau: np.ndarray | float, p: VasicekParams) -> tuple[np.ndarray | float, np.ndarray | float]:
    """Return (A(tau), B(tau)) such that P(t, t+tau) = A(tau) * exp(-B(tau) * r_t)."""
    scalar = np.ndim(tau) == 0
    t = np.asarray(tau, dtype=float)
    if np.any(t < 0):
        raise ValueError("tau must be >= 0")
    k, th, s = p.kappa, p.theta, p.sigma
    B = -np.expm1(-k * t) / k
    # logA = -k theta int_0^t B + s^2/2 int_0^t B^2, written so that kappa*t -> 0 does not cancel
    x = k * t
    small = x < 1e-2
    xs = np.where(small, 1.0, x)
    e = np.expm1(-xs)
    g = np.where(small, 0.5 - x / 6 + x**2 / 24 - x**3 / 120 + x**4 / 720, (xs + e) / xs**2)
    h3 = np.where(small, 1 / 3 - x / 4 + 7 * x**2 / 60 - x**3 / 24 + 31 * x**4 / 2520, (xs + e - 0.5 * e * e) / xs**3)
    logA = -th * k * t * t * g + 0.5 * s * s * t**3 * h3
    A = np.exp(logA)
    return (float(A), float(B)) if scalar else (A, B)


def vasicek_zcb(r0: float, tau: np.ndarray | float, p: VasicekParams) -> np.ndarray | float:
    A, B = vasicek_ab(tau, p)
    return A * np.exp(-B * r0)


def vasicek_yield(r0: float, tau: np.ndarray | float, p: VasicekParams) -> np.ndarray | float:
    """Continuously compounded zero yield y(tau) = -log P(0, tau) / tau (limit r0 as tau -> 0)."""
    scalar = np.ndim(tau) == 0
    t = np.asarray(tau, dtype=float)
    t_safe = np.where(t > 0, t, 1.0)
    price = np.asarray(vasicek_zcb(r0, t_safe, p), dtype=float)
    y = np.where(t > 0, -np.log(price) / t_safe, r0)
    return float(y) if scalar else y


def vasicek_bond_option(
    r0: float, T_opt: float, T_bond: float, K: float, p: VasicekParams, kind: str = "call"
) -> float:
    """Exact European call/put option on a zero-coupon bond maturing at T_bond (Jamshidian 1989)."""
    if kind not in ("call", "put"):
        raise ValueError("kind must be 'call' or 'put'")
    if not (0.0 < T_opt < T_bond):
        raise ValueError("Require 0 < T_opt < T_bond")
    if K <= 0:
        raise ValueError("Strike K must be > 0")
    P_t = float(vasicek_zcb(r0, T_opt, p))
    P_s = float(vasicek_zcb(r0, T_bond, p))
    if p.sigma == 0.0:
        pay = max(P_s - K * P_t, 0.0) if kind == "call" else max(K * P_t - P_s, 0.0)
        return float(pay)
    _, B_rem = vasicek_ab(T_bond - T_opt, p)
    sig_p = p.sigma * np.sqrt(-np.expm1(-2.0 * p.kappa * T_opt) / (2.0 * p.kappa)) * B_rem
    h = np.log(P_s / (K * P_t)) / sig_p + 0.5 * sig_p
    if kind == "call":
        return float(P_s * ndtr(h) - K * P_t * ndtr(h - sig_p))
    return float(K * P_t * ndtr(sig_p - h) - P_s * ndtr(-h))


# ------------------------------------------------------------------------------------------------------- CIR (1985)
@dataclass(frozen=True)
class CIRParams:
    kappa: float
    theta: float
    sigma: float

    def __post_init__(self) -> None:
        if not (self.kappa > 0 and self.theta > 0 and self.sigma >= 0):
            raise ValueError("Require kappa > 0, theta > 0, sigma >= 0")

    def feller(self) -> bool:
        return 2.0 * self.kappa * self.theta >= self.sigma**2


def cir_ab(tau: np.ndarray | float, p: CIRParams) -> tuple[np.ndarray | float, np.ndarray | float]:
    """Return (A(tau), B(tau)) such that P(t, t+tau) = A(tau) * exp(-B(tau) * r_t)."""
    scalar = np.ndim(tau) == 0
    t = np.asarray(tau, dtype=float)
    if np.any(t < 0):
        raise ValueError("tau must be >= 0")
    k, th, s = p.kappa, p.theta, p.sigma
    if s == 0.0:
        B = -np.expm1(-k * t) / k
        A = np.exp(th * (B - t))
        return (float(A), float(B)) if scalar else (A, B)
    h = np.sqrt(k * k + 2.0 * s * s)
    eh = np.exp(-h * t)
    # Overflow-safe form using exp(-h*t) instead of exp(+h*t)
    denom = (k + h) + (h - k) * eh
    B = 2.0 * (1.0 - eh) / denom
    # (2 k th / s^2) [ln(2h/denom) + (k-h)t/2] with the h - k = 2 s^2/(h+k) factor cancelled analytically
    z = (h - k) * (1.0 - eh) / (2.0 * h)
    zs = np.where(z > 1e-12, z, 0.5)
    log_ratio = np.where(z > 1e-12, -np.log1p(-zs) / zs, 1.0 + 0.5 * z)
    logA = (4.0 * k * th / (h + k)) * ((1.0 - eh) / (2.0 * h) * log_ratio - 0.5 * t)
    A = np.exp(logA)
    return (float(A), float(B)) if scalar else (A, B)


def cir_zcb(r0: float, tau: np.ndarray | float, p: CIRParams) -> np.ndarray | float:
    A, B = cir_ab(tau, p)
    return A * np.exp(-B * r0)


def cir_yield(r0: float, tau: np.ndarray | float, p: CIRParams) -> np.ndarray | float:
    scalar = np.ndim(tau) == 0
    t = np.asarray(tau, dtype=float)
    t_safe = np.where(t > 0, t, 1.0)
    price = np.asarray(cir_zcb(r0, t_safe, p), dtype=float)
    y = np.where(t > 0, -np.log(price) / t_safe, r0)
    return float(y) if scalar else y


def cir_bond_option(
    r0: float, T_opt: float, T_bond: float, K: float, p: CIRParams, kind: str = "call"
) -> float:
    """Exact European call/put option on a CIR zero-coupon bond (Cox-Ingersoll-Ross 1985)."""
    if kind not in ("call", "put"):
        raise ValueError("kind must be 'call' or 'put'")
    if not (0.0 < T_opt < T_bond):
        raise ValueError("Require 0 < T_opt < T_bond")
    if K <= 0 or r0 < 0:
        raise ValueError("Require K > 0 and r0 >= 0")
    P_t = float(cir_zcb(r0, T_opt, p))
    P_s = float(cir_zcb(r0, T_bond, p))
    if p.sigma == 0.0:
        return float(max(P_s - K * P_t, 0.0) if kind == "call" else max(K * P_t - P_s, 0.0))

    k, th, s = p.kappa, p.theta, p.sigma
    h = np.sqrt(k * k + 2.0 * s * s)
    eh = np.exp(-h * T_opt)
    rho = (2.0 * h * eh) / (s * s * (1.0 - eh))
    psi = (k + h) / (s * s)
    A_rem, B_rem = cir_ab(T_bond - T_opt, p)
    if K >= A_rem:
        call_val = 0.0
    else:
        r_star = np.log(A_rem / K) / B_rem
        df = 4.0 * k * th / (s * s)
        # Overflow-safe product: rho^2 * exp(h * T_opt) = (2h / (s^2 (1 - e^{-hT})))^2 * e^{-hT}
        c_rho = (2.0 * h) / (s * s * (1.0 - eh))
        rho2_eh = c_rho * c_rho * eh
        nc1 = 2.0 * rho2_eh * r0 / (rho + psi + B_rem)
        nc2 = 2.0 * rho2_eh * r0 / (rho + psi)
        q1 = 2.0 * r_star * (rho + psi + B_rem)
        q2 = 2.0 * r_star * (rho + psi)
        call_val = float(P_s * ncx2.cdf(q1, df, nc1) - K * P_t * ncx2.cdf(q2, df, nc2))
    if kind == "call":
        return call_val
    # Put-call parity
    return float(call_val - P_s + K * P_t)


# ---------------------------------------------------------------------------- Nelson-Siegel / Svensson Yield Curves
@dataclass(frozen=True)
class NSSParams:
    beta0: float  # level
    beta1: float  # slope
    beta2: float  # curvature 1
    tau1: float  # decay 1 (> 0)
    beta3: float = 0.0  # curvature 2 (0 => pure Nelson-Siegel)
    tau2: float | None = None  # decay 2 (> 0 when NSS)

    def __post_init__(self) -> None:
        if not self.tau1 > 0:
            raise ValueError("tau1 must be > 0")
        if self.tau2 is not None and not self.tau2 > 0:
            raise ValueError("tau2 must be > 0 when provided")


def _ns_loadings(tau: np.ndarray, lam: float) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(tau, dtype=float) / lam
    small = np.abs(x) < 1e-8
    xs = np.where(small, 1.0, x)
    l1 = np.where(small, 1.0 - 0.5 * x, -np.expm1(-xs) / xs)
    l2 = l1 - np.exp(-x)
    return l1, l2


def nss_zero_yield(tau: np.ndarray | float, p: NSSParams) -> np.ndarray | float:
    scalar = np.ndim(tau) == 0
    t = np.asarray(tau, dtype=float)
    l1, l2 = _ns_loadings(t, p.tau1)
    y = p.beta0 + p.beta1 * l1 + p.beta2 * l2
    if p.beta3 != 0.0 and p.tau2 is not None:
        _, l3 = _ns_loadings(t, p.tau2)
        y = y + p.beta3 * l3
    return float(y) if scalar else y


def nss_forward_rate(tau: np.ndarray | float, p: NSSParams) -> np.ndarray | float:
    """Instantaneous forward rate f(tau) = beta0 + beta1 exp(-t/tau1) + beta2 (t/tau1) exp(-t/tau1) + ..."""
    scalar = np.ndim(tau) == 0
    t = np.asarray(tau, dtype=float)
    x1 = t / p.tau1
    f = p.beta0 + p.beta1 * np.exp(-x1) + p.beta2 * x1 * np.exp(-x1)
    if p.beta3 != 0.0 and p.tau2 is not None:
        x2 = t / p.tau2
        f = f + p.beta3 * x2 * np.exp(-x2)
    return float(f) if scalar else f


def nss_discount(tau: np.ndarray | float, p: NSSParams) -> np.ndarray | float:
    y = nss_zero_yield(tau, p)
    return np.exp(-np.asarray(y, float) * np.asarray(tau, float))


def fit_nelson_siegel(
    maturities: np.ndarray, yields: np.ndarray, tau_bounds: tuple[float, float] = (0.1, 15.0)
) -> tuple[NSSParams, float]:
    """Fit Nelson-Siegel (1987) via variable projection (closed-form OLS in betas, 1-D search over tau1)."""
    t = np.asarray(maturities, dtype=float)
    y = np.asarray(yields, dtype=float)
    if t.shape != y.shape or t.size < 3:
        raise ValueError("maturities and yields must have identical shape with at least 3 points")

    def solve_betas(tau1: float) -> tuple[np.ndarray, float]:
        l1, l2 = _ns_loadings(t, tau1)
        X = np.column_stack([np.ones_like(t), l1, l2])
        b, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        sse = float(np.sum((y - X @ b) ** 2))
        return b, sse

    # the SSE is non-convex in tau: coarse log grid first, then refine around the best cell
    grid = np.geomspace(tau_bounds[0], tau_bounds[1], 200)
    sses = [solve_betas(float(g))[1] for g in grid]
    i = int(np.argmin(sses))
    res = minimize_scalar(lambda u: solve_betas(float(np.exp(u)))[1], method="bounded", options={"xatol": 1e-10},
                          bounds=(np.log(grid[max(i - 1, 0)]), np.log(grid[min(i + 1, grid.size - 1)])))
    tau_hat = float(np.exp(res.x)) if res.fun <= sses[i] else float(grid[i])
    if min(tau_hat / tau_bounds[0], tau_bounds[1] / tau_hat) < 1.0 + 1e-4:
        warnings.warn(f"Nelson-Siegel tau={tau_hat:.6g} sits on a bound of {tau_bounds}", RuntimeWarning, stacklevel=2)
    b, sse = solve_betas(tau_hat)
    rmse = float(np.sqrt(sse / len(t)))
    return NSSParams(beta0=float(b[0]), beta1=float(b[1]), beta2=float(b[2]), tau1=tau_hat), rmse


# --------------------------------------------------------------------------------------------------- Bond Analytics
def bond_cashflows(face: float, coupon_rate: float, maturity: float, freq: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Return (times_in_years, cashflows) for a standard fixed-coupon bullet bond."""
    if not (face > 0 and maturity > 0 and freq >= 1 and coupon_rate >= 0):
        raise ValueError("Invalid bond parameters")
    # schedule runs backward from maturity: T, T - 1/f, ... > 0 (a short first period is a stub)
    n = max(1, int(np.ceil(maturity * freq - 1e-9)))
    times = float(maturity) - np.arange(n - 1, -1, -1, dtype=float) / freq
    cf = np.full(n, face * coupon_rate / freq, dtype=float)
    cf[-1] += face
    return times, cf


def bond_accrued_interest(face: float, coupon_rate: float, maturity: float, freq: int = 2) -> float:
    """Coupon accrued since the last (notional) coupon date; zero when maturity is on the coupon grid."""
    times, _ = bond_cashflows(face, coupon_rate, maturity, freq)
    return float(face * coupon_rate / freq * max(0.0, 1.0 - times[0] * freq))


def bond_price(
    face: float, coupon_rate: float, maturity: float, ytm: float, freq: int = 2
) -> float:
    """Dirty (full) price from nominal yield compounded `freq` times per year; clean = this - bond_accrued_interest."""
    times, cf = bond_cashflows(face, coupon_rate, maturity, freq)
    disc = (1.0 + ytm / freq) ** (-freq * times)
    return float(np.sum(cf * disc))


def bond_ytm(
    price: float, face: float, coupon_rate: float, maturity: float, freq: int = 2
) -> float:
    """Solve for yield-to-maturity (``price`` is the dirty price) using Brent's method."""
    if price <= 0:
        raise ValueError("price must be > 0")
    return float(brentq(lambda y: bond_price(face, coupon_rate, maturity, y, freq) - price, -0.5, 5.0, xtol=1e-12))


def bond_risk_metrics(
    face: float, coupon_rate: float, maturity: float, ytm: float, freq: int = 2
) -> dict[str, float]:
    """Price, Macaulay duration, modified duration, convexity, and DV01 (price drop per +1 bp)."""
    times, cf = bond_cashflows(face, coupon_rate, maturity, freq)
    step = 1.0 + ytm / freq
    if step <= 0.0:
        raise ValueError("Require 1 + ytm / freq > 0")
    pv = cf * (step ** (-freq * times))
    price = float(np.sum(pv))
    mac_dur = float(np.sum(times * pv) / price)
    mod_dur = mac_dur / step
    conv = float(np.sum(pv * times * (times + 1.0 / freq)) / (price * step * step))
    dv01 = mod_dur * price * 1e-4
    accrued = bond_accrued_interest(face, coupon_rate, maturity, freq)
    return {
        "price": price,
        "accrued_interest": accrued,
        "clean_price": price - accrued,
        "macaulay_duration": mac_dur,
        "modified_duration": mod_dur,
        "convexity": conv,
        "dv01": dv01,
    }


def key_rate_durations(
    face: float,
    coupon_rate: float,
    maturity: float,
    zero_curve_fn,
    knots: np.ndarray,
    bump: float = 1e-4,
    freq: int = 2,
) -> np.ndarray:
    """Key-rate durations via symmetric tent bumps on a continuously compounded zero curve."""
    knots = np.asarray(knots, dtype=float)
    if knots.ndim != 1 or knots.size < 2 or np.any(np.diff(knots) <= 0):
        raise ValueError("knots must be strictly increasing 1-D array with >= 2 points")
    times, cf = bond_cashflows(face, coupon_rate, maturity, freq)
    base_z = np.asarray(zero_curve_fn(times), dtype=float)
    p0 = float(np.sum(cf * np.exp(-base_z * times)))
    krds = np.zeros(len(knots), dtype=float)
    for i, k in enumerate(knots):
        tent = np.zeros_like(times)
        if i == 0:
            left = times <= k
            tent[left] = 1.0
        else:
            kl = knots[i - 1]
            m = (times > kl) & (times <= k)
            tent[m] = (times[m] - kl) / (k - kl)
        if i == len(knots) - 1:
            right = times >= k
            tent[right] = 1.0
        else:
            kr = knots[i + 1]
            m = (times > k) & (times < kr)
            tent[m] = (kr - times[m]) / (kr - k)
        p_up = float(np.sum(cf * np.exp(-(base_z + bump * tent) * times)))
        p_dn = float(np.sum(cf * np.exp(-(base_z - bump * tent) * times)))
        krds[i] = -(p_up - p_dn) / (2.0 * bump * p0)
    return krds
