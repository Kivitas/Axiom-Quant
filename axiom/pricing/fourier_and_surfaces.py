"""Fourier option pricing (COS, Carr-Madan FFT, Lewis), SVI volatility surfaces, and Dupire local volatility.

All characteristic functions ``cf(u)`` follow the Axiom-Quant convention (matching
``axiom.stochastic.heston._cf``):

    cf(u) = E_Q[exp(i * u * ln S_T)].
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.integrate import quad
from scipy.interpolate import RectBivariateSpline
from scipy.optimize import minimize


def _check_kind(kind: str) -> str:
    k = kind.lower()
    if k not in ("call", "put"):
        raise ValueError("kind must be 'call' or 'put'")
    return k


def _cos_chi(k: np.ndarray, a: float, b: float, c: float, d: float) -> np.ndarray:
    """Fang & Oosterlee (2008) cosine coefficients chi_k(c, d)."""
    ba = b - a
    omega = k * np.pi / ba
    ed = np.exp(d)
    ec = np.exp(c)
    return (
        np.cos(omega * (d - a)) * ed
        - np.cos(omega * (c - a)) * ec
        + omega * (np.sin(omega * (d - a)) * ed - np.sin(omega * (c - a)) * ec)
    ) / (1.0 + omega * omega)


def _cos_psi(k: np.ndarray, a: float, b: float, c: float, d: float) -> np.ndarray:
    """Fang & Oosterlee (2008) cosine coefficients psi_k(c, d)."""
    ba = b - a
    out = np.empty_like(k, dtype=float)
    zero = k == 0
    out[zero] = d - c
    nz = ~zero
    if np.any(nz):
        omega = k[nz] * np.pi / ba
        out[nz] = (np.sin(omega * (d - a)) - np.sin(omega * (c - a))) / omega
    return out


def _estimate_cumulants(cf_ret: Callable[[np.ndarray], np.ndarray], h: float = 1e-3) -> tuple[float, float, float]:
    """Estimate (c1, c2, c4) of log(S_T / S_0) via central finite differences of log(cf_ret(u)).

    A first pass gets the scale c2; the second uses h = 0.01 / sqrt(c2) so that rounding noise in c4 stays ~1e-7 c2^2.
    """

    def diffs(h: float) -> tuple[float, float, float]:
        u = np.array([-2.0 * h, -h, 0.0, h, 2.0 * h], dtype=float)
        vals = np.asarray(cf_ret(u), dtype=np.complex128)
        if np.any(~np.isfinite(vals)) or np.any(np.abs(vals) == 0.0):
            raise ValueError("characteristic function is zero or non-finite near u=0: pass c1, c2, c4 or a, b")
        psi = np.log(vals)
        im = np.unwrap(psi.imag)
        re = psi.real
        c1 = float((im[3] - im[1]) / (2.0 * h))
        c2 = float(-(re[3] - 2.0 * re[2] + re[1]) / (h * h))
        c4 = float((re[4] - 4.0 * re[3] + 6.0 * re[2] - 4.0 * re[1] + re[0]) / (h**4))
        return c1, c2, c4

    c1, c2, _ = diffs(h)
    h2 = min(0.01 / np.sqrt(max(c2, 1e-12)), 0.5 / max(abs(c1), 1e-12), 100.0)
    c1, c2, c4 = diffs(h2)
    return c1, max(c2, 1e-12), max(c4, 0.0)


def cos_price(
    cf: Callable[[np.ndarray], np.ndarray],
    S0: float,
    K: float | np.ndarray,
    r: float,
    T: float,
    kind: str = "call",
    q: float = 0.0,
    N: int | None = None,
    L: float = 10.0,
    c1: float | None = None,
    c2: float | None = None,
    c4: float | None = None,
    a: float | None = None,
    b: float | None = None,
):
    """Fang & Oosterlee (2008) COS method European option pricer.

    ``cf(u)`` must return ``E[exp(i * u * ln S_T)]`` for 1D real array ``u``.
    Supports scalar or 1D array strike ``K``.  With ``N=None`` the number of terms is doubled from 128 until the prices
    settle (change < 1e-9 S0), warning if they have not by 2^18; an explicit ``N`` is used as given, unchecked.
    """
    if N is None:
        kw = dict(kind=kind, q=q, L=L, c1=c1, c2=c2, c4=c4, a=a, b=b)
        n = 128
        prev = cos_price(cf, S0, K, r, T, N=n, **kw)
        while n < 2**18:
            n *= 2
            cur = cos_price(cf, S0, K, r, T, N=n, **kw)
            if np.max(np.abs(np.asarray(cur) - np.asarray(prev))) < 1e-9 * S0:
                return cur
            prev = cur
        warnings.warn(f"COS series did not converge at N={n}", RuntimeWarning, stacklevel=2)
        return prev
    knd = _check_kind(kind)
    is_scalar = np.ndim(K) == 0
    K_arr = np.atleast_1d(np.asarray(K, dtype=float))
    if S0 <= 0.0 or np.any(K_arr <= 0.0) or T < 0.0:
        raise ValueError("Require S0 > 0, K > 0, T >= 0")
    if N < 8:
        raise ValueError("Require N >= 8")

    disc_r = float(np.exp(-r * T))
    disc_q = float(np.exp(-q * T))
    if T == 0.0:
        out = np.maximum(S0 - K_arr, 0.0) if knd == "call" else np.maximum(K_arr - S0, 0.0)
        return float(out[0]) if is_scalar else out

    log_S0 = float(np.log(S0))
    x = np.log(S0 / K_arr)

    def cf_ret(u: np.ndarray) -> np.ndarray:
        return np.asarray(cf(u), dtype=np.complex128) * np.exp(-1j * u * log_S0)

    if a is None or b is None:
        if c1 is None or c2 is None:
            est_c1, est_c2, est_c4 = _estimate_cumulants(cf_ret)
            c1_v = est_c1 if c1 is None else float(c1)
            c2_v = est_c2 if c2 is None else float(c2)
            c4_v = est_c4 if c4 is None else float(c4)
        else:
            c1_v = float(c1)
            c2_v = max(float(c2), 1e-12)
            c4_v = max(0.0 if c4 is None else float(c4), 0.0)
        # Keep truncation domain wide enough for log-moneyness shifts and heavy tails
        rad = float(L * np.sqrt(c2_v + np.sqrt(c4_v)))
        a_v = float(c1_v + min(float(np.min(x)), 0.0) - rad) if a is None else float(a)
        b_v = float(c1_v + max(float(np.max(x)), 0.0) + rad) if b is None else float(b)
    else:
        a_v, b_v = float(a), float(b)

    if not (a_v < b_v):
        raise ValueError("Require truncation bounds a < b")

    k = np.arange(N, dtype=float)
    u = k * np.pi / (b_v - a_v)
    phi = cf_ret(u)

    # Price puts directly (avoids exp(b) overflow for wide tails) and recover calls via put-call parity.
    c_lo = min(a_v, 0.0)
    d_hi = min(b_v, 0.0)
    if d_hi <= c_lo:
        put_val = np.zeros_like(K_arr)
    else:
        vk_put = (2.0 / (b_v - a_v)) * (-_cos_chi(k, a_v, b_v, c_lo, d_hi) + _cos_psi(k, a_v, b_v, c_lo, d_hi))
        vk_put[0] *= 0.5
        weighted = phi * vk_put
        if N <= 4096:
            put_val = disc_r * K_arr * (np.exp(1j * np.outer(x - a_v, u)) @ weighted).real
        else:  # row by row keeps memory O(N)
            put_val = disc_r * K_arr * np.array([(np.exp(1j * (xi - a_v) * u) @ weighted).real for xi in x])

    if knd == "put":
        out = put_val
    else:
        out = put_val + S0 * disc_q - K_arr * disc_r
    out = np.maximum(out, 0.0)
    return float(out[0]) if is_scalar else out


def carr_madan_fft(
    cf: Callable[[np.ndarray], np.ndarray],
    S0: float,
    r: float,
    T: float,
    q: float = 0.0,
    N: int = 4096,
    eta: float = 0.25,
    alpha: float = 1.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Carr & Madan (1999) FFT European call pricer.

    ``cf(u)`` returns ``E[exp(i * u * ln S_T)]``. Returns ``(strikes, call_prices)``.
    """
    if S0 <= 0.0 or T <= 0.0 or eta <= 0.0 or alpha <= 0.0 or N < 16:
        raise ValueError("Invalid Carr-Madan FFT parameters")

    lam = 2.0 * np.pi / (N * eta)
    k_min = float(np.log(S0)) - 0.5 * N * lam
    j = np.arange(N, dtype=float)
    v = j * eta
    k = k_min + j * lam

    u_shift = v - (alpha + 1.0) * 1j
    phi = np.asarray(cf(u_shift), dtype=np.complex128)
    denom = alpha * alpha + alpha - v * v + 1j * (2.0 * alpha + 1.0) * v
    psi = np.exp(-r * T) * phi / denom

    # Simpson's rule weights
    w = (eta / 3.0) * (3.0 + np.where((np.arange(N) % 2) == 0, -1.0, 1.0))
    w[0] = eta / 3.0

    fft_in = np.exp(-1j * k_min * v) * psi * w
    fft_out = np.fft.fft(fft_in).real
    calls = np.exp(-alpha * k) / np.pi * fft_out
    strikes = np.exp(k)
    return strikes, calls


def lewis_call(
    cf: Callable[[np.ndarray], np.ndarray],
    S0: float,
    K: float,
    r: float,
    T: float,
    q: float = 0.0,
) -> float:
    """Alan Lewis (2001) Fourier-integral European call price.

    ``cf(u)`` returns ``E[exp(i * u * ln S_T)]``.
    """
    if S0 <= 0.0 or K <= 0.0 or T < 0.0:
        raise ValueError("Require S0 > 0, K > 0, T >= 0")
    if T == 0.0:
        return float(max(S0 - K, 0.0))

    F = S0 * np.exp((r - q) * T)
    log_F = np.log(F)
    k = float(np.log(K / F))

    def integrand(u: float) -> float:
        z = u - 0.5j
        phi_norm = complex(cf(z)) * np.exp(-1j * z * log_F)
        return float((np.exp(-1j * u * k) * phi_norm).real / (u * u + 0.25))

    integral, _ = quad(integrand, 0.0, np.inf, limit=400)
    price = S0 * np.exp(-q * T) - np.sqrt(S0 * K) * np.exp(-0.5 * (r + q) * T) / np.pi * integral
    return float(max(price, 0.0))


# --------------------------------------------------------------------------------------------- SVI Volatility Surface
@dataclass(frozen=True)
class SVIParams:
    """Raw SVI total implied variance parameters (Gatheral 2004)."""

    a: float
    b: float
    rho: float
    m: float
    sigma: float

    def __post_init__(self):
        if not all(np.isfinite(x) for x in (self.a, self.b, self.rho, self.m, self.sigma)):
            raise ValueError("SVIParams must be finite")
        if self.b < 0.0 or not (-1.0 < self.rho < 1.0) or self.sigma <= 0.0:
            raise ValueError("Require b >= 0, -1 < rho < 1, sigma > 0")

    def min_variance(self) -> float:
        return float(self.a + self.b * self.sigma * np.sqrt(1.0 - self.rho * self.rho))

    def is_non_negative(self) -> bool:
        return self.min_variance() >= 0.0


def svi_total_variance(k, p: SVIParams):
    """Raw SVI total variance w(k) = a + b * (rho * (k - m) + sqrt((k - m)^2 + sigma^2))."""
    k_a = np.asarray(k, dtype=float)
    dx = k_a - p.m
    w = p.a + p.b * (p.rho * dx + np.sqrt(dx * dx + p.sigma * p.sigma))
    return float(w) if np.ndim(k) == 0 else w


def svi_g_function(k, p: SVIParams):
    """Gatheral & Jacquier (2014) butterfly-arbitrage density factor g(k)."""
    k_a = np.asarray(k, dtype=float)
    dx = k_a - p.m
    root = np.sqrt(dx * dx + p.sigma * p.sigma)
    w = p.a + p.b * (p.rho * dx + root)
    wp = p.b * (p.rho + dx / root)
    wpp = p.b * (p.sigma * p.sigma) / (root**3)
    with np.errstate(divide="ignore", invalid="ignore"):
        g = (1.0 - k_a * wp / (2.0 * w)) ** 2 - 0.25 * wp * wp * (1.0 / w + 0.25) + 0.5 * wpp
    return float(g) if np.ndim(k) == 0 else g


def svi_rn_density(K, F: float, T: float, p: SVIParams):
    """Exact undiscounted risk-neutral density q(K, T) implied by an SVI total variance slice.

    q(K, T) = g(k) / sqrt(2 * pi * w(k)) * exp(-d2^2 / 2) / K,
    with k = ln(K / F) and d2 = -k / sqrt(w(k)) - sqrt(w(k)) / 2.
    """
    if F <= 0.0 or T <= 0.0:
        raise ValueError("Require F > 0 and T > 0")
    K_a = np.asarray(K, dtype=float)
    if np.any(K_a <= 0.0):
        raise ValueError("Require K > 0")
    k = np.log(K_a / F)
    w = np.asarray(svi_total_variance(k, p), dtype=float)
    if np.any(w <= 0.0):
        raise ValueError("SVI total variance must be strictly positive to compute density")
    g = np.asarray(svi_g_function(k, p), dtype=float)
    sw = np.sqrt(w)
    d2 = -k / sw - 0.5 * sw
    q = g / np.sqrt(2.0 * np.pi * w) * np.exp(-0.5 * d2 * d2) / K_a
    return float(q) if np.ndim(K) == 0 else q


def calibrate_svi(
    k: np.ndarray,
    total_var: np.ndarray,
    weights: np.ndarray | None = None,
    butterfly_penalty: float = 0.0,
) -> SVIParams:
    """Calibrate raw SVI parameters to total implied variance quotes ``(k, w)``."""
    k_a = np.asarray(k, dtype=float)
    w_a = np.asarray(total_var, dtype=float)
    if k_a.ndim != 1 or w_a.shape != k_a.shape or k_a.size < 5:
        raise ValueError("Need 1D arrays k and total_var of equal length >= 5")
    if np.any(w_a <= 0.0):
        raise ValueError("total_var must be strictly positive")
    wt = np.ones_like(w_a) if weights is None else np.asarray(weights, dtype=float)
    wt = wt / np.maximum(wt.sum(), 1e-30)

    # fit w / mean(w) so tolerances, floors and start points do not depend on the level of total variance
    scale = float(w_a.mean())
    w_a = w_a / scale
    w_min = float(w_a.min())
    w_max = float(w_a.max())
    k_span = max(float(k_a.max() - k_a.min()), 0.5)
    k_min_idx = int(np.argmin(w_a))
    m_init = float(k_a[k_min_idx])
    b_scale = max((w_max - w_min) / k_span, 0.05)

    bounds = [
        (-w_max, w_max * 2.0),
        (1e-6, 10.0),
        (-0.999, 0.999),
        (float(k_a.min()) - k_span, float(k_a.max()) + k_span),
        (1e-4, 5.0 * k_span),
    ]

    def loss(theta: np.ndarray) -> float:
        a, b, rho, m, sigma = theta
        dx = k_a - m
        root = np.sqrt(dx * dx + sigma * sigma)
        w_hat = a + b * (rho * dx + root)
        min_w = a + b * sigma * np.sqrt(max(1.0 - rho * rho, 0.0))
        pen = 0.0
        if min_w < 1e-8:
            pen += 1e3 * (1e-8 - min_w) ** 2
        if np.any(w_hat <= 1e-8):
            pen += 1e3 * float(np.sum(np.maximum(1e-8 - w_hat, 0.0) ** 2))
        if butterfly_penalty > 0.0 and np.all(w_hat > 1e-8):
            wp = scale * b * (rho + dx / root)
            wpp = scale * b * (sigma * sigma) / (root**3)
            wr = scale * w_hat
            g = (1.0 - k_a * wp / (2.0 * wr)) ** 2 - 0.25 * wp * wp * (1.0 / wr + 0.25) + 0.5 * wpp
            pen += butterfly_penalty * float(np.sum(np.maximum(-g, 0.0) ** 2)) / scale**2
        err = float(np.sum(wt * (w_hat - w_a) ** 2))
        return err + pen

    starts = [
        np.array([0.5 * w_min, b_scale, -0.3, m_init, 0.2 * k_span]),
        np.array([0.8 * w_min, 0.5 * b_scale, -0.6, m_init, 0.1 * k_span]),
        np.array([0.2 * w_min, 1.5 * b_scale, 0.0, 0.0, 0.3 * k_span]),
        np.array([0.5 * w_min, b_scale, 0.3, m_init, 0.25 * k_span]),
    ]
    best = None
    for s in starts:
        s_clip = np.array([np.clip(val, lo + 1e-7, hi - 1e-7) for val, (lo, hi) in zip(s, bounds)])
        res = minimize(loss, s_clip, method="L-BFGS-B", bounds=bounds, options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 2000})
        if best is None or res.fun < best.fun:
            best = res

    a, b, rho, m, sigma = (float(x) for x in best.x)
    return SVIParams(a=a * scale, b=b * scale, rho=float(np.clip(rho, -0.9999, 0.9999)), m=m, sigma=max(sigma, 1e-6))


# --------------------------------------------------------------------------------------------- Dupire Local Vol
def dupire_local_vol_fn(
    call_surface: np.ndarray,
    strikes: np.ndarray,
    maturities: np.ndarray,
    S0: float,
    r: float,
    q: float = 0.0,
    min_vol: float = 1e-4,
    max_vol: float = 5.0,
    fill_value: float | None = None,
    rtol: float = 0.01,
) -> Callable[[np.ndarray, float], np.ndarray]:
    """Construct a Dupire (1994) local volatility function ``sigma_fn(S, t)`` compatible with ``axiom.pde.cn``.

    Parameters
    ----------
    call_surface : array of shape ``(len(strikes), len(maturities))``
        European call prices ``C(K_i, T_j)``.
    fill_value, rtol :
        Where the surface does not determine the local vol (Dupire numerator or denominator not positive, result outside
        ``[min_vol, max_vol]``, or differing by more than ``rtol`` from the same formula on every other quote) ``sigma_fn``
        returns NaN, or ``fill_value`` if the caller asks for one (``cn`` needs a number everywhere).
        ``sigma_fn.valid_mask(S, t)`` reports which points are determined by the data.  Spots and times outside the grid
        take the value at the nearest edge.
    strikes : 1D strictly increasing array of strikes ``K > 0``.
    maturities : 1D strictly increasing array of maturities ``T > 0``.
    """
    K = np.asarray(strikes, dtype=float)
    T = np.asarray(maturities, dtype=float)
    C = np.asarray(call_surface, dtype=float)
    if C.shape != (K.size, T.size):
        raise ValueError(f"call_surface shape {C.shape} must match (len(strikes), len(maturities)) = {(K.size, T.size)}")
    if np.any(np.diff(K) <= 0.0) or np.any(np.diff(T) <= 0.0):
        raise ValueError("strikes and maturities must be strictly increasing")
    if np.any(K <= 0.0) or np.any(T <= 0.0) or S0 <= 0.0:
        raise ValueError("Require S0, strikes, maturities > 0")

    kx = min(3, K.size - 1)
    ky = min(3, T.size - 1)
    spline = RectBivariateSpline(K, T, C, kx=kx, ky=ky)
    # second fit on every other quote: the change between the two estimates the discretisation error
    ic = np.unique(np.r_[0 : K.size : 2, K.size - 1])
    it = np.unique(np.r_[0 : T.size : 2, T.size - 1]) if T.size > 6 else np.arange(T.size)
    coarse = RectBivariateSpline(K[ic], T[it], C[np.ix_(ic, it)], kx=min(3, ic.size - 1), ky=min(3, it.size - 1))

    K_min, K_max = float(K[0]), float(K[-1])
    T_min, T_max = float(T[0]), float(T[-1])

    def estimate(spl, k_eval, t_eval) -> np.ndarray:
        num = (
            spl.ev(k_eval, t_eval, dx=0, dy=1)
            + (r - q) * k_eval * spl.ev(k_eval, t_eval, dx=1, dy=0)
            + q * spl.ev(k_eval, t_eval)
        )
        den = 0.5 * k_eval * k_eval * spl.ev(k_eval, t_eval, dx=2, dy=0)
        ok = (den > 1e-12) & (num > 0.0)
        return np.sqrt(np.where(ok, num / np.where(ok, den, 1.0), np.nan))

    def raw(S, t: float) -> np.ndarray:
        S_flat = np.atleast_1d(np.asarray(S, dtype=float)).ravel()
        k_eval = np.clip(S_flat, K_min, K_max)
        t_eval = np.full_like(k_eval, float(np.clip(t, T_min, T_max)))
        lv = estimate(spline, k_eval, t_eval)
        with np.errstate(invalid="ignore"):
            ok = (lv >= min_vol) & (lv <= max_vol) & (np.abs(lv - estimate(coarse, k_eval, t_eval)) <= rtol * lv)
        return np.where(ok, lv, np.nan).reshape(np.shape(S))

    def sigma_fn(S, t: float):
        lv = raw(S, t)
        if fill_value is not None:
            lv = np.where(np.isfinite(lv), lv, fill_value)
        return float(lv) if np.ndim(S) == 0 else lv

    sigma_fn.valid_mask = lambda S, t: np.isfinite(raw(S, t))  # type: ignore[attr-defined]
    return sigma_fn
