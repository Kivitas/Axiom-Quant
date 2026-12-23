"""Spectral random matrix theory: exact Tracy-Widom (Bornemann), BBP optimal shrinkage,
Ledoit-Wolf (2020) analytical nonlinear shrinkage, and free probability convolutions.

Pure NumPy/SciPy implementation with no external optional dependencies.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache

import numpy as np
from scipy import optimize, special

# --------------------------------------------------------------------------- Bornemann (2010) Tracy-Widom


@lru_cache(maxsize=16)
def _leggauss(m: int) -> tuple[np.ndarray, np.ndarray]:
    t, w = np.polynomial.legendre.leggauss(m)
    return t, w


def _tw_cdf_scalar(s: float, beta: int, m: int) -> float:
    """Evaluate F_beta(s) via Bornemann's (2010) Nystrom Fredholm determinant solver.

    Uses the smooth map x(t) = s + c * tan(pi/4 * (1 + t)) from (-1, 1) to (s, inf):
    * beta = 2 (Airy kernel):      K_Ai(x, y) = (Ai(x) Ai'(y) - Ai'(x) Ai(y)) / (x - y),
                                   K_Ai(x, x) = Ai'(x)^2 - x Ai(x)^2.
    * beta = 1 (Ferrari-Spohn):    B(x, y) = 0.5 * Ai((x + y) / 2).
    """
    if not np.isfinite(s):
        return 0.0 if s < 0 else 1.0
    if s > 15.0:
        return 1.0
    t, w = _leggauss(m)
    c = 10.0
    u = 0.25 * np.pi * (1.0 + t)
    x = s + c * np.tan(u)
    dx = c * 0.25 * np.pi / (np.cos(u) ** 2)
    sw = np.sqrt(w * dx)
    if beta == 1:
        ai, _, _, _ = special.airy(0.5 * (x[:, None] + x[None, :]))
        K = 0.5 * ai
    elif beta == 2:
        ai, aip, _, _ = special.airy(x)
        diff = x[:, None] - x[None, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            K = (ai[:, None] * aip[None, :] - aip[:, None] * ai[None, :]) / diff
        diag = aip**2 - x * ai**2
        np.fill_diagonal(K, diag)
    else:
        raise ValueError(f"beta must be 1 or 2 (got {beta})")
    A = np.eye(m) - (sw[:, None] * K) * sw[None, :]
    val = float(np.linalg.det(A))
    return float(np.clip(val, 0.0, 1.0))


def tracy_widom_cdf(s: float | np.ndarray, beta: int = 1, m: int = 40) -> float | np.ndarray:
    """Exact Tracy-Widom CDF F_beta(s) for beta in {1, 2} via Bornemann's (2010) Fredholm determinant Nystrom method."""
    if beta not in (1, 2):
        raise ValueError(f"beta must be 1 or 2 (got {beta})")
    if m < 4:
        raise ValueError(f"quadrature order m must be >= 4 (got {m})")
    if np.ndim(s) == 0:
        return _tw_cdf_scalar(float(s), beta, m)
    arr = np.asarray(s, dtype=float)
    out = np.array([_tw_cdf_scalar(float(v), beta, m) for v in arr.ravel()], dtype=float)
    return out.reshape(arr.shape)


def tracy_widom_quantile(alpha: float, beta: int = 1, m: int = 40) -> float:
    """Exact Tracy-Widom quantile F_beta^{-1}(alpha) for alpha in (0, 1), beta in {1, 2}."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1) (got {alpha})")
    if beta not in (1, 2):
        raise ValueError(f"beta must be 1 or 2 (got {beta})")
    lo, hi = -8.0, 6.0
    while _tw_cdf_scalar(lo, beta, m) > alpha and lo > -20.0:
        lo -= 4.0
    while _tw_cdf_scalar(hi, beta, m) < alpha and hi < 20.0:
        hi += 4.0
    return float(optimize.brentq(lambda s: _tw_cdf_scalar(s, beta, m) - alpha, lo, hi, xtol=1e-12, rtol=1e-12))


def tw_edge_exact(N: int, T: int, alpha: float = 0.95, second_order: bool = True) -> float:
    """Upper edge for the largest sample eigenvalue of a white Wishart covariance (divided by n = T - 1).

    Uses the exact Bornemann (2010) TW1 quantile at level ``alpha``.
    * ``second_order=True``: Ma (2012) second-order centering/scaling with (n - 1/2, N - 1/2).
    * ``second_order=False``: Johnstone (2001) centering/scaling with (n, N) where n = T - 1.
    """
    if T <= 1 or N < 1:
        raise ValueError(f"need T > 1 and N >= 1 (got N={N}, T={T})")
    n = T - 1.0
    if second_order:
        sn = np.sqrt(n - 0.5)
        sp = np.sqrt(N - 0.5)
    else:
        sn = np.sqrt(n)
        sp = np.sqrt(N)
    a = sn + sp
    mu = a**2 / n
    sig = (a / n) * (1.0 / sn + 1.0 / sp) ** (1.0 / 3.0)
    z = tracy_widom_quantile(alpha, beta=1)
    return float(mu + z * sig)


# --------------------------------------------------------------------------- BBP phase transition & spike shrinkage


def bbp_invert(ell: float | np.ndarray, q: float) -> float | np.ndarray:
    """Invert the BBP map ell = lam * (1 + q / (lam - 1)) for the population spike lam > 1 + sqrt(q).

    Eigenvalues at or below the Marchenko-Pastur upper edge (1 + sqrt(q))^2 are submerged in the bulk and map to 1.0.
    """
    if q <= 0:
        raise ValueError("q must be > 0")
    hi = (1.0 + np.sqrt(q)) ** 2
    scalar = np.ndim(ell) == 0
    arr = np.asarray(ell, dtype=float)
    out = np.ones_like(arr, dtype=float)
    mask = arr > hi
    if np.any(mask):
        e = arr[mask]
        b = e + 1.0 - q
        disc = np.maximum(b**2 - 4.0 * e, 0.0)
        out[mask] = 0.5 * (b + np.sqrt(disc))
    return float(out) if scalar else out


def bbp_overlap(lam: float | np.ndarray, q: float) -> float | np.ndarray:
    """Asymptotic squared cosine overlap |<v, v_hat>|^2 between population and sample spike eigenvectors (BBP).

    c^2(lam, q) = (1 - q / (lam - 1)^2) / (1 + q / (lam - 1)) for lam > 1 + sqrt(q), else 0.
    """
    if q <= 0:
        raise ValueError("q must be > 0")
    thr = 1.0 + np.sqrt(q)
    scalar = np.ndim(lam) == 0
    arr = np.asarray(lam, dtype=float)
    out = np.zeros_like(arr, dtype=float)
    mask = arr > thr
    if np.any(mask):
        d = arr[mask] - 1.0
        out[mask] = np.clip((1.0 - q / (d * d)) / (1.0 + q / d), 0.0, 1.0)
    return float(out) if scalar else out


def spiked_shrink(C: np.ndarray, T: int, loss: str = "frobenius") -> np.ndarray:
    """Optimal eigenvalue shrinkage for the spiked identity covariance/correlation model (Donoho, Gavish & Johnstone 2018).

    Bulk eigenvalues ell <= (1 + sqrt(q))^2 (q = N / T) are shrunk to 1.0.
    Outlying spikes ell > (1 + sqrt(q))^2 are mapped through the BBP inverse lam = bbp_invert(ell, q) and overlap
    c^2 = bbp_overlap(lam, q), s^2 = 1 - c^2:
    * ``loss='frobenius'``: eta = lam * c^2 + s^2
    * ``loss='stein'``:     eta = 1 / (c^2 / lam + s^2)
    """
    if loss not in ("frobenius", "stein"):
        raise ValueError(f"loss must be 'frobenius' or 'stein' (got {loss!r})")
    C = np.asarray(C, dtype=float)
    if C.ndim != 2 or C.shape[0] != C.shape[1]:
        raise ValueError("C must be a square 2-D matrix")
    if T < 1:
        raise ValueError("T must be >= 1")
    N = C.shape[0]
    q = N / float(T)
    Cs = 0.5 * (C + C.T)
    w, V = np.linalg.eigh(Cs)
    lam = bbp_invert(w, q)
    c2 = bbp_overlap(lam, q)
    s2 = 1.0 - c2
    if loss == "frobenius":
        eta = lam * c2 + s2
    else:
        eta = 1.0 / (c2 / lam + s2)
    out = (V * eta) @ V.T
    return 0.5 * (out + out.T)


# --------------------------------------------------------------------------- Ledoit-Wolf (2020) nonlinear shrinkage


def _pav(y: np.ndarray) -> np.ndarray:
    """Pool Adjacent Violators (PAV) algorithm for non-decreasing isotonic regression."""
    n = len(y)
    if n <= 1:
        return y.copy()
    sums: list[float] = []
    counts: list[int] = []
    for val in y:
        sums.append(float(val))
        counts.append(1)
        while len(sums) >= 2 and sums[-2] / counts[-2] > sums[-1] / counts[-1]:
            sums[-2] += sums[-1]
            counts[-2] += counts[-1]
            sums.pop()
            counts.pop()
    out = np.empty(n, dtype=float)
    pos = 0
    for s, c in zip(sums, counts):
        out[pos : pos + c] = s / c
        pos += c
    return out


def lw_nonlinear_shrink(X: np.ndarray) -> np.ndarray:
    """Ledoit-Wolf (2020) analytical nonlinear shrinkage covariance estimator.

    Uses the locally scaled Epanechnikov kernel density estimate and its exact Hilbert transform
    (bandwidth h = n^{-1/3}, n = T - 1 degrees of freedom), handles both q = N/n <= 1 and q > 1,
    and applies PAV isotonic regression to guarantee non-decreasing shrunk eigenvalues.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be a 2-D array of shape (T, N)")
    T, p = X.shape
    if T <= 1 or p < 1:
        raise ValueError(f"need T > 1 and N >= 1 (got T={T}, N={p})")
    n = T - 1
    c = p / float(n)
    Xc = X - X.mean(axis=0)
    S = (Xc.T @ Xc) / n
    S = 0.5 * (S + S.T)

    lam, V = np.linalg.eigh(S)
    # Use the m = min(p, n) positive sample eigenvalues
    start = max(0, p - n)
    lam_pos = lam[start:].copy()
    scale_floor = 1e-12 * max(float(np.max(lam_pos)), 1.0)
    lam_pos = np.maximum(lam_pos, scale_floor)

    h = n ** (-1.0 / 3.0)
    hj = lam_pos * h  # locally scaled bandwidth, shape (m,)

    # Scaled pairwise differences x_{ij} = (lam_i - lam_j) / (lam_j * h)
    sqrt5 = np.sqrt(5.0)
    x = (lam_pos[:, None] - lam_pos[None, :]) / hj[None, :]
    in_supp = np.abs(x) < sqrt5

    # Epanechnikov kernel density estimate f_tilde(lam_i)
    ep = np.where(in_supp, (3.0 / (4.0 * sqrt5)) * (1.0 - (x * x) / 5.0), 0.0)
    f_tilde = np.mean(ep / hj[None, :], axis=1)

    # Exact Hilbert transform of the Epanechnikov kernel (LW 2020 Eq. 3.3)
    # H(x) = -3/(10*pi)*x + 3/(4*sqrt(5)*pi)*(1 - x^2/5)*log(|(sqrt(5)-x)/(sqrt(5)+x)|)
    H = -(3.0 / (10.0 * np.pi)) * x
    num = np.abs(sqrt5 - x)
    den = np.abs(sqrt5 + x)
    safe = (num > 1e-15) & (den > 1e-15)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_term = np.where(safe, np.log(num / den), 0.0)
    H = H + (3.0 / (4.0 * sqrt5 * np.pi)) * (1.0 - (x * x) / 5.0) * log_term
    Hf_tilde = np.mean(H / hj[None, :], axis=1)

    if p <= n:
        # Case c = p / n <= 1: m = p
        a = np.pi * c * lam_pos * f_tilde
        b = 1.0 - c - np.pi * c * lam_pos * Hf_tilde
        d_pos = lam_pos / (a * a + b * b)
        d_hat = _pav(np.maximum(d_pos, scale_floor))
    else:
        # Case c = p / n > 1: m = n positive eigenvalues + (p - n) zero eigenvalues
        a = np.pi * lam_pos * f_tilde
        b = np.pi * Hf_tilde * lam_pos
        d_pos = lam_pos / (a * a + b * b)
        d_pos = _pav(np.maximum(d_pos, scale_floor))
        # Null-space eigenvalues: h -> 0 limit of the LW (2020) formula, i.e. the unsmoothed Stieltjes value at zero.  The
        # authors' estimator may smooth it with bandwidth h; that was not verified against their code, so this is not claimed exact.
        m_under_0 = float(np.mean(1.0 / lam_pos))
        d0 = 1.0 / ((c - 1.0) * m_under_0)
        d_hat = np.empty(p, dtype=float)
        d_hat[:start] = max(d0, scale_floor)
        d_hat[start:] = d_pos
        # Ensure global monotonicity across d0 and positive eigenvalues
        d_hat = _pav(d_hat)

    out = (V * d_hat) @ V.T
    return 0.5 * (out + out.T)


# --------------------------------------------------------------------------- Free probability


def stieltjes_mp(z: complex | np.ndarray, q: float) -> complex | np.ndarray:
    """Stieltjes transform m(z) = int dmu_MP(t) / (t - z) of the Marchenko-Pastur law with parameter q > 0.

    Satisfies q * z * m^2 + (z + q - 1) * m + 1 = 0 with the physical branch Im(m(z)) > 0 for Im(z) > 0
    and m(z) ~ -1/z as |z| -> inf.
    """
    if q <= 0:
        raise ValueError("q must be > 0")
    scalar = np.ndim(z) == 0
    za = np.asarray(z, dtype=np.complex128)
    b = za + q - 1.0
    disc = np.sqrt(b * b - 4.0 * q * za)
    # Two roots: choose the one matching the physical branch (Im(m) > 0 when Im(z) > 0, or m ~ -1/z)
    m1 = (-b + disc) / (2.0 * q * za)
    m2 = (-b - disc) / (2.0 * q * za)
    use_m1 = np.where(
        np.imag(za) > 0,
        np.imag(m1) > np.imag(m2),
        np.where(
            np.imag(za) < 0,
            np.imag(m1) < np.imag(m2),
            np.abs(m1) < np.abs(m2),
        ),
    )
    out = np.where(use_m1, m1, m2)
    return complex(out) if scalar else out


def _newton_solve(fn: Callable[[complex], complex], w0: complex, max_iter: int = 80, tol: float = 1e-11) -> complex:
    """Damped complex Newton solver with central finite-difference derivative."""
    w = complex(w0)
    for _ in range(max_iter):
        fv = fn(w)
        if not np.isfinite(fv):
            break
        if abs(fv) < tol:
            return w
        h = 1e-7 * max(1.0, abs(w))
        df = (fn(w + h) - fn(w - h)) / (2.0 * h)
        if not np.isfinite(df) or abs(df) < 1e-15:
            break
        step = fv / df
        # Backtracking line search
        alpha = 1.0
        f_abs = abs(fv)
        accepted = False
        while alpha > 1e-6:
            w_try = w - alpha * step
            f_try = fn(w_try)
            if np.isfinite(f_try) and abs(f_try) < f_abs:
                w = w_try
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            break
    return w


def free_add_conv(
    r_fn1: Callable[[complex], complex],
    r_fn2: Callable[[complex], complex],
    x_grid: np.ndarray,
    eta: float = 1e-3,
) -> np.ndarray:
    """Density of the free additive convolution mu_1 [+] mu_2 on ``x_grid`` via the R-transform.

    Solves R_1(w) + R_2(w) + 1/w = z for z = x + i*eta with physical branch Im(w) < 0 (Cauchy transform G = w),
    and returns rho(x) = -Im(G(x + i*eta)) / pi.
    """
    if eta <= 0:
        raise ValueError("eta must be > 0")
    xg = np.asarray(x_grid, dtype=float)
    order = np.argsort(xg)[::-1]  # march from largest x inward for smooth continuation
    density = np.zeros_like(xg, dtype=float)

    w_prev: complex | None = None
    for idx in order:
        z = complex(xg[idx], eta)

        def eq(w: complex, z_val: complex = z) -> complex:
            if w == 0:
                return complex(np.inf, np.inf)
            return r_fn1(w) + r_fn2(w) + 1.0 / w - z_val

        # Try continuation guess first, fall back to 1/z and lower half-plane seed
        guesses = []
        if w_prev is not None and np.isfinite(w_prev) and np.imag(w_prev) < 0:
            guesses.append(w_prev)
        guesses.extend([1.0 / z, 1.0 / z - 0.5j, -0.5j / max(1.0, abs(z))])

        best_w = None
        best_res = np.inf
        for g in guesses:
            w_sol = _newton_solve(eq, g)
            res = abs(eq(w_sol)) if np.isfinite(w_sol) else np.inf
            if np.isfinite(w_sol) and np.imag(w_sol) < 1e-12 and res < best_res:
                best_w, best_res = w_sol, res
                if res < 1e-9:
                    break
        if best_w is not None and best_res < 1e-5:
            w_prev = best_w
            density[idx] = max(-float(np.imag(best_w)) / np.pi, 0.0)
        else:
            density[idx] = 0.0
    return density


def free_mul_conv(
    s_fn1: Callable[[complex], complex],
    s_fn2: Callable[[complex], complex],
    x_grid: np.ndarray,
    eta: float = 1e-3,
) -> np.ndarray:
    """Density of the free multiplicative convolution mu_1 [x] mu_2 on ``x_grid`` via the S-transform.

    Solves z * (t / (1 + t)) * S_1(t) * S_2(t) = 1 for t = z * G(z) - 1 at z = x + i*eta
    (with physical branch Im(t) < 0), recovers G(z) = (1 + t) / z, and returns rho(x) = -Im(G(x + i*eta)) / pi.
    """
    if eta <= 0:
        raise ValueError("eta must be > 0")
    xg = np.asarray(x_grid, dtype=float)
    order = np.argsort(xg)[::-1]
    density = np.zeros_like(xg, dtype=float)

    try:
        s0 = complex(s_fn1(0.0) * s_fn2(0.0))
        m1_est = 1.0 / s0 if np.isfinite(s0) and abs(s0) > 1e-12 else 1.0
    except Exception:
        m1_est = 1.0

    t_prev: complex | None = None
    for idx in order:
        z = complex(xg[idx], eta)

        def eq(t: complex, z_val: complex = z) -> complex:
            if abs(1.0 + t) < 1e-15:
                return complex(np.inf, np.inf)
            return z_val * (t / (1.0 + t)) * s_fn1(t) * s_fn2(t) - 1.0

        guesses = []
        if t_prev is not None and np.isfinite(t_prev) and np.imag(t_prev) < 0:
            guesses.append(t_prev)
        guesses.extend([m1_est / z, 1.0 / z, -0.5 - 0.5j, -0.2 - 0.8j])

        best_t = None
        best_res = np.inf
        for g in guesses:
            t_sol = _newton_solve(eq, g)
            res = abs(eq(t_sol)) if np.isfinite(t_sol) else np.inf
            if np.isfinite(t_sol) and res < best_res:
                G_sol = (1.0 + t_sol) / z
                if np.imag(G_sol) < 1e-12:
                    best_t, best_res = t_sol, res
                    if res < 1e-9:
                        break
        if best_t is not None and best_res < 1e-5:
            t_prev = best_t
            G_sol = (1.0 + best_t) / z
            density[idx] = max(-float(np.imag(G_sol)) / np.pi, 0.0)
        else:
            density[idx] = 0.0
    return density
