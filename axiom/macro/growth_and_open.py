"""Neoclassical growth, open-economy macro, and business-cycle filters.

Pure NumPy/SciPy implementations:
  - Ramsey-Cass-Koopmans (RCK) optimal growth steady state & saddle-path shooting solver.
  - IS-LM and Mundell-Fleming (flexible & fixed exchange rate) comparative statics.
  - Dornbusch (1976) overshooting exchange-rate dynamics.
  - Hodrick-Prescott (HP) filter and Hamilton (2018) regression filter.
"""

from __future__ import annotations

import numpy as np
from scipy import integrate, sparse
from scipy.sparse.linalg import spsolve


def rck_steady_state(
    *,
    alpha: float = 0.33,
    delta: float = 0.05,
    rho: float = 0.03,
    n: float = 0.01,
    g: float = 0.02,
    theta: float = 2.0,
) -> dict:
    """Ramsey-Cass-Koopmans steady state in efficiency units (per effective worker).

    Production ``f(k) = k^alpha``, CRRA utility with IES ``1/theta``.
    Steady state satisfies ``f'(k*) = delta + rho + theta * g``.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")
    if delta < 0 or rho <= 0 or theta <= 0:
        raise ValueError("Require delta >= 0, rho > 0, theta > 0")
    if rho + (theta - 1.0) * g <= n:
        raise ValueError("Transversality condition violated: require rho + (theta-1)*g > n")

    mpk_star = delta + rho + theta * g
    k_star = float((alpha / mpk_star) ** (1.0 / (1.0 - alpha)))
    y_star = float(k_star**alpha)
    c_star = float(y_star - (n + g + delta) * k_star)
    r_star = float(mpk_star - delta)
    k_gold = float((alpha / (n + g + delta)) ** (1.0 / (1.0 - alpha)))
    s_star = float((n + g + delta) * k_star / y_star)

    # Linearized Jacobian eigenvalues around (k*, c*)
    # k_dot = f(k) - c - (n+g+delta)k  -> df/dk = r* - (n+g), df/dc = -1
    # c_dot = (c/theta)*(f'(k) - delta - rho - theta*g) -> df/dk = (c*/theta)*f''(k*), df/dc = 0
    fpp = alpha * (alpha - 1.0) * (k_star ** (alpha - 2.0))
    J = np.array(
        [
            [r_star - (n + g), -1.0],
            [(c_star / theta) * fpp, 0.0],
        ],
        dtype=float,
    )
    eigvals = np.linalg.eigvals(J)
    stable_eig = float(np.min(eigvals.real))

    return {
        "k_star": k_star,
        "c_star": c_star,
        "y_star": y_star,
        "r_star": r_star,
        "k_gold": k_gold,
        "saving_rate": s_star,
        "jacobian": J,
        "eigenvalues": eigvals,
        "convergence_speed": -stable_eig,
    }


def rck_saddle_path(
    k0: float,
    *,
    T: float = 80.0,
    n_grid: int = 200,
    alpha: float = 0.33,
    delta: float = 0.05,
    rho: float = 0.03,
    n: float = 0.01,
    g: float = 0.02,
    theta: float = 2.0,
) -> dict:
    """Compute the RCK saddle-path transition from ``k0`` toward ``(k*, c*)`` via shooting."""
    if k0 <= 0:
        raise ValueError("k0 must be positive")
    ss = rck_steady_state(alpha=alpha, delta=delta, rho=rho, n=n, g=g, theta=theta)
    k_star, c_star = ss["k_star"], ss["c_star"]
    if abs(k0 - k_star) <= 1e-10 * k_star:
        t_grid = np.linspace(0.0, T, n_grid)
        return {
            "t": t_grid,
            "k": np.full(n_grid, k_star),
            "c": np.full(n_grid, c_star),
            "c0": c_star,
            "steady_state": ss,
        }

    def rhs(_t: float, state: np.ndarray) -> np.ndarray:
        k, c = state
        if k <= 1e-12 or c <= 1e-12:
            return np.array([0.0, 0.0])
        fk = k**alpha
        fpk = alpha * k ** (alpha - 1.0)
        dk = fk - c - (n + g + delta) * k
        dc = (c / theta) * (fpk - delta - rho - theta * g)
        return np.array([dk, dc])

    if k0 < k_star:
        # On saddle path, c0 < c* and k(T) increases monotonically to k*
        lo, hi = 1e-4 * c_star, c_star
        # Higher c0 -> lower k(T) -> negative residual
        def obj(c0: float) -> float:
            sol = integrate.solve_ivp(rhs, (0.0, T), np.array([k0, c0]), max_step=0.5, rtol=1e-6, atol=1e-8)
            return float(sol.y[0, -1] - k_star)
    else:
        lo, hi = c_star, 0.999 * (k0**alpha)
        def obj(c0: float) -> float:
            sol = integrate.solve_ivp(rhs, (0.0, T), np.array([k0, c0]), max_step=0.5, rtol=1e-6, atol=1e-8)
            return float(sol.y[0, -1] - k_star)

        # consumption can exceed output while capital is run down: widen until k(T) falls below k*
        while obj(hi) > 0:
            lo, hi = hi, 1.5 * hi

    # Bisection with robust termination even near asymptotic separatrix
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        val = obj(mid)
        if abs(val) < 1e-6 * k_star or (hi - lo) < 1e-12 * max(c_star, 1.0):
            c0_hat = mid
            break
        if val > 0:
            lo = mid
        else:
            hi = mid
    else:
        c0_hat = 0.5 * (lo + hi)

    t_eval = np.linspace(0.0, T, n_grid)
    sol = integrate.solve_ivp(rhs, (0.0, T), np.array([k0, c0_hat]), t_eval=t_eval, rtol=1e-7, atol=1e-9)
    return {
        "t": sol.t,
        "k": sol.y[0],
        "c": sol.y[1],
        "c0": float(c0_hat),
        "steady_state": ss,
    }


def is_lm_equilibrium(
    *,
    A0: float,
    b: float,
    M_over_P: float,
    k: float,
    h: float,
    mpc: float = 0.8,
) -> dict:
    """Closed-economy linear IS-LM equilibrium.

    IS: ``Y = m * (A0 - b * r)`` with ``m = 1 / (1 - mpc)``.
    LM: ``M / P = k * Y - h * r``.
    """
    if not (0.0 < mpc < 1.0) or b <= 0 or k <= 0 or h <= 0:
        raise ValueError("Require 0 < mpc < 1 and b, k, h > 0")
    mult = 1.0 / (1.0 - mpc)
    # Solve [1, m*b; k, -h] [Y; r] = [m*A0; M/P]
    A = np.array([[1.0, mult * b], [k, -h]], dtype=float)
    rhs = np.array([mult * A0, M_over_P], dtype=float)
    Y, r = np.linalg.solve(A, rhs)
    fiscal_mult = float(h * mult / (h + mult * b * k))
    monetary_mult = float(mult * b / (h + mult * b * k))
    return {
        "Y": float(Y),
        "r": float(r),
        "fiscal_multiplier": fiscal_mult,
        "monetary_multiplier": monetary_mult,
    }


def mundell_fleming(
    *,
    A0: float,
    b: float,
    M_over_P: float,
    k: float,
    h: float,
    nx_e: float,
    r_world: float,
    regime: str = "floating",
    mpc: float = 0.8,
) -> dict:
    """Small open-economy Mundell-Fleming equilibrium under perfect capital mobility (``r = r*``).

    Under ``"floating"``: ``M/P`` pins down ``Y`` and exchange rate ``e`` clears IS.
    Under ``"fixed"``: ``e`` is fixed (normalized to 0 deviation), IS pins down ``Y``, and ``M/P`` adjusts endogenously.
    """
    if regime not in ("floating", "fixed"):
        raise ValueError("regime must be 'floating' or 'fixed'")
    if not (0.0 < mpc < 1.0) or b <= 0 or k <= 0 or h <= 0 or nx_e <= 0:
        raise ValueError("Invalid Mundell-Fleming parameters")
    mult = 1.0 / (1.0 - mpc)
    if regime == "floating":
        Y = (M_over_P + h * r_world) / k
        e = (Y / mult - A0 + b * r_world) / nx_e
        M_eff = M_over_P
    else:
        e = 0.0
        Y = mult * (A0 - b * r_world + nx_e * e)
        M_eff = k * Y - h * r_world
    return {
        "Y": float(Y),
        "r": float(r_world),
        "e": float(e),
        "M_over_P": float(M_eff),
        "regime": regime,
    }


def dornbusch_overshoot(
    dm: float,
    *,
    theta: float = 0.5,
    delta: float = 0.3,
    lambda_m: float = 1.0,
    phi: float = 0.5,
    t_grid: np.ndarray | None = None,
) -> dict:
    """Dornbusch (1976) sticky-price exchange-rate overshooting after a permanent money shock ``dm``.

    Deviations from the initial steady state: money demand r = (phi y - (dm - p)) / lambda_m, uncovered parity
    de/dt = r and demand y = delta (e - p).  With ``phi > 0`` prices adjust as dp/dt = y (``theta`` is not used) and
    the path is the stable arm of that system.  With ``phi = 0`` it is the textbook case of regressive expectations
    de/dt = theta (e_long - e), hence overshooting by 1 / (lambda_m theta).  These are two different models: ``delta`` is
    unused when ``phi = 0``, ``theta`` when ``phi > 0``, so the results are not continuous as ``phi -> 0``.

    Returns impact jump ``de_impact``, long-run shift ``de_long = dm``, overshoot ratio, and time path.
    """
    if theta <= 0 or delta <= 0 or lambda_m <= 0 or phi < 0:
        raise ValueError("Require theta, delta, lambda_m > 0 and phi >= 0")
    t = np.linspace(0.0, 10.0, 101) if t_grid is None else np.asarray(t_grid, dtype=float)
    if phi > 0:
        # d(p, e)/dt has trace -delta (1 - phi/lambda_m) and determinant -delta/lambda_m; v = -(stable eigenvalue)
        b = delta * (1.0 - phi / lambda_m)
        v = 0.5 * (b + np.sqrt(b**2 + 4.0 * delta / lambda_m))
        overshoot_coeff = v / delta  # dp/dt(0) = v dm = delta e(0)
    else:
        v = theta
        overshoot_coeff = 1.0 + 1.0 / (lambda_m * theta)

    de_long = float(dm)
    de_impact = float(overshoot_coeff * dm)
    e_path = de_long + (de_impact - de_long) * np.exp(-v * t)
    p_path = de_long * (1.0 - np.exp(-v * t))
    return {
        "t": t,
        "e_path": e_path,
        "p_path": p_path,
        "de_impact": de_impact,
        "de_long": de_long,
        "overshoot_ratio": float(overshoot_coeff),
        "speed": float(v),
    }


def hp_filter(y: np.ndarray, lamb: float = 1600.0) -> tuple[np.ndarray, np.ndarray]:
    """Hodrick-Prescott filter returning ``(trend, cycle)`` using sparse banded solve."""
    y_a = np.asarray(y, dtype=float).ravel()
    T = y_a.size
    if T < 4:
        raise ValueError("HP filter requires at least 4 observations")
    if lamb <= 0:
        raise ValueError("lamb must be positive")
    # Second-difference matrix D of shape (T-2, T)
    diags = [np.ones(T - 2), -2.0 * np.ones(T - 2), np.ones(T - 2)]
    D = sparse.diags(diags, offsets=[0, 1, 2], shape=(T - 2, T), format="csc")
    A = sparse.eye(T, format="csc") + lamb * (D.T @ D)
    trend = spsolve(A, y_a)
    return trend, y_a - trend


def hamilton_filter(y: np.ndarray, h: int = 8, p: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Hamilton (2018) regression filter: regress ``y_{t+h}`` on ``[1, y_t, ..., y_{t-p+1}]``.

    Returns ``(trend, cycle)`` arrays of length ``T`` with leading ``h + p - 1`` entries set to ``np.nan``.
    """
    y_a = np.asarray(y, dtype=float).ravel()
    T = y_a.size
    if h < 1 or p < 1:
        raise ValueError("Require h >= 1 and p >= 1")
    start = h + p - 1
    if T <= start + p + 1:
        raise ValueError("Series too short for Hamilton filter with given h and p")

    n_obs = T - start
    target = y_a[start:]
    cols = [np.ones(n_obs)]
    for lag in range(p):
        cols.append(y_a[p - 1 - lag : T - h - lag])
    X = np.column_stack(cols)
    beta = np.linalg.lstsq(X, target, rcond=None)[0]
    fitted = X @ beta
    trend = np.full(T, np.nan, dtype=float)
    cycle = np.full(T, np.nan, dtype=float)
    trend[start:] = fitted
    cycle[start:] = target - fitted
    return trend, cycle
