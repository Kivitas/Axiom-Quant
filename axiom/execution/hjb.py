"""Avellaneda-Stoikov market making: exact HJB reduction, residual checks, simulation against naive quoting.

ALL results are SIMULATED (synthetic); the fill model is an assumption, not an estimate from real order books.

Model. Mid price dS = sigma dW. A market maker posts a bid at S - d_b and an ask at S + d_a. Market orders hit the quotes as
Poisson processes with intensity A exp(-k d) (unit size). Inventory q in {-Q..Q} (no bid at q=Q, no ask at q=-Q), cash X.
Objective: sup E[-exp(-gamma (X_T + q_T S_T))] (mark-to-market, no terminal penalty).

Reduction. Writing v(t,x,s,q) = -exp(-gamma (x + q s + theta(t,q))) removes (x, s) and gives the HJB for theta(t,q):

    0 = theta_t - gamma sigma^2 q^2 / 2 + sup_{d_b} (A e^{-k d_b}/gamma) [1 - exp(-gamma (d_b + theta(q+1) - theta(q)))]
                                          + sup_{d_a} (A e^{-k d_a}/gamma) [1 - exp(-gamma (d_a + theta(q-1) - theta(q)))],
    theta(T, q) = 0.

The first-order condition is solved exactly:  d_b* = L/gamma - (theta(q+1) - theta(q)),  d_a* = L/gamma - (theta(q-1) - theta(q)),
L = ln(1 + gamma/k) (the sup is attained at the interior point; the bracket is positive there). Substituting gives the closed
ODE system (Gueant-Lehalle-Fernandez-Tapia reduction)

    theta_t = gamma sigma^2 q^2 / 2 - C [ e^{k (theta(q+1)-theta(q))} 1{q<Q} + e^{k (theta(q-1)-theta(q))} 1{q>-Q} ],
    C = A/(k+gamma) (1 + gamma/k)^(-k/gamma),

integrated backward from T with RK4 (``solve_theta``) or with explicit-Euler backward induction (first order, ``scheme="euler"``).

Quotes. bid = s - d_b*, ask = s + d_a*. The quote mid is s + (theta(q+1) - theta(q-1))/2 =: r(t,q) (reservation-type price) and the
spread is 2L/gamma - (theta(q+1) + theta(q-1) - 2 theta(q)). Avellaneda-Stoikov's closed-form approximation (continuous q,
small-gamma expansion) is r = s - q gamma sigma^2 (T-t) and spread = gamma sigma^2 (T-t) + (2/gamma) ln(1+gamma/k);
we compare, we do not assume equality (unit-size jumps and the inventory limits make them differ).

Limits: unit order size, exponential fill intensity, constant volatility, no adverse selection, no fees.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize
from scipy.special import logsumexp


@dataclass(frozen=True)
class MMParams:
    A: float = 20.0
    k: float = 1.5
    gamma: float = 0.1
    sigma: float = 1.0
    T: float = 1.0
    Q: int = 15
    S0: float = 100.0

    def __post_init__(self):
        if not (self.A > 0 and self.k > 0 and self.gamma > 0 and self.sigma >= 0 and self.T > 0 and self.Q >= 2):
            raise ValueError("need A,k,gamma>0, sigma>=0, T>0, Q>=2")

    @property
    def L(self) -> float:
        return float(np.log1p(self.gamma / self.k))

    @property
    def C(self) -> float:
        return float(self.A / (self.k + self.gamma) * (1 + self.gamma / self.k) ** (-self.k / self.gamma))

    @property
    def q(self) -> np.ndarray:
        return np.arange(-self.Q, self.Q + 1, dtype=float)


def _deltas(p: MMParams, th: np.ndarray):
    """Differences theta(q+1)-theta(q) (nan at q=Q) and theta(q-1)-theta(q) (nan at q=-Q)."""
    up = np.full_like(th, np.nan)
    dn = np.full_like(th, np.nan)
    up[..., :-1] = th[..., 1:] - th[..., :-1]
    dn[..., 1:] = th[..., :-1] - th[..., 1:]
    return up, dn


def _rhs(p: MMParams, th: np.ndarray) -> np.ndarray:
    """theta_t from the reduced HJB (right-hand side)."""
    up, dn = _deltas(p, th)
    h = np.nan_to_num(np.exp(p.k * up), nan=0.0) + np.nan_to_num(np.exp(p.k * dn), nan=0.0)
    return 0.5 * p.gamma * p.sigma**2 * p.q**2 - p.C * h


def solve_theta(p: MMParams, nt: int, scheme: str = "rk4"):
    """Backward integration of theta from T. Returns (t, theta) with theta of shape (nt+1, 2Q+1), t increasing."""
    if scheme not in ("rk4", "euler"):
        raise ValueError("scheme must be 'rk4' or 'euler'")
    ds = p.T / nt
    th = np.zeros(2 * p.Q + 1)
    out = [th.copy()]
    for _ in range(nt):
        if scheme == "euler":
            th = th - ds * _rhs(p, th)  # d theta / d s = -theta_t, s = T - t
        else:
            k1 = -_rhs(p, th)
            k2 = -_rhs(p, th + 0.5 * ds * k1)
            k3 = -_rhs(p, th + 0.5 * ds * k2)
            k4 = -_rhs(p, th + ds * k3)
            th = th + ds / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        out.append(th.copy())
    return np.linspace(0, p.T, nt + 1), np.array(out[::-1])


def optimal_deltas(p: MMParams, th: np.ndarray):
    """(d_b*, d_a*) arrays (nan where the quote is not posted), same shape as th."""
    up, dn = _deltas(p, th)
    return p.L / p.gamma - up, p.L / p.gamma - dn


def quotes(p: MMParams, th: np.ndarray):
    """Quote mid offset r - s and spread (nan at the inventory limits where one side is absent)."""
    db, da = optimal_deltas(p, th)
    return 0.5 * (da - db), da + db


def as_approx(p: MMParams, t: np.ndarray):
    """Avellaneda-Stoikov closed-form approximation: (reservation offset per unit inventory, spread) as functions of t."""
    tt = p.T - np.asarray(t)
    return -p.gamma * p.sigma**2 * tt, p.gamma * p.sigma**2 * tt + 2.0 / p.gamma * p.L


def _sup_numeric(A, k, gamma, Delta) -> float:
    """sup over delta of (A e^{-k d}/gamma)(1 - exp(-gamma (d + Delta))) by bounded scalar optimisation (independent of the FOC)."""
    f = lambda d: -(A * np.exp(-k * d) / gamma) * (1 - np.exp(-gamma * (d + Delta)))  # noqa: E731
    lo, hi = -Delta - 5.0, 40.0 / k
    r = optimize.minimize_scalar(f, bounds=(lo, hi), method="bounded", options={"xatol": 1e-12})
    return float(-r.fun)


def hjb_residual(p: MMParams, t: np.ndarray, th: np.ndarray, n_times: int = 12) -> dict:
    """Residual of theta_t - gamma sigma^2 q^2/2 + sup_b + sup_a at sampled times, with theta_t by 4th-order central
    differences of the computed solution and the sups by numerical optimisation (not the closed-form FOC)."""
    nt = len(t) - 1
    h = t[1] - t[0]
    idx = np.unique(np.linspace(3, nt - 3, n_times).astype(int))
    res, scale = [], []
    for n in idx:
        tht = (-th[n + 2] + 8 * th[n + 1] - 8 * th[n - 1] + th[n - 2]) / (12 * h)
        up, dn = _deltas(p, th[n])
        for j, q in enumerate(p.q):
            hq = 0.5 * p.gamma * p.sigma**2 * q * q
            sb = _sup_numeric(p.A, p.k, p.gamma, up[j]) if j < 2 * p.Q else 0.0
            sa = _sup_numeric(p.A, p.k, p.gamma, dn[j]) if j > 0 else 0.0
            res.append(tht[j] - hq + sb + sa)
            scale.append(max(abs(tht[j]), abs(hq), abs(sb + sa)))
    res, scale = np.abs(res), np.array(scale)
    rel = np.where(scale > 0.0, res / np.where(scale > 0.0, scale, 1.0), 0.0)
    return {"max_abs": float(res.max()), "max_rel": float(rel.max()), "n_checked": int(len(res))}


def simulate(
    p: MMParams,
    th: np.ndarray,
    n_paths: int,
    rng: np.random.Generator,
    strategy: str = "hjb",
    delta_sym: float | None = None,
) -> dict:
    """Monte Carlo of the fill model on the time grid of ``th`` (nt steps). 'hjb' quotes d*(t,q); 'naive' quotes +-delta_sym.

    Final wealth W = X_T + q_T S_T (S_0 omitted: W - q_0 S_0 with q_0 = 0). Returns arrays and mean half-spread used.
    """
    nt = th.shape[0] - 1
    dt = p.T / nt
    if strategy == "hjb":
        db_tab, da_tab = optimal_deltas(p, th)
    elif strategy == "naive":
        if delta_sym is None:
            raise ValueError("naive strategy needs delta_sym")
    else:
        raise ValueError("strategy must be 'hjb' or 'naive'")
    S = np.zeros(n_paths)
    X = np.zeros(n_paths)
    qi = np.full(n_paths, p.Q, dtype=int)  # index of inventory 0
    sd = p.sigma * np.sqrt(dt)
    half_sum, half_cnt = 0.0, 0
    q2_sum = np.zeros(n_paths)
    for n in range(nt):
        if strategy == "hjb":
            db, da = db_tab[n][qi], da_tab[n][qi]
        else:
            db = da = np.full(n_paths, delta_sym)
        can_bid, can_ask = qi < 2 * p.Q, qi > 0
        lam_b = p.A * np.exp(-p.k * np.where(can_bid, db, 0.0))
        lam_a = p.A * np.exp(-p.k * np.where(can_ask, da, 0.0))
        pb = np.where(can_bid, -np.expm1(-lam_b * dt), 0.0)
        pa = np.where(can_ask, -np.expm1(-lam_a * dt), 0.0)
        fb = rng.random(n_paths) < pb
        fa = rng.random(n_paths) < pa
        X += np.where(fa, S + da, 0.0) - np.where(fb, S - db, 0.0)
        qi = qi + fb.astype(int) - fa.astype(int)
        q2_sum += (qi - p.Q) ** 2 * dt
        S = S + sd * rng.standard_normal(n_paths)
        m = can_bid & can_ask
        half_sum += float(0.5 * (da + db)[m].sum())
        half_cnt += int(m.sum())
    q = qi - p.Q
    W = X + q * S
    return {"W": W, "q_T": q, "q2_time_avg": q2_sum / p.T, "mean_half_spread": half_sum / max(half_cnt, 1)}


def summarise(W: np.ndarray, qT: np.ndarray, q2: np.ndarray, gamma: float, q_limit: int) -> dict:
    """Mean/std/Sharpe-like ratio with standard errors; exponential-utility certainty equivalent via the delta method."""
    n = len(W)
    m, s = float(W.mean()), float(W.std(ddof=1))
    sr = m / s if s > 0.0 else float("nan")
    lw = -gamma * W
    ce = float(-(logsumexp(lw) - np.log(n)) / gamma)
    us = np.exp(lw - float(lw.max()))
    mu_us = float(us.mean())
    se_us = float(us.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    ce_se = float(se_us / (gamma * mu_us)) if mu_us > 0.0 else float("nan")
    q2_mean = float(q2.mean())
    rms_inv = float(np.sqrt(q2_mean))
    rms_inv_se = float(np.std(q2, ddof=1) / np.sqrt(n) / (2.0 * rms_inv)) if q2_mean > 0.0 else 0.0
    sr_se = float(np.sqrt((1 + 0.5 * sr**2) / n)) if np.isfinite(sr) else float("nan")
    return {
        "mean_pnl": m, "mean_pnl_se": s / np.sqrt(n),
        "std_pnl": s, "std_pnl_se": s / np.sqrt(2 * (n - 1)),
        "sharpe_like": sr, "sharpe_like_se": sr_se,
        "mean_qT": float(qT.mean()), "std_qT": float(qT.std(ddof=1)), "std_qT_se": float(qT.std(ddof=1) / np.sqrt(2 * (n - 1))),
        "rms_inventory": rms_inv, "rms_inventory_se": rms_inv_se,
        "max_abs_qT": float(np.abs(qT).max()),
        "frac_at_limit": float(np.mean(np.abs(qT) >= q_limit)),
        "certainty_equiv": ce, "certainty_equiv_se": ce_se,
    }
