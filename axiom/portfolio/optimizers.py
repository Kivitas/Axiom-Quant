r"""Portfolio optimisers implemented from scratch (numpy/scipy) and validated against closed forms in ``tests/test_portfolio.py``.

Notation: ``mu`` expected (excess) returns, ``Sigma`` covariance, ``w`` weights, ``lam`` risk aversion. All quantities are in the
same period units (the optimisers are scale-covariant: ``lam`` has no period unit when ``mu`` and ``Sigma`` share one).

Contents
--------
* :func:`solve_qp_nonneg` primal active-set solver for ``min 1/2 x'Qx + c'x  s.t.  Ax = b, x >= 0`` (validated against the KKT
  conditions, against SLSQP, and against brute-force enumeration of supports on small problems).
* :func:`min_variance`, :func:`mean_variance`, :func:`max_sharpe`: long-only (active set) and long/short (closed form).
* :func:`risk_parity`: equal (or budgeted) risk contributions by Newton's method on the Spinu convex program
  ``min 1/2 x'Sigma x - sum_i b_i log x_i`` (stationarity: ``x_i (Sigma x)_i = b_i``); weights ``x / sum x``.
* :func:`cvar_min`: Rockafellar-Uryasev linear program, ``CVaR_b(L) = min_a a + E[(L - a)^+]/(1 - b)`` jointly in ``(w, a)``
  (solved by HiGHS through ``scipy.optimize.linprog``).
* :func:`kelly_weights`: growth-optimal weights; for Gaussian log-returns in continuous time, ``w* = Sigma^-1 (mu - r)``, and the
  growth rate of a fraction ``f`` of Kelly is ``f (2 - f)`` times the optimal one.
* :func:`vol_target_scale`: leverage to hit a volatility target from a trailing realised-vol estimate (past data only).
* :func:`gp_rate`, :func:`gp_partial_adjust`: Garleanu-Pedersen-style partial adjustment toward an aim portfolio.
  Deterministic quadratic problem ``min sum_t rho^t [a/2 (x_t - m)^2 + lam/2 (x_t - x_{t-1})^2]`` has Euler equation
  ``a (x_t - m) + lam (x_t - x_{t-1}) - rho lam (x_{t+1} - x_t) = 0`` whose stable solution is ``x_t - m = phi^t (x_0 - m)`` with
  ``phi`` the root in (0,1) of ``rho lam phi^2 - (a + lam + rho lam) phi + lam = 0``; the per-period trading rate is ``1 - phi``.
  (With cost matrix proportional to Sigma the multi-asset problem decouples into the same scalar problem along each eigenvector,
  so a single rate applies; that extension is a derivation sketch, not tested here.) The literature statement of the full
  stochastic-alpha model is UNVERIFIED; only the deterministic single-asset solution above is validated numerically.
* :func:`cov_estimate`: sample / Ledoit-Wolf / eigenvalue-clipping covariance (reuses ``axiom.rmt.core``).
"""

from __future__ import annotations

import numpy as np
from scipy import optimize

from axiom.rmt import core as rmt

EPS = 1e-12


# --------------------------------------------------------------------------------------------- covariance estimators
def cov_estimate(X: np.ndarray, kind: str = "sample") -> np.ndarray:
    """Covariance of the (T x N) return matrix ``X`` by ``kind`` in {'sample', 'lw', 'clip'}.

    'lw' is Ledoit-Wolf shrinkage to ``mu I``; 'clip' applies Marchenko-Pastur eigenvalue clipping to the correlation matrix
    and rescales by the sample standard deviations (``axiom.rmt.core.clip_denoise``).
    """
    X = np.asarray(X, dtype=float)
    if kind == "sample":
        return np.atleast_2d(np.cov(X, rowvar=False))
    if kind == "lw":
        return rmt.ledoit_wolf(X)[0]
    if kind == "clip":
        sd = X.std(0, ddof=1)
        C = rmt.clip_denoise(rmt.sample_corr(X), X.shape[0])
        return C * np.outer(sd, sd)
    raise ValueError(f"unknown covariance kind {kind!r}")


# --------------------------------------------------------------------------------------------- active-set QP
def _kkt_step(Q: np.ndarray, g: np.ndarray, A: np.ndarray, free: np.ndarray):
    """Solve min 1/2 p'Q_FF p + g_F'p s.t. A_F p = 0 on the free set; return (p_F, nu) with Q p + A'nu = -g."""
    F = np.flatnonzero(free)
    m = A.shape[0]
    K = np.zeros((len(F) + m, len(F) + m))
    K[: len(F), : len(F)] = Q[np.ix_(F, F)] + EPS * np.trace(Q) / len(Q) * np.eye(len(F))
    K[: len(F), len(F) :] = A[:, F].T
    K[len(F) :, : len(F)] = A[:, F]
    rhs = np.concatenate([-g[F], np.zeros(m)])
    try:
        sol = np.linalg.solve(K, rhs)
    except np.linalg.LinAlgError:
        sol = np.linalg.lstsq(K, rhs, rcond=None)[0]
    return F, sol[: len(F)], sol[len(F) :]


def solve_qp_nonneg(
    Q: np.ndarray, c: np.ndarray, A: np.ndarray | None, b: np.ndarray | None, x0: np.ndarray, tol: float = 1e-11, max_iter: int | None = None
) -> dict:
    """Primal active-set method (Nocedal-Wright, Alg. 16.3) for ``min 1/2 x'Qx + c'x  s.t.  Ax = b, x >= 0``.

    ``Q`` must be symmetric positive semi-definite; ``x0`` must be feasible (``A x0 = b``, ``x0 >= 0``). The active set starts as
    the zero coordinates of ``x0``. Returns ``x``, the multipliers ``nu`` (equalities) and ``s`` (bound multipliers, ``>= 0`` at
    the optimum, complementary to ``x``), and the iteration count. Raises ``RuntimeError`` if the iteration limit is hit.
    """
    n = len(c)
    A = np.zeros((0, n)) if A is None else np.atleast_2d(np.asarray(A, dtype=float))
    b = np.zeros(0) if b is None else np.atleast_1d(np.asarray(b, dtype=float))
    x = np.asarray(x0, dtype=float).copy()
    if np.abs(A @ x - b).max(initial=0.0) > 1e-8 or x.min() < -1e-12:
        raise ValueError("x0 must be feasible")
    x = np.maximum(x, 0.0)
    active = x <= 1e-14
    max_iter = max_iter or 20 * n + 100
    nu = np.zeros(A.shape[0])
    for it in range(max_iter):
        g = Q @ x + c
        F, pF, nu = _kkt_step(Q, g, A, ~active)
        p = np.zeros(n)
        p[F] = pF
        if np.abs(p).max() <= 1e-12 * (1.0 + np.abs(x).max()):
            s = g + A.T @ nu
            sW = np.where(active, s, 0.0)
            j = int(np.argmin(sW))
            if sW[j] >= -tol * (1.0 + np.abs(g).max()):
                return {"x": x, "nu": nu, "s": s, "iters": it + 1}
            active[j] = False
            continue
        neg = (p < -1e-15) & ~active
        alpha = 1.0
        blocking = -1
        if neg.any():
            ratios = np.where(neg, -x / np.where(neg, p, -1.0), np.inf)
            k = int(np.argmin(ratios))
            if ratios[k] < 1.0:
                alpha, blocking = float(ratios[k]), k
        x = x + alpha * p
        if blocking >= 0:
            x[blocking] = 0.0
            active[blocking] = True
    raise RuntimeError("active-set QP did not converge")


def min_variance(Sigma: np.ndarray, long_only: bool = True) -> np.ndarray:
    """Global minimum-variance weights with ``sum w = 1`` (closed form long/short; active set if ``long_only``)."""
    n = len(Sigma)
    if not long_only:
        return rmt.min_variance_weights(Sigma)
    return solve_qp_nonneg(Sigma, np.zeros(n), np.ones((1, n)), np.ones(1), np.full(n, 1.0 / n))["x"]


def mean_variance(mu: np.ndarray, Sigma: np.ndarray, risk_aversion: float, long_only: bool = True) -> np.ndarray:
    """``max mu'w - (lam/2) w'Sigma w`` s.t. ``sum w = 1`` (and ``w >= 0`` if ``long_only``).

    Long/short closed form: ``w = Sigma^-1 (mu - nu 1)/lam`` with the multiplier ``nu`` fixed by the budget.
    """
    mu = np.asarray(mu, dtype=float)
    n = len(mu)
    if long_only:
        return solve_qp_nonneg(risk_aversion * Sigma, -mu, np.ones((1, n)), np.ones(1), np.full(n, 1.0 / n))["x"]
    ones = np.ones(n)
    si_mu, si_1 = np.linalg.solve(Sigma, mu), np.linalg.solve(Sigma, ones)
    nu = (ones @ si_mu - risk_aversion) / (ones @ si_1)
    return (si_mu - nu * si_1) / risk_aversion


def max_sharpe(mu: np.ndarray, Sigma: np.ndarray, long_only: bool = True) -> np.ndarray | None:
    """Tangency (maximum Sharpe) portfolio for EXCESS returns ``mu`` normalised to ``sum w = 1``.

    Long/short: ``w proportional to Sigma^-1 mu`` (returns ``None`` when ``1' Sigma^-1 mu <= 0``, where normalisation flips the
    portfolio to minimum Sharpe or divides by zero). Long-only: solve ``min y'Sigma y  s.t.  mu'y = 1, y >= 0`` (a QP whose solution
    is proportional to the max-Sharpe weights, valid when some ``mu_i > 0``) and normalise. Returns ``None`` when no asset has a
    positive excess return (the long-only problem is then unbounded/degenerate); the caller must choose a fallback.
    """
    mu = np.asarray(mu, dtype=float)
    if not long_only:
        y = np.linalg.solve(Sigma, mu)
        s = float(y.sum())
        if s <= 0.0 or s <= 1e-12 * float(np.abs(y).sum()):
            return None
        return y / s
    k = int(np.argmax(mu))
    if mu[k] <= 0:
        return None
    x0 = np.zeros(len(mu))
    x0[k] = 1.0 / mu[k]
    y = solve_qp_nonneg(Sigma, np.zeros(len(mu)), mu[None, :], np.ones(1), x0)["x"]
    return y / y.sum()


# --------------------------------------------------------------------------------------------- risk parity
def risk_contributions(w: np.ndarray, Sigma: np.ndarray) -> np.ndarray:
    """Fractional risk contributions ``w_i (Sigma w)_i / w'Sigma w`` (sum to one)."""
    m = w * (Sigma @ w)
    return m / m.sum()


def risk_parity(Sigma: np.ndarray, budgets: np.ndarray | None = None, tol: float = 1e-15, max_iter: int = 100) -> np.ndarray:
    """Equal (or budgeted) risk contribution portfolio, long-only, ``sum w = 1``.

    Newton's method with backtracking on the strictly convex ``f(x) = 1/2 x'Sigma x - sum_i b_i log x_i`` (``x > 0``); the
    stationary point satisfies ``x_i (Sigma x)_i = b_i`` for all i, i.e. risk contributions proportional to the budgets ``b``.
    Quadratic convergence: contributions equal to machine precision after ~8-10 iterations.
    """
    Sigma = np.asarray(Sigma, dtype=float)
    n = len(Sigma)
    diag = np.diag(Sigma)
    if np.any(diag <= 0.0) or not np.all(np.isfinite(diag)):
        raise ValueError("Sigma must have finite strictly positive diagonal variances")
    if budgets is None:
        b = np.full(n, 1.0 / n)
    else:
        b_raw = np.asarray(budgets, dtype=float)
        if b_raw.shape != (n,) or np.any(b_raw <= 0.0) or not np.all(np.isfinite(b_raw)):
            raise ValueError("budgets must be a finite strictly positive vector of length n")
        b = b_raw / b_raw.sum()
    # Solve in unit-diagonal correlation space C y = b / y for scale invariance & tight conditioning
    d = np.sqrt(diag)
    C = Sigma / np.outer(d, d)
    C = 0.5 * (C + C.T)
    y = np.sqrt(b)
    y_var = float(y @ C @ y)
    if y_var <= 0.0 or not np.isfinite(y_var):
        raise ValueError("Sigma must be positive definite")
    y *= np.sqrt(b.sum() / y_var)

    def f(z):
        return 0.5 * z @ C @ z - b @ np.log(z)

    scale_tol = max(tol, 1e-14)
    for _ in range(max_iter):
        grad = C @ y - b / y
        if np.abs(grad).max() <= scale_tol * (1.0 + np.abs(b / y).max()):
            break
        H = C + np.diag(b / y**2)
        step = np.linalg.solve(H, -grad)
        if np.abs(step).max() <= 1e-15 * np.abs(y).max():
            break
        t = 1.0
        # Below this decrement f cannot resolve progress (rounding), so take the Newton step once it is feasible.
        search = -(grad @ step) >= 1e-8
        while np.any(y + t * step <= 0) or (search and f(y + t * step) > f(y) + 1e-4 * t * (grad @ step)):
            t *= 0.5
            if t < 1e-14:
                break
        y = y + t * step
    w = y / d
    return w / w.sum()


# --------------------------------------------------------------------------------------------- CVaR LP
def cvar_ru(losses: np.ndarray, beta: float) -> tuple[float, float]:
    """Empirical (VaR, CVaR) at level ``beta`` of a loss sample under the Rockafellar-Uryasev definition.

    ``CVaR = min_a a + mean((L - a)^+)/(1-beta)``; the minimiser is a ``beta``-quantile (VaR) of the sample. With ``S`` scenarios,
    ``k = (1-beta) S``: CVaR is the average of the ``k`` largest losses with fractional weight on the boundary one.
    """
    if not (0.0 <= beta < 1.0):
        raise ValueError("beta must satisfy 0 <= beta < 1")
    L = np.sort(np.asarray(losses, dtype=float))[::-1]
    S = len(L)
    k = (1.0 - beta) * S
    kf = int(np.floor(k + 1e-12))
    frac = k - kf
    tail = L[:kf].sum() + (frac * L[kf] if frac > 1e-12 and kf < S else 0.0)
    var = L[kf] if frac > 1e-12 else L[max(kf - 1, 0)]
    return float(var), float(tail / k)


def cvar_min(
    scenarios: np.ndarray,
    beta: float = 0.95,
    long_only: bool = True,
    mu_target: float | None = None,
    max_weight: float | None = None,
) -> dict:
    """Minimise portfolio CVaR with the Rockafellar-Uryasev LP.

    Variables ``(w, a, u_1..u_S)``: ``min a + sum_s u_s / ((1-beta) S)`` s.t. ``u_s >= -r_s'w - a``, ``u_s >= 0``, ``sum w = 1``,
    optionally ``w >= 0``, ``|w| <= max_weight``, ``mean(r)'w >= mu_target``. Returns weights, VaR (``a``), CVaR (objective) and the
    ``scipy`` result (with HiGHS dual marginals, used to verify strong duality in the tests).
    """
    R = np.asarray(scenarios, dtype=float)
    S, n = R.shape
    c = np.concatenate([np.zeros(n), [1.0], np.full(S, 1.0 / ((1.0 - beta) * S))])
    A_ub = [np.hstack([-R, -np.ones((S, 1)), -np.eye(S)])]
    b_ub = [np.zeros(S)]
    if mu_target is not None:
        A_ub.append(np.concatenate([-R.mean(0), np.zeros(1 + S)])[None, :])
        b_ub.append(np.array([-mu_target]))
    A_eq = np.concatenate([np.ones(n), np.zeros(1 + S)])[None, :]
    ub = np.inf if max_weight is None else max_weight
    lb = 0.0 if long_only else (None if max_weight is None else -max_weight)  # |w| <= max_weight when shorting
    bounds = [(lb, ub if long_only else max_weight)] * n + [(None, None)] + [(0.0, None)] * S
    res = optimize.linprog(c, A_ub=np.vstack(A_ub), b_ub=np.concatenate(b_ub), A_eq=A_eq, b_eq=[1.0], bounds=bounds, method="highs")
    if res.status != 0:
        raise RuntimeError(f"CVaR LP failed: {res.message}")
    return {"w": res.x[:n], "var": float(res.x[n]), "cvar": float(res.fun), "lp": res, "c": c, "b_ub": np.concatenate(b_ub)}


# --------------------------------------------------------------------------------------------- Kelly
def kelly_weights(mu: np.ndarray, Sigma: np.ndarray, fraction: float = 1.0) -> np.ndarray:
    """Growth-optimal (log-utility) weights for Gaussian log-returns, continuous time: ``fraction * Sigma^-1 mu`` (mu EXCESS).

    ``mu`` and ``Sigma`` are per-unit-time drift and covariance of simple returns (the weights are the fraction of wealth in each
    asset, the remainder in cash). The long-run growth rate at fraction ``f`` is ``r + f(2-f) mu'Sigma^-1 mu / 2``.
    """
    return fraction * np.linalg.solve(Sigma, np.asarray(mu, dtype=float))


def kelly_growth(w: np.ndarray, mu: np.ndarray, Sigma: np.ndarray) -> float:
    """Continuous-time excess growth rate ``w'mu - w'Sigma w / 2``."""
    return float(w @ mu - 0.5 * w @ Sigma @ w)


# --------------------------------------------------------------------------------------------- volatility targeting
def vol_target_scale(trailing_returns: np.ndarray, target_ann_vol: float, cap: float = 1.0, periods: int = 252) -> float:
    """``min(cap, target / realised)`` from a trailing window of returns (use only past data)."""
    s = np.std(trailing_returns, ddof=1) * np.sqrt(periods)
    return float(cap if s <= 0 else min(cap, target_ann_vol / s))


# --------------------------------------------------------------------------------------------- Garleanu-Pedersen style
def gp_rate(a: float, lam: float, rho: float = 1.0) -> float:
    """Per-period trading rate ``1 - phi`` of the deterministic quadratic-cost problem (see the module docstring).

    ``a`` = risk-penalty curvature (``gamma sigma^2``), ``lam`` = quadratic cost, ``rho`` = discount factor in (0, 1].
    """
    if a <= 0 or lam <= 0 or not 0 < rho <= 1:
        raise ValueError("need a > 0, lam > 0, 0 < rho <= 1")
    B = a + lam + rho * lam
    phi = (B - np.sqrt(B * B - 4.0 * rho * lam * lam)) / (2.0 * rho * lam)
    return float(1.0 - phi)


def gp_partial_adjust(w_current: np.ndarray, w_target: np.ndarray, rate: float) -> np.ndarray:
    """Trade a fraction ``rate`` of the way from current (drifted) holdings to the aim portfolio."""
    return w_current + rate * (w_target - w_current)
