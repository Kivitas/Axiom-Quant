"""Economic scenario generator built on the Minnesota BVAR.

Unconditional scenarios: for each of ``n_paths`` independent posterior draws (A, c, Sigma) of the BVAR, simulate one future path
y_{T+1..T+H} with fresh Gaussian shocks, so every path reflects BOTH parameter and shock uncertainty. Outputs are plain numpy
arrays (n_paths, H, n_vars) plus metadata, ready to be consumed by downstream modules (e.g. a market-temperature module).

Conditional scenarios (Waggoner-Zha 1999 hard conditioning): stacking the future, y = mu + M e with e ~ N(0, I) the stacked
structural shocks (Cholesky impact B = chol(Sigma), ordering = variable order), the constraint  R y = r  (selected variables
pinned on selected dates) is linear in e. Conditional on it, the shocks that are allowed to move ("free" shocks) are drawn from
their exact Gaussian conditional law  e_F | G e_F = q ~ N(G'(GG')^+ q, I - G'(GG')^+ G),  G = R M_F,
q = r - R mu - R M_O e_O, with the remaining shocks e_O unconditional N(0,I) draws. ``free_shocks=None`` lets all shocks move
(the classical conditional forecast); ``free_shocks=[policy index]`` attributes the whole constraint to the policy shock (a
'policy-shock scenario': then G is square/invertible when one variable is pinned, and the conditional covariance is zero).

Limits: linear-Gaussian BVAR, constant parameters (no regime change, no ZLB, no stochastic volatility); conditioning on a policy path
by shocks ignores the Lucas critique (agents would respond to the announced path); the 'policy shock' is a Cholesky shock whose
meaning depends on the ordering. Event probabilities are model-based and inherit all of this. Monte-Carlo error is reported.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from axiom.econometrics.bvar import BVARPosterior, simulate_paths
from axiom.econometrics.var import ma_coefficients


@dataclass
class ScenarioSet:
    paths: np.ndarray  # (n_paths, H, n_vars)
    var_names: list[str]
    history: np.ndarray  # last observations used to condition (p, n_vars), oldest first
    meta: dict = field(default_factory=dict)

    def quantiles(self, qs=(0.05, 0.16, 0.5, 0.84, 0.95)) -> np.ndarray:
        """(len(qs), H, n_vars) pointwise quantiles (fan chart data)."""
        return np.quantile(self.paths, qs, axis=0)

    def mean(self) -> np.ndarray:
        return self.paths.mean(0)


def generate(
    post: BVARPosterior,
    y_hist: np.ndarray,
    var_names: list[str],
    horizon: int,
    n_paths: int,
    rng: np.random.Generator,
    meta: dict | None = None,
) -> ScenarioSet:
    """Unconditional joint scenarios with parameter uncertainty."""
    paths = simulate_paths(post, np.asarray(y_hist, float), horizon, n_paths, rng)
    m = {"kind": "unconditional", "horizon": horizon, "n_paths": n_paths, "p": post.p, "lam": post.prior.lam,
         "d_post": post.d_post, "log_ml": post.log_ml, **(meta or {})}
    return ScenarioSet(paths, list(var_names), np.asarray(y_hist, float)[-post.p :], m)


def event_probability(
    paths: np.ndarray, var: int, op: str, threshold: float, when: str | int = "any"
) -> dict:
    """P(event) with Monte-Carlo standard error.

    ``op`` in {'>', '<'}; ``when``: 'any' (at some date within the horizon), 'end' (at the last date), 'all', or an integer
    horizon index (0-based). Returns {'prob', 'mc_se', 'n'}.
    """
    if op not in (">", "<"):
        raise ValueError(f"op must be '>' or '<', got {op!r}")
    x = paths[:, :, var]
    hit = x > threshold if op == ">" else x < threshold
    if when == "any":
        e = hit.any(axis=1)
    elif when == "all":
        e = hit.all(axis=1)
    elif when == "end":
        e = hit[:, -1]
    else:
        e = hit[:, int(when)]
    p = float(e.mean())
    return {"prob": p, "mc_se": float(np.sqrt(p * (1 - p) / len(e))), "n": int(len(e))}


def event_probability_by_horizon(paths: np.ndarray, var: int, op: str, threshold: float) -> np.ndarray:
    if op not in (">", "<"):
        raise ValueError(f"op must be '>' or '<', got {op!r}")
    x = paths[:, :, var]
    return (x > threshold if op == ">" else x < threshold).mean(0)


def wz_shock_draw(
    mu: np.ndarray, M: np.ndarray, sel: np.ndarray, r: np.ndarray, cols_free: np.ndarray, cols_other: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """One exact draw of the stacked structural shocks e given  (mu + M e)[sel] = r  (Waggoner-Zha).

    Non-free shocks are unconditional N(0,1); free shocks are N(0,I) conditioned on the linear constraint
    (projection / Matheron-type draw: e0 + G'(GG')^+ (q - G e0))."""
    e = np.zeros(M.shape[1])
    if len(cols_other):
        e[cols_other] = rng.standard_normal(len(cols_other))
    G = M[np.ix_(sel, cols_free)]
    q = r - mu[sel] - M[sel] @ e  # e is zero in the free slots
    e0 = rng.standard_normal(len(cols_free))
    e_f = e0 + G.T @ np.linalg.pinv(G @ G.T) @ (q - G @ e0)
    resid = float(np.linalg.norm(G @ e_f - q))
    if resid > 1e-8 * (1.0 + float(np.linalg.norm(q))):
        raise ValueError(f"conditional forecast constraint is infeasible (residual={resid:.3e})")
    e[cols_free] = e_f
    return e


def conditional_forecast(
    post: BVARPosterior,
    y_hist: np.ndarray,
    var_names: list[str],
    horizon: int,
    constraints: dict[int, np.ndarray],
    n_paths: int,
    rng: np.random.Generator,
    free_shocks: list[int] | None = None,
    meta: dict | None = None,
) -> ScenarioSet:
    """Waggoner-Zha conditional forecasts. ``constraints[var]`` is an array (H,) of target values, NaN = unconstrained."""
    n, p = post.n, post.p
    y_hist = np.asarray(y_hist, float)
    for v, arr in constraints.items():
        if len(arr) != horizon:
            raise ValueError(f"constraint for variable {v} has length {len(arr)}, expected {horizon}")
    coefs, cons, sig = post.draw(n_paths, rng)
    rows = [(h, v) for v, arr in constraints.items() for h, x in enumerate(arr) if np.isfinite(x)]
    if not rows:
        raise ValueError("no finite constraint supplied")
    sel = np.array([h * n + v for h, v in rows])
    r = np.array([constraints[v][h] for h, v in rows])
    F = list(range(n)) if free_shocks is None else list(free_shocks)
    cols_free = np.array([k * n + s for k in range(horizon) for s in F])
    cols_other = np.array([k * n + s for k in range(horizon) for s in range(n) if s not in F], dtype=int)
    out = np.zeros((n_paths, horizon, n))
    for i in range(n_paths):
        Phi = ma_coefficients(coefs[i], horizon - 1)
        B = np.linalg.cholesky(sig[i])
        # unconditional mean path (iterated)
        buf = list(y_hist[-p:][::-1])
        mu = np.zeros((horizon, n))
        for h in range(horizon):
            y = cons[i].copy()
            for l in range(p):
                y = y + coefs[i][l] @ buf[l]
            mu[h] = y
            buf = [y] + buf[: p - 1]
        M = np.zeros((horizon * n, horizon * n))
        for h in range(horizon):
            for k in range(h + 1):
                M[h * n : (h + 1) * n, k * n : (k + 1) * n] = Phi[h - k] @ B
        e = wz_shock_draw(mu.reshape(-1), M, sel, r, cols_free, cols_other, rng)
        out[i] = (mu.reshape(-1) + M @ e).reshape(horizon, n)
    m = {"kind": "conditional (Waggoner-Zha)", "horizon": horizon, "n_paths": n_paths, "p": post.p,
         "lam": post.prior.lam, "free_shocks": F, "constrained": {var_names[v]: [float(x) for x in constraints[v]]
                                                                for v in constraints}, **(meta or {})}
    return ScenarioSet(out, list(var_names), y_hist[-p:], m)
