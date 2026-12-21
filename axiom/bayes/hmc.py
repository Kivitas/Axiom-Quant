"""Hamiltonian Monte Carlo from scratch: leapfrog, Metropolis correction, adaptation, random-walk baseline.

Math
----
Target density pi(q) on R^d, potential U(q) = -log pi(q), momentum p ~ N(0, M), kinetic K(p) = p' M^{-1} p / 2,
H(q, p) = U(q) + K(p).  The leapfrog (Stormer-Verlet) integrator

    p <- p - (eps/2) grad U(q);  q <- q + eps M^{-1} p;  p <- p - (eps/2) grad U(q)

is volume preserving and time-reversible (flip p, integrate, flip p returns to the start), with global energy error
O(eps^2) on a fixed trajectory length.  Metropolis acceptance min(1, exp(H0 - H1)) restores exact invariance.

Adaptation (during warmup only; draws used for inference are generated with frozen settings):

* step size: Nesterov dual averaging of Hoffman & Gelman (2014), target mean acceptance ``delta`` (default 0.8);
* mass matrix: Stan-style windowed estimate of the posterior variance (``diag``) or covariance (``dense``) in
  doubling windows, regularised towards the identity.  The inverse mass matrix is set to that estimate.

``rwm`` is an adaptive random-walk Metropolis baseline (proposal covariance = (2.38^2/d) x warmup sample
covariance), used only as a comparison.

Gradients come from jax autodiff (CPU, float64) or analytic numpy callables via :class:`Target`.
Everything is seeded through ``numpy.random.Generator``.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field

try:
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
except ImportError:
    jax = None
    jnp = None
import numpy as np

DIVERGENCE_THRESHOLD = 1000.0  # |H1 - H0| above this marks a divergent transition (Stan's default)


def _require_jax(feature: str) -> None:
    if jax is None or jnp is None:
        raise ImportError(f"jax is required for {feature}; install jax or use NumpyTarget")


# ---------------------------------------------------------------------------------------------- targets
class Target:
    """Log density with gradient and evaluation counters.

    ``Target(logp_jax, dim)`` jit-compiles ``value_and_grad`` of a jax function ``logp(q, *args)``.
    ``bind(*args)`` returns a new Target sharing the compiled functions (no recompilation per dataset).
    """

    def __init__(self, logp: Callable, dim: int, name: str = "", args: tuple = (), _fns=None):
        _require_jax("Target")
        self.dim = int(dim)
        self.name = name
        self.args = args
        self.n_grad = 0
        self.n_logp = 0
        if _fns is None:
            _fns = (jax.jit(jax.value_and_grad(logp)), jax.jit(logp), jax.jit(jax.hessian(logp)))
        self._vg, self._lp, self._hess = _fns
        self._logp_fn = logp

    def bind(self, *args) -> Target:
        return Target(self._logp_fn, self.dim, self.name, args, _fns=(self._vg, self._lp, self._hess))

    def __call__(self, q: np.ndarray) -> tuple[float, np.ndarray]:
        self.n_grad += 1
        v, g = self._vg(q, *self.args)
        return float(v), np.asarray(g)

    def logp(self, q: np.ndarray) -> float:
        self.n_logp += 1
        return float(self._lp(q, *self.args))

    def hessian(self, q: np.ndarray) -> np.ndarray:
        """Hessian of the log density (jax autodiff); used for Laplace approximations / metric initialisation."""
        return np.asarray(self._hess(jnp.asarray(q), *self.args))


def fd_hessian(target, q: np.ndarray, h: float = 1e-4) -> np.ndarray:
    """Hessian of the log density by central differences of the autodiff gradient (2d gradient calls)."""
    d = len(q)
    H = np.empty((d, d))
    for j in range(d):
        e = np.zeros(d)
        e[j] = h
        H[:, j] = (target(q + e)[1] - target(q - e)[1]) / (2 * h)
    return 0.5 * (H + H.T)


def laplace_inv_metric(target, q_mode: np.ndarray, floor: float = 1e-6, exact: bool = False) -> np.ndarray:
    """Inverse of the negative Hessian at ``q_mode`` (Laplace covariance), eigenvalue-floored to be positive definite.

    ``exact=True`` uses jax second-order autodiff (needs a :class:`Target`; slow to compile for big graphs);
    the default uses finite differences of the gradient.
    """
    Hm = target.hessian(q_mode) if exact else fd_hessian(target, q_mode)
    w, V = np.linalg.eigh(0.5 * (-Hm - Hm.T))
    w = np.clip(w, max(floor, 1e-9 * float(w.max())), None)
    return (V / w) @ V.T


class NumpyTarget:
    """Target from analytic numpy callables ``fn(q) -> (logp, grad)``."""

    def __init__(self, fn: Callable, dim: int, name: str = ""):
        self.fn, self.dim, self.name = fn, int(dim), name
        self.n_grad = 0
        self.n_logp = 0

    def __call__(self, q):
        self.n_grad += 1
        v, g = self.fn(q)
        return float(v), np.asarray(g, dtype=float)

    def logp(self, q):
        self.n_logp += 1
        return float(self.fn(q)[0])


def gaussian_target(cov: np.ndarray, name: str = "gaussian") -> Target:
    """Zero-mean Gaussian N(0, cov) (analytic precision)."""
    _require_jax("gaussian_target")
    cov = np.asarray(cov, dtype=float)
    prec = jnp.asarray(np.linalg.inv(cov))
    return Target(lambda q: -0.5 * q @ prec @ q, cov.shape[0], name)


def correlated_gaussian(d: int, rho: float = 0.95, scale_ratio: float = 1.0) -> np.ndarray:
    """Covariance with AR(1)-type correlation rho^|i-j| and marginal sds geometric from 1 to ``scale_ratio``."""
    idx = np.arange(d)
    corr = rho ** np.abs(idx[:, None] - idx[None, :])
    sd = scale_ratio ** (idx / max(d - 1, 1))
    return corr * sd[:, None] * sd[None, :]


def banana_target(b: float = 0.03, s1: float = 10.0) -> Target:
    """Haario banana in 2-d: x1 ~ N(0, s1^2), x2 | x1 ~ N(b (s1^2 - x1^2), 1).

    Exact moments: E x1 = 0, E x1^2 = s1^2, E x2 = 0, Var x2 = 1 + 2 b^2 s1^4.
    """
    return Target(lambda q: -0.5 * (q[0] / s1) ** 2 - 0.5 * (q[1] + b * q[0] ** 2 - b * s1**2) ** 2, 2, "banana")


def funnel_target(d: int = 10, s: float = 3.0, centered: bool = True) -> Target:
    """Neal's funnel: v ~ N(0, s^2), x_i | v ~ N(0, exp(v)).  Coordinates q = (v, x_1..x_{d-1}).

    ``centered=False`` samples z_i ~ N(0,1) with x_i = exp(v/2) z_i (the standard non-centred fix).
    """
    if centered:

        def logp(q):
            v, x = q[0], q[1:]
            return -0.5 * (v / s) ** 2 - 0.5 * (d - 1) * v - 0.5 * jnp.sum(x**2) * jnp.exp(-v)

        return Target(logp, d, "funnel_centered")

    def logp_nc(q):
        v, z = q[0], q[1:]
        return -0.5 * (v / s) ** 2 - 0.5 * jnp.sum(z**2)

    return Target(logp_nc, d, "funnel_noncentered")


def logistic_target(prior_sd: float = 2.5) -> Target:
    """Bayesian logistic regression; ``bind(X, y)`` supplies the data. Prior beta_j ~ N(0, prior_sd^2)."""

    def logp(beta, X, y):
        eta = X @ beta
        return jnp.sum(y * eta - jnp.logaddexp(0.0, eta)) - 0.5 * jnp.sum((beta / prior_sd) ** 2)

    return Target(logp, 0, "logistic")  # dim fixed by bind-time data; see logistic_for


def logistic_for(X: np.ndarray, y: np.ndarray, prior_sd: float = 2.5) -> Target:
    _require_jax("logistic_for")
    t = logistic_target(prior_sd)
    t.dim = X.shape[1]
    return t.bind(jnp.asarray(X), jnp.asarray(y))


def hier_normal_target(J: int, tau: float, sigma: float) -> Target:
    """Conjugate hierarchical normal: mu ~ N(0,1), theta_j | mu ~ N(mu, tau^2), y_j | theta_j ~ N(theta_j, sigma^2).

    q = (mu, theta_1..theta_J); ``bind(y)`` supplies data.  The posterior is exactly Gaussian (see
    :func:`hier_normal_exact`).
    """

    def logp(q, y):
        mu, th = q[0], q[1:]
        return -0.5 * mu**2 - 0.5 * jnp.sum(((th - mu) / tau) ** 2) - 0.5 * jnp.sum(((y - th) / sigma) ** 2)

    return Target(logp, J + 1, "hier_normal")


def hier_normal_exact(y: np.ndarray, tau: float, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """Exact posterior mean and covariance of (mu, theta) for :func:`hier_normal_target`."""
    J = len(y)
    P = np.zeros((J + 1, J + 1))
    P[0, 0] = 1.0 + J / tau**2
    P[0, 1:] = -1.0 / tau**2
    P[1:, 0] = -1.0 / tau**2
    P[1:, 1:] = np.eye(J) * (1.0 / tau**2 + 1.0 / sigma**2)
    b = np.concatenate([[0.0], np.asarray(y) / sigma**2])
    cov = np.linalg.inv(P)
    return cov @ b, cov


# ---------------------------------------------------------------------------------------------- metric
class Metric:
    """Euclidean metric with inverse mass matrix ``minv`` (vector for diagonal, matrix for dense)."""

    def __init__(self, minv: np.ndarray):
        self.minv = np.asarray(minv, dtype=float)
        self.dense = self.minv.ndim == 2
        if self.dense:
            self.minv = 0.5 * (self.minv + self.minv.T)
            # momentum covariance M = minv^{-1}; clip eigenvalues of self.minv itself so momentum draws
            # (Cov = M) and kinetic energy (p' minv p / 2) always use the exact same SPD matrix.
            w, V = np.linalg.eigh(self.minv)
            w = np.clip(w, 1e-12 * max(float(w.max()), 1e-300), None)
            self.minv = (V * w) @ V.T
            self.minv = 0.5 * (self.minv + self.minv.T)
            self._chol = V / np.sqrt(w)
        else:
            self.minv = np.clip(self.minv, 1e-12 * max(float(self.minv.max()), 1e-300), None)
            self._sd = 1.0 / np.sqrt(self.minv)

    @classmethod
    def unit(cls, d: int) -> Metric:
        return cls(np.ones(d))

    def velocity(self, p: np.ndarray) -> np.ndarray:
        return self.minv @ p if self.dense else self.minv * p

    def kinetic(self, p: np.ndarray) -> float:
        return 0.5 * float(p @ self.velocity(p))

    def draw_momentum(self, rng: np.random.Generator) -> np.ndarray:
        z = rng.standard_normal(self.minv.shape[0])
        return self._chol @ z if self.dense else self._sd * z


# ---------------------------------------------------------------------------------------------- leapfrog
def leapfrog(q, p, grad, eps, target, metric: Metric):
    """One leapfrog step. Returns (q', p', logp', grad').  ``eps`` may be negative (backward in time)."""
    p = p + 0.5 * eps * grad
    q = q + eps * metric.velocity(p)
    lp, g = target(q)
    p = p + 0.5 * eps * g
    return q, p, lp, g


def integrate(q0, p0, eps, n_steps, target, metric: Metric):
    """Leapfrog trajectory; returns (q, p, logp, grad, max |H - H0| along the path)."""
    lp, g = target(q0)
    H0 = -lp + metric.kinetic(p0)
    q, p = q0.copy(), p0.copy()
    dmax = 0.0
    for _ in range(n_steps):
        q, p, lp, g = leapfrog(q, p, g, eps, target, metric)
        dmax = max(dmax, abs(-lp + metric.kinetic(p) - H0))
    return q, p, lp, g, dmax


# ---------------------------------------------------------------------------------------------- adaptation
class DualAveraging:
    """Hoffman-Gelman dual averaging for log step size (their Algorithm 5 constants)."""

    def __init__(self, eps0: float, delta: float = 0.8, gamma: float = 0.05, t0: float = 10.0, kappa: float = 0.75):
        self.delta, self.gamma, self.t0, self.kappa = delta, gamma, t0, kappa
        self.restart(eps0)

    def restart(self, eps0: float) -> None:
        self.mu = math.log(10.0 * eps0)
        self.t = 0
        self.hbar = 0.0
        self.log_eps = math.log(eps0)
        self.log_eps_bar = 0.0

    def update(self, accept: float) -> float:
        self.t += 1
        t = self.t
        eta = 1.0 / (t + self.t0)
        self.hbar = (1 - eta) * self.hbar + eta * (self.delta - accept)
        self.log_eps = self.mu - math.sqrt(t) / self.gamma * self.hbar
        w = t ** (-self.kappa)
        self.log_eps_bar = w * self.log_eps + (1 - w) * self.log_eps_bar
        return math.exp(self.log_eps)

    @property
    def final(self) -> float:
        return math.exp(self.log_eps_bar)


class RunningCov:
    """Welford accumulator for mean and covariance."""

    def __init__(self, d: int):
        self.d = d
        self.reset()

    def reset(self) -> None:
        self.n = 0
        self.mean = np.zeros(self.d)
        self.m2 = np.zeros((self.d, self.d))

    def add(self, x: np.ndarray) -> None:
        self.n += 1
        dx = x - self.mean
        self.mean += dx / self.n
        self.m2 += np.outer(dx, x - self.mean)

    def cov(self) -> np.ndarray:
        return self.m2 / max(self.n - 1, 1)


def warmup_windows(n_warm: int) -> tuple[int, list[int]]:
    """(start of the slow phase, end indices (exclusive) of the metric-adaptation windows), Stan schedule."""
    if n_warm < 20:
        return 0, []
    init, term, base = 75, 50, 25
    if init + base + term > n_warm:
        init, term = int(0.15 * n_warm), int(0.10 * n_warm)
        base = n_warm - init - term
    ends, pos, w = [], init, base
    while pos < n_warm - term:
        end = pos + w
        if end + 2 * w > n_warm - term:
            end = n_warm - term
        ends.append(end)
        pos, w = end, 2 * w
    return init, ends


def regularised(cov: np.ndarray, n: int, dense: bool):
    """Stan's shrinkage of the windowed estimate toward 1e-3 * I."""
    w = n / (n + 5.0)
    if dense:
        return w * cov + 1e-3 * (1 - w) * np.eye(cov.shape[0])
    return w * np.diag(cov) + 1e-3 * (1 - w)


def find_reasonable_epsilon(q, lp, grad, target, metric: Metric, rng, eps: float = 1.0) -> float:
    """Heuristic of Hoffman-Gelman Algorithm 4: double/halve until the one-step acceptance crosses 1/2."""
    p = metric.draw_momentum(rng)
    H0 = -lp + metric.kinetic(p)

    def dH(e):
        q1, p1, lp1, _ = leapfrog(q, p, grad, e, target, metric)
        h = -lp1 + metric.kinetic(p1)
        return H0 - h if np.isfinite(h) else -np.inf

    a = 1.0 if dH(eps) > math.log(0.5) else -1.0
    for _ in range(60):
        if a * dH(eps) > a * math.log(0.5):
            nxt = eps * (2.0**a)
            if nxt >= 1e6 or nxt <= 1e-12 or not np.isfinite(nxt):
                break
            eps = nxt
        else:
            break
    return float(eps)


# ---------------------------------------------------------------------------------------------- results
@dataclass
class SampleResult:
    name: str
    samples: np.ndarray  # (n, d)
    logp: np.ndarray
    accept: np.ndarray
    n_leapfrog: np.ndarray
    divergent: np.ndarray
    energy: np.ndarray
    treedepth: np.ndarray
    step_size: float
    inv_metric: np.ndarray
    n_grad_warmup: int
    n_grad_sample: int
    time_warmup: float
    time_sample: float
    extra: dict = field(default_factory=dict)

    @property
    def n_div(self) -> int:
        return int(np.sum(self.divergent))


def adaptive_driver(
    transition: Callable,
    target,
    q0: np.ndarray,
    n_samples: int,
    n_warmup: int,
    rng: np.random.Generator,
    metric: str = "diag",
    delta: float = 0.8,
    init_eps: float | None = None,
    name: str = "hmc",
    adapt_step: bool = True,
    init_inv_metric: np.ndarray | None = None,
) -> SampleResult:
    """Warmup (dual averaging + windowed metric) then sampling with frozen settings.

    ``transition(q, lp, grad, eps, metric, rng) -> (q, lp, grad, stats)`` where stats has keys
    accept, n_leapfrog, divergent, energy, depth.
    """
    d = len(q0)
    q = np.asarray(q0, dtype=float).copy()
    lp, g = target(q)
    if not np.isfinite(lp):
        raise ValueError("initial point has non-finite log density")
    met = Metric.unit(d) if init_inv_metric is None else Metric(init_inv_metric)
    eps = init_eps or find_reasonable_epsilon(q, lp, g, target, met, rng)
    da = DualAveraging(eps, delta)
    first_window_begin, windows = warmup_windows(n_warmup) if metric in ("diag", "dense") else (0, [])
    acc = RunningCov(d)
    ng0, t0 = target.n_grad, time.perf_counter()
    cur_win = 0
    for it in range(n_warmup):
        q, lp, g, st = transition(q, lp, g, eps, met, rng)
        if adapt_step:
            eps = da.update(st["accept"])
        if windows and it >= first_window_begin and cur_win < len(windows) and it < windows[-1]:
            acc.add(q)
        if windows and cur_win < len(windows) and it + 1 == windows[cur_win]:
            cov = regularised(acc.cov(), acc.n, metric == "dense")
            met = Metric(cov)
            acc.reset()
            cur_win += 1
            eps = find_reasonable_epsilon(q, lp, g, target, met, rng)
            da.restart(eps)
    if adapt_step and n_warmup > 0:
        eps = da.final
    ng1, t1 = target.n_grad, time.perf_counter()
    out = {k: [] for k in ("q", "lp", "acc", "nl", "div", "en", "dep")}
    for _ in range(n_samples):
        q, lp, g, st = transition(q, lp, g, eps, met, rng)
        out["q"].append(q.copy())
        out["lp"].append(lp)
        out["acc"].append(st["accept"])
        out["nl"].append(st["n_leapfrog"])
        out["div"].append(st["divergent"])
        out["en"].append(st["energy"])
        out["dep"].append(st.get("depth", 0))
    ng2, t2 = target.n_grad, time.perf_counter()
    return SampleResult(
        name=name,
        samples=np.array(out["q"]),
        logp=np.array(out["lp"]),
        accept=np.array(out["acc"]),
        n_leapfrog=np.array(out["nl"]),
        divergent=np.array(out["div"], dtype=bool),
        energy=np.array(out["en"]),
        treedepth=np.array(out["dep"]),
        step_size=float(eps),
        inv_metric=met.minv.copy(),
        n_grad_warmup=ng1 - ng0,
        n_grad_sample=ng2 - ng1,
        time_warmup=t1 - t0,
        time_sample=t2 - t1,
    )


# ---------------------------------------------------------------------------------------------- static HMC
def hmc(
    target,
    q0: np.ndarray,
    n_samples: int,
    n_warmup: int = 500,
    seed: int = 0,
    n_leapfrog: int | None = None,
    traj_len: float | None = None,
    metric: str = "diag",
    delta: float = 0.8,
    jitter: float = 0.0,
    init_eps: float | None = None,
    init_inv_metric: np.ndarray | None = None,
) -> SampleResult:
    """Static-trajectory HMC with Metropolis correction.

    Trajectory: either a fixed number of leapfrog steps ``n_leapfrog`` or a fixed length ``traj_len`` (then
    L = max(1, round(traj_len / eps)), so L changes while eps adapts).  ``jitter`` randomises eps by a factor
    U(1 - jitter, 1 + jitter) per iteration.  ``metric`` in {"unit", "diag", "dense"}.
    """
    if (n_leapfrog is None) == (traj_len is None):
        raise ValueError("give exactly one of n_leapfrog, traj_len")
    rng = np.random.default_rng(seed)

    def transition(q, lp, g, eps, met, rng):
        e = eps * (1.0 + jitter * (2 * rng.random() - 1.0)) if jitter else eps
        L = n_leapfrog if n_leapfrog is not None else max(1, int(round(traj_len / e)))
        p = met.draw_momentum(rng)
        H0 = -lp + met.kinetic(p)
        q1, p1, lp1, g1 = q, p, lp, g
        div = False
        for _ in range(L):
            q1, p1, lp1, g1 = leapfrog(q1, p1, g1, e, target, met)
            H1 = -lp1 + met.kinetic(p1)
            if not np.isfinite(H1) or H1 - H0 > DIVERGENCE_THRESHOLD:
                div = True
                break
        if div:
            return q, lp, g, dict(accept=0.0, n_leapfrog=L, divergent=True, energy=H0, depth=0)
        a = min(1.0, math.exp(min(0.0, H0 - H1)))
        if rng.random() < a:
            return q1, lp1, g1, dict(accept=a, n_leapfrog=L, divergent=False, energy=H1, depth=0)
        return q, lp, g, dict(accept=a, n_leapfrog=L, divergent=False, energy=H0, depth=0)

    return adaptive_driver(
        transition, target, q0, n_samples, n_warmup, rng, metric, delta, init_eps, f"hmc_{metric}",
        init_inv_metric=init_inv_metric,
    )


# ---------------------------------------------------------------------------------------------- RWM
def rwm(
    target,
    q0: np.ndarray,
    n_samples: int,
    n_warmup: int = 2000,
    seed: int = 0,
    scale: float | None = None,
    target_accept: float | None = None,
) -> SampleResult:
    """Adaptive random-walk Metropolis (log-density evaluations only).

    Warmup: proposal covariance = scale^2 * (running sample covariance + 1e-6 I), with scale = 2.38/sqrt(d), and a
    global scale multiplier nudged by Robbins-Monro towards the optimal acceptance (0.234, or 0.44 for d = 1).
    Frozen after warmup.  ``n_grad_*`` fields count log-density evaluations (one per iteration).
    """
    rng = np.random.default_rng(seed)
    d = len(q0)
    q = np.asarray(q0, dtype=float).copy()
    lp = target.logp(q)
    if not np.isfinite(lp):
        raise ValueError("initial point has non-finite log density")
    ta = target_accept or (0.44 if d == 1 else 0.234)
    mult = 1.0
    base = (2.38 / math.sqrt(d)) if scale is None else scale
    cov = np.eye(d)
    chol = np.eye(d)
    run = RunningCov(d)
    t0 = time.perf_counter()
    n0 = target.n_logp
    for it in range(n_warmup):
        prop = q + base * mult * (chol @ rng.standard_normal(d))
        lpp = target.logp(prop)
        a = math.exp(min(0.0, lpp - lp)) if np.isfinite(lpp) else 0.0
        if rng.random() < a:
            q, lp = prop, lpp
        mult *= math.exp((a - ta) / math.sqrt(it + 1 + 10))
        run.add(q)
        if it >= 50 and (it + 1) % 50 == 0 and (it + 1) < n_warmup:
            cov = run.cov() + 1e-6 * np.eye(d)
            chol = np.linalg.cholesky(cov)
    if n_warmup >= 100:
        cov = run.cov() + 1e-6 * np.eye(d)
        chol = np.linalg.cholesky(cov)
    t1 = time.perf_counter()
    n1 = target.n_logp
    out = np.empty((n_samples, d))
    lps = np.empty(n_samples)
    acc = np.empty(n_samples)
    z = rng.standard_normal((n_samples, d))
    u = rng.random(n_samples)
    step = base * mult
    for i in range(n_samples):
        prop = q + step * (chol @ z[i])
        lpp = target.logp(prop)
        a = math.exp(min(0.0, lpp - lp)) if np.isfinite(lpp) else 0.0
        if u[i] < a:
            q, lp = prop, lpp
        out[i], lps[i], acc[i] = q, lp, a
    t2 = time.perf_counter()
    n2 = target.n_logp
    ones = np.ones(n_samples)
    return SampleResult(
        name="rwm",
        samples=out,
        logp=lps,
        accept=acc,
        n_leapfrog=ones.astype(int),
        divergent=np.zeros(n_samples, dtype=bool),
        energy=-lps,
        treedepth=np.zeros(n_samples, dtype=int),
        step_size=float(step),
        inv_metric=cov,
        n_grad_warmup=n1 - n0,
        n_grad_sample=n2 - n1,
        time_warmup=t1 - t0,
        time_sample=t2 - t1,
    )
