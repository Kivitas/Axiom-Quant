"""Univariate Hawkes process with exponential kernel: simulation, exact likelihood, MLE, goodness of fit.

Model.  Conditional intensity (events t_1 < t_2 < ... on [0, T], process started empty at 0)

    lambda(t) = mu + sum_{t_i < t} alpha * exp(-beta (t - t_i)),     mu, alpha, beta > 0.

Branching ratio n = alpha / beta = expected number of direct offspring of one event. The process is
stationary iff n < 1; then E lambda = mu / (1 - n) (stationary mean intensity). Started empty at t=0,
the mean intensity is m(t) = m_inf + (mu - m_inf) exp(-(beta - alpha) t), m_inf = mu/(1-n), so

    E N(T) = m_inf T + (mu - m_inf) (1 - exp(-(beta - alpha) T)) / (beta - alpha)         (exact).

Simulation (two independent exact algorithms).
  * Ogata thinning: between events the intensity is decreasing, so the current value is a valid
    upper bound; propose Exp(lambda*) waiting times and accept with probability lambda(t)/lambda*.
  * Cluster (immigrant-offspring) representation: immigrants ~ Poisson(mu) on [0,T]; every event
    spawns Poisson(n) children at i.i.d. Exp(beta) delays; generations are simulated until extinction.
    Fully vectorised per generation. Requires n < 1 (otherwise the cascade is not a.s. finite).

Likelihood (exact, O(N)).  With A_i = sum_{j<i} exp(-beta (t_i - t_j)) = exp(-beta d_i) (1 + A_{i-1}),
A_1 = 0, d_i = t_i - t_{i-1}:

    log L = -mu T - (alpha/beta) sum_i (1 - exp(-beta (T - t_i))) + sum_i log(mu + alpha A_i).

We evaluate A_i with a numerically stable, chunked cumulative-sum formulation (vectorised) and check it
against the plain O(N) Python recursion in the tests.

Estimation.  MLE in the parametrisation (log mu, log beta, logit n) with box bounds so that n in
(0, 1) and mu, beta > 0, several starting points, bounded Nelder-Mead plus a restart (derivative-free: L-BFGS-B
was ~3x slower here because scipy's L-BFGS-B suffers from BLAS thread contention on tiny problems). Standard
errors from a central-difference Hessian of -log L in the natural parameters (mu, alpha, beta); the SE of
n = alpha/beta by the delta method. The Wald intervals are asymptotic and degrade near n -> 1 (the
information about n becomes weakly identified, the likelihood is skewed; measured in the benchmark).
A parametric bootstrap (simulate from the fit, refit) is provided as an alternative.

Goodness of fit (random time change theorem). With the compensator Lambda(t) = int_0^t lambda(s) ds, the
transformed inter-arrival times tau_i = Lambda(t_i) - Lambda(t_{i-1}) are i.i.d. Exp(1) if the model is
correct. We test with a KS test against Exp(1) and report the Q-Q data. Caveat: when the parameters are
estimated from the same data the nominal KS p-value is conservative (Lilliefors effect), so a small
p-value is strong evidence against the model while a moderate p-value is weaker evidence for it.
Independence of the tau_i is checked with the lag-1 autocorrelation (z-score, ~N(0, 1/N)) and a Ljung-Box
test over 10 lags (same Lilliefors-type caveat). KS alone looks only at the marginal law of tau and can miss
misspecification that leaves it ~Exp(1) (e.g. slow deterministic modulation of a Poisson rate, which a fitted
self-exciting process can mimic: measured in the benchmark).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import optimize, stats

# ----------------------------------------------------------------------------------------------
# helpers


def _check_params(mu: float, alpha: float, beta: float, require_stationary: bool = False) -> None:
    if not (mu > 0 and alpha >= 0 and beta > 0):
        raise ValueError("require mu > 0, alpha >= 0, beta > 0")
    if require_stationary and alpha >= beta:
        raise ValueError(f"branching ratio alpha/beta = {alpha / beta:.4g} must be < 1")


def branching_ratio(alpha: float, beta: float) -> float:
    return alpha / beta


def stationary_intensity(mu: float, alpha: float, beta: float) -> float:
    """mu / (1 - n); valid for n = alpha/beta < 1."""
    _check_params(mu, alpha, beta, require_stationary=True)
    return mu / (1.0 - alpha / beta)


def expected_count(mu: float, alpha: float, beta: float, T: float) -> float:
    """E N(T) for the process started empty at t = 0 (exact; see module docstring)."""
    _check_params(mu, alpha, beta)
    g = beta - alpha
    # = mu T + alpha mu T^2 h(g T), h(x) = (x - 1 + exp(-x)) / x^2: no 1/g^2 cancellation near criticality (h(0) = 1/2)
    x = g * T
    h = 0.5 - x / 6 + x**2 / 24 - x**3 / 120 + x**4 / 720 if abs(x) < 1e-2 else (x + np.expm1(-x)) / x**2
    return float(mu * T + alpha * mu * T * T * h)


def _as_times(times, T: float) -> np.ndarray:
    t = np.asarray(times, dtype=float)
    if t.ndim != 1:
        raise ValueError("times must be 1-D")
    if t.size and (np.any(np.diff(t) < 0) or t[0] < 0 or t[-1] > T):
        raise ValueError("times must be sorted and lie in [0, T]")
    return t


# ----------------------------------------------------------------------------------------------
# simulation


def simulate_thinning(
    mu: float, alpha: float, beta: float, T: float, rng: np.random.Generator, burn_in: float = 0.0
) -> np.ndarray:
    """Ogata thinning. Returns sorted event times in [0, T]. burn_in > 0 simulates on [-burn_in, T] and
    shifts, approximating the stationary regime (n < 1 required then)."""
    _check_params(mu, alpha, beta, require_stationary=burn_in > 0)
    T0 = T + burn_in
    out: list[float] = []
    t, ex = 0.0, 0.0  # ex = excitation part of the intensity just after the last event/proposal
    block = 4096
    while True:
        e1 = rng.exponential(1.0, block)
        u = rng.random(block)
        done = False
        for k in range(block):
            lam_star = mu + ex  # intensity only decays until the next event => valid bound
            w = e1[k] / lam_star
            t += w
            if t >= T0:
                done = True
                break
            ex *= np.exp(-beta * w)
            if u[k] * lam_star <= mu + ex:
                out.append(t)
                ex += alpha
        if done:
            break
    arr = np.asarray(out, dtype=float) - burn_in
    return arr[arr >= 0.0]


def simulate_cluster(
    mu: float,
    alpha: float,
    beta: float,
    T: float,
    rng: np.random.Generator,
    burn_in: float = 0.0,
    delay_sampler=None,
) -> np.ndarray:
    """Cluster / branching representation. Requires n = alpha/beta < 1.

    delay_sampler(rng, size) -> offspring delays; default Exp(beta). Passing another sampler (with the
    same branching ratio alpha/beta) gives a Hawkes process with a different kernel (used for the
    misspecification experiment: kernel = n * density of the delay)."""
    _check_params(mu, alpha, beta, require_stationary=True)
    n = alpha / beta
    T0 = T + burn_in
    k0 = rng.poisson(mu * T0)
    gen = np.sort(rng.random(k0) * T0)
    allt = [gen]
    while gen.size:
        nc = rng.poisson(n, gen.size)
        parents = np.repeat(gen, nc)
        d = rng.exponential(1.0 / beta, parents.size) if delay_sampler is None else delay_sampler(rng, parents.size)
        gen = parents + d
        gen = gen[gen < T0]
        if gen.size:
            allt.append(gen)
    arr = np.sort(np.concatenate(allt)) - burn_in
    return arr[arr >= 0.0]


def simulate_inhomogeneous_poisson(rate_fn, rate_max: float, T: float, rng: np.random.Generator) -> np.ndarray:
    """Lewis-Shedler thinning for an inhomogeneous Poisson process with rate_fn(t) <= rate_max."""
    k = rng.poisson(rate_max * T)
    cand = np.sort(rng.random(k) * T)
    keep = rng.random(k) * rate_max <= rate_fn(cand)
    return cand[keep]


# ----------------------------------------------------------------------------------------------
# recursion for A_i


def recursion_A_reference(times: np.ndarray, beta: float) -> np.ndarray:
    """Plain O(N) Python recursion A_i = exp(-beta d_i)(1 + A_{i-1}); reference for tests."""
    A = np.zeros(len(times))
    for i in range(1, len(times)):
        A[i] = np.exp(-beta * (times[i] - times[i - 1])) * (1.0 + A[i - 1])
    return A


def recursion_A(times: np.ndarray, beta: float, max_exp: float = 300.0) -> np.ndarray:
    """A_i = sum_{j<i} exp(-beta (t_i - t_j)), vectorised in time-chunks of span <= max_exp/beta so that
    exp(beta (t_j - t_chunk_start)) never overflows; all summands positive (no cancellation)."""
    t = np.asarray(times, dtype=float)
    N = t.size
    A = np.zeros(N)
    if N == 0:
        return A
    span = max_exp / beta
    s = 0
    S_prev = 0.0  # sum_{j in earlier chunks} exp(-beta (t_last_prev - t_j)), inclusive of last_prev
    t_prev = t[0]
    while s < N:
        e = int(np.searchsorted(t, t[s] + span, side="right"))
        e = max(e, s + 1)
        seg = t[s:e]
        t0 = seg[0]
        w = np.exp(beta * (seg - t0))
        c = np.cumsum(w)
        excl = np.concatenate(([0.0], c[:-1]))
        local = np.exp(-beta * (seg - t0)) * excl
        carry = S_prev * np.exp(-beta * (seg - t_prev))
        A[s:e] = local + carry
        S_prev = float(np.exp(-beta * (seg[-1] - t0)) * c[-1] + S_prev * np.exp(-beta * (seg[-1] - t_prev)))
        t_prev = seg[-1]
        s = e
    return A


# ----------------------------------------------------------------------------------------------
# likelihood


def loglik(params, times, T: float) -> float:
    """Exact log-likelihood; params = (mu, alpha, beta). Returns -inf for invalid parameters."""
    mu, alpha, beta = (float(p) for p in params)
    if not (mu > 0 and alpha >= 0 and beta > 0):
        return -np.inf
    t = _as_times(times, T)
    A = recursion_A(t, beta)
    lam = mu + alpha * A
    return float(-mu * T - (alpha / beta) * np.sum(-np.expm1(-beta * (T - t))) + np.sum(np.log(lam)))


def compensator_increments(times, T: float, mu: float, alpha: float, beta: float) -> np.ndarray:
    """tau_i = Lambda(t_i) - Lambda(t_{i-1}) (t_0 = 0). i.i.d. Exp(1) under the model (time-change theorem).

    Lambda(t_i) - Lambda(t_{i-1}) = mu d_i + (alpha/beta) (1 + A_{i-1}) (1 - exp(-beta d_i)), A_0 + 1 := 0."""
    t = _as_times(times, T)
    if t.size == 0:
        return np.empty(0)
    A = recursion_A(t, beta)
    d = np.diff(t, prepend=0.0)
    prev_state = np.concatenate(([0.0], 1.0 + A[:-1]))  # sum_{j<=i-1} exp(-beta (t_{i-1} - t_j))
    return mu * d + (alpha / beta) * prev_state * (-np.expm1(-beta * d))


def intensity_at(grid, times, mu: float, alpha: float, beta: float) -> np.ndarray:
    """lambda(g) (left-continuous version: events strictly before g) on an array of evaluation times."""
    t = np.asarray(times, dtype=float)
    g = np.asarray(grid, dtype=float)
    if t.size == 0:
        return np.full(g.shape, float(mu))
    S = 1.0 + recursion_A(t, beta)  # excitation state right after each event (in units of alpha)
    k = np.searchsorted(t, g, side="left") - 1  # last event strictly before g
    out = np.full(g.shape, float(mu))  # an integer mu must not make this an integer array
    ok = k >= 0
    out[ok] = mu + alpha * S[k[ok]] * np.exp(-beta * (g[ok] - t[k[ok]]))
    return out


# ----------------------------------------------------------------------------------------------
# estimation


@dataclass
class HawkesFit:
    mu: float
    alpha: float
    beta: float
    loglik: float
    n_events: int
    T: float
    converged: bool
    cov: np.ndarray | None = None  # covariance of (mu, alpha, beta) from the numerical observed information
    se: dict = field(default_factory=dict)  # standard errors: mu, alpha, beta, n
    message: str = ""

    @property
    def n(self) -> float:
        return self.alpha / self.beta

    def ci(self, name: str, level: float = 0.95) -> tuple[float, float]:
        z = stats.norm.ppf(0.5 + level / 2)
        est = {"mu": self.mu, "alpha": self.alpha, "beta": self.beta, "n": self.n}[name]
        s = self.se.get(name, np.nan)
        return est - z * s, est + z * s

    def to_dict(self) -> dict:
        return dict(
            mu=self.mu,
            alpha=self.alpha,
            beta=self.beta,
            n=self.n,
            loglik=self.loglik,
            n_events=self.n_events,
            T=self.T,
            converged=self.converged,
            se=self.se,
        )


_NMAX = 12.0  # logit(n) bound: n in (6e-6, 1 - 6e-6)


def _unpack(theta):
    mu = np.exp(theta[0])
    beta = np.exp(theta[1])
    n = 1.0 / (1.0 + np.exp(-theta[2]))
    return mu, n * beta, beta


def numerical_hessian(f, x: np.ndarray, rel: float = 1e-3) -> np.ndarray:
    """Central-difference Hessian with per-coordinate steps rel * |x_i|."""
    x = np.asarray(x, dtype=float)
    d = len(x)
    h = rel * np.maximum(np.abs(x), 1e-8)
    H = np.zeros((d, d))
    f0 = f(x)
    for i in range(d):
        ei = np.zeros(d)
        ei[i] = h[i]
        H[i, i] = (f(x + ei) - 2 * f0 + f(x - ei)) / h[i] ** 2
        for j in range(i + 1, d):
            ej = np.zeros(d)
            ej[j] = h[j]
            H[i, j] = H[j, i] = (f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)) / (4 * h[i] * h[j])
    return H


def fit_mle(times, T: float, with_se: bool = True, starts: list | None = None) -> HawkesFit:
    """Maximum likelihood for (mu, alpha, beta). See module docstring for the parametrisation."""
    t = _as_times(times, T)
    N = t.size
    if N < 5:
        raise ValueError("need at least 5 events to fit")
    rate = N / T

    def nll(theta):
        mu, alpha, beta = _unpack(theta)
        v = loglik((mu, alpha, beta), t, T)
        return -v if np.isfinite(v) else 1e30

    if starts is None:
        starts = []
        for n0, b0 in ((0.2, 1.0), (0.5, 1.0), (0.8, 1.0), (0.5, 8.0)):
            # beta start in units of the observed event rate (1/mean inter-arrival time)
            starts.append(np.array([np.log(max(rate * (1.0 - n0), 1e-6)), np.log(b0 * rate), np.log(n0 / (1 - n0))]))
    bounds = [(-30.0, 30.0), (-30.0, 30.0), (-_NMAX, _NMAX)]
    opts = dict(xatol=1e-7, fatol=1e-10, maxiter=3000, maxfev=3000)
    best = None
    for x0 in starts:
        r = optimize.minimize(nll, x0, method="Nelder-Mead", bounds=bounds, options=opts)
        if best is None or r.fun < best.fun:
            best = r
    # restart from the best point (Nelder-Mead simplex can stall early on a flat ridge)
    r2 = optimize.minimize(nll, best.x, method="Nelder-Mead", bounds=bounds, options=opts)
    if r2.fun <= best.fun:
        best = r2
    theta = np.clip(best.x, [b[0] for b in bounds], [b[1] for b in bounds])
    mu, alpha, beta = _unpack(theta)
    at_bound = abs(theta[2]) >= _NMAX - 1e-6
    fit = HawkesFit(
        mu=float(mu),
        alpha=float(alpha),
        beta=float(beta),
        loglik=float(-best.fun),
        n_events=int(N),
        T=float(T),
        converged=bool(best.success) and not at_bound,
        message=str(best.message) + (" [n at bound]" if at_bound else ""),
    )
    if with_se:
        _attach_se(fit, t, T)
    return fit


def _attach_se(fit: HawkesFit, t: np.ndarray, T: float) -> None:
    x = np.array([fit.mu, fit.alpha, fit.beta])

    def f(p):
        v = loglik(p, t, T)
        return -v if np.isfinite(v) else 1e30

    try:
        H = numerical_hessian(f, x)
        if not np.all(np.isfinite(H)) or np.min(np.linalg.eigvalsh(H)) <= 0:
            raise np.linalg.LinAlgError("observed information not positive definite")
        cov = np.linalg.inv(H)
        fit.cov = cov
        se = np.sqrt(np.diag(cov))
        g = np.array([0.0, 1.0 / fit.beta, -fit.alpha / fit.beta**2])  # grad of n = alpha/beta
        fit.se = dict(mu=float(se[0]), alpha=float(se[1]), beta=float(se[2]), n=float(np.sqrt(g @ cov @ g)))
    except np.linalg.LinAlgError:
        fit.cov = None
        fit.se = dict(mu=np.nan, alpha=np.nan, beta=np.nan, n=np.nan)


def parametric_bootstrap(
    fit: HawkesFit, B: int, rng: np.random.Generator, simulator=simulate_cluster
) -> dict[str, np.ndarray]:
    """Simulate B datasets from the fitted model on [0, T], refit each. Returns arrays of mu, alpha, beta, n.
    (Fit failures are dropped; the count is recorded as 'failed'.)"""
    out = {k: [] for k in ("mu", "alpha", "beta", "n")}
    failed = 0
    for _ in range(B):
        s = simulator(fit.mu, fit.alpha, fit.beta, fit.T, rng)
        if s.size < 5:
            failed += 1
            continue
        try:
            f = fit_mle(s, fit.T, with_se=False)
        except (RuntimeError, ValueError):
            failed += 1
            continue
        for k in ("mu", "alpha", "beta"):
            out[k].append(getattr(f, k))
        out["n"].append(f.n)
    res = {k: np.asarray(v) for k, v in out.items()}
    res["failed"] = np.array(failed)
    return res


# ----------------------------------------------------------------------------------------------
# goodness of fit


def gof_time_change(times, T: float, mu: float, alpha: float, beta: float) -> dict:
    """Time-change residual analysis: KS vs Exp(1), lag-1 autocorrelation z-score, Q-Q data."""
    tau = compensator_increments(times, T, mu, alpha, beta)
    N = tau.size
    if N == 0:
        return dict(
            n=0,
            ks_stat=float("nan"),
            ks_pvalue=float("nan"),
            lag1_autocorr_z=float("nan"),
            ljung_box_p=float("nan"),
            tau_mean=float("nan"),
            tau_var=float("nan"),
            qq_theoretical=np.empty(0),
            qq_empirical=np.empty(0),
        )
    ks = stats.kstest(tau, "expon")
    tc = tau - tau.mean()
    ss = float(tc @ tc)
    if N > 3 and ss > 0.0:
        s0, s1 = np.std(tau[:-1]), np.std(tau[1:])
        z1 = float(np.corrcoef(tau[:-1], tau[1:])[0, 1] * np.sqrt(N)) if (s0 > 0.0 and s1 > 0.0) else float("nan")
    else:
        z1 = float("nan")
    if N > 1 and ss > 0.0:
        m = min(10, max(1, N // 5), N - 1)
        rho = np.array([float(tc[:-k] @ tc[k:]) / ss for k in range(1, m + 1)])
        Q = N * (N + 2) * float(np.sum(rho**2 / (N - np.arange(1, m + 1))))
        lb_p = float(stats.chi2.sf(Q, m))
    else:
        lb_p = float("nan")
    srt = np.sort(tau)
    theo = -np.log(1.0 - (np.arange(1, N + 1) - 0.5) / N)
    return dict(
        n=int(N),
        ks_stat=float(ks.statistic),
        ks_pvalue=float(ks.pvalue),
        lag1_autocorr_z=z1,
        ljung_box_p=lb_p,
        tau_mean=float(tau.mean()),
        tau_var=float(tau.var(ddof=1)) if N > 1 else float("nan"),
        qq_theoretical=theo,
        qq_empirical=srt,
    )
