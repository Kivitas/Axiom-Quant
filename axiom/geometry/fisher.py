"""Fisher information and information geometry of parametric models, and a Fisher-information ABSTAIN trigger.

Everything here is built on JAX autodiff (x64 enabled at import) of log-likelihoods:

* observed information      J(theta) = -d^2 log L / d theta d theta'   (autodiff Hessian)
* expected information      F(theta) = E[s s'],  s = d log L / d theta (Monte Carlo over simulated samples,
                            the "information equality" E[s s'] = E[J] holds for correctly specified models),
                            and analytically where known (Gaussian, AR(1), exponential families).
* Cramer-Rao                var(MLE) >= F^{-1}; efficiency ratio = simulated var(MLE)_jj / (F^{-1})_jj
* spectrum / sloppiness     eigenvalues of F (and of the log-parameter information D F D, D = diag(theta),
                            which is invariant to the units of each parameter), condition number,
                            spread log10(lambda_max / lambda_min)
* geometry                  Fisher-Rao metric g = F; closed-form geodesic distance of the Gaussian family
                            (hyperbolic geometry) checked against numerical integration of the geodesic ODE
                            built from Christoffel symbols obtained by autodiff of the metric; local relation
                            KL(theta, theta + d) = 0.5 d' F d + O(|d|^3); Jeffreys prior sqrt(det F);
                            natural gradient (F^{-1} grad) against ordinary gradient on an ill-conditioned MLE.

Models: Gaussian (mean, variance), AR(1), GARCH(1,1) normal, exponential-kernel Hawkes, two-regime Markov-switching
Gaussian. The jax likelihoods are validated against the numpy implementations in ``axiom.econometrics.garch``,
``axiom.stochastic.hawkes`` and ``axiom.econometrics.regime_switching`` (see tests).

==============================================================================================================
ABSTAIN TRIGGER: DEFINITION, FIXED BEFORE ANY REAL-DATA RESULT WAS LOOKED AT
==============================================================================================================
Purpose: a statistic computed ONLY from past data that says "the model is currently poorly identified / sensitive",
used as an abstain signal for a downstream decision model. Whether it is informative is an empirical question.

1. Window. At the close of day t take the last W = 500 observations y_{t-W+1..t}, subtract the window mean, divide by
   the window standard deviation (all past-only), and fit a zero-mean GARCH(1,1) with normal likelihood
   (omega, alpha, beta) by maximum likelihood (alpha, beta in (0,1), omega > 0; started from (0.05, 0.08, 0.90) and
   from the previous window's solution, keeping the higher likelihood). Refit every STEP = 20 days; between refits the most
   recent value is held (so it is always a function of data up to the refit date <= t).
2. Statistics computed at the MLE from the autodiff observed information (3x3, total over the window):
     T1 (PRIMARY)  log10 condition number of the observed information in LOG-parameters (log omega, log alpha, log beta).
                   eigenvalues are clipped at 1e-12 * lambda_max if the Hessian is not positive definite.
     T2 (secondary) log10 trace of the inverse observed information restricted to (alpha, beta), raw parameters
                   (= sum of the two asymptotic parameter variances).
     T3 (secondary) log10 delta-method variance of the persistence alpha + beta.
   Larger = more sensitive / less identified.
3. Robust z-score. z_k = (T_k - median(ref)) / (1.4826 * MAD(ref)), where ref = the statistics of the previous
   REF = 60 refits (= 1200 days, current value excluded; at least 30 required, else no score).
4. Trigger. Fire when z > Z_THR = 3.0 (one-sided: only INCREASED sensitivity counts). The threshold was fixed in
   advance and is NOT tuned. The risk-coverage analysis does not use the threshold at all (it ranks days by T_k or z).
5. Evaluation (real data: Fama-French US market excess return, daily): the next-day QLIKE loss of an expanding-window
   GARCH(1,1) variance forecast (parameters re-estimated on all data up to the last refit date, same grid), and the
   next-21-day realized volatility and maximum drawdown. Risk-coverage: abstain on the highest-scoring fraction of
   days; compare with abstaining on high trailing 21-day realized volatility, on the GARCH model's own forecast
   volatility, and on a random subset of equal size. PRIMARY test, declared in advance: T1, next-day QLIKE,
   abstaining on the top 20% of days, difference in the drop of mean loss versus the 21-day-volatility baseline.
   Definitions tried in total: 3 trigger statistics x 1 window x 1 threshold; 3 outcomes; 2 non-random baselines
   (+ random); the primary is a single pre-declared cell, the rest is exploratory and uncorrected.

Limits: this is a diagnostic of a misspecified (GARCH normal) working model; the observed information of a
misspecified model measures curvature of the quasi-likelihood, not the sampling variance of the QMLE (that needs the
sandwich). The statistic is strongly tied to the volatility regime of the window, which is exactly why the volatility
baseline is the relevant comparison.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from jax import lax  # noqa: E402
from scipy import optimize, signal  # noqa: E402

from axiom.econometrics import garch as _garch  # noqa: E402
from axiom.econometrics import regime_switching as _ms  # noqa: E402
from axiom.stochastic import hawkes as _hawkes  # noqa: E402

LOG2PI = math.log(2.0 * math.pi)


# ==============================================================================================================
# jax log-likelihoods: f(theta, *data) -> total log-likelihood
# ==============================================================================================================
def gaussian_ll(theta, y):
    """theta = (mu, sigma2)."""
    mu, s2 = theta[0], theta[1]
    return -0.5 * jnp.sum(LOG2PI + jnp.log(s2) + (y - mu) ** 2 / s2)


def ar1_ll(theta, y):
    """Conditional (on y_0) AR(1): y_t = c + phi y_{t-1} + eps, eps ~ N(0, s2). theta = (c, phi, s2)."""
    c, phi, s2 = theta[0], theta[1], theta[2]
    e = y[1:] - c - phi * y[:-1]
    return -0.5 * jnp.sum(LOG2PI + jnp.log(s2) + e**2 / s2)


def _backcast(e, tau: int = 75, decay: float = 0.94):
    tau = min(tau, e.shape[0])
    w = decay ** jnp.arange(tau)
    w = w / jnp.sum(w)
    return jnp.sum(w * e[:tau] ** 2)


def garch_ll3(theta, e):
    """Zero-mean GARCH(1,1) normal on the centred series e. theta = (omega, alpha, beta). Same backcast
    initialisation as ``axiom.econometrics.garch`` so the two likelihoods agree to rounding."""
    omega, alpha, beta = theta[0], theta[1], theta[2]
    bc = _backcast(e)

    def step(c, et):
        s2p, e2p = c
        s2 = omega + alpha * e2p + beta * s2p
        return (s2, et * et), -0.5 * (LOG2PI + jnp.log(s2) + et * et / s2)

    _, ll = lax.scan(step, (bc, bc), e)
    return jnp.sum(ll)


def garch_ll(theta, y):
    """theta = (mu, omega, alpha, beta), the layout of ``axiom.econometrics.garch`` (kind 'garch', dist 'normal')."""
    return garch_ll3(theta[1:], y - theta[0])


def hawkes_ll(theta, t, mask, T):
    """Exponential-kernel Hawkes log-likelihood, theta = (mu, alpha, beta). ``t`` sorted event times padded to a fixed
    length, ``mask`` 1 for real events / 0 for padding, ``T`` the observation horizon."""
    mu, alpha, beta = theta[0], theta[1], theta[2]

    def step(c, x):
        a_prev, t_prev = c
        ti, m = x
        a = jnp.exp(-beta * (ti - t_prev)) * (1.0 + a_prev)  # a_prev = -1 at the start gives A_0 = 0
        ll = m * jnp.log(mu + alpha * a)
        return (jnp.where(m > 0, a, a_prev), jnp.where(m > 0, ti, t_prev)), ll

    _, ll = lax.scan(step, (-1.0, t[0]), (t, mask))
    comp = mu * T + (alpha / beta) * jnp.sum(mask * (1.0 - jnp.exp(-beta * (T - t))))
    return jnp.sum(ll) - comp


def ms_ll(theta, y):
    """Two-regime Markov-switching Gaussian, Hamilton filter from the ergodic distribution.
    theta = (mu1, mu2, s2_1, s2_2, p11, p22), P = [[p11, 1-p11], [1-p22, p22]]."""
    mu = theta[0:2]
    s2 = theta[2:4]
    p11, p22 = theta[4], theta[5]
    P = jnp.array([[p11, 1.0 - p11], [1.0 - p22, p22]])
    pi0 = jnp.array([1.0 - p22, 1.0 - p11]) / (2.0 - p11 - p22)

    def step(p, yt):
        ld = -0.5 * (LOG2PI + jnp.log(s2) + (yt - mu) ** 2 / s2)
        mx = jnp.max(ld)
        f = p * jnp.exp(ld - mx)
        s = jnp.sum(f)
        return (f / s) @ P, mx + jnp.log(s)

    _, ll = lax.scan(step, pi0, y)
    return jnp.sum(ll)


def exponential_ll(theta, y):
    """Exponential with rate theta[0]."""
    return jnp.sum(jnp.log(theta[0]) - theta[0] * y)


def poisson_ll(theta, y):
    return jnp.sum(y * jnp.log(theta[0]) - theta[0] - jax.scipy.special.gammaln(y + 1.0))


def bernoulli_ll(theta, y):
    return jnp.sum(y * jnp.log(theta[0]) + (1.0 - y) * jnp.log1p(-theta[0]))


# ==============================================================================================================
# autodiff information
# ==============================================================================================================
_JIT: dict = {}


def _jit(kind: str, f: Callable, extra=()):
    key = (kind, f, extra)
    if key not in _JIT:
        if kind == "grad":
            _JIT[key] = jax.jit(jax.grad(f))
        elif kind == "hess":
            _JIT[key] = jax.jit(jax.hessian(f))
        elif kind == "val":
            _JIT[key] = jax.jit(f)
        else:
            raise ValueError(kind)
    return _JIT[key]


def score(ll: Callable, theta, *data) -> np.ndarray:
    return np.asarray(_jit("grad", ll)(jnp.asarray(theta, float), *data))


def observed_information(ll: Callable, theta, *data) -> np.ndarray:
    """-Hessian of the total log-likelihood by autodiff."""
    return -np.asarray(_jit("hess", ll)(jnp.asarray(theta, float), *data))


def log_param_information(F: np.ndarray, theta) -> np.ndarray:
    """Information in log-parameters phi = log theta at a stationary point: D F D, D = diag(theta). Unit-free."""
    d = np.asarray(theta, float)
    return F * np.outer(d, d)


def information_spectrum(F: np.ndarray) -> dict:
    """Eigenvalues (descending), condition number, sloppiness spread log10(lmax/lmin). Non-positive-definite input is
    clipped at 1e-12 * lmax and flagged."""
    F = 0.5 * (F + F.T)
    w = np.linalg.eigvalsh(F)[::-1]
    wmax = w[0]
    pd_ok = bool(w[-1] > 0)
    wc = np.maximum(w, 1e-12 * wmax)
    return {
        "eigenvalues": w.tolist(),
        "cond": float(wc[0] / wc[-1]),
        "log10_cond": float(np.log10(wc[0] / wc[-1])),
        "positive_definite": pd_ok,
    }


def psd_inverse(F: np.ndarray) -> np.ndarray:
    """Inverse with eigenvalue clipping at 1e-12 * lmax (so the inverse of a near-singular matrix is finite)."""
    F = 0.5 * (F + F.T)
    w, V = np.linalg.eigh(F)
    w = np.maximum(w, 1e-12 * max(w[-1], 1e-300))
    return (V / w) @ V.T


# ==============================================================================================================
# model registry: simulate, likelihood, transforms, analytic information where known
# ==============================================================================================================
def pad_times(t: np.ndarray, T: float, bucket: int = 256):
    """Pad event times to a multiple of ``bucket`` (limits jit recompilation); returns (times, mask, T)."""
    n = max(len(t), 1)
    m = int(math.ceil(n / bucket) * bucket)
    tp = np.full(m, float(T))
    tp[: len(t)] = t
    mk = np.zeros(m)
    mk[: len(t)] = 1.0
    return jnp.asarray(tp), jnp.asarray(mk), jnp.asarray(float(T))


@dataclass
class Model:
    name: str
    names: list[str]
    ll: Callable
    simulate: Callable  # (theta, n, rng) -> tuple of data arrays
    transforms: list[str]  # per parameter 'id' | 'log' | 'logit' (used to make the MLE unconstrained)
    size: Callable = field(default=lambda theta, n: float(n))  # "sample size" used to scale information per unit
    analytic: Callable | None = None  # (theta, n) -> F
    canon: Callable = field(default=lambda th: th)  # relabelling (label switching)


def _sim_gaussian(theta, n, rng):
    return (jnp.asarray(theta[0] + math.sqrt(theta[1]) * rng.standard_normal(n)),)


def _sim_ar1(theta, n, rng):
    c, phi, s2 = theta
    z = math.sqrt(s2) * rng.standard_normal(n)
    m = c / (1.0 - phi)
    y0 = m + math.sqrt(s2 / (1.0 - phi**2)) * rng.standard_normal()
    z[0] = 0.0
    y, _ = signal.lfilter([1.0], [1.0, -phi], z + c * np.r_[0.0, np.ones(n - 1)], zi=[phi * y0])
    y[0] = y0
    return (jnp.asarray(y),)


def _sim_garch(theta, n, rng):
    mu, om, al, be = theta
    y, _ = _garch.simulate_garch("garch", {"mu": mu, "omega": om, "alpha": al, "beta": be}, n, rng, burn=500)
    return (jnp.asarray(y),)


def _sim_hawkes(theta, T, rng):
    mu, al, be = theta
    t = _hawkes.simulate_thinning(mu, al, be, float(T), rng, burn_in=min(20.0 / (be * max(1 - al / be, 0.005)), 3000.0))
    return pad_times(t, float(T))


def _sim_ms(theta, n, rng):
    mu1, mu2, s1, s2, p11, p22 = theta
    y, _ = _ms.simulate_ms(n, [mu1, mu2], [s1, s2], np.array([[p11, 1 - p11], [1 - p22, p22]]), rng, burn=200)
    return (jnp.asarray(y),)


def gaussian_fisher(theta, n: float = 1.0) -> np.ndarray:
    """n * diag(1/s2, 1/(2 s2^2)) for (mu, sigma2)."""
    s2 = theta[1]
    return n * np.diag([1.0 / s2, 0.5 / s2**2])


def ar1_fisher(theta, n: float = 1.0) -> np.ndarray:
    """Expected information of the conditional AR(1) likelihood (stationary), (c, phi, s2): derived from the score
    s_c = e/s2, s_phi = e y_{t-1}/s2, s_s2 = (e^2/s2 - 1)/(2 s2), e ~ N(0,s2) independent of y_{t-1}."""
    c, phi, s2 = theta
    m = c / (1.0 - phi)
    v = s2 / (1.0 - phi**2)
    F = np.array([[1.0, m, 0.0], [m, v + m * m, 0.0], [0.0, 0.0, 0.5 / s2]])
    F[:2, :] /= s2
    F[2, 2] = 0.5 / s2**2
    return (n - 1.0) * F


MODELS: dict[str, Model] = {
    "gaussian": Model("gaussian", ["mu", "sigma2"], gaussian_ll, _sim_gaussian, ["id", "log"], analytic=gaussian_fisher),
    "ar1": Model("ar1", ["c", "phi", "sigma2"], ar1_ll, _sim_ar1, ["id", "id", "log"], analytic=ar1_fisher),
    "garch": Model("garch", ["mu", "omega", "alpha", "beta"], garch_ll, _sim_garch, ["id", "log", "logit", "logit"]),
    "hawkes": Model("hawkes", ["mu", "alpha", "beta"], hawkes_ll, _sim_hawkes, ["log", "log", "log"], size=lambda th, n: float(n)),
    "ms2": Model(
        "ms2",
        ["mu1", "mu2", "s2_1", "s2_2", "p11", "p22"],
        ms_ll,
        _sim_ms,
        ["id", "id", "log", "log", "logit", "logit"],
        canon=lambda th: th if th[0] <= th[1] else np.array([th[1], th[0], th[3], th[2], th[5], th[4]]),
    ),
}


# ==============================================================================================================
# expected information by Monte Carlo; MLE; Cramer-Rao
# ==============================================================================================================
def expected_information_mc(model: Model, theta, n: float, n_rep: int, rng: np.random.Generator) -> dict:
    """F_hat = mean over simulated samples of s s'  (s = total score at the true theta), together with the mean observed
    information over the same samples (information equality) and a Monte Carlo standard error of each entry."""
    th = jnp.asarray(theta, float)
    gfun, hfun = _jit("grad", model.ll), _jit("hess", model.ll)
    k = len(theta)
    S = np.empty((n_rep, k))
    J = np.empty((n_rep, k, k))
    for r in range(n_rep):
        data = model.simulate(np.asarray(theta, float), n, rng)
        S[r] = np.asarray(gfun(th, *data))
        J[r] = -np.asarray(hfun(th, *data))
    outer = S[:, :, None] * S[:, None, :]
    return {
        "F": outer.mean(0),
        "F_se": outer.std(0, ddof=1) / math.sqrt(n_rep),
        "J_mean": J.mean(0),
        "J_se": J.std(0, ddof=1) / math.sqrt(n_rep),
        "score_mean": S.mean(0),
        "score_mean_se": S.std(0, ddof=1) / math.sqrt(n_rep),
    }


def _to_u(theta, transforms):
    out = []
    for v, t in zip(theta, transforms, strict=True):
        if t == "log":
            out.append(math.log(max(v, 1e-12)))
        elif t == "logit":
            v = min(max(v, 1e-8), 1.0 - 1e-8)  # a warm start sitting on a bound must stay finite
            out.append(math.log(v / (1.0 - v)))
        else:
            out.append(v)
    return np.array(out)


def _from_u(u, transforms):
    out = []
    for v, t in zip(u, transforms, strict=True):
        out.append(jnp.exp(v) if t == "log" else jax.nn.sigmoid(v) if t == "logit" else v)
    return jnp.stack(out)


@dataclass
class MLEFit:
    theta: np.ndarray
    loglik: float
    success: bool
    nit: int


def fit_mle(ll: Callable, theta0, data: tuple, transforms: list[str], n_scale: float, maxiter: int = 400) -> MLEFit:
    """Unconstrained MLE (L-BFGS-B on the transformed parameters, autodiff gradient) of -ll / n_scale."""
    tr = tuple(transforms)

    key = ("vg", ll, tr)
    if key not in _JIT:  # cached per (likelihood, transforms) so that jit compiles once, not per call

        def obj(u, scale, *d):
            return -ll(_from_u(u, tr), *d) / scale

        _JIT[key] = jax.jit(jax.value_and_grad(obj))
    vg_ = _JIT[key]

    def vg(u, *d):
        return vg_(u, n_scale, *d)

    def f(u):
        v, g = vg(jnp.asarray(u), *data)
        return float(v), np.asarray(g)

    r = optimize.minimize(f, _to_u(theta0, tr), jac=True, method="L-BFGS-B", options={"maxiter": maxiter, "ftol": 1e-13, "gtol": 1e-9})
    th = np.asarray(_from_u(jnp.asarray(r.x), tr))
    return MLEFit(th, float(-r.fun * n_scale), bool(r.success), int(r.nit))


def cramer_rao_study(
    model: Model, theta, n: float, n_rep: int, rng: np.random.Generator, F: np.ndarray | None = None, n_mc_info: int = 200
) -> dict:
    """Simulated covariance of the MLE (started at the truth, relabelled if needed) against inverse expected information."""
    theta = np.asarray(theta, float)
    if F is None:
        F = model.analytic(theta, n) if model.analytic is not None else expected_information_mc(model, theta, n, n_mc_info, rng)["F"]
    est, ok = [], 0
    for _ in range(n_rep):
        data = model.simulate(theta, n, rng)
        fit = fit_mle(model.ll, theta, data, model.transforms, float(model.size(theta, n)))
        th = model.canon(fit.theta)
        est.append(th)
        ok += int(fit.success)
    est = np.array(est)
    cov = np.cov(est.T)
    crb = np.linalg.inv(F)
    return {
        "theta": theta.tolist(),
        "names": model.names,
        "n": n,
        "n_rep": n_rep,
        "F": F.tolist(),
        "crb_var": np.diag(crb).tolist(),
        "mle_var": np.diag(cov).tolist(),
        "mle_mean": est.mean(0).tolist(),
        "bias": (est.mean(0) - theta).tolist(),
        "efficiency_ratio": (np.diag(cov) / np.diag(crb)).tolist(),
        "ratio_se": (np.diag(cov) / np.diag(crb) * math.sqrt(2.0 / (n_rep - 1))).tolist(),
        "converged_fraction": ok / n_rep,
    }


# ==============================================================================================================
# information geometry
# ==============================================================================================================
def gaussian_metric(x) -> jnp.ndarray:
    """Fisher metric of N(mu, sigma^2) in coordinates (mu, sigma): diag(1/sigma^2, 2/sigma^2)."""
    return jnp.diag(jnp.array([1.0, 2.0])) / x[1] ** 2


def gaussian_fisher_rao(p, q) -> float:
    """Closed form distance between (mu1, sigma1) and (mu2, sigma2):  sqrt(2) arccosh(1 + (dmu^2/2 + dsigma^2)/(2 s1 s2)).
    (Upper half plane with x = mu / sqrt 2 and curvature -1/2.)"""
    (m1, s1), (m2, s2) = p, q
    arg = 1.0 + ((m1 - m2) ** 2 / 2.0 + (s1 - s2) ** 2) / (2.0 * s1 * s2)
    return math.sqrt(2.0) * math.acosh(max(arg, 1.0))


def christoffel(metric: Callable, x) -> jnp.ndarray:
    """Gamma^k_ij = 0.5 g^{kl} (d_i g_lj + d_j g_li - d_l g_ij), derivatives of the metric by autodiff."""
    x = jnp.asarray(x, float)
    g = metric(x)
    dg = jax.jacfwd(metric)(x)  # dg[a, b, c] = d g_ab / d x_c
    inner = jnp.einsum("lji->lij", dg) + dg - jnp.einsum("ijl->lij", dg)  # d_i g_lj + d_j g_li - d_l g_ij
    return 0.5 * jnp.einsum("kl,lij->kij", jnp.linalg.inv(g), inner)


def integrate_geodesic(metric: Callable, x0, v0, t_end: float = 1.0, n_out: int = 200, rtol: float = 1e-11):
    """Integrate x'' + Gamma(x)(x', x') = 0; returns (t, x(t), length) with length = int sqrt(g x' x') dt."""
    from scipy.integrate import solve_ivp

    gam = jax.jit(lambda x: christoffel(metric, x))
    gmet = jax.jit(metric)
    k = len(x0)

    def rhs(t, z):
        x, v = z[:k], z[k:]
        a = -np.einsum("kij,i,j->k", np.asarray(gam(jnp.asarray(x))), v, v)
        return np.concatenate([v, a])

    ts = np.linspace(0.0, t_end, n_out)
    sol = solve_ivp(rhs, (0.0, t_end), np.concatenate([x0, v0]), t_eval=ts, rtol=rtol, atol=1e-13, method="DOP853")
    X, V = sol.y[:k].T, sol.y[k:].T
    speed = np.array([math.sqrt(float(v @ np.asarray(gmet(jnp.asarray(x))) @ v)) for x, v in zip(X, V, strict=True)])
    length = float(np.trapezoid(speed, sol.t))
    return sol.t, X, length, speed


def kl_gaussian(p, q) -> float:
    """KL( N(mu1, s1^2) || N(mu2, s2^2) ), p = (mu, sigma)."""
    (m1, s1), (m2, s2) = p, q
    return math.log(s2 / s1) + (s1**2 + (m1 - m2) ** 2) / (2.0 * s2**2) - 0.5


def kl_exponential(l1: float, l2: float) -> float:
    """KL( Exp(l1) || Exp(l2) )."""
    return math.log(l1 / l2) + l2 / l1 - 1.0


def jeffreys_log_density(F: np.ndarray) -> float:
    """log of the (unnormalised) Jeffreys prior density sqrt(det F) at the point where F is evaluated."""
    sign, ld = np.linalg.slogdet(F)
    if sign <= 0:
        raise ValueError("Fisher information is not positive definite")
    return 0.5 * float(ld)


def make_logistic_problem(n: int, d: int, cond_target: float, rng: np.random.Generator):
    """Logistic regression with correlated columns of very different scales (Fisher cond ~ cond_target)."""
    Z = rng.standard_normal((n, d))
    # correlate the columns and spread their scales geometrically
    mix = np.eye(d) + 0.8 * np.tril(np.ones((d, d)), -1) / d
    scales = np.logspace(0, -0.5 * math.log10(cond_target), d)
    X = (Z @ mix.T) * scales
    beta = rng.standard_normal(d) / scales * 0.5
    p = 1.0 / (1.0 + np.exp(-X @ beta))
    y = (rng.random(n) < p).astype(float)
    return X, y


def _logistic_parts(X, y):
    def nll(b):
        z = X @ b
        return float(np.sum(np.logaddexp(0.0, z) - y * z)) / len(y)

    def grad(b):
        return X.T @ (1.0 / (1.0 + np.exp(-(X @ b))) - y) / len(y)

    def fisher(b):
        p = 1.0 / (1.0 + np.exp(-(X @ b)))
        return (X * (p * (1 - p))[:, None]).T @ X / len(y)

    return nll, grad, fisher


def natural_vs_ordinary_gradient(X, y, tol: float = 1e-8, max_iter: int = 200_000) -> dict:
    """Iterations to reach ||grad||_{F^{-1}} < tol: gradient descent with step 1/L (L = lambda_max of the worst-case
    Fisher 0.25 X'X/n) versus natural gradient (Fisher scoring, step 1, backtracking if the loss does not fall).
    Stopping uses the Fisher-norm of the gradient (affine invariant), identical for both."""
    nll, grad, fisher = _logistic_parts(X, y)
    d = X.shape[1]
    L = 0.25 * float(np.linalg.eigvalsh(X.T @ X / len(y))[-1])

    def crit(b):
        g = grad(b)
        return math.sqrt(float(g @ np.linalg.solve(fisher(b), g)))

    b = np.zeros(d)
    it_gd, hist_gd = 0, [nll(b)]
    while crit(b) > tol and it_gd < max_iter:
        b = b - grad(b) / L
        it_gd += 1
        if it_gd % 50 == 0 or it_gd < 50:
            hist_gd.append(nll(b))
    gd_converged = crit(b) <= tol
    b_gd = b
    b = np.zeros(d)
    it_ng, hist_ng = 0, [nll(b)]
    while crit(b) > tol and it_ng < 1000:
        step = np.linalg.solve(fisher(b), grad(b))
        t = 1.0
        f0 = nll(b)
        while nll(b - t * step) > f0 and t > 1e-8:
            t *= 0.5
        b = b - t * step
        it_ng += 1
        hist_ng.append(nll(b))
    return {
        "fisher_cond": float(np.linalg.cond(fisher(b))),
        "gd_iterations": it_gd,
        "gd_converged": bool(gd_converged),
        "ng_iterations": it_ng,
        "ng_converged": bool(crit(b) <= tol),
        "gd_loss_history": hist_gd,
        "ng_loss_history": hist_ng,
        "loss_opt": nll(b),
        "gd_final_loss": nll(b_gd),
        "agree_max_abs": float(np.abs(b - b_gd).max()),
    }


# ==============================================================================================================
# ABSTAIN TRIGGER (definition in the module docstring)
# ==============================================================================================================
@dataclass(frozen=True)
class TriggerConfig:
    window: int = 500
    step: int = 20
    ref_len: int = 60  # previous refits used as reference (= 1200 days at step 20)
    min_ref: int = 30
    z_threshold: float = 3.0


_GARCH_TR = ("log", "logit", "logit")
_GARCH_DEFAULT = np.array([0.05, 0.08, 0.90])


def garch_window_fit(e: np.ndarray, start: np.ndarray | None = None) -> MLEFit:
    """Zero-mean normal GARCH(1,1) MLE on a standardised window. Fits from the default start AND from ``start`` (the previous
    window's solution) and keeps the higher likelihood: a warm start alone can get stuck on a boundary (alpha -> 0) and then
    propagate that state to every later window (observed in a first run; fixed before any outcome analysis)."""
    data = (jnp.asarray(e),)
    best = None
    fallback = None
    starts = [_GARCH_DEFAULT]
    if start is not None and np.all(np.isfinite(start)) and float(start[1] + start[2]) < 0.9999:
        starts.append(start)
    for s0 in starts:
        f = fit_mle(garch_ll3, s0, data, list(_GARCH_TR), float(len(e)))
        if fallback is None:
            fallback = f
        if not (np.all(np.isfinite(f.theta)) and float(f.theta[1] + f.theta[2]) < 1.0):
            continue
        if best is None or not np.isfinite(best.loglik) or f.loglik > best.loglik:
            best = f
    if best is None:
        return MLEFit(fallback.theta, fallback.loglik, False, fallback.nit)
    return best


def _garch_ll3_log(phi, e):
    return garch_ll3(jnp.exp(phi), e)


def garch_information_stats(theta: np.ndarray, e: np.ndarray) -> dict:
    """T1, T2, T3 of the module docstring at ``theta`` for the standardised window ``e``."""
    data = (jnp.asarray(e),)
    H_raw = observed_information(garch_ll3, theta, *data)
    H_log = -np.asarray(_jit("hess", _garch_ll3_log)(jnp.log(jnp.asarray(theta)), *data))
    cond = information_spectrum(H_log)
    inv = psd_inverse(H_raw)
    w = np.array([0.0, 1.0, 1.0])
    return {
        "T1": cond["log10_cond"],
        "T2": float(np.log10(max(inv[1, 1] + inv[2, 2], 1e-300))),
        "T3": float(np.log10(max(w @ inv @ w, 1e-300))),
        "eig_log": cond["eigenvalues"],
        "pd": cond["positive_definite"],
    }


def rolling_garch_information(y: np.ndarray, cfg: TriggerConfig = TriggerConfig(), progress: Callable | None = None) -> dict:
    """Statistics at refit dates t = W-1, W-1+step, ... (window y[t-W+1 : t+1], past-only)."""
    y = np.asarray(y, float)
    W = cfg.window
    ends = np.arange(W - 1, len(y), cfg.step)
    out = {k: np.full(len(ends), np.nan) for k in ("T1", "T2", "T3", "omega", "alpha", "beta", "ok")}
    prev = None
    for k, t in enumerate(ends):
        w = y[t - W + 1 : t + 1]
        sd = w.std()
        if not np.isfinite(sd) or sd <= 0:
            continue
        e = (w - w.mean()) / sd
        fit = garch_window_fit(e, prev)
        th = fit.theta
        st = garch_information_stats(th, e)
        out["T1"][k], out["T2"][k], out["T3"][k] = st["T1"], st["T2"], st["T3"]
        out["omega"][k], out["alpha"][k], out["beta"][k] = th
        out["ok"][k] = float(fit.success)
        prev = th if fit.success else None
        if progress and k % 200 == 0:
            progress(k, len(ends))
    out["end_idx"] = ends
    return out


def robust_z(stat: np.ndarray, cfg: TriggerConfig = TriggerConfig()) -> np.ndarray:
    """Median/MAD z-score against the previous ``ref_len`` values (current excluded)."""
    z = np.full(len(stat), np.nan)
    for k in range(len(stat)):
        ref = stat[max(0, k - cfg.ref_len) : k]
        ref = ref[np.isfinite(ref)]
        if ref.size < cfg.min_ref or not np.isfinite(stat[k]):
            continue
        med = np.median(ref)
        mad = 1.4826 * np.median(np.abs(ref - med))
        if mad < 1e-9:
            continue
        z[k] = (stat[k] - med) / mad
    return z


def realized_variance_stat(y: np.ndarray, cfg: TriggerConfig = TriggerConfig(), span: int = 100) -> np.ndarray:
    """Baseline detector statistic on the same grid: log of the trailing ``span``-day realized variance."""
    ends = np.arange(cfg.window - 1, len(y), cfg.step)
    return np.array([math.log(max(float(np.mean(y[t - span + 1 : t + 1] ** 2)), 1e-300)) for t in ends])


# ---- synthetic scenarios with a known change ---------------------------------------------------------------
def simulate_garch_path(n: int, theta_fn: Callable[[int], tuple[float, float, float]], rng: np.random.Generator) -> np.ndarray:
    """GARCH(1,1) normal with time-varying (omega, alpha, beta) = theta_fn(t); zero mean."""
    z = rng.standard_normal(n + 500)
    s2 = np.empty(n)
    y = np.empty(n)
    om, al, be = theta_fn(0)
    v = om / (1.0 - al - be)
    for t in range(-500, n):
        om, al, be = theta_fn(max(t, 0))
        if t >= 0:
            s2[t] = v
            y[t] = math.sqrt(v) * z[t + 500]
            e = y[t]
        else:
            e = math.sqrt(v) * z[t + 500]
        v = om + al * e * e + be * v
    return y


def scenario_theta_fn(kind: str, change_at: int) -> Callable[[int], tuple[float, float, float]]:
    """(omega, alpha, beta) paths. Unconditional variance is held at 1 (omega = 1 - alpha - beta) except in level_shift."""

    def mk(al, be, var=1.0):
        return (var * (1.0 - al - be), al, be)

    base = mk(0.08, 0.90)
    if kind == "null":
        return lambda t: base
    if kind == "param_shift":  # more ARCH, less GARCH, lower persistence (0.98 -> 0.95), same variance level
        return lambda t: base if t < change_at else mk(0.15, 0.80)
    if kind == "level_shift":  # variance level x3 only: a pure scale change, same dynamics
        return lambda t: base if t < change_at else mk(0.08, 0.90, 3.0)
    if kind == "drift_critical":  # persistence ramps 0.98 -> 0.998 over 1000 obs (beta drifts), same variance level

        def f(t):
            a = min(max((t - change_at) / 1000.0, 0.0), 1.0)
            return mk(0.08, 0.90 + a * 0.018)

        return f
    raise ValueError(kind)


def detection_summary(z: np.ndarray, end_idx: np.ndarray, change_at: int, thr: float, horizon: int | None = None) -> dict:
    """Alarm = z > thr. Pre-change false-alarm rate (per scored refit) and any-alarm flag; post-change detection, delay."""
    pre = (end_idx < change_at) & np.isfinite(z)
    post = (end_idx >= change_at) & np.isfinite(z)
    if horizon is not None:
        post &= end_idx < change_at + horizon
    alarms = z > thr
    first = np.where(post & alarms)[0]
    return {
        "pre_alarm_rate": float(alarms[pre].mean()) if pre.any() else float("nan"),
        "pre_any_alarm": bool(alarms[pre].any()) if pre.any() else False,
        "detected": bool(first.size > 0),
        "delay": float(end_idx[first[0]] - change_at) if first.size else float("nan"),
        "post_alarm_rate": float(alarms[post].mean()) if post.any() else float("nan"),
    }


# ==============================================================================================================
# evaluation machinery: losses, forward outcomes, drawdown episodes, risk-coverage, bootstrap
# ==============================================================================================================
def qlike_loss(r_pct: np.ndarray, h: np.ndarray, floor: float = 1e-4) -> np.ndarray:
    """QLIKE = p/h - log(p/h) - 1 with proxy p = max(r^2, floor). returns in percent (floor 1e-4 = (0.01%)^2)."""
    p = np.maximum(np.asarray(r_pct) ** 2, floor)
    q = p / h
    return q - np.log(q) - 1.0


def expanding_garch_variance(y: np.ndarray, fit_ends: np.ndarray, min_obs: int = 750) -> dict:
    """h[j] = GARCH(1,1)-normal variance forecast for day j made after day j-1, with parameters estimated on y[:g+1] where
    g is the last refit date <= j-1 (expanding window). NaN before the first refit date. y in percent."""
    y = np.asarray(y, float)
    n = len(y)
    h = np.full(n, np.nan)
    prev = None
    ends = [g for g in fit_ends if g + 1 >= min_obs]
    params = []
    for i, g in enumerate(ends):
        g_next = ends[i + 1] if i + 1 < len(ends) else n - 1
        res = _garch.fit_garch(y[: g + 1], "garch", "normal", start=prev, compute_se=False)
        if prev is not None and not res.converged:
            cold = _garch.fit_garch(y[: g + 1], "garch", "normal", compute_se=False)
            if cold.loglik > res.loglik:
                res = cold
        prev = res.theta if res.converged else None
        p = dict(zip(res.names, res.theta.tolist(), strict=True))
        s2 = _garch.conditional_variance("garch", p, y[: g_next + 1])
        h[g + 1 : g_next + 1] = s2[g + 1 : g_next + 1]
        params.append(res.theta.tolist() + [float(res.converged)])
    return {"h": h, "fit_ends": np.array(ends), "params": np.array(params)}


def forward_outcomes(r_pct: np.ndarray, horizon: int = 21) -> dict:
    """For origin t: realised st.dev. and maximum drawdown (of the cumulative sum of returns, in %) over t+1..t+horizon."""
    r = np.asarray(r_pct, float)
    n = len(r)
    vol = np.full(n, np.nan)
    dd = np.full(n, np.nan)
    if n > horizon:
        win = np.lib.stride_tricks.sliding_window_view(r[1:], horizon)  # win[t] = r[t+1 : t+1+horizon]
        m = win.shape[0]
        vol[:m] = np.sqrt((win**2).mean(1))
        c = np.cumsum(win, axis=1)
        runmax = np.maximum.accumulate(np.concatenate([np.zeros((m, 1)), c], axis=1), axis=1)[:, 1:]
        dd[:m] = (runmax - c).max(1)
    return {"fwd_vol": vol, "fwd_dd": dd}


def trailing_vol(r_pct: np.ndarray, span: int = 21) -> np.ndarray:
    r = np.asarray(r_pct, float)
    out = np.full(len(r), np.nan)
    cs = np.cumsum(np.r_[0.0, r**2])
    out[span - 1 :] = np.sqrt((cs[span:] - cs[:-span]) / span)
    return out


def drawdown_episodes(r_pct: np.ndarray, dates, min_depth: float = 0.2, onset_depth: float = 0.1) -> list[dict]:
    """Peak-to-recovery episodes of the wealth index prod(1 + r/100) whose trough depth >= min_depth. Derived from the data.
    onset = first day the drawdown reaches onset_depth."""
    w = np.cumprod(1.0 + np.asarray(r_pct, float) / 100.0)
    peak = np.maximum.accumulate(w)
    dd = w / peak - 1.0
    eps = []
    i, n = 0, len(w)
    while i < n:
        if dd[i] < 0:
            j = i - 1  # peak index
            k = i
            while k < n and dd[k] < 0:
                k += 1
            seg = dd[i:k]
            tr = i + int(np.argmin(seg))
            depth = -float(seg.min())
            if depth >= min_depth:
                ons = np.where(seg <= -onset_depth)[0]
                eps.append(
                    {
                        "peak_idx": int(max(j, 0)),
                        "onset_idx": int(i + ons[0]),
                        "trough_idx": int(tr),
                        "recovery_idx": int(k) if k < n else None,
                        "depth": depth,
                        "peak_date": str(dates[max(j, 0)])[:10],
                        "onset_date": str(dates[i + ons[0]])[:10],
                        "trough_date": str(dates[tr])[:10],
                    }
                )
            i = k
        else:
            i += 1
    return eps


def _curve(score: np.ndarray, loss: np.ndarray, fracs: np.ndarray) -> np.ndarray:
    """Mean loss over the days that are answered when the top ``f`` fraction of score is abstained."""
    order = np.argsort(-score, kind="stable")
    cs = np.cumsum(loss[order])
    n = len(loss)
    ks = np.round(fracs * n).astype(int)
    prev = np.where(ks > 0, cs[np.maximum(ks - 1, 0)], 0.0)
    denom = n - ks
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(denom > 0, (cs[-1] - prev) / np.where(denom > 0, denom, 1), np.nan)


def block_indices(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    nb = int(math.ceil(n / block))
    st = rng.integers(0, n, size=nb)
    return ((st[:, None] + np.arange(block)[None, :]) % n).ravel()[:n]


def risk_coverage_study(
    scores: dict[str, np.ndarray],
    loss: np.ndarray,
    reference: str,
    fracs: np.ndarray,
    n_boot: int,
    block: int,
    rng: np.random.Generator,
    n_random: int = 50,
) -> dict:
    """Risk-coverage curves (mean loss of answered days vs abstained fraction) for each score, a random abstention, and
    circular-block-bootstrap bands. gain(f) = mean(all) - mean(answered at f) (positive = abstaining helps).
    Also paired bootstrap CI of gain(score) - gain(reference)."""
    ok = np.isfinite(loss)
    for s in scores.values():
        ok &= np.isfinite(s)
    L = loss[ok]
    S = {k: v[ok] for k, v in scores.items()}
    n = len(L)
    base = float(L.mean())
    pt = {k: _curve(v, L, fracs) for k, v in S.items()}
    rnd = np.mean([_curve(rng.random(n), L, fracs) for _ in range(n_random)], axis=0)
    boot = {k: np.empty((n_boot, len(fracs))) for k in S}
    boot_base = np.empty(n_boot)
    for b in range(n_boot):
        idx = block_indices(n, block, rng)
        Lb = L[idx]
        boot_base[b] = Lb.mean()
        for k, v in S.items():
            boot[k][b] = _curve(v[idx], Lb, fracs)
    out = {"n": n, "mean_loss_all": base, "fracs": fracs.tolist(), "random_curve": rnd.tolist(), "scores": {}}
    gain_boot = {k: boot_base[:, None] - boot[k] for k in S}
    for k in S:
        g = base - pt[k]
        lo, hi = np.percentile(boot[k], [5, 95], axis=0)
        glo, ghi = np.percentile(gain_boot[k], [5, 95], axis=0)
        d = {
            "curve": pt[k].tolist(),
            "curve_lo": lo.tolist(),
            "curve_hi": hi.tolist(),
            "gain": g.tolist(),
            "gain_lo": glo.tolist(),
            "gain_hi": ghi.tolist(),
        }
        if k != reference:
            dg = gain_boot[k] - gain_boot[reference]
            dlo, dhi = np.percentile(dg, [5, 95], axis=0)
            d["gain_minus_ref"] = (g - (base - pt[reference])).tolist()
            d["gain_minus_ref_lo"] = dlo.tolist()
            d["gain_minus_ref_hi"] = dhi.tolist()
            d["gain_minus_ref_boot_se"] = dg.std(0).tolist()
        out["scores"][k] = d
    return out


def _rank(x: np.ndarray) -> np.ndarray:
    from scipy.stats import rankdata

    return rankdata(x)


def partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    rx, ry, rz = _rank(x), _rank(y), _rank(z)
    c = np.corrcoef([rx, ry, rz])
    return float((c[0, 1] - c[0, 2] * c[1, 2]) / math.sqrt(max((1 - c[0, 2] ** 2) * (1 - c[1, 2] ** 2), 1e-300)))


def correlation_study(x: np.ndarray, y: np.ndarray, z: np.ndarray, n_boot: int, block: int, rng: np.random.Generator) -> dict:
    """Spearman(x, y), Spearman(z, y) and partial Spearman(x, y | z) with block-bootstrap 90% intervals."""
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    x, y, z = x[ok], y[ok], z[ok]
    n = len(x)

    def stats_(xx, yy, zz):
        c = np.corrcoef([_rank(xx), _rank(yy), _rank(zz)])
        return c[0, 1], c[2, 1], (c[0, 1] - c[0, 2] * c[1, 2]) / math.sqrt(max((1 - c[0, 2] ** 2) * (1 - c[1, 2] ** 2), 1e-300))

    pt = stats_(x, y, z)
    bs = np.array([stats_(x[i], y[i], z[i]) for i in (block_indices(n, block, rng) for _ in range(n_boot))])
    lo, hi = np.percentile(bs, [5, 95], axis=0)
    names = ("spearman_x_y", "spearman_z_y", "partial_x_y_given_z")
    return {k: {"est": float(pt[i]), "lo": float(lo[i]), "hi": float(hi[i])} for i, k in enumerate(names)} | {"n": n}
