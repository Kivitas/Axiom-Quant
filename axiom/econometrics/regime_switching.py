"""Hamilton Markov-switching models with Gaussian emissions (K = 2, 3, ... regimes).

Model: a latent Markov chain ``s_t in {0..K-1}`` with transition matrix ``P[i, j] = Pr(s_t = j | s_{t-1} = i)``
and ``y_t | s_t = k ~ N(mu_k, sigma2_k)`` (conditionally independent given the path). Any of the mean and the
variance may switch (``switch = "mean" | "var" | "both"``); the non-switching one is shared by the regimes.

Implemented from the recursions:

* Hamilton filter (scaled, log-likelihood by prediction-error decomposition; NaN observations skip the update).
* Kim smoother (backward pass, ``Pr(s_t = j | y_{1:n})``) and pairwise smoothed transition probabilities.
* Viterbi (most likely path) in log space.
* EM (Baum-Welch) with closed-form M-steps, multiple starts screened by a short run; direct ML by L-BFGS-B on an
  unconstrained parametrisation (multinomial-logit rows of P, log variances) with the *ergodic* initial law, which is
  the likelihood that statsmodels' ``MarkovRegression`` uses by default.
* Regimes are *ordered* after estimation (by mean when the mean switches, otherwise by variance), which fixes the
  label-switching ambiguity of the likelihood (it is invariant to permuting the labels).

Known failure modes (measured in the benchmark, not just asserted): weakly separated regimes (the likelihood is
nearly flat/ multimodal, accuracy degrades to the share of the majority regime), a regime variance collapsing onto a
few points (guarded by a variance floor and reported), local optima (hence multiple starts, which reduce but do not
exclude the problem), and a regime visited for a handful of observations (its mean/variance are weakly identified).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
from scipy import optimize

SWITCH = ("mean", "var", "both")


def ergodic_distribution(P: np.ndarray) -> np.ndarray:
    """Stationary distribution pi = pi P (solves the linear system with the normalisation sum(pi) = 1)."""
    K = P.shape[0]
    A = np.vstack([P.T - np.eye(K), np.ones(K)])
    b = np.zeros(K + 1)
    b[-1] = 1.0
    pi = np.linalg.lstsq(A, b, rcond=None)[0]
    return np.clip(pi, 0.0, None) / np.clip(pi, 0.0, None).sum()


def expected_durations(P: np.ndarray) -> np.ndarray:
    """Expected sojourn time in each regime, 1 / (1 - p_kk) (in periods)."""
    d = np.diag(P)
    with np.errstate(divide="ignore"):
        return np.where(d >= 1.0, np.inf, 1.0 / (1.0 - d))


def _check_P(P: np.ndarray) -> None:
    if np.any(P < -1e-12) or not np.allclose(P.sum(1), 1.0, atol=1e-8):
        raise ValueError("P must be a row-stochastic matrix")


def _log_dens(y: np.ndarray, mu: np.ndarray, sigma2: np.ndarray) -> np.ndarray:
    return -0.5 * (math.log(2 * math.pi) + np.log(sigma2)[None, :] + (y[:, None] - mu[None, :]) ** 2 / sigma2[None, :])


def hamilton_filter(y, mu, sigma2, P, pi0=None) -> dict:
    """Hamilton filter. Returns dict(pred, filt, loglik, loglik_t); ``pred[t] = Pr(s_t | y_{1:t-1})``,
    ``filt[t] = Pr(s_t | y_{1:t})``; ``pi0`` defaults to the ergodic distribution."""
    y = np.asarray(y, float).ravel()
    mu, sigma2, P = np.asarray(mu, float), np.asarray(sigma2, float), np.asarray(P, float)
    _check_P(P)
    if np.any(sigma2 <= 0):
        raise ValueError("variances must be positive")
    n, K = y.size, mu.size
    ld = _log_dens(np.nan_to_num(y), mu, sigma2)
    obs = ~np.isnan(y)
    mx = ld.max(1)
    E = np.exp(ld - mx[:, None])
    E[~obs] = 1.0  # missing: no information, filtered = predicted
    pred = np.zeros((n, K))
    filt = np.zeros((n, K))
    ssum = np.ones(n)
    p = ergodic_distribution(P) if pi0 is None else np.asarray(pi0, float)
    for t in range(n):
        pred[t] = p
        f = p * E[t]
        s = f.sum()
        ssum[t] = s
        f /= s
        filt[t] = f
        p = f @ P
    llt = np.where(obs, mx + np.log(ssum), 0.0)
    return {"pred": pred, "filt": filt, "loglik": float(llt.sum()), "loglik_t": llt}


def kim_smoother(filt: np.ndarray, pred: np.ndarray, P: np.ndarray, return_pairs: bool = False):
    """Kim (1994) backward smoother: Pr(s_t=j|y_{1:n}) = filt[t,j] sum_k P[j,k] sm[t+1,k] / pred[t+1,k]."""
    n, K = filt.shape
    sm = np.zeros((n, K))
    sm[-1] = filt[-1]
    inv_pred = 1.0 / np.maximum(pred, 1e-300)
    for t in range(n - 2, -1, -1):
        sm[t] = filt[t] * (P @ (sm[t + 1] * inv_pred[t + 1]))
    if not return_pairs:
        return sm
    ratio = sm[1:] * inv_pred[1:]
    pairs = filt[:-1, :, None] * P[None, :, :] * ratio[:, None, :]
    return sm, pairs


def viterbi(y, mu, sigma2, P, pi0=None) -> np.ndarray:
    """Most likely state path argmax_{s_{1:n}} Pr(s | y) (log-space dynamic programming)."""
    y = np.asarray(y, float).ravel()
    P = np.asarray(P, float)
    n, K = y.size, len(mu)
    ld = _log_dens(np.nan_to_num(y), np.asarray(mu, float), np.asarray(sigma2, float))
    ld[np.isnan(y)] = 0.0
    with np.errstate(divide="ignore"):
        lP = np.log(P)
        l0 = np.log(ergodic_distribution(P) if pi0 is None else np.asarray(pi0, float))
    delta = l0 + ld[0]
    back = np.zeros((n, K), dtype=int)
    for t in range(1, n):
        cand = delta[:, None] + lP
        back[t] = cand.argmax(0)
        delta = cand.max(0) + ld[t]
    path = np.zeros(n, dtype=int)
    path[-1] = int(delta.argmax())
    for t in range(n - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


def simulate_ms(n: int, mu, sigma2, P, rng: np.random.Generator, burn: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Simulate (y, s) from the model; s_1 from the ergodic distribution."""
    mu, sigma2, P = np.asarray(mu, float), np.asarray(sigma2, float), np.asarray(P, float)
    _check_P(P)
    K = mu.size
    N = n + burn
    cum = np.cumsum(P, axis=1)
    u = rng.random(N)
    s = np.zeros(N, dtype=int)
    s[0] = int(np.searchsorted(np.cumsum(ergodic_distribution(P)), u[0]))
    for t in range(1, N):
        s[t] = min(int(np.searchsorted(cum[s[t - 1]], u[t])), K - 1)
    y = mu[s] + np.sqrt(sigma2[s]) * rng.standard_normal(N)
    return y[burn:], s[burn:]


@dataclass
class MSResult:
    mu: np.ndarray
    sigma2: np.ndarray
    P: np.ndarray
    loglik: float
    switch: str
    method: str
    n: int
    converged: bool
    n_iter: int
    filt: np.ndarray
    pred: np.ndarray
    smooth: np.ndarray
    pi0: np.ndarray
    se: dict | None = None
    floor_hit: bool = False

    @property
    def K(self) -> int:
        return self.mu.size

    @property
    def n_params(self) -> int:
        K = self.K
        return K * (K - 1) + (K if self.switch in ("mean", "both") else 1) + (K if self.switch in ("var", "both") else 1)

    @property
    def aic(self) -> float:
        return -2 * self.loglik + 2 * self.n_params

    @property
    def bic(self) -> float:
        return -2 * self.loglik + self.n_params * math.log(self.n)

    @property
    def durations(self) -> np.ndarray:
        return expected_durations(self.P)

    @property
    def ergodic(self) -> np.ndarray:
        return ergodic_distribution(self.P)


def _order(mu, sigma2, P, switch):
    key = sigma2 if switch == "var" else mu
    o = np.argsort(key)
    return mu[o], sigma2[o], P[np.ix_(o, o)], o


def _mstep(y, g, switch, floor):
    K = g.shape[1]
    w = g.sum(0)
    if switch == "mean":
        mu = (g * y[:, None]).sum(0) / np.maximum(w, 1e-12)
        s2 = np.full(K, float((g * (y[:, None] - mu[None, :]) ** 2).sum() / g.sum()))
    elif switch == "var":
        # alternate: mean weighted by 1/sigma2, variance by regime (one pass is enough inside EM)
        return None
    else:
        mu = (g * y[:, None]).sum(0) / np.maximum(w, 1e-12)
        s2 = (g * (y[:, None] - mu[None, :]) ** 2).sum(0) / np.maximum(w, 1e-12)
    return mu, np.maximum(s2, floor)


def _em_run(y, mu, s2, P, switch, floor, max_iter, tol):
    obs = ~np.isnan(y)
    yo = np.where(obs, y, 0.0)
    prev = -np.inf
    ll = -np.inf
    converged = False
    pi0 = ergodic_distribution(P)
    it = 0
    for it in range(1, max_iter + 1):  # noqa: B007
        fh = hamilton_filter(y, mu, s2, P, pi0)
        ll = fh["loglik"]
        sm, pairs = kim_smoother(fh["filt"], fh["pred"], P, True)
        # M-step
        pi0 = sm[0] / sm[0].sum()
        Pn = pairs.sum(0) + 1e-12
        # missing obs: pairs/filter handle them since filt = pred there; transition counts remain valid
        P = Pn / Pn.sum(1, keepdims=True)
        g = sm * obs[:, None]
        if switch == "var":
            K = mu.size
            prec = 1.0 / s2
            m0 = float((g * yo[:, None] * prec[None, :]).sum() / (g * prec[None, :]).sum())
            mu = np.full(K, m0)
            s2 = np.maximum((g * (yo[:, None] - mu[None, :]) ** 2).sum(0) / np.maximum(g.sum(0), 1e-12), floor)
        else:
            mu, s2 = _mstep(yo, g, switch, floor)
        if abs(ll - prev) < tol * (1 + abs(ll)):
            converged = True
            break
        prev = ll
    return mu, s2, P, pi0, ll, converged, it


def _init_params(y, K, switch, rng, how: int):
    yo = y[~np.isnan(y)]
    q = np.quantile(yo, np.linspace(0, 1, K + 2)[1:-1])
    v = float(np.var(yo))
    if how == 0:  # quantile-based
        mu = q.copy()
        s2 = np.full(K, v)
        if switch in ("var", "both"):
            s2 = v * np.linspace(0.3, 2.0, K)
    elif how == 1:  # variance-ordered clusters (|y - median|): good for variance-switching
        mu = np.full(K, float(np.median(yo))) + 0.1 * np.sqrt(v) * rng.standard_normal(K)
        s2 = v * np.geomspace(0.25, 3.0, K)
    else:  # random
        mu = rng.choice(yo, K, replace=False)
        s2 = v * rng.uniform(0.3, 2.0, K)
    if switch == "mean":
        s2 = np.full(K, v * 0.7)
    if switch == "var":
        mu = np.full(K, float(np.mean(yo)))
    P = np.full((K, K), 0.1 / max(K - 1, 1)) + np.eye(K) * (0.9 - 0.1 / max(K - 1, 1))
    return mu, s2, P


def fit_em(
    y, K: int = 2, switch: str = "both", n_starts: int = 6, seed: int = 0, max_iter: int = 300, tol: float = 1e-7,
    screen_iter: int = 15, var_floor: float = 1e-3,
) -> MSResult:  # fmt: skip
    """EM / Baum-Welch with multiple starts: each start runs ``screen_iter`` iterations, the best two are run to
    convergence. EM maximises the likelihood with a free initial law pi0 (returned); the reported ``loglik`` is
    re-evaluated with the ergodic initial law so that it is comparable to :func:`fit_mle` and statsmodels."""
    if switch not in SWITCH:
        raise ValueError(f"switch must be one of {SWITCH}")
    y = np.asarray(y, float).ravel()
    if np.sum(~np.isnan(y)) < 20 * K:
        raise ValueError("too few observations for this many regimes")
    rng = np.random.default_rng(seed)
    floor = var_floor * float(np.nanvar(y))
    runs = []
    for i in range(n_starts):
        mu, s2, P = _init_params(y, K, switch, rng, i % 3)
        r = _em_run(y, mu, s2, P, switch, floor, screen_iter, tol)
        runs.append(r)
    runs.sort(key=lambda r: -r[4])
    finals = []
    for r in runs[:2]:
        finals.append(_em_run(y, r[0], r[1], r[2], switch, floor, max_iter, tol))
    best = max(finals, key=lambda r: r[4])
    mu, s2, P, pi0, _, conv, it = best
    mu, s2, P, o = _order(mu, s2, P, switch)
    pi0 = pi0[o]
    fh = hamilton_filter(y, mu, s2, P)
    sm = kim_smoother(fh["filt"], fh["pred"], P)
    hit = bool(np.any(s2 <= floor * 1.0001))
    return MSResult(mu, s2, P, fh["loglik"], switch, "em", int(np.sum(~np.isnan(y))), conv, it, fh["filt"], fh["pred"], sm, pi0, floor_hit=hit)


def _pack(mu, s2, P, switch):
    K = mu.size
    parts = [mu if switch in ("mean", "both") else mu[:1], np.log(s2 if switch in ("var", "both") else s2[:1])]
    lp = []
    for i in range(K):
        for j in range(K):
            if j != i:
                lp.append(math.log(P[i, j] / P[i, i]))
    return np.concatenate([*parts, lp])


def _unpack(u, K, switch):
    k_mu = K if switch in ("mean", "both") else 1
    k_s = K if switch in ("var", "both") else 1
    mu = u[:k_mu]
    s2 = np.exp(u[k_mu : k_mu + k_s])
    if k_mu == 1:
        mu = np.full(K, mu[0])
    if k_s == 1:
        s2 = np.full(K, s2[0])
    lp = u[k_mu + k_s :]
    P = np.zeros((K, K))
    c = 0
    for i in range(K):
        row = np.ones(K)
        for j in range(K):
            if j != i:
                row[j] = math.exp(lp[c])
                c += 1
        P[i] = row / row.sum()
    return mu, s2, P


def _ll_u(u, y, K, switch):
    mu, s2, P = _unpack(u, K, switch)
    if np.any(s2 < 1e-8 * np.nanvar(y)):
        return -1e12
    return hamilton_filter(y, mu, s2, P)["loglik"]


def fit_mle(
    y, K: int = 2, switch: str = "both", start: MSResult | None = None, seed: int = 0, se: bool = True, n_starts: int = 6
) -> MSResult:  # fmt: skip
    """Direct maximum likelihood (ergodic initial law), started from EM. Standard errors (natural parameters
    mu, sigma2, P[i,j]) by the delta method from the numerical Hessian of the unconstrained log-likelihood."""
    if switch not in SWITCH:
        raise ValueError(f"switch must be one of {SWITCH}")
    y = np.asarray(y, float).ravel()
    if np.sum(~np.isnan(y)) < 20 * K:
        raise ValueError("too few observations for this many regimes")
    st = start or fit_em(y, K, switch, n_starts=n_starts, seed=seed)
    u0 = _pack(st.mu, st.sigma2, st.P, switch)
    r = optimize.minimize(lambda u: -_ll_u(u, y, K, switch), u0, method="L-BFGS-B", options={"maxiter": 300, "ftol": 1e-13, "gtol": 1e-7})
    u = r.x
    mu, s2, P = _unpack(u, K, switch)
    used_em_fallback = False
    if -r.fun < st.loglik:  # never return something worse than the EM start
        mu, s2, P, u = st.mu, st.sigma2, st.P, u0
        used_em_fallback = True
    mu, s2, P, o = _order(mu, s2, P, switch)
    fh = hamilton_filter(y, mu, s2, P)
    sm = kim_smoother(fh["filt"], fh["pred"], P)
    ses = None
    if se:
        ses = _mle_se(y, mu, s2, P, switch, K)
    converged = False if used_em_fallback else bool(r.success)
    return MSResult(mu, s2, P, fh["loglik"], switch, "mle", int(np.sum(~np.isnan(y))), converged, int(r.nit), fh["filt"], fh["pred"], sm, ergodic_distribution(P), se=ses)


def _natural(u, K, switch):
    mu, s2, P = _unpack(u, K, switch)
    k_mu = K if switch in ("mean", "both") else 1
    k_s = K if switch in ("var", "both") else 1
    return np.concatenate([mu[:k_mu], s2[:k_s], P[~np.eye(K, dtype=bool)]])


def _mle_se(y, mu, s2, P, switch, K) -> dict:
    u = _pack(mu, s2, P, switch)
    k = u.size
    h = 1e-4 * np.maximum(np.abs(u), 1.0)
    f0 = _ll_u(u, y, K, switch)
    H = np.zeros((k, k))
    for i in range(k):
        for j in range(i, k):
            ei, ej = np.zeros(k), np.zeros(k)
            ei[i], ej[j] = h[i], h[j]
            if i == j:
                H[i, i] = (_ll_u(u + ei, y, K, switch) - 2 * f0 + _ll_u(u - ei, y, K, switch)) / h[i] ** 2
            else:
                H[i, j] = H[j, i] = (
                    _ll_u(u + ei + ej, y, K, switch) - _ll_u(u + ei - ej, y, K, switch)
                    - _ll_u(u - ei + ej, y, K, switch) + _ll_u(u - ei - ej, y, K, switch)
                ) / (4 * h[i] * h[j])  # fmt: skip
    nat = _natural(u, K, switch)
    J = np.zeros((nat.size, k))
    for i in range(k):
        e = np.zeros(k)
        e[i] = 1e-6
        J[:, i] = (_natural(u + e, K, switch) - _natural(u - e, K, switch)) / 2e-6
    try:
        cov = J @ np.linalg.inv(-H) @ J.T
        d = np.diag(cov)
        sd = np.sqrt(np.where(d > 0, d, np.nan))
    except np.linalg.LinAlgError:
        sd = np.full(nat.size, np.nan)
    k_mu = K if switch in ("mean", "both") else 1
    k_s = K if switch in ("var", "both") else 1
    off = P.shape[0]
    Pse = np.full((K, K), np.nan)
    Pse[~np.eye(K, dtype=bool)] = sd[k_mu + k_s :]
    return {"mu": sd[:k_mu].tolist(), "sigma2": sd[k_mu : k_mu + k_s].tolist(), "P_offdiag": Pse.tolist(), "K": off}


def fit_markov_switching(y, K: int = 2, switch: str = "both", seed: int = 0, n_starts: int = 6, se: bool = True) -> MSResult:
    """EM from several starts followed by a direct-ML polish."""
    em = fit_em(y, K, switch, n_starts=n_starts, seed=seed)
    return fit_mle(y, K, switch, start=em, se=se)


def best_permutation_accuracy(s_true: np.ndarray, s_hat: np.ndarray, K: int) -> tuple[float, tuple]:
    """Accuracy maximised over relabelings of the estimated regimes (brute force, K small)."""
    best, arg = -1.0, None
    for perm in itertools.permutations(range(K)):
        acc = float(np.mean(np.array(perm)[s_hat] == s_true))
        if acc > best:
            best, arg = acc, perm
    return best, arg


def roc_auc(score: np.ndarray, label: np.ndarray) -> float:
    """ROC AUC as the Mann-Whitney statistic P(score_pos > score_neg) + 0.5 P(tie)."""
    from scipy.stats import rankdata

    score, label = np.asarray(score, float), np.asarray(label).astype(bool)
    ok = np.isfinite(score)
    score, label = score[ok], label[ok]
    n1, n0 = label.sum(), (~label).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
