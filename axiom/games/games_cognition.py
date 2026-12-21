"""Quantum-probability order effects, the QQ equation, and model selection against a classical anchoring model (synthetic respondents).

Questions A and B are yes/no.  Respondents are split between two orders (A first / B first), BETWEEN subjects.  For each question pair k
and order o the data are multinomial counts over the 4 ordered outcomes (first answer, second answer) in (yy, yn, ny, nn).

QQ equation (Wang & Busemeyer 2014) for sequential two-outcome projective measurements:
    P_AB(A=y, B=n) + P_AB(A=n, B=y)  =  P_BA(B=y, A=n) + P_BA(B=n, A=y),
i.e. the probability that the two answers DISAGREE does not depend on the order of the questions.  Proof: with projectors P_A, P_B the
difference of the two sides is <psi|(P_A + P_B - P_A P_B - P_B P_A) - (P_B + P_A - P_B P_A - P_A P_B)|psi> = 0, for ANY pure or mixed state,
dimension and ranks (also verified numerically in ``qq_gap_random``, including unequal ranks, where I expected failure and measured none).
It fails for non-projective (unsharp, POVM/Lueders) measurements (``qq_gap_povm_random``).

Generators
  * quantum:  real 2-D Hilbert space, state psi = (cos a, sin a), yes_A = e1, yes_B = (cos f, sin f); sequential projective measurement.
              2 parameters / pair (a, f).  Satisfies QQ AND the stronger reciprocity P(Ay)P(By|Ay) = P(By)P(Ay|By).
  * classical: latent joint p(a, b) (3 free parameters / pair) common to both orders; the SECOND answer is tilted by anchoring on the
              first:  logit P(second = y | first = x) = logit p0(second = y | first = x) + kappa * (+1 if x = y else -1).  4 params / pair.
              A Bayesian-flavoured, order-dependent anchoring model; it can violate QQ and need not.
Model families fitted by maximum likelihood (pairs are independent, so the likelihood factorises over pairs):
  M_sat (6 params/pair), M_noorder (3, classical joint, no order effect), M_anchor (4), M_quantum (2).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq, minimize

OUT = ("yy", "yn", "ny", "nn")


# ----------------------------------------------------------------------------------------------------------- QQ equation
def random_projector(dim: int, rank: int, rng: np.random.Generator) -> np.ndarray:
    Q, _ = np.linalg.qr(rng.standard_normal((dim, rank)))
    return Q @ Q.T


def disagree_prob_sequential(psi: np.ndarray, PA: np.ndarray, PB: np.ndarray) -> tuple[float, float]:
    """(P(disagree | A first), P(disagree | B first)) for sequential projective yes/no measurements on pure state psi."""
    I = np.eye(len(psi))
    NA, NB = I - PA, I - PB
    ab = np.linalg.norm(NB @ PA @ psi) ** 2 + np.linalg.norm(PB @ NA @ psi) ** 2
    ba = np.linalg.norm(NA @ PB @ psi) ** 2 + np.linalg.norm(PA @ NB @ psi) ** 2
    return float(ab), float(ba)


def qq_gap_random(dim: int, rank_a: int, rank_b: int, n: int, seed: int) -> float:
    """max |P_AB(disagree) - P_BA(disagree)| over n random (state, projector pair) draws (rounding-level for every rank pair)."""
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(n):
        psi = rng.standard_normal(dim)
        psi /= np.linalg.norm(psi)
        d = disagree_prob_sequential(psi, random_projector(dim, rank_a, rng), random_projector(dim, rank_b, rng))
        worst = max(worst, abs(d[0] - d[1]))
    return worst


def qq_gap_povm_random(dim: int, n: int, seed: int) -> float:
    """Same quantity for unsharp two-outcome measurements E_y = V diag(l) V', E_n = I - E_y with Lueders instruments sqrt(E): not zero in general."""
    rng = np.random.default_rng(seed)

    def effect():
        V, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
        lam = rng.uniform(0.1, 0.9, dim)
        return V @ np.diag(np.sqrt(lam)) @ V.T, V @ np.diag(np.sqrt(1 - lam)) @ V.T  # sqrt(E_y), sqrt(E_n)

    worst = 0.0
    for _ in range(n):
        psi = rng.standard_normal(dim)
        psi /= np.linalg.norm(psi)
        (ay, an), (by, bn) = effect(), effect()
        ab = np.linalg.norm(bn @ ay @ psi) ** 2 + np.linalg.norm(by @ an @ psi) ** 2
        ba = np.linalg.norm(an @ by @ psi) ** 2 + np.linalg.norm(ay @ bn @ psi) ** 2
        worst = max(worst, abs(ab - ba))
    return worst


# ----------------------------------------------------------------------------------------------------------- model probabilities
def quantum_probs(a: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Outcome probabilities, shape (K, 2 orders, 4), for 2-D real quantum model parameters a, f (arrays of length K)."""
    a, f = np.atleast_1d(a), np.atleast_1d(f)
    ca2, sa2 = np.cos(a) ** 2, np.sin(a) ** 2
    cf2, sf2 = np.cos(f) ** 2, np.sin(f) ** 2
    cb2, sb2 = np.cos(a - f) ** 2, np.sin(a - f) ** 2
    ab = np.stack([ca2 * cf2, ca2 * sf2, sa2 * sf2, sa2 * cf2], axis=-1)
    ba = np.stack([cb2 * cf2, cb2 * sf2, sb2 * sf2, sb2 * cf2], axis=-1)
    return np.stack([ab, ba], axis=1)


def quantum_probs_general(psi: np.ndarray, PA: np.ndarray, PB: np.ndarray) -> np.ndarray:
    """Outcome probabilities (2 orders, 4) for sequential projective yes/no measurements on a pure state in any dimension (QQ holds exactly)."""
    I = np.eye(len(psi))
    NA, NB = I - PA, I - PB

    def n2(M):
        return float(np.linalg.norm(M @ psi) ** 2)
    ab = [n2(PB @ PA), n2(NB @ PA), n2(PB @ NA), n2(NB @ NA)]
    ba = [n2(PA @ PB), n2(NA @ PB), n2(PA @ NB), n2(NA @ NB)]
    return np.array([ab, ba])


def order_effect_tv(P: np.ndarray) -> np.ndarray:
    """Per-pair total-variation distance between the joint (a, b) distributions implied by the two orders.  P: (K, 2, 4)."""
    return 0.5 * np.abs(P[:, 0, :] - swap_order_outcomes(P[:, 1, :])).sum(-1)


def _joint_from_logits(z: np.ndarray) -> np.ndarray:
    """Softmax over (yy, yn, ny, nn) with last logit fixed to 0; z has shape (K, 3)."""
    e = np.exp(np.concatenate([z, np.zeros((len(z), 1))], axis=1) - np.max(z, axis=1, keepdims=True).clip(0))
    return e / e.sum(axis=1, keepdims=True)


def anchor_probs(joint: np.ndarray, kappa: np.ndarray) -> np.ndarray:
    """Outcome probabilities (K, 2, 4) for the classical anchoring model.  joint: (K, 4) over (A,B) = (yy, yn, ny, nn); kappa: (K,).

    Order AB: first = A with marginal p(a); second = B | A with tilted conditional.  Order BA: first = B, second = A|B tilted.
    Outcome index order is always (first answer, second answer)."""
    joint = np.asarray(joint, float)
    kappa = np.atleast_1d(kappa).astype(float)
    J = joint.reshape(-1, 2, 2)  # [a, b]
    ek = np.exp(kappa)

    def tilted(c, first_yes):
        """P(second = y | first) after multiplying the odds by exp(+kappa) (first = yes) or exp(-kappa) (first = no)."""
        c = np.clip(c, 1e-9, 1 - 1e-9)
        m = ek if first_yes else 1.0 / ek
        return c * m / (c * m + 1.0 - c)

    pa = J.sum(2)           # P(A = y), P(A = n)
    pb = J.sum(1)           # P(B = y), P(B = n)
    if np.any(pa <= 0.0) or np.any(pb <= 0.0):
        raise ValueError("anchor_probs requires strictly positive marginals for A and B")
    t_by_ay, t_by_an = tilted(J[:, 0, 0] / pa[:, 0], True), tilted(J[:, 1, 0] / pa[:, 1], False)
    ab = np.stack([pa[:, 0] * t_by_ay, pa[:, 0] * (1 - t_by_ay), pa[:, 1] * t_by_an, pa[:, 1] * (1 - t_by_an)], axis=-1)
    t_ay_by, t_ay_bn = tilted(J[:, 0, 0] / pb[:, 0], True), tilted(J[:, 0, 1] / pb[:, 1], False)
    ba = np.stack([pb[:, 0] * t_ay_by, pb[:, 0] * (1 - t_ay_by), pb[:, 1] * t_ay_bn, pb[:, 1] * (1 - t_ay_bn)], axis=-1)
    return np.stack([ab, ba], axis=1)


def disagree_by_order(P: np.ndarray) -> np.ndarray:
    """P: (..., 2, 4) -> disagreement probability per order, (..., 2)."""
    return P[..., 1] + P[..., 2]


def swap_order_outcomes(counts_ba: np.ndarray) -> np.ndarray:
    """Map BA-order (first=B, second=A) outcomes (yy, yn, ny, nn) to (a, b) labelling (yy, ny, yn, nn)."""
    return counts_ba[..., [0, 2, 1, 3]]


# ----------------------------------------------------------------------------------------------------------- data generation
def silent_classical_pairs(K: int, kappa: float, rng, min_effect: float = 0.03):
    """Classical anchoring pairs tuned (root finding on one joint logit) so that P_AB(disagree) = P_BA(disagree) while the two order
    distributions still differ (total variation >= min_effect after relabelling).  Returns joint (K,4), kappa (K,)."""
    joints = []
    while len(joints) < K:
        z = rng.normal(0.0, 0.8, 3)

        def q(t, z=z):
            zz = z.copy()
            zz[0] = t
            P = anchor_probs(_joint_from_logits(zz[None]), np.array([kappa]))
            d = disagree_by_order(P)[0]
            return d[0] - d[1]
        grid = np.linspace(-3, 3, 25)
        vals = np.array([q(t) for t in grid])
        idx = np.where(vals[:-1] * vals[1:] < 0)[0]
        if len(idx) == 0:
            continue
        t0 = brentq(q, grid[idx[0]], grid[idx[0] + 1])
        zz = z.copy()
        zz[0] = t0
        j = _joint_from_logits(zz[None])
        P = anchor_probs(j, np.array([kappa]))[0]
        tv = 0.5 * np.abs(P[0] - swap_order_outcomes(P[1])).sum()
        # P[1] is in (first=B, second=A) order; compare in (a, b) labelling: AB (yy,yn,ny,nn) vs BA relabelled (yy,ny,yn,nn)
        if tv >= min_effect:
            joints.append(j[0])
    return np.array(joints), np.full(K, kappa)


def draw_counts(P: np.ndarray, n_per_cell: int, rng: np.random.Generator) -> np.ndarray:
    """Multinomial counts (K, 2, 4); n_per_cell respondents per (pair, order) cell, different respondents in every cell (between subjects)."""
    K = P.shape[0]
    out = np.zeros((K, 2, 4), int)
    for k in range(K):
        for o in range(2):
            out[k, o] = rng.multinomial(n_per_cell, P[k, o] / P[k, o].sum())
    return out


def random_quantum_params(K: int, rng: np.random.Generator, f_range=(0.25, 1.2)) -> tuple[np.ndarray, np.ndarray]:
    return rng.uniform(0.0, np.pi, K), rng.uniform(*f_range, K)


def random_anchor_params(K: int, rng: np.random.Generator, kappa: float) -> tuple[np.ndarray, np.ndarray]:
    z = rng.normal(0.0, 0.8, (K, 3))
    return _joint_from_logits(z), np.full(K, kappa)


# ----------------------------------------------------------------------------------------------------------- likelihood and fits
def loglik(counts: np.ndarray, P: np.ndarray) -> float:
    """Multinomial log-likelihood up to the data-only constant (same constant for every model)."""
    return float(np.sum(counts * np.log(np.clip(P, 1e-300, None))))


def fit_saturated(counts: np.ndarray) -> tuple[np.ndarray, float, int]:
    denom = counts.sum(axis=-1, keepdims=True)
    if np.any(denom <= 0):
        raise ValueError("counts must have positive sum in every (pair, order) cell")
    P = counts / denom
    return P, loglik(counts, P), 6 * counts.shape[0]


def fit_noorder(counts: np.ndarray) -> tuple[np.ndarray, float, int]:
    """Classical joint p(a,b) common to both orders: MLE is the pooled frequency (BA outcomes relabelled to (a, b))."""
    pooled = counts[:, 0, :] + swap_order_outcomes(counts[:, 1, :])
    denom = pooled.sum(axis=1, keepdims=True)
    if np.any(denom <= 0):
        raise ValueError("pooled counts must have positive sum for every pair")
    joint = pooled / denom
    P = np.stack([joint, swap_order_outcomes(joint)], axis=1)
    return P, loglik(counts, P), 3 * counts.shape[0]


def fit_quantum(counts: np.ndarray) -> tuple[np.ndarray, float, int]:
    """Per-pair MLE of (a, f): vectorised grid (180 x 90) then a local L-BFGS-B polish."""
    K = counts.shape[0]
    ag, fg = np.meshgrid(np.linspace(0, np.pi, 180, endpoint=False), np.linspace(0.0, np.pi / 2, 91), indexing="ij")
    Pg = quantum_probs(ag.ravel(), fg.ravel())  # (G, 2, 4)
    logPg = np.log(np.clip(Pg, 1e-300, None))
    Ps = np.zeros((K, 2, 4))
    ll = 0.0
    for k in range(K):
        scores = np.einsum("od,god->g", counts[k], logPg)
        j = int(np.argmax(scores))
        x0 = np.array([ag.ravel()[j], fg.ravel()[j]])
        r = minimize(lambda x, k=k: -loglik(counts[k], quantum_probs(x[0:1], x[1:2])[0]), x0, method="L-BFGS-B",
                     bounds=[(-0.1, np.pi + 0.1), (0.0, np.pi / 2)])
        use = r.x if -r.fun >= scores[j] else x0
        Ps[k] = quantum_probs(use[0:1], use[1:2])[0]
        ll += loglik(counts[k], Ps[k])
    return Ps, ll, 2 * K


def fit_anchor(counts: np.ndarray) -> tuple[np.ndarray, float, int]:
    """Joint MLE over all pairs (separable objective, numeric-gradient L-BFGS) from three kappa starts; best start chosen PER PAIR."""
    K = counts.shape[0]
    pooled = counts[:, 0, :] + swap_order_outcomes(counts[:, 1, :])
    j0 = np.clip((pooled + 0.5) / (pooled + 0.5).sum(axis=1, keepdims=True), 1e-4, None)
    z0 = np.log(j0[:, :3] / j0[:, 3:4])

    def probs(x):
        X = x.reshape(K, 4)
        return anchor_probs(_joint_from_logits(X[:, :3]), X[:, 3])

    def per_pair_nll(x):
        P = probs(x)
        return -np.sum(counts * np.log(np.clip(P, 1e-300, None)), axis=(1, 2))

    def fun_grad(x, eps=1e-6):
        f0 = per_pair_nll(x)
        g = np.empty((K, 4))
        for j in range(4):  # objective is separable over pairs: perturb coordinate j of EVERY pair at once
            xp = x.reshape(K, 4).copy()
            xp[:, j] += eps
            g[:, j] = (per_pair_nll(xp.ravel()) - f0) / eps
        return float(f0.sum()), g.ravel()

    best_ll = np.full(K, -np.inf)
    best_P = np.zeros((K, 2, 4))
    for kk in (-1.0, 0.0, 1.0):
        x0 = np.concatenate([z0, np.full((K, 1), kk)], axis=1).ravel()
        r = minimize(fun_grad, x0, jac=True, method="L-BFGS-B", bounds=[(-12, 12)] * (4 * K), options={"maxiter": 200, "ftol": 1e-10})
        per = -per_pair_nll(r.x)
        better = per > best_ll
        best_ll[better] = per[better]
        best_P[better] = probs(r.x)[better]
    return best_P, float(best_ll.sum()), 4 * K


FITTERS = {"saturated": fit_saturated, "noorder": fit_noorder, "quantum": fit_quantum, "anchor": fit_anchor}


def information_criteria(ll: float, n_params: int, n_obs: int) -> dict[str, float]:
    return {"loglik": ll, "k": n_params, "aic": 2 * n_params - 2 * ll, "bic": np.log(n_obs) * n_params - 2 * ll}


def qq_test(counts: np.ndarray) -> dict[str, float]:
    """Pooled QQ test across pairs: q = mean_k [P_AB(disagree) - P_BA(disagree)] with a z statistic (independent samples, binomial variances)."""
    n = counts.sum(axis=-1)
    if np.any(n <= 0):
        raise ValueError("counts must have positive sum in every (pair, order) cell")
    d = counts[..., 1] + counts[..., 2]
    pd = d / n
    q_k = pd[:, 0] - pd[:, 1]
    p_pool = (d[:, 0] + d[:, 1]) / (n[:, 0] + n[:, 1])
    var_k = p_pool * (1.0 - p_pool) * (1.0 / n[:, 0] + 1.0 / n[:, 1])
    q = float(q_k.mean())
    se = float(np.sqrt(var_k.sum()) / len(q_k))
    chi2 = float(np.sum(q_k**2 / np.clip(var_k, 1e-12, None)))
    return {"q": q, "se": se, "z": q / se if se > 0 else 0.0, "chi2_pairs": chi2, "df": int(len(q_k))}


def select_models(counts: np.ndarray, criterion: str = "bic", models=("noorder", "quantum", "anchor")) -> dict:
    n_obs = int(counts.sum())
    res = {}
    for name in ("saturated", *models):
        P, ll, k = FITTERS[name](counts)
        res[name] = information_criteria(ll, k, n_obs)
    best = min(models, key=lambda m: res[m][criterion])
    return {"fits": res, "best": best}


def cv_loglik(counts: np.ndarray, seed: int, models=("noorder", "quantum", "anchor")) -> dict[str, float]:
    """Two-fold cross-validated held-out log-likelihood per respondent: split each cell's respondents randomly into halves, fit on one,
    score on the other (both directions averaged).  Higher is better."""
    rng = np.random.default_rng(seed)
    K = counts.shape[0]
    half = np.zeros_like(counts)
    for k in range(K):
        for o in range(2):
            n = counts[k, o].sum()
            half[k, o] = rng.multivariate_hypergeometric(counts[k, o], n // 2)
    other = counts - half
    out = {}
    for m in models:
        tot = 0.0
        for tr, te in ((half, other), (other, half)):
            P, _, _ = FITTERS[m](tr)
            tot += loglik(te, P)
        out[m] = tot / (2 * counts.sum() / 2)  # per held-out respondent (each respondent scored once per direction pair)
    return out
