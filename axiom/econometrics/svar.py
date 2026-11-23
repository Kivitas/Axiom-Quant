"""Structural VAR identification: Cholesky, Blanchard-Quah long-run restrictions, sign restrictions (RWZ).

Reduced form  y_t = c + sum_l A_l y_{t-l} + u_t,  Var(u) = Sigma.  Structural shocks e_t ~ (0, I), u_t = B e_t, B B' = Sigma.
All identification schemes choose B; they differ in what they assume (everything beyond Sigma is an *assumption*, not data):

* Cholesky: B = chol(Sigma). Assumes a recursive contemporaneous ordering (variable j does not react within the period
  to shocks to variables ordered after it).
* Blanchard-Quah: B = C(1)^{-1} chol(C(1) Sigma C(1)'), C(1) = (I - sum A_l)^{-1}. The cumulative long-run response matrix
  C(1)B is lower triangular: shock j has no long-run effect on variables ordered before j. Needs the first variable in
  first differences (or otherwise a variable whose level is driven by the 'permanent' shock) and a well-conditioned C(1);
  it is known to be imprecise when the VAR is close to non-stationary (small-sample bias of C(1)).
* Sign restrictions (Rubio-Ramirez, Waggoner, Zha 2010 algorithm): draw Q from the Haar measure on O(n) via the QR
  decomposition of an n x n standard normal matrix (with diag(R) > 0), set B_cand = P Q (P = chol Sigma), keep the draw if the
  implied impulse responses of the targeted shocks have the required signs over the required horizons (the column may be
  multiplied by -1 to meet a sign normalisation), otherwise reject. The identified object is a SET: any accepted rotation is
  observationally equivalent given Sigma. Bands from pooled accepted draws mix the likelihood (via the posterior of A, Sigma)
  with the *uniform-Haar prior over rotations*; the Baumeister-Hamilton (2015) critique is exactly that this prior is not
  innocuous: it is informative about the structural parameters (e.g. implies particular prior beliefs about impact elasticities),
  and the set bands do not shrink with sample size to a point. We therefore report (i) the acceptance rate, (ii) the width of the
  set at the point estimate (pure identification width) and (iii) posterior bands (identification width plus sampling uncertainty).

IRF array convention: (H+1, n_vars, n_shocks).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .var import cholesky_impact, ma_coefficients


# ---------------------------------------------------------------------------------------------- Cholesky / BQ
def cholesky_identify(sigma: np.ndarray) -> np.ndarray:
    return cholesky_impact(sigma)


def blanchard_quah(coefs: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Impact matrix B with C(1) B lower-triangular with positive diagonal (Blanchard-Quah long-run restrictions)."""
    n = sigma.shape[0]
    C1 = np.linalg.inv(np.eye(n) - coefs.sum(axis=0))
    L = np.linalg.cholesky(C1 @ sigma @ C1.T)
    return np.linalg.solve(C1, L)


def long_run_response(coefs: np.ndarray, impact: np.ndarray) -> np.ndarray:
    n = impact.shape[0]
    return np.linalg.inv(np.eye(n) - coefs.sum(axis=0)) @ impact


# ---------------------------------------------------------------------------------------------- sign restrictions
@dataclass(frozen=True)
class SignRestriction:
    """Shock ``shock``'s response of variable ``var`` has sign ``sign`` (+1/-1) at every horizon in ``horizons``."""

    shock: int
    var: int
    sign: int
    horizons: tuple[int, ...]

    def __post_init__(self):
        if self.sign not in (-1, 1):
            raise ValueError("sign must be +1 or -1")


def haar_orthogonal(n: int, size: int, rng: np.random.Generator) -> np.ndarray:
    """``size`` independent Haar-distributed orthogonal matrices, shape (size, n, n) (QR of Gaussian, diag(R)>0)."""
    Z = rng.standard_normal((size, n, n))
    Q, R = np.linalg.qr(Z)
    d = np.sign(np.diagonal(R, axis1=1, axis2=2))
    d[d == 0] = 1.0
    return Q * d[:, None, :]


def _check(Th: np.ndarray, restr: list[SignRestriction]):
    """Th: (b, H+1, n, n) candidate IRFs. Returns (ok (b,), flip (b, n_restricted_shocks), shocks list)."""
    shocks = sorted({r.shock for r in restr})
    b = Th.shape[0]
    ok = np.ones(b, bool)
    flip = np.zeros((b, len(shocks)), bool)
    for si, s in enumerate(shocks):
        okp = np.ones(b, bool)
        okn = np.ones(b, bool)
        for r in (x for x in restr if x.shock == s):
            v = Th[:, list(r.horizons), r.var, s] * r.sign
            okp &= np.all(v >= 0, axis=1)
            okn &= np.all(v <= 0, axis=1)
        flip[:, si] = ~okp & okn
        ok &= okp | okn
    return ok, flip, shocks


def sign_restricted_irfs(
    coefs: np.ndarray,
    sigma: np.ndarray,
    restrictions: list[SignRestriction],
    horizon: int,
    n_accept: int,
    rng: np.random.Generator,
    max_tries: int = 200000,
    batch: int = 500,
) -> dict:
    """RWZ accept/reject at FIXED reduced-form parameters: the identified set of IRFs (sampled).

    Restricted shocks must be labelled 0..m-1 (they are assigned to the first m columns of the Haar draw; other
    columns, if any, are left unrestricted). Returns dict(irfs (m, H+1, n, n), accept_rate, tries, accepted).
    """
    n = sigma.shape[0]
    shocks = sorted({r.shock for r in restrictions})
    if shocks != list(range(len(shocks))):
        raise ValueError("restricted shocks must be 0..m-1")
    P = np.linalg.cholesky(sigma)
    Phi = ma_coefficients(coefs, horizon)  # (H+1, n, n)
    Th0 = Phi @ P
    kept: list[np.ndarray] = []
    tries = acc = 0
    while acc < n_accept and tries < max_tries:
        Q = haar_orthogonal(n, batch, rng)
        Th = np.einsum("hij,bjk->bhik", Th0, Q)
        ok, flip, sh = _check(Th, restrictions)
        tries += batch
        if ok.any():
            Qa = Q[ok].copy()
            for si, s in enumerate(sh):
                Qa[flip[ok][:, si], :, s] *= -1.0
            kept.append(np.einsum("hij,bjk->bhik", Th0, Qa))
            acc += int(ok.sum())
    irfs = np.concatenate(kept)[:n_accept] if kept else np.zeros((0, horizon + 1, n, n))
    return {"irfs": irfs, "accept_rate": acc / max(tries, 1), "tries": tries, "accepted": acc}


def sign_restricted_posterior(
    coefs_draws: np.ndarray,
    sigma_draws: np.ndarray,
    restrictions: list[SignRestriction],
    horizon: int,
    rng: np.random.Generator,
    rot_per_draw: int = 1,
    tries_per_draw: int = 2000,
    batch: int = 250,
) -> dict:
    """For each reduced-form posterior draw, search for ``rot_per_draw`` admissible rotations (<= tries_per_draw).

    Draws with no admissible rotation are dropped (and counted): this is part of what the sign restrictions say about the
    data (an empty set at some draws means the restrictions are in tension with those parameter values).
    Returns pooled accepted IRFs, the overall rotation acceptance rate and the share of parameter draws with a non-empty set.
    """
    m = coefs_draws.shape[0]
    n = sigma_draws.shape[1]
    out, tot_tries, tot_acc, nonempty = [], 0, 0, 0
    for i in range(m):
        r = sign_restricted_irfs(
            coefs_draws[i], sigma_draws[i], restrictions, horizon, rot_per_draw, rng, max_tries=tries_per_draw, batch=batch
        )
        tot_tries += r["tries"]
        # whole batches are evaluated, so accepted/tries is a consistent acceptance-rate estimate (the stopping rule
        # at batch granularity makes it slightly conservative for draws that stop early)
        tot_acc += r["accepted"]
        if r["irfs"].shape[0] > 0:
            out.append(r["irfs"])
            nonempty += 1
    pooled = np.concatenate(out) if out else np.zeros((0, horizon + 1, n, n))
    return {
        "irfs": pooled,
        "accept_rate": tot_acc / max(tot_tries, 1),
        "frac_draws_nonempty": nonempty / m,
        "n_param_draws": m,
        "tries": tot_tries,
    }


def band_summary(irfs: np.ndarray, level: float = 0.68) -> dict:
    """Pointwise median and (level) quantile band of pooled draws (n_draws, H+1, n, n), plus min/max (set range)."""
    a = (1 - level) / 2
    lo, md, hi = np.quantile(irfs, [a, 0.5, 1 - a], axis=0)
    return {"lo": lo, "median": md, "hi": hi, "min": irfs.min(0), "max": irfs.max(0)}


def fry_pagan_median_target(irfs: np.ndarray, shock: int, variables: list[int] | None = None) -> int:
    """Index of the single accepted draw closest (standardised squared distance) to the pointwise median response of
    ``shock`` (Fry-Pagan 2011): a coherent structural model that represents the 'median' rather than a mix of models."""
    x = irfs[:, :, :, shock]
    if variables is not None:
        x = x[:, :, variables]
    med = np.median(x, axis=0)
    sd = x.std(0)
    sd[sd == 0] = 1.0
    d = (((x - med) / sd) ** 2).sum(axis=(1, 2))
    return int(np.argmin(d))


# ------------------------------------------------------------------------------- simulated systems (known truth)
def recursive_system() -> dict:
    """3-variable [activity, inflation, policy rate] SVAR(1) whose true impact matrix is lower triangular, so a Cholesky
    scheme with this ordering is correctly specified. A model ANALOGY (New-Keynesian-like signs), not an estimated economy."""
    A1 = np.array([[0.70, 0.00, -0.15], [0.10, 0.60, -0.10], [0.10, 0.30, 0.80]])
    B = np.array([[1.0, 0.0, 0.0], [0.3, 0.8, 0.0], [0.4, 0.2, 0.6]])
    return {"coefs": A1[None], "impact": B, "names": ["activity", "inflation", "rate"], "intercept": np.zeros(3)}


def sign_system() -> dict:
    """3-variable SVAR(1) with a NON-recursive true impact matrix and the sign pattern of demand / supply / monetary shocks
    (columns): demand (+,+,+), supply (+,-,-), monetary (-,-,+) on [activity, inflation, rate]. Truth lies in the sign-identified set."""
    A1 = np.array([[0.60, 0.00, -0.10], [0.10, 0.50, -0.05], [0.10, 0.20, 0.70]])
    B = np.array([[1.0, 0.6, -0.3], [0.5, -0.7, -0.2], [0.4, -0.2, 0.6]])
    return {"coefs": A1[None], "impact": B, "names": ["activity", "inflation", "rate"], "intercept": np.zeros(3)}


def sign_restrictions_demand_supply_monetary() -> list[SignRestriction]:
    """Shocks 0=demand, 1=supply, 2=monetary; restrictions on impact and the next period (horizons 0 and 1)."""
    h = (0, 1)
    return [
        SignRestriction(0, 0, +1, h), SignRestriction(0, 1, +1, h), SignRestriction(0, 2, +1, h),
        SignRestriction(1, 0, +1, h), SignRestriction(1, 1, -1, h),
        SignRestriction(2, 0, -1, h), SignRestriction(2, 1, -1, h), SignRestriction(2, 2, +1, h),
    ]


def bq_system() -> dict:
    """Bivariate [output growth, unemployment] SVAR(1) built so that the long-run matrix C(1)B is exactly lower triangular:
    shock 0 = 'supply' (permanent effect on the output LEVEL), shock 1 = 'demand' (zero long-run effect on the output level)."""
    A1 = np.array([[0.30, -0.15], [0.10, 0.55]])
    n = 2
    C1 = np.linalg.inv(np.eye(n) - A1)
    L = np.array([[1.0, 0.0], [-0.6, 0.8]])  # long-run responses (lower triangular)
    B = np.linalg.solve(C1, L)
    return {"coefs": A1[None], "impact": B, "names": ["dy", "u"], "intercept": np.zeros(2), "long_run": L}
