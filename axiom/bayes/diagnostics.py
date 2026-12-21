"""MCMC diagnostics, own implementation (Vehtari et al. 2021 rank-normalised R-hat and ESS; Betancourt 2016 E-BFMI).

Conventions: chain arrays have shape (n_chains, n_draws) for one scalar, or (n_chains, n_draws, d) for a vector.

* ``split_rhat``: classic split-R-hat (each chain halved, so within-chain trends show up as between-chain differences).
* ``rhat``: rank-normalised split-R-hat, max of bulk and folded (tail) versions.
* ``ess_bulk`` / ``ess_tail``: effective sample sizes from Geyer's initial monotone positive sequence of the
  multi-chain autocorrelation estimate; bulk on rank-normalised draws, tail = min ESS of the 5% and 95% quantile
  indicators.  ``ess_mean`` is the plain (non-ranked) ESS of the mean.
* ``ebfmi``: energy Bayesian fraction of missing information per chain; values below ~0.3 flag poor momentum
  resampling relative to energy variation (heavy tails / funnels).
* ``rank_histogram`` / ``sbc_uniformity``: simulation-based calibration helpers.
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def _split(x: np.ndarray) -> np.ndarray:
    m, n = x.shape
    h = n // 2
    return np.concatenate([x[:, :h], x[:, n - h :]], axis=0)


def _rank_normalize(x: np.ndarray) -> np.ndarray:
    r = stats.rankdata(x.ravel(), method="average").reshape(x.shape)
    return stats.norm.ppf((r - 0.375) / (x.size + 0.25))


def _rhat_plain(x: np.ndarray) -> float:
    m, n = x.shape
    cm = x.mean(axis=1)
    B = n * np.var(cm, ddof=1) if m > 1 else 0.0
    W = np.mean(np.var(x, axis=1, ddof=1))
    if W <= 0:
        return np.nan
    return float(np.sqrt(((n - 1) / n * W + B / n) / W))


def split_rhat(x: np.ndarray) -> float:
    """Classic split R-hat for one scalar, x of shape (chains, draws)."""
    return _rhat_plain(_split(np.asarray(x, float)))


def rhat(x: np.ndarray) -> float:
    """Rank-normalised split R-hat (max of bulk and folded)."""
    s = _split(np.asarray(x, float))
    if np.all(s == s.flat[0]):
        return float("nan")
    bulk = _rhat_plain(_rank_normalize(s))
    folded = _rhat_plain(_rank_normalize(np.abs(s - np.median(s))))
    if not (np.isfinite(bulk) or np.isfinite(folded)):
        return float("nan")
    return float(np.nanmax([bulk, folded]))


def _autocov(x: np.ndarray) -> np.ndarray:
    """Per-chain biased autocovariance via FFT, shape (chains, n)."""
    m, n = x.shape
    xc = x - x.mean(axis=1, keepdims=True)
    nfft = 1 << (2 * n - 1).bit_length()
    f = np.fft.rfft(xc, nfft, axis=1)
    ac = np.fft.irfft(f * np.conj(f), nfft, axis=1)[:, :n] / n
    return ac


def _ess_core(x: np.ndarray) -> float:
    """ESS for already-split chains x (chains, draws)."""
    m, n = x.shape
    if n < 4:
        return np.nan
    ac = _autocov(x)  # (m, n)
    chain_var = ac[:, 0] * n / (n - 1)
    W = chain_var.mean()
    B = n * np.var(x.mean(axis=1), ddof=1) if m > 1 else 0.0
    var_plus = (n - 1) / n * W + B / n
    if var_plus <= 0 or not np.isfinite(var_plus):
        return np.nan
    mean_ac = ac.mean(axis=0) * n / (n - 1)
    rho = 1.0 - (W - mean_ac) / var_plus
    rho[0] = 1.0
    # Geyer initial positive sequence on pairs, then monotone
    npair = (n - 1) // 2
    P = rho[0 : 2 * npair : 2] + rho[1 : 2 * npair : 2]
    tau_terms = []
    last = np.inf
    for k in range(npair):
        if P[k] < 0:
            break
        last = min(last, P[k])
        tau_terms.append(last)
    tau = -1.0 + 2.0 * np.sum(tau_terms)
    tau = max(tau, 1.0 / np.log10(m * n))  # antithetic floor as in Stan
    return float(m * n / tau)


def ess_bulk(x: np.ndarray) -> float:
    return _ess_core(_rank_normalize(_split(np.asarray(x, float))))


def ess_tail(x: np.ndarray) -> float:
    s = _split(np.asarray(x, float))
    out = []
    for q in (0.05, 0.95):
        thr = np.quantile(s, q)
        out.append(_ess_core((s <= thr).astype(float)))
    return float(np.nanmin(out))


def ess_mean(x: np.ndarray) -> float:
    """Plain ESS of the posterior mean (no rank normalisation)."""
    return _ess_core(_split(np.asarray(x, float)))


def ess_var(x: np.ndarray) -> float:
    """ESS for the second moment (ESS of (x - mean)^2), relevant for variance estimates."""
    s = _split(np.asarray(x, float))
    return _ess_core((s - s.mean()) ** 2)


def ebfmi(energy: np.ndarray) -> float:
    """E-BFMI for one chain: sum (E_n - E_{n-1})^2 / sum (E_n - mean E)^2."""
    e = np.asarray(energy, float)
    denom = float(np.sum((e - e.mean()) ** 2))
    if denom <= 0.0:
        return float("nan")
    return float(np.sum(np.diff(e) ** 2) / denom)


def energy_stats(energy: np.ndarray) -> dict:
    """Marginal energy vs energy-transition densities (histogram data for the energy plot)."""
    e = np.asarray(energy, float)
    e = e - e.mean()
    d = np.diff(np.asarray(energy, float))
    lo, hi = min(e.min(), d.min()), max(e.max(), d.max())
    bins = np.linspace(lo, hi, 41)
    return dict(
        bins=bins.tolist(),
        marginal=np.histogram(e, bins=bins, density=True)[0].tolist(),
        transition=np.histogram(d, bins=bins, density=True)[0].tolist(),
        ebfmi=ebfmi(energy),
    )


def summarize(chains: np.ndarray, names: list[str] | None = None) -> dict:
    """Per-coordinate summary: mean, sd, rhat, ess_bulk, ess_tail. ``chains`` is (n_chains, n_draws, d)."""
    chains = np.asarray(chains, float)
    if chains.ndim == 2:
        chains = chains[:, :, None]
    d = chains.shape[2]
    names = names or [f"x{i}" for i in range(d)]
    rows = {}
    for j, nm in enumerate(names):
        x = chains[:, :, j]
        rows[nm] = dict(
            mean=float(x.mean()),
            sd=float(x.std(ddof=1)),
            rhat=rhat(x),
            ess_bulk=ess_bulk(x),
            ess_tail=ess_tail(x),
            ess_mean=ess_mean(x),
        )
    return rows


def mcse_mean(x: np.ndarray) -> float:
    """Monte-Carlo standard error of the mean using the plain ESS."""
    x = np.asarray(x, float)
    return float(x.std(ddof=1) / np.sqrt(ess_mean(x)))


# ------------------------------------------------------------------------------------- SBC
def sbc_rank(theta_true: float, draws: np.ndarray) -> int:
    """Rank of the true value among L posterior draws: #{draws < truth}, in 0..L."""
    return int(np.sum(np.asarray(draws) < theta_true))


def rank_histogram(ranks: np.ndarray, L: int, n_bins: int) -> np.ndarray:
    """Counts of ranks (0..L) in ``n_bins`` equal-width bins; requires (L + 1) % n_bins == 0 for exact uniformity."""
    if (L + 1) % n_bins:
        raise ValueError("L + 1 must be divisible by n_bins")
    return np.bincount(np.asarray(ranks) // ((L + 1) // n_bins), minlength=n_bins)


def sbc_uniformity(ranks: np.ndarray, L: int, n_bins: int) -> dict:
    """Chi-square goodness of fit of the rank histogram to uniform, plus coarse central coverage."""
    h = rank_histogram(ranks, L, n_bins)
    n = int(h.sum())
    chi2 = float(np.sum((h - n / n_bins) ** 2 / (n / n_bins)))
    p = float(stats.chi2.sf(chi2, n_bins - 1))
    u = (np.asarray(ranks) + 0.5) / (L + 1)
    cov50 = float(np.mean(np.abs(u - 0.5) < 0.25))
    cov90 = float(np.mean(np.abs(u - 0.5) < 0.45))
    return dict(hist=h.tolist(), n=n, chi2=chi2, p_value=p, cover50=cov50, cover90=cov90)


def thin_to(draws: np.ndarray, L: int) -> np.ndarray:
    """Evenly thin a 1-d array of draws to exactly L values (first axis)."""
    idx = np.linspace(0, len(draws) - 1, L).round().astype(int)
    return np.asarray(draws)[idx]
