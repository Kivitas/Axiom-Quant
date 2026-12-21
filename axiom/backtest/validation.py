r"""Backtest validation: purged/embargoed CV, CPCV, PSR/DSR, PBO (CSCV), minimum track record, stationary bootstrap.

All Sharpe ratios in the formulas below are PER-PERIOD (not annualised) unless a function says otherwise.
Citations are from memory of the literature and are UNVERIFIED (no network access to the papers); every formula is
validated by simulation in ``tests/test_backtest_risk.py`` and ``benchmarks/phase3_backtest_risk.py``.

Formulas implemented
--------------------
* Probabilistic Sharpe Ratio (Bailey & Lopez de Prado 2012, UNVERIFIED):
  ``PSR(SR*) = Phi( (SR_hat - SR*) sqrt(T-1) / sqrt(1 - g3 SR_hat + (g4 - 1)/4 SR_hat^2) )``,
  ``g3`` = skewness, ``g4`` = (non-excess) kurtosis of the returns, ``T`` = number of observations.
* Expected maximum Sharpe of ``N`` independent null trials with cross-trial variance ``V`` of the Sharpe estimates
  (Bailey & Lopez de Prado 2014, UNVERIFIED): ``E[max] ~= sqrt(V) ((1-gamma) Phi^-1(1-1/N) + gamma Phi^-1(1-1/(N e)))``,
  ``gamma`` = Euler-Mascheroni constant. This is an extreme-value approximation; ``exact_expected_max_normal`` gives the
  exact value for N iid standard normals by numerical integration (used to measure the approximation error).
* Deflated Sharpe Ratio: ``DSR = PSR(SR* = E[max])``.
* Minimum track record length: ``MinTRL = 1 + (1 - g3 SR + (g4-1)/4 SR^2) (z_{1-alpha} / (SR - SR*))^2`` (observations).
* Probability of Backtest Overfitting via CSCV (Bailey, Borwein, Lopez de Prado, Zhu 2017, UNVERIFIED): split the T x N
  performance matrix into ``S`` contiguous blocks; for every choice of ``S/2`` blocks as in-sample (IS) pick the strategy
  ``n*`` with the best IS Sharpe; let ``omega`` be the relative rank of ``n*`` among all N strategies out-of-sample
  (``rank/(N+1)``), ``lambda = ln(omega/(1-omega))``; ``PBO = P(lambda <= 0)``.
* Purged/embargoed K-fold and CPCV (Lopez de Prado 2018, UNVERIFIED): observation ``i`` has a label spanning positions
  ``[i, t1[i]]``; a training observation is dropped if its label interval intersects the span of the test labels, and
  ``embargo`` further observations after that span are dropped.
* Stationary bootstrap (Politis & Romano 1994, UNVERIFIED): blocks of geometric length with mean ``b``, wrap-around.
"""

from __future__ import annotations

import itertools
from math import comb

import numpy as np
from scipy import stats

EULER_GAMMA = 0.5772156649015329


# ---------------------------------------------------------------------------------------------- Sharpe moments
def sharpe_moments(x) -> dict:
    """Per-period Sharpe, skewness and (non-excess) kurtosis of a return series."""
    x = np.asarray(x, dtype=float)
    sd = x.std(ddof=1)
    return {
        "sr": float(x.mean() / sd),
        "skew": float(stats.skew(x, bias=True)),
        "kurt": float(stats.kurtosis(x, fisher=False, bias=True)),
        "n": len(x),
    }


def psr(sr_hat: float, n: int, skew: float = 0.0, kurt: float = 3.0, sr_star: float = 0.0) -> float:
    """Probabilistic Sharpe Ratio: P(true SR > sr_star) under the Mertens (2002) SE of the Sharpe estimator."""
    denom = 1.0 - skew * sr_hat + (kurt - 1.0) / 4.0 * sr_hat**2
    if denom <= 0:
        return float("nan")
    return float(stats.norm.cdf((sr_hat - sr_star) * np.sqrt(n - 1.0) / np.sqrt(denom)))


def expected_max_sharpe(n_trials: int, var_sr: float) -> float:
    """Extreme-value approximation of E[max of N null Sharpe estimates] with variance ``var_sr`` (per period)."""
    if n_trials < 2:
        return 0.0
    g = EULER_GAMMA
    return float(
        np.sqrt(var_sr) * ((1 - g) * stats.norm.ppf(1 - 1.0 / n_trials) + g * stats.norm.ppf(1 - 1.0 / (n_trials * np.e)))
    )


def exact_expected_max_normal(n: int) -> float:
    """Exact E[max of n iid N(0,1)] = n * int x phi(x) Phi(x)^(n-1) dx (Gauss-Legendre-free: dense trapezoid)."""
    x = np.linspace(-9, 9, 40001)
    f = n * x * stats.norm.pdf(x) * stats.norm.cdf(x) ** (n - 1)
    return float(np.trapezoid(f, x))


def deflated_sharpe(
    sr_hat: float, n: int, n_trials: int, var_sr_trials: float, skew: float = 0.0, kurt: float = 3.0
) -> dict:
    """DSR = PSR evaluated against the expected maximum Sharpe of ``n_trials`` null trials."""
    sr0 = expected_max_sharpe(n_trials, var_sr_trials)
    return {"sr0": sr0, "dsr": psr(sr_hat, n, skew, kurt, sr0)}


def min_track_record_length(sr_hat: float, sr_star: float = 0.0, skew: float = 0.0, kurt: float = 3.0, alpha: float = 0.05) -> float:
    """Observations needed for PSR(sr_star) to reach 1-alpha at the observed Sharpe (inf if sr_hat <= sr_star)."""
    if sr_hat <= sr_star:
        return float("inf")
    z = stats.norm.ppf(1 - alpha)
    return float(1.0 + (1.0 - skew * sr_hat + (kurt - 1.0) / 4.0 * sr_hat**2) * (z / (sr_hat - sr_star)) ** 2)


# ---------------------------------------------------------------------------------------------- PBO (CSCV)
def _block_sums(M: np.ndarray, S: int):
    T = (M.shape[0] // S) * S
    B = M[:T].reshape(S, T // S, M.shape[1])
    return B.sum(1), (B**2).sum(1), T // S


def pbo_cscv(M: np.ndarray, S: int = 16, max_combos: int = 5000, seed: int = 0) -> dict:
    """Probability of Backtest Overfitting. ``M``: T x N matrix of strategy returns (per-period)."""
    M = np.asarray(M, dtype=float)
    if S % 2 or S < 4:
        raise ValueError("S must be even and >= 4")
    s1, s2, m = _block_sums(M, S)
    N = M.shape[1]
    total = comb(S, S // 2)
    if total <= max_combos:
        combos = np.array(list(itertools.combinations(range(S), S // 2)))
    else:
        rng = np.random.default_rng(seed)
        combos = np.unique(np.sort(np.array([rng.choice(S, S // 2, replace=False) for _ in range(max_combos)]), axis=1), axis=0)
    ind = np.zeros((len(combos), S))
    np.put_along_axis(ind, combos, 1.0, axis=1)
    n_is = (S // 2) * m
    A1, A2 = ind @ s1, ind @ s2
    B1, B2 = s1.sum(0) - A1, s2.sum(0) - A2

    def sharpe(a1, a2, n):
        mu = a1 / n
        var = np.maximum(a2 - n * mu**2, 0.0) / max(n - 1, 1)
        sd = np.sqrt(var)
        return np.where(sd > 1e-15, mu / np.where(sd > 1e-15, sd, 1.0), 0.0)

    sr_is, sr_oos = sharpe(A1, A2, n_is), sharpe(B1, B2, n_is)
    best = sr_is.argmax(axis=1)
    sr_oos_best = sr_oos[np.arange(len(best)), best]
    rank = (sr_oos < sr_oos_best[:, None]).sum(1) + 1 + 0.5 * ((sr_oos == sr_oos_best[:, None]).sum(1) - 1)
    omega = rank / (N + 1.0)
    logit = np.log(omega / (1 - omega))
    return {
        "pbo": float((logit <= 0).mean()),
        "logits": logit,
        "n_combos": int(len(combos)),
        "sr_is_best": sr_is[np.arange(len(best)), best],
        "sr_oos_of_best": sr_oos_best,
        "n_strategies": N,
        "S": S,
    }


# ---------------------------------------------------------------------------------------------- purged CV / CPCV
def _purge(n: int, t1: np.ndarray, blocks: list[tuple[int, int]], embargo: int) -> np.ndarray:
    """Training positions left after removing, for each test block ``[a, b]``: every observation whose label interval
    ``[i, t1_i]`` intersects the span of the test labels ``[a, max(t1[a..b])]`` (this includes the block itself), and the
    ``embargo`` observations that follow that span."""
    keep = np.ones(n, dtype=bool)
    pos = np.arange(n)
    for a, b in blocks:
        end = max(b, int(t1[a : b + 1].max()))
        keep &= ~((pos <= end) & (t1 >= a))
        if embargo > 0:
            keep &= ~((pos > end) & (pos <= end + embargo))
    return np.flatnonzero(keep)


def purged_kfold_splits(n: int, t1, n_splits: int = 5, embargo: int = 0):
    """Yield (train_idx, test_idx) with contiguous test folds, purging overlapping labels and an embargo after each fold."""
    t1 = np.asarray(t1, dtype=int)
    if len(t1) != n or np.any(t1 < np.arange(n)):
        raise ValueError("t1[i] must be >= i and have length n")
    edges = np.linspace(0, n, n_splits + 1).astype(int)
    for k in range(n_splits):
        a, b = edges[k], edges[k + 1] - 1
        yield _purge(n, t1, [(a, b)], embargo), np.arange(a, b + 1)


def cpcv_splits(n: int, t1, n_groups: int = 6, n_test_groups: int = 2, embargo: int = 0):
    """Combinatorial purged CV: yield (train_idx, test_idx, test_group_tuple) for all C(N, k) group choices."""
    t1 = np.asarray(t1, dtype=int)
    if len(t1) != n or np.any(t1 < np.arange(n)):
        raise ValueError("t1[i] must be >= i and have length n")
    edges = np.linspace(0, n, n_groups + 1).astype(int)
    for combo in itertools.combinations(range(n_groups), n_test_groups):
        blocks = [(edges[g], edges[g + 1] - 1) for g in combo]
        test = np.concatenate([np.arange(a, b + 1) for a, b in blocks])
        yield _purge(n, t1, blocks, embargo), test, combo


def cpcv_paths(n_groups: int, n_test_groups: int) -> list[dict[int, tuple[int, ...]]]:
    """Assemble backtest paths: path p maps each group to the split (identified by its test-group tuple) that supplies it.

    Number of paths = C(N-1, k-1); every group appears exactly once per path and each split is used by k paths' worth of groups.
    """
    splits = list(itertools.combinations(range(n_groups), n_test_groups))
    per_group = {g: [s for s in splits if g in s] for g in range(n_groups)}
    n_paths = comb(n_groups - 1, n_test_groups - 1)
    return [{g: per_group[g][p] for g in range(n_groups)} for p in range(n_paths)]


# ---------------------------------------------------------------------------------------------- bootstrap
def stationary_bootstrap_indices(T: int, B: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    """B x T index matrix of stationary-bootstrap resamples (circular, geometric block lengths with mean ``mean_block``)."""
    new = rng.random((B, T)) < 1.0 / mean_block
    new[:, 0] = True
    start = rng.integers(0, T, size=(B, T))
    pos = np.broadcast_to(np.arange(T), (B, T))
    last = np.maximum.accumulate(np.where(new, pos, 0), axis=1)
    head = np.take_along_axis(start, last, axis=1)
    return (head + (pos - last)) % T


def _sr_rows(X: np.ndarray) -> np.ndarray:
    return X.mean(1) / X.std(1, ddof=1)


def bootstrap_sharpe_ci(x, B: int = 2000, mean_block: float | None = None, alpha: float = 0.05, seed: int = 0) -> dict:
    """Percentile CI for the per-period Sharpe ratio (and the standard error) by the stationary bootstrap."""
    x = np.asarray(x, dtype=float)
    T = len(x)
    b = mean_block if mean_block is not None else max(2.0, T ** (1.0 / 3.0))
    rng = np.random.default_rng(seed)
    idx = stationary_bootstrap_indices(T, B, b, rng)
    srs = _sr_rows(x[idx])
    lo, hi = np.quantile(srs, [alpha / 2, 1 - alpha / 2])
    return {"sr": float(x.mean() / x.std(ddof=1)), "lo": float(lo), "hi": float(hi), "se": float(srs.std(ddof=1)), "mean_block": b}


def bootstrap_sharpe_diff_ci(x, y, B: int = 2000, mean_block: float | None = None, alpha: float = 0.05, seed: int = 0) -> dict:
    """CI for SR(x) - SR(y) by a paired stationary bootstrap (same resampled dates for both series)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or len(x) != len(y):
        raise ValueError("x and y must be 1-D arrays of equal length")
    T = len(x)
    if T < 2:
        raise ValueError("need at least 2 observations")
    b = mean_block if mean_block is not None else max(2.0, T ** (1.0 / 3.0))
    idx = stationary_bootstrap_indices(T, B, b, np.random.default_rng(seed))
    d = _sr_rows(x[idx]) - _sr_rows(y[idx])
    lo, hi = np.quantile(d, [alpha / 2, 1 - alpha / 2])
    return {"diff": float(x.mean() / x.std(ddof=1) - y.mean() / y.std(ddof=1)), "lo": float(lo), "hi": float(hi)}
