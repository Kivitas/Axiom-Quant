r"""Data-snooping tests over a panel of strategies: SPA, Reality Check, StepM, and p-value adjustments.

``perf`` is ``T x K`` per-period performance, HIGHER IS BETTER (``arch`` takes losses: pass it ``-perf``). With
``d_t = perf_t - benchmark_t`` the null is ``max_k E[d_k] <= 0``. Series must be stationary and weakly dependent, and ``perf``
must hold EVERY strategy tried: strategies left out of the panel are snooping that no test here can see.

* White (2000), Reality Check: ``max_k sqrt(T) mean(d_k)``, all K means recentred at the null boundary (least favourable).
* Hansen (2005), SPA: ``max(0, max_k sqrt(T) mean(d_k) / omega_k)`` with three recentrings, so that
  ``p_lower <= p_consistent <= p_upper``. ``p_upper`` recentres every model; ``p_consistent`` leaves a model at its own poor
  mean when its t-statistic is below ``-sqrt(2 log log T)``; ``p_lower`` does so for every model with a negative mean.
* Romano & Wolf (2005), StepM: step-down rejection with familywise error rate control.

``omega_k^2`` is the exact stationary-bootstrap variance of ``sqrt(T) mean(d_k)`` (Politis & Romano 1994),
``C_k(0) + 2 sum_i (1 - i/T)(1 - 1/b)^i C_k(i)`` with circular autocovariances ``C_k`` and mean block length ``b``.

Conventions, and where ``arch`` (9.0) differs:

* p-values are ``(1 + #{T* >= T}) / (B + 1)``, never below ``1 / (B + 1)``. ``arch`` reports ``#{T* > T} / B``, which can be 0.
* The statistic is truncated at 0 as in Hansen, so p = 1 when no model beats the benchmark. ``arch`` does not truncate.
* Each replication is studentized by its own standard error, as in Romano & Wolf (Hansen divides by the fixed ``omega_k``,
  which over-rejected in our simulations: 8.6% to 24% at a nominal 5% for T = 100). It is computed from the iid resampled blocks, ``omega*^2 = sum_j (S_j - L_j mean*)^2 / T``, where ``arch``
  applies its kernel to the resample. The price is power when T holds few blocks: with 100 iid observations, 50 strategies and
  b = 10 the size was below 1% (``arch``: 7%) and power 7% (``arch``: 34%). Keep ``T / b`` above about 20, as the default does
  from T = 100.
* StepM recentres every remaining model (least favourable, as Romano & Wolf). ``arch`` uses Hansen's consistent recentring,
  which rejects a little more when the panel holds clearly poor models.
* Default mean block is ``max(2, T^(1/3))``, as elsewhere in this package; ``arch`` uses ``sqrt(T)``.
"""

from __future__ import annotations

import numpy as np

from axiom.backtest.validation import stationary_bootstrap_indices

_MIN_OBS = 10
_INDEX_BUDGET = 2_000_000  # index entries drawn at once (about 100 MB at the peak); depends on T only, so K does not move draws
_SUM_BUDGET = 4_000_000  # block sums held at once


# ---------------------------------------------------------------------------------------------- input
def _differentials(perf, benchmark):
    """``(d, used, excluded)``: finite T x K' differentials, their original column positions, and the constant columns."""
    names = list(getattr(perf, "columns", []))
    P = np.asarray(perf, dtype=float)
    if P.ndim == 1:
        P = P[:, None]
    if P.ndim != 2 or P.shape[1] == 0:
        raise ValueError("perf must be a T x K array with K >= 1")
    T, K = P.shape
    if T < _MIN_OBS:
        raise ValueError(f"need at least {_MIN_OBS} observations, got {T}")

    def label(k: int) -> str:
        return f"{k} ({names[k]!r})" if names else str(k)

    if not np.isfinite(P).all():
        bad = ", ".join(label(k) for k in np.flatnonzero(~np.isfinite(P).all(axis=0)))
        raise ValueError(f"perf has NaN or infinite values in column(s) {bad}")
    b = np.zeros(T)
    if benchmark is not None:
        b = np.asarray(benchmark, dtype=float)
        if b.shape != (T,):
            raise ValueError(f"benchmark must be 1-D of length {T}, got shape {b.shape}")
        if not np.isfinite(b).all():
            raise ValueError("benchmark has NaN or infinite values")
        if hasattr(perf, "columns") and hasattr(benchmark, "index") and not perf.index.equals(benchmark.index):
            raise ValueError("perf and benchmark have different indexes; align them first")
    d = P - b[:, None]
    if not np.isfinite(d).all():
        raise ValueError("perf minus benchmark overflows")
    # constant up to the rounding error of the subtraction: there is no standard error to test with
    size = np.maximum(np.abs(P).max(axis=0), np.abs(b).max())
    const = np.ptp(d, axis=0) <= 8 * np.finfo(float).eps * size
    if const.all():
        raise ValueError("every column of perf minus benchmark has zero variance: " + ", ".join(label(k) for k in range(K)))
    used = np.flatnonzero(~const)
    return d[:, used], used, [int(k) for k in np.flatnonzero(const)]


def _mean_block(T: int, mean_block) -> float:
    b = max(2.0, T ** (1.0 / 3.0)) if mean_block is None else float(mean_block)
    if not 1.0 <= b <= T:
        raise ValueError(f"mean_block must be between 1 and the number of observations ({T})")
    return b


def _check_B(B) -> int:
    if int(B) != B or B < 1:
        raise ValueError("B must be a positive integer")
    return int(B)


# ---------------------------------------------------------------------------------------------- bootstrap
def _long_run_variance(Z: np.ndarray, b: float) -> np.ndarray:
    """Exact stationary-bootstrap variance of ``sqrt(T) mean`` for each column of the CENTRED matrix ``Z``."""
    T = len(Z)
    i = np.arange(T)
    w = (1.0 - i / T) * (1.0 - 1.0 / b) ** i
    w[1:] *= 2.0
    out = np.empty(Z.shape[1])
    for k in range(Z.shape[1]):  # one column at a time keeps the FFT memory at O(T)
        f = np.fft.rfft(Z[:, k])
        out[k] = w @ np.fft.irfft(f.real**2 + f.imag**2, T) / T
    return out


def _bootstrap(Z: np.ndarray, B: int, b: float, seed, studentize: bool):
    """``sqrt(T)`` times the B x K resampled means of the centred ``Z``, and their squared standard errors (or None).

    Works on block sums taken from prefix sums, so memory is bounded by the budgets above and not by ``B T K``.
    """
    T, K = Z.shape
    rng = np.random.default_rng(seed)
    prefix = np.zeros((T, K))  # columns of Z sum to 0, so a block that wraps around needs no correction
    np.cumsum(Z[:-1], axis=0, out=prefix[1:])
    M = np.empty((B, K))
    V = np.empty((B, K)) if studentize else None
    step = max(1, _INDEX_BUDGET // T)
    for lo in range(0, B, step):
        n = min(step, B - lo)
        idx = stationary_bootstrap_indices(T, n, b, rng)
        new = np.ones((n, T), dtype=bool)
        new[:, 1:] = idx[:, 1:] != (idx[:, :-1] + 1) % T
        start = np.flatnonzero(new)
        length = np.diff(np.append(start, n * T))
        head = idx.ravel()[start]
        tail = (head + length) % T
        rep = start // T
        first = np.flatnonzero(np.diff(rep, prepend=-1))
        cols = max(1, _SUM_BUDGET // len(start))
        for c in range(0, K, cols):
            s = slice(c, c + cols)
            S = prefix[tail, s] - prefix[head, s]
            m = np.add.reduceat(S, first, axis=0) / T
            M[lo : lo + n, s] = m * np.sqrt(T)
            if studentize:
                S -= length[:, None] * m[rep]
                V[lo : lo + n, s] = np.add.reduceat(S * S, first, axis=0) / T
    return M, V


def _statistics(d: np.ndarray, used: np.ndarray, B: int, b: float, seed, studentize: bool):
    """``(root, omega, size, M, scale)`` in units of each column's largest value ``size``, so that tiny or huge returns neither
    under- nor overflow: ``root = sqrt(T) mean``, its standard error, centred B x K resamples ``M`` and what to divide them by."""
    size = np.abs(d).max(axis=0)
    Z = d / size
    mean = Z.mean(axis=0)
    Z -= mean
    omega2 = _long_run_variance(Z, b)
    if not (omega2 > 0).all():
        raise ValueError(f"no positive long-run variance in column(s) {used[~(omega2 > 0)].tolist()}")
    M, V = _bootstrap(Z, B, b, seed, studentize)
    # a resample in which a column is constant has no standard error of its own: use the full-sample one
    scale = np.sqrt(np.where(V > 1e-12 * omega2, V, omega2)) if studentize else 1.0 / size
    return np.sqrt(len(d)) * mean, np.sqrt(omega2), size, M, scale


# ---------------------------------------------------------------------------------------------- tests
def spa_test(perf, benchmark=None, B: int = 2000, mean_block: float | None = None, seed=0, studentize: bool = True) -> dict:
    """Hansen's test of superior predictive ability. Null: no column of ``perf`` has a higher mean than ``benchmark`` (0 if None).

    ``best`` is the column with the largest statistic and ``n_models`` the number of columns tested. Columns whose differential
    is constant cannot be tested; they are left out and listed in ``excluded``. Non-finite values are refused.
    """
    B = _check_B(B)
    d, used, excluded = _differentials(perf, benchmark)
    T, K = d.shape
    b = _mean_block(T, mean_block)
    root, omega, size, M, scale = _statistics(d, used, B, b, seed, studentize)
    t = root / omega if studentize else root * size
    stat = max(0.0, float(t.max()))
    poor = {
        "p_lower": np.minimum(root, 0.0),
        "p_consistent": np.where(root / omega < -np.sqrt(2.0 * np.log(np.log(T))), root, 0.0),
        "p_upper": np.zeros(K),
    }
    out = {}
    for key, shift in poor.items():
        sim = np.maximum(((M + shift) / scale).max(axis=1), 0.0)
        out[key] = float((1 + np.count_nonzero(sim >= stat)) / (B + 1))
    return {
        **out,
        "statistic": stat,
        "best": int(used[t.argmax()]),
        "n_models": K,
        "n_obs": T,
        "mean_block": b,
        "excluded": excluded,
    }


def reality_check(perf, benchmark=None, B: int = 2000, mean_block: float | None = None, seed=0) -> dict:
    """White's Reality Check: unstudentized, so the most volatile column dominates; prefer ``spa_test``.

    Same keys as ``spa_test`` plus ``p_value``, White's least-favourable p-value (equal to ``p_upper``).
    """
    out = spa_test(perf, benchmark, B=B, mean_block=mean_block, seed=seed, studentize=False)
    return {"p_value": out["p_upper"], **out}


def step_m(perf, benchmark=None, alpha: float = 0.05, B: int = 2000, mean_block: float | None = None, seed=0) -> dict:
    """Romano-Wolf StepM on studentized statistics: which columns beat ``benchmark``, with P(any false rejection) <= ``alpha``.

    Control is asymptotic, as for any block bootstrap test. ``superior`` holds column positions; ``critical_values`` has one entry per
    round, the last round rejecting nothing unless no model is left. ``p_adjusted`` (one per tested column, in the order of
    ``tested``) are the equivalent step-down p-values: ``superior`` is exactly where they are ``<= alpha``.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    B = _check_B(B)
    rank = int(np.floor(alpha * (B + 1) * (1 + 1e-12)))
    if rank < 1:
        raise ValueError(f"B = {B} is too small for alpha = {alpha}: need B >= 1/alpha - 1")
    d, used, excluded = _differentials(perf, benchmark)
    T, K = d.shape
    b = _mean_block(T, mean_block)
    root, omega, _, M, scale = _statistics(d, used, B, b, seed, True)
    t = root / omega
    sim = np.maximum(M / scale, 0.0)

    left = np.ones(K, dtype=bool)
    critical = []
    while left.any():
        # t > c is the same event as (1 + #{max* >= t}) / (B + 1) <= alpha
        c = float(np.partition(sim[:, left].max(axis=1), B - rank)[B - rank])
        critical.append(c)
        reject = left & (t > c)
        if not reject.any():
            break
        left &= ~reject

    order = np.argsort(-t, kind="stable")
    tail_max = np.maximum.accumulate(sim[:, order[::-1]], axis=1)[:, ::-1]
    p = (1 + np.count_nonzero(tail_max >= np.maximum(t[order], 0.0), axis=0)) / (B + 1)
    adjusted = np.empty(K)
    adjusted[order] = np.maximum.accumulate(p)
    return {
        "superior": [int(k) for k in used[~left]],
        "rounds": len(critical),
        "critical_values": critical,
        "tested": [int(k) for k in used],
        "t_stats": t,
        "p_adjusted": adjusted,
        "alpha": alpha,
        "n_models": K,
        "n_obs": T,
        "mean_block": b,
        "excluded": excluded,
    }


def adjust_pvalues(p, method: str = "holm") -> np.ndarray:
    """Adjusted p-values in the input order; reject where ``<= alpha``.

    ``holm`` (1979) controls the familywise error rate under any dependence. ``bh`` (Benjamini & Hochberg 1995) controls the
    false discovery rate under independence or positive regression dependence; ``by`` (Benjamini & Yekutieli 2001) under any.
    """
    p = np.asarray(p, dtype=float)
    if p.ndim != 1:
        raise ValueError("p must be 1-D")
    if not ((p >= 0) & (p <= 1)).all():
        raise ValueError("p-values must be finite and in [0, 1]")
    m = len(p)
    order = np.argsort(p, kind="stable")
    rank = np.arange(1, m + 1)
    if method == "holm":
        q = np.maximum.accumulate(p[order] * (m - rank + 1))
    elif method in ("bh", "by"):
        penalty = np.sum(1.0 / rank) if method == "by" else 1.0
        q = np.minimum.accumulate((p[order] * m * penalty / rank)[::-1])[::-1]
    else:
        raise ValueError("method must be 'holm', 'bh' or 'by'")
    out = np.empty(m)
    out[order] = np.minimum(q, 1.0)
    return out
