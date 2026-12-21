"""Decision metrics with explicit, hardened conventions (implemented from scratch, no sklearn).

Conventions (each has a test):
* Labels are integers in ``range(K)`` (binary: 0/1 or bool). Out-of-range / non-binary labels, empty option sets and empty
  inputs raise ``ValueError``; nothing is clipped silently.
* Macro precision / recall / F1 average over the classes with gold support OR predicted support (or an explicit
  ``labels``); a class with gold support is never dropped: undefined precision (no predictions) counts as 0, undefined
  recall (no gold) counts as 0. F-beta is 0 (not undefined) when precision and recall are both 0.
  Example: gold [0, 2], pred [0, 1] -> macro-F1 = 1/3 (classes 1 and 2 score 0), not 1.0.
* Binary confidence is that of the decision actually made: ``p`` if ``p >= threshold`` (predict yes) else ``1 - p``.
  At a threshold other than 0.5 this can be < 0.5; that is intended.
* Balanced accuracy = (recall + specificity) / 2, ``None`` unless the gold set has both a positive and a negative.
* Ties: top-1, rank of the true class, MRR and top-k all use the same order: higher score first, ties by lower index.
* Calibration: ECE uses 10 equal-width bins on the confidence of the predicted label ((lo, hi], first bin includes 0).
* AUROC is the rank-based Mann-Whitney statistic with mid-ranks for ties; ``None`` if a class is absent.
* Selective prediction: examples are accepted in order of decreasing confidence; ties are accepted together
  (coverage steps only at distinct confidence values); AURC = sum_j (cov_j - cov_{j-1}) * risk_j.
* Conformal: split-conformal LAC sets with score 1 - p_true and the finite-sample quantile ceil((n+1)(1-alpha))/n;
  adaptive conformal (Gibbs & Candes 2021) updates alpha_t online, with an optional label delay (labels observed
  ``delay`` steps late, as with forward-looking market labels). Coverage guarantees need exchangeability and do not hold
  under time-series dependence or shift: empirical coverage is reported, never assumed.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

EPS = 1e-15


# ------------------------------------------------------------------------------------------------ validation
def _labels(y, k: int | None = None, name: str = "labels") -> np.ndarray:
    a = np.asarray(y)
    if a.size == 0:
        raise ValueError(f"{name} is empty")
    if a.dtype == bool:
        a = a.astype(int)
    if not np.issubdtype(a.dtype, np.integer):
        if np.all(np.isfinite(a.astype(float))) and np.all(a.astype(float) == np.round(a.astype(float))):
            a = a.astype(int)
        else:
            raise ValueError(f"{name} must be integers")
    if a.min() < 0 or (k is not None and a.max() >= k):
        raise ValueError(f"{name} out of range for {k} classes: min {a.min()}, max {a.max()}")
    return a


def _binary(y, name="labels") -> np.ndarray:
    a = _labels(y, 2, name)
    return a


def _probs(P, y=None) -> np.ndarray:
    P = np.asarray(P, float)
    if P.ndim != 2 or P.shape[1] < 2:
        raise ValueError("probabilities must have shape (n, K) with K >= 2 (empty option sets are invalid)")
    if P.shape[0] == 0:
        raise ValueError("empty inputs")
    if not np.all(np.isfinite(P)) or P.min() < -1e-9:
        raise ValueError("probabilities must be finite and non-negative")
    if np.any(np.abs(P.sum(1) - 1) > 1e-6):
        raise ValueError("probability rows must sum to 1")
    if y is not None and len(y) != P.shape[0]:
        raise ValueError("length mismatch")
    return P


# ------------------------------------------------------------------------------------------------ point metrics
def accuracy(y_true, y_pred) -> float:
    a, b = _labels(y_true), _labels(y_pred, name="predictions")
    if a.shape != b.shape:
        raise ValueError("length mismatch")
    return float(np.mean(a == b))


def per_class_prf(y_true, y_pred, k: int | None = None, beta: float = 1.0) -> dict:
    """Per-class precision, recall, F-beta and gold/predicted support (undefined ratios are 0)."""
    a, b = _labels(y_true), _labels(y_pred, name="predictions")
    if a.shape != b.shape:
        raise ValueError("length mismatch")
    k = int(max(a.max(), b.max()) + 1) if k is None else k
    a, b = _labels(a, k), _labels(b, k, "predictions")
    tp = np.bincount(a[a == b], minlength=k).astype(float)
    gold = np.bincount(a, minlength=k).astype(float)
    pred = np.bincount(b, minlength=k).astype(float)
    p = np.divide(tp, pred, out=np.zeros(k), where=pred > 0)
    r = np.divide(tp, gold, out=np.zeros(k), where=gold > 0)
    f = fbeta(p, r, beta)
    return {"precision": p, "recall": r, "f": f, "gold": gold, "pred": pred}


def fbeta(p, r, beta: float = 1.0):
    """F-beta from precision and recall; exactly 0 (not NaN) when both are 0."""
    p, r = np.asarray(p, float), np.asarray(r, float)
    den = beta**2 * p + r
    out = np.divide((1 + beta**2) * p * r, den, out=np.zeros(np.broadcast(p, r).shape), where=den > 0)
    return float(out) if out.ndim == 0 else out


def macro_prf(y_true, y_pred, k: int | None = None, labels: list[int] | None = None, beta: float = 1.0) -> dict:
    if labels is not None:
        k = max(k or 0, max(labels) + 1)
    d = per_class_prf(y_true, y_pred, k, beta)
    sel = np.where((d["gold"] > 0) | (d["pred"] > 0))[0] if labels is None else np.asarray(labels, int)
    if len(sel) == 0:
        raise ValueError("no classes to average")
    return {
        "precision": float(d["precision"][sel].mean()), "recall": float(d["recall"][sel].mean()),
        "f": float(d["f"][sel].mean()), "classes": [int(i) for i in sel],
    }


def binary_decision(p, threshold: float = 0.5) -> np.ndarray:
    return (np.asarray(p, float) >= threshold).astype(int)


def binary_confidence(p, threshold: float = 0.5) -> np.ndarray:
    """Confidence in the decision actually made: p if p >= threshold (predict yes) else 1 - p."""
    p = np.asarray(p, float)
    return np.where(p >= threshold, p, 1.0 - p)


def balanced_accuracy(y_true, y_pred) -> float | None:
    """(recall + specificity) / 2; None unless both are defined (gold has positives and negatives)."""
    a, b = _binary(y_true), _binary(y_pred, "predictions")
    if a.shape != b.shape:
        raise ValueError("length mismatch")
    pos, neg = a == 1, a == 0
    if not pos.any() or not neg.any():
        return None
    return float((np.mean(b[pos] == 1) + np.mean(b[neg] == 0)) / 2)


def predict_top1(S) -> np.ndarray:
    """Top-1 under the shared tie order (higher score first, ties by lower index) == np.argmax."""
    S = np.asarray(S, float)
    if S.ndim != 2 or S.shape[1] < 1:
        raise ValueError("empty option set")
    return np.argmax(S, axis=1)


def true_class_rank(S, y) -> np.ndarray:
    """1-based rank of the gold class under the same tie order as :func:`predict_top1`."""
    S = np.asarray(S, float)
    if S.ndim != 2 or S.shape[1] < 1 or S.shape[0] == 0:
        raise ValueError("empty option set or inputs")
    y = _labels(y, S.shape[1])
    st = S[np.arange(len(y)), y][:, None]
    idx = np.arange(S.shape[1])[None, :]
    return 1 + np.sum((S > st) | ((S == st) & (idx < y[:, None])), axis=1)


def top1_accuracy(S, y) -> float:
    return float(np.mean(true_class_rank(S, y) == 1))


def topk_accuracy(S, y, k: int) -> float:
    return float(np.mean(true_class_rank(S, y) <= k))


def mean_reciprocal_rank(S, y) -> float:
    return float(np.mean(1.0 / true_class_rank(S, y)))


# ------------------------------------------------------------------------------------------------ probabilistic
def log_loss(P, y, eps: float = EPS) -> float:
    P = _probs(P)
    y = _labels(y, P.shape[1])
    if len(y) != len(P):
        raise ValueError("length mismatch")
    p = np.clip(P[np.arange(len(y)), y], eps, 1.0)
    return float(-np.mean(np.log(p)))


def brier(P, y) -> float:
    """Multiclass Brier score: mean over examples of sum_k (p_k - 1[y=k])^2 (binary: twice the (p - y)^2 form)."""
    P = _probs(P)
    y = _labels(y, P.shape[1])
    if len(y) != len(P):
        raise ValueError("length mismatch")
    Y = np.eye(P.shape[1])[y]
    return float(np.mean(np.sum((P - Y) ** 2, axis=1)))


def brier_binary(p, y) -> float:
    p = np.asarray(p, float)
    y = _binary(y)
    if len(p) != len(y):
        raise ValueError("length mismatch")
    if not np.all(np.isfinite(p)) or p.min() < 0.0 or p.max() > 1.0:
        raise ValueError("probabilities must be finite and in [0, 1]")
    return float(np.mean((p - y) ** 2))


def reliability_table(conf, correct, n_bins: int = 10) -> list[dict]:
    """Equal-width bins on (0, 1]: count, mean confidence, accuracy per bin (empty bins have count 0, values None)."""
    c = np.asarray(conf, float)
    ok = np.asarray(correct, float)
    if c.size == 0 or c.shape != ok.shape:
        raise ValueError("empty or mismatched inputs")
    if c.min() < 0 or c.max() > 1:
        raise ValueError("confidence must be in [0, 1]")
    edges = np.linspace(0, 1, n_bins + 1)
    b = np.clip(np.ceil(c * n_bins).astype(int) - 1, 0, n_bins - 1)  # (lo, hi]; 0 goes to the first bin
    out = []
    for i in range(n_bins):
        m = b == i
        out.append({
            "lo": float(edges[i]), "hi": float(edges[i + 1]), "n": int(m.sum()),
            "confidence": float(c[m].mean()) if m.any() else None, "accuracy": float(ok[m].mean()) if m.any() else None,
        })
    return out


def ece(conf, correct, n_bins: int = 10) -> float:
    """Expected calibration error with 10 equal-width bins (weighted mean |accuracy - confidence|)."""
    tab = reliability_table(conf, correct, n_bins)
    n = sum(t["n"] for t in tab)
    return float(sum(t["n"] * abs(t["accuracy"] - t["confidence"]) for t in tab if t["n"]) / n)


def multiclass_conf_correct(P, y) -> tuple[np.ndarray, np.ndarray]:
    P = _probs(P)
    y = _labels(y, P.shape[1])
    return P.max(1), (np.argmax(P, 1) == y).astype(float)


def auroc(score, y) -> float | None:
    """Rank-based AUROC (Mann-Whitney U / (n1 n0)) with mid-ranks for ties; None if one class is absent."""
    s = np.asarray(score, float)
    y = _binary(y)
    if s.shape != y.shape:
        raise ValueError("length mismatch")
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    ss = s[order]
    ranks = np.empty(len(s))
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auroc_ovr_macro(P, y) -> float | None:
    """Macro one-vs-rest AUROC over the classes with both positives and negatives."""
    P = _probs(P)
    y = _labels(y, P.shape[1])
    v = [auroc(P[:, k], (y == k).astype(int)) for k in range(P.shape[1])]
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None


# ------------------------------------------------------------------------------------------------ selective prediction
def risk_coverage_curve(confidence, loss) -> tuple[np.ndarray, np.ndarray]:
    """(coverage, risk) at each distinct confidence level, accepting the most confident first (ties together)."""
    c = np.asarray(confidence, float)
    l = np.asarray(loss, float)
    if c.size == 0 or c.shape != l.shape:
        raise ValueError("empty or mismatched inputs")
    order = np.argsort(-c, kind="mergesort")
    cs, ls = c[order], l[order]
    cum = np.cumsum(ls)
    k = np.arange(1, len(c) + 1)
    last = np.r_[cs[1:] != cs[:-1], True]  # end of each tie group
    return k[last] / len(c), cum[last] / k[last]


def aurc(confidence, loss) -> float:
    """Area under the risk-coverage curve = sum_j (cov_j - cov_{j-1}) risk_j (lower is better; random gate -> mean loss)."""
    cov, risk = risk_coverage_curve(confidence, loss)
    return float(np.sum(np.diff(np.r_[0.0, cov]) * risk))


def risk_at_coverage(confidence, loss, coverage: float) -> float | None:
    """Risk of the most confident ``ceil(coverage * n)`` examples (ties broken by the stable order)."""
    c = np.asarray(confidence, float)
    l = np.asarray(loss, float)
    if c.size == 0 or c.shape != l.shape:
        raise ValueError("empty or mismatched inputs")
    if not np.all(np.isfinite(c)) or not np.all(np.isfinite(l)):
        raise ValueError("confidence and loss must be finite")
    if not math.isfinite(coverage) or not 0.0 <= coverage <= 1.0:
        raise ValueError("coverage must be in [0, 1]")
    k = int(math.ceil(coverage * len(c) - 1e-12))
    if k < 1:
        return None
    order = np.argsort(-c, kind="mergesort")[:k]
    return float(l[order].mean())


# ------------------------------------------------------------------------------------------------ conformal
def conformal_quantile(scores, alpha: float) -> float:
    """Finite-sample split-conformal threshold: the ceil((n+1)(1-alpha))-th smallest score (inf if that exceeds n)."""
    s = np.sort(np.asarray(scores, float))
    n = len(s)
    if n == 0:
        raise ValueError("empty calibration set")
    if not math.isfinite(alpha) or alpha < 0.0 or alpha >= 1.0:
        raise ValueError("alpha must be in [0, 1)")
    k = math.ceil((n + 1) * (1 - alpha))
    return math.inf if k > n else float(s[max(k, 1) - 1])


def nonconformity(P, y) -> np.ndarray:
    P = _probs(P)
    y = _labels(y, P.shape[1])
    return 1.0 - P[np.arange(len(y)), y]


def conformal_sets(P, q: float) -> np.ndarray:
    """Boolean membership matrix: class k is in the set iff 1 - p_k <= q."""
    return (1.0 - _probs(P)) <= q + 1e-12


def split_conformal(P_cal, y_cal, P_test, alpha: float = 0.1) -> dict:
    q = conformal_quantile(nonconformity(P_cal, y_cal), alpha)
    return {"q": q, "sets": conformal_sets(P_test, q)}


def coverage_report(sets, y) -> dict:
    y = _labels(y, sets.shape[1])
    cov = sets[np.arange(len(y)), y]
    size = sets.sum(1)
    return {"coverage": float(cov.mean()), "mean_size": float(size.mean()), "frac_empty": float(np.mean(size == 0)),
            "frac_singleton": float(np.mean(size == 1))}


def adaptive_conformal(P_stream, y_stream, scores_init, alpha: float = 0.1, gamma: float = 0.02, delay: int = 0) -> dict:
    """Adaptive conformal inference for classification (Gibbs & Candes 2021) on an ordered stream.

    At step t the set uses the (1 - alpha_t) quantile of all scores revealed so far (the initial calibration scores plus
    the scores of steps <= t - 1 - delay); alpha_t is updated with the miss indicator of every step as soon as its label is
    revealed: alpha <- alpha + gamma (alpha_target - miss). alpha_t <= 0 -> full set, >= 1 -> empty set."""
    P = _probs(P_stream)
    y = _labels(y_stream, P.shape[1])
    n = len(y)
    pool = list(np.asarray(scores_init, float))
    if not pool:
        raise ValueError("need initial calibration scores")
    a = alpha
    sets = np.zeros_like(P, dtype=bool)
    trace = np.empty(n)
    miss = np.zeros(n)
    sc = nonconformity(P, y)
    for t in range(n):
        r = t - delay - 1
        if r >= 0:  # label of step r is now known
            pool.append(sc[r])
            a += gamma * (alpha - miss[r])
        trace[t] = a
        if a <= 0:
            sets[t] = True
        elif a >= 1:
            sets[t] = False
        else:
            sets[t] = (1.0 - P[t]) <= conformal_quantile(pool, a) + 1e-12
        miss[t] = float(not sets[t, y[t]])
    return {"sets": sets, "alpha_trace": trace, **coverage_report(sets, y)}


# ------------------------------------------------------------------------------------------------ resampling
def block_bootstrap(stat: Callable[[np.ndarray], dict], n: int, block: int, B: int = 300, seed: int = 0,
                    level: float = 0.95) -> dict:
    """Moving-block bootstrap of ``stat(index_array) -> dict of floats|None``: point estimate and percentile CIs."""
    rng = np.random.default_rng(seed)
    block = max(1, min(block, n))
    point = stat(np.arange(n))
    draws: dict[str, list] = {k: [] for k in point}
    nb = math.ceil(n / block)
    for _ in range(B):
        starts = rng.integers(0, n - block + 1, nb)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n]
        s = stat(idx)
        for k, v in s.items():
            if v is not None and np.isfinite(v):
                draws[k].append(v)
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    out = {}
    for k, v in point.items():
        d = np.asarray(draws[k], float)
        ok = len(d) >= max(10, B // 2)
        out[k] = {"value": v, "lo": float(np.quantile(d, lo)) if ok else None, "hi": float(np.quantile(d, hi)) if ok else None}
    return out
