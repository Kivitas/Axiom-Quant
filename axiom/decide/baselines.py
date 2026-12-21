"""Classical baselines and abstention gates on the evidence vectors of the decision tasks.

Every baseline is trained on the ``train`` split of a task and evaluated on the later splits (time-ordered, embargoed by
the task generator). All use the SAME numeric evidence vectors (``evidence.FEATURE_NAMES`` read back from the JSONL
``state``); columns that are entirely missing in train are dropped; remaining NaNs are median-imputed with TRAIN medians
(HistGradientBoosting handles NaN natively). Models: ``majority`` (train class frequencies), ``logreg``, ``hgb``
(HistGradientBoosting, 1 thread), ``knn`` (k = 25, standardised), and two trivial trailing-volatility logits
(``rv21_logit`` = log rv21 only, ``rvz_logit`` = rv21_z only) and ``relative_logit`` (the three scale-free vol features).

Abstention gates produce a confidence score (higher = answer); the system abstains on the lowest-confidence examples:
``maxprob`` (model max probability), ``abs_rvz`` (|trailing vol z-score|: decide when volatility is atypical),
``low_vol`` (-rv21_z: decide only in calm markets), ``garch_agree`` (-|log(garch_vol_20 / rv21)|: decide when the GARCH
forecast agrees with trailing vol) and ``random`` (reference: expected AURC = overall error). Risk = 0/1 error of the
chosen model. Everything is evaluated with a moving-block bootstrap (blocks of consecutive decision dates, because labels
overlap), so CIs reflect serial dependence but NOT the very small number of independent market episodes.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from . import metrics as M
from .evidence import FEATURE_NAMES, evidence_vector
from .tasks import OUT_DIR, TASKS, class_index, read_jsonl

MODELS = ("majority", "logreg", "hgb", "knn", "rv21_logit", "rvz_logit", "relative_logit")
RELATIVE = ("rv21_z", "rv21_pct", "rv21_over_rv250")  # scale-free vol-regime features (robust to a change in vol level)
GATES = ("maxprob", "abs_rvz", "low_vol", "garch_agree", "random")


def load_task(task: str, split: str, root: Path = OUT_DIR) -> dict:
    spec = TASKS[task]
    lines = read_jsonl(root / task / f"{split}.jsonl")
    X = np.array([evidence_vector(ln["state"]) for ln in lines]) if lines else np.empty((0, len(FEATURE_NAMES)))
    y = np.array([class_index(spec, ln["questions"][0]) for ln in lines], int)
    return {"X": X, "y": y, "dates": [ln.get("date") for ln in lines], "n_classes": 2 if spec.primitive == "noul" else len(
        spec.options)}


def fit_predict(name: str, X_tr, y_tr, X_list: list, k: int, seed: int = 0) -> list[np.ndarray]:
    """Fit ``name`` on train and return class-probability matrices for each matrix in ``X_list`` (n_test x k)."""
    ix = {n: i for i, n in enumerate(FEATURE_NAMES)}
    if name == "majority":
        prior = np.bincount(y_tr, minlength=k) / len(y_tr)
        return [np.tile(prior, (len(X), 1)) for X in X_list]
    if name == "rv21_logit":
        cols = [ix["rv21"]]
        f = lambda a: np.where(a > 0, np.log(np.where(a > 0, a, 1.0)), np.nan)  # noqa: E731
    elif name == "rvz_logit":
        cols, f = [ix["rv21_z"]], (lambda a: a)
    elif name == "relative_logit":
        cols, f = [ix[c] for c in RELATIVE], (lambda a: a)
    else:
        cols, f = list(np.where(np.isfinite(X_tr).any(0))[0]), (lambda a: a)
    if name in ("logreg", "rv21_logit", "rvz_logit", "relative_logit"):
        model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
    elif name == "knn":
        model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), KNeighborsClassifier(25))
    elif name == "hgb":
        model = HistGradientBoostingClassifier(max_iter=120, learning_rate=0.05, max_depth=3, min_samples_leaf=40,
                                               l2_regularization=1.0, early_stopping=False, random_state=seed)
    else:
        raise ValueError(name)
    with threadpool_limits(1):
        model.fit(f(X_tr[:, cols]), y_tr)
        outs = []
        for X in X_list:
            P = np.zeros((len(X), k))
            P[:, model.classes_] = model.predict_proba(f(X[:, cols]))
            outs.append(P)
    return outs


# ------------------------------------------------------------------------------------------------ evaluation
def eval_stat(P: np.ndarray, y: np.ndarray, binary: bool, ordinal: bool = False):
    """Function idx -> dict of metrics, for the bootstrap."""
    k = P.shape[1]

    def stat(idx):
        Pi, yi = P[idx], y[idx]
        pred = Pi.argmax(1)
        out = {"accuracy": M.accuracy(yi, pred), "log_loss": M.log_loss(Pi, yi), "brier": M.brier(Pi, yi)}
        conf, correct = M.multiclass_conf_correct(Pi, yi)
        out["ece"] = M.ece(conf, correct)
        if binary:
            out["auroc"] = M.auroc(Pi[:, 1], yi)
            out["balanced_accuracy"] = M.balanced_accuracy(yi, pred)
            out["f1_yes"] = float(M.per_class_prf(yi, pred, 2)["f"][1])
            out["brier"] = M.brier_binary(Pi[:, 1], yi)
        else:
            out["macro_f1"] = M.macro_prf(yi, pred, k)["f"]
            out["auroc_ovr"] = M.auroc_ovr_macro(Pi, yi)
            if ordinal:
                out["mae_levels"] = float(np.mean(np.abs(pred - yi)))
        return out

    return stat


def reliability(P: np.ndarray, y: np.ndarray, binary: bool, n_bins: int = 10) -> list[dict]:
    """Binary: predicted P(yes) vs observed yes-frequency; multiclass: top-label confidence vs accuracy."""
    if binary:
        return M.reliability_table(P[:, 1], y.astype(float), n_bins)
    conf, correct = M.multiclass_conf_correct(P, y)
    return M.reliability_table(conf, correct, n_bins)


def gate_scores(P: np.ndarray, X: np.ndarray, rng: np.random.Generator) -> dict[str, np.ndarray]:
    ix = {n: i for i, n in enumerate(FEATURE_NAMES)}
    z = X[:, ix["rv21_z"]]
    with np.errstate(invalid="ignore", divide="ignore"):
        ag = -np.abs(np.log(X[:, ix["garch_vol_20"]] / X[:, ix["rv21"]]))
    fill = lambda a: np.where(np.isfinite(a), a, np.nanmin(a) if np.isfinite(a).any() else 0.0)  # noqa: E731
    return {"maxprob": P.max(1), "abs_rvz": fill(np.abs(z)), "low_vol": fill(-z), "garch_agree": fill(ag),
            "random": rng.random(len(P))}


def risk_coverage_ci(P, y, X, block: int, B: int, seed: int, grid=(0.2, 0.4, 0.6, 0.8, 1.0)) -> dict:
    """Per gate: AURC and selective error at coverage grid with block-bootstrap CIs; risk = 0/1 error of ``P`` argmax."""
    err = (P.argmax(1) != y).astype(float)
    gates = gate_scores(P, X, np.random.default_rng(seed))
    out = {}
    for g, conf in gates.items():
        def stat(idx, conf=conf):
            d = {"aurc": M.aurc(conf[idx], err[idx])}
            for c in grid:
                d[f"risk@{c}"] = M.risk_at_coverage(conf[idx], err[idx], c)
            return d

        res = M.block_bootstrap(stat, len(y), block, B, seed)
        cov, risk = M.risk_coverage_curve(conf, err)
        sel = np.unique(np.linspace(0, len(cov) - 1, min(40, len(cov))).astype(int))
        res["curve"] = {"coverage": cov[sel].round(4).tolist(), "risk": risk[sel].round(4).tolist()}
        out[g] = res
    out["overall_error"] = float(err.mean())
    return out


def conformal_eval(P_cal, y_cal, P_te, y_te, alpha: float, delay: int, gamma: float = 0.02) -> dict:
    sc = M.split_conformal(P_cal, y_cal, P_te, alpha)
    rep = M.coverage_report(sc["sets"], y_te)
    rep["q"] = None if not math.isfinite(sc["q"]) else float(sc["q"])
    ac = M.adaptive_conformal(P_te, y_te, M.nonconformity(P_cal, y_cal), alpha, gamma, delay)
    return {"alpha": alpha, "split": rep, "adaptive": {k: ac[k] for k in ("coverage", "mean_size", "frac_empty")}}


def run_task(task: str, eval_splits: tuple[str, ...], root: Path = OUT_DIR, B: int = 200, block: int = 20, seed: int = 0,
             alpha: float = 0.1, step: int = 3, models: tuple[str, ...] = MODELS) -> dict:
    """Train all baselines on ``train`` and evaluate on ``eval_splits``; conformal calibrated on ``val``."""
    spec = TASKS[task]
    binary = spec.primitive == "noul"
    tr, va = load_task(task, "train", root), load_task(task, "val", root)
    ev = {s: load_task(task, s, root) for s in eval_splits}
    k = tr["n_classes"]
    keys = ["val"] + list(eval_splits)
    Xs = [va["X"]] + [ev[s]["X"] for s in eval_splits]
    ys = {"val": va["y"], **{s: ev[s]["y"] for s in eval_splits}}
    delay = max(1, math.ceil(spec.horizon / step))
    res: dict = {"task": task, "n_train": len(tr["y"]), "n_classes": k, "models": {}, "train_rate": np.bincount(
        tr["y"], minlength=k).tolist()}
    probs = {m: dict(zip(keys, fit_predict(m, tr["X"], tr["y"], Xs, k), strict=True)) for m in models}
    for m in models:
        res["models"][m] = {}
        for s in eval_splits:
            P, y = probs[m][s], ys[s]
            r = M.block_bootstrap(eval_stat(P, y, binary, spec.primitive == "score"), len(y), block, B, seed)
            r["reliability"] = reliability(P, y, binary)
            r["conformal"] = conformal_eval(probs[m]["val"], ys["val"], P, y, alpha, delay)
            res["models"][m][s] = r
    # abstention: use the best of logreg / hgb by validation log-loss
    cand = [m for m in ("logreg", "hgb") if m in models]
    best = min(cand, key=lambda m: M.log_loss(probs[m]["val"], ys["val"]))
    res["gate_model"] = best
    res["abstention"] = {s: risk_coverage_ci(probs[best][s], ys[s], ev[s]["X"], block, B, seed) for s in eval_splits}
    res["n"] = {s: len(ys[s]) for s in keys}
    res["base_rate"] = {s: np.bincount(ys[s], minlength=k).tolist() for s in keys}
    return res
