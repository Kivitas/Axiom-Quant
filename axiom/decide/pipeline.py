"""End-to-end decision pipeline: evidence -> engine probabilities -> calibration -> conformal set -> abstention gate -> policy
-> target exposure, plus the paper-trading helpers used by ``benchmarks/phase5_decision_pipeline.py``.

PRE-REGISTERED RULES (fixed in this docstring BEFORE any test-split result was looked at; the benchmark reports them verbatim)

Engine selection (per task, r1 = P(next-20d vol high), r4 = 3-class stance). Candidates: ``logreg`` (the classical baseline on the
15 evidence numbers) and ``arlo_b3`` (the Arlo-style head on the frozen numeric-token encoder B3, with RHEN temperature/conformal
validation, ``axiom.decide.hybrid``). Both are trained on the TRAIN split only, then BOTH get a one-parameter temperature fitted on
the VALIDATION split (so neither has a calibration advantage); the choice is the candidate with the lowest validation log-loss
after temperature scaling. The hybrid is eligible only if its saved 'validated' status (ECE <= 0.10 and conformal coverage within
2 binomial SE on the second half of val, fitted on the first half) is True. The test split plays no part. RHEN-from-scratch is
NOT a candidate: in ``rhen_engine`` / ``rhen_scaleup`` it did not learn the 15-number state on a CPU budget (see docs/RESULTS.md).

Calibration and conformal: temperature on val; split-conformal threshold (alpha = 0.1, nonconformity 1 - p_y) on val.

Abstention gate: candidates ``rvz_low`` (-rv21_z), ``rvz_abs`` (|rv21_z|), ``maxprob``, ``garch_agree`` (-|log(garch_vol_20 / rv21)|),
``conformal_size`` (-set size, ties by max prob). Rule: answer iff score >= the 25th percentile of the val scores (abstain on the
lowest-scoring ~25% of val). The gate used by the strategies is the one with the lowest mean per-row log-loss of the calibrated
engine on its ANSWERED val rows. A missing score (NaN) abstains.

Policy (``axiom.decide.policy``): options exposure {full 1.0, half 0.5, cash 0.0}; payoff[o, s] = mean realised mean-variance utility
(A = 4, daily units) of exposure o over the label horizon among TRAIN rows in state s, shifted to be non-negative; score(o) =
sum_s P(s) payoff[o, s]; constraints: no shorting, leverage <= 1, required evidence finite. ABSTAIN falls back to HOLD the previous
position (initial 0.5); sensitivity: fixed 0.5. Strategies on the 3-day decision grid (positions held between decisions):
  * ``bh``            buy-and-hold, exposure 1.
  * ``tvt``           trailing-vol targeting, w = min(1, sigma* / rv21), sigma* = annualised vol of the train-period market.
  * ``eng_r1``        r1 engine + policy (vol timing).   * ``eng_r4`` r4 engine + policy (stance).
  * ``combined``      min(exposure of r1 policy, exposure of r4 policy); EXECUTE only if both execute.
  each ``_abs`` variant adds that task's gate (``tvt_abs`` and ``combined_abs`` use the r1 gate / both gates).
Nothing here is tuned on the test split. Limits: a short test period with a handful of independent episodes; payoffs/engines are
in-sample on train and val; a closure-precomputed weight series passes the engine's prefix test trivially, so the causal
guarantee rests on the pipeline-level prefix-invariance test (decisions at t unchanged if later data is altered).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from axiom.backtest import engine as BT

from . import metrics as M
from . import policy as P
from .arlo_head import ArloConfig, ArloDecider, fit_head, softmax_np
from .encoders import NumericTokenEncoder, load_examples
from .evidence import FEATURE_NAMES, MarketInputs, build_evidence, evidence_dict
from .hybrid import ArloHybrid, Tolerances
from .tasks import TASKS, real_labels, simulate_regime_market

ALPHA = 0.1
RISK_AVERSION = 4.0
GATE_COVERAGE = 0.75
GATE_NAMES = ("rvz_low", "rvz_abs", "maxprob", "garch_agree", "conformal_size")
EXPOSURES = {"full": 1.0, "half": 0.5, "cash": 0.0}
_W = tuple(EXPOSURES.values())
FIX = {n: i for i, n in enumerate(FEATURE_NAMES)}
HORIZON = {"r1_vol_high_next_20d": 20, "r4_stance": 21}


# ------------------------------------------------------------------------------------------------ engines
def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Temperature minimising the NLL of softmax(logits / T) (bounded scalar search on log T)."""
    y = np.asarray(y, int)

    def nll(logT):
        Pm = softmax_np(logits, math.exp(logT))
        return float(-np.mean(np.log(np.clip(Pm[np.arange(len(y)), y], 1e-12, 1.0))))

    r = minimize_scalar(nll, bounds=(math.log(0.05), math.log(20.0)), method="bounded")
    return float(math.exp(r.x))


class RawEngine:
    """Uncalibrated logits from an evidence matrix ``X`` (n x 15, NaN = missing)."""

    def __init__(self, kind: str, k: int, fn, info: dict | None = None):
        self.kind, self.k, self.fn, self.info = kind, k, fn, info or {}

    def logits(self, X: np.ndarray) -> np.ndarray:
        return self.fn(np.atleast_2d(X))


def fit_logreg(X_tr: np.ndarray, y_tr: np.ndarray, k: int) -> RawEngine:
    cols = list(np.where(np.isfinite(X_tr).any(0))[0])
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
    with threadpool_limits(1):
        model.fit(X_tr[:, cols], y_tr)

    def fn(X):
        with threadpool_limits(1):
            p = np.full((len(X), k), 1e-9)
            p[:, model.classes_] = model.predict_proba(X[:, cols])
        return np.log(np.clip(p / p.sum(1, keepdims=True), 1e-12, 1.0))

    return RawEngine("logreg", k, fn)


def pretrain_encoder(X_train: np.ndarray, seed: int, steps: int) -> NumericTokenEncoder:
    import torch

    torch.manual_seed(seed)
    enc = NumericTokenEncoder()
    enc.pretrain(X_train, steps=steps, seed=seed)
    return enc


def fit_arlo(task: str, enc: NumericTokenEncoder, X_tr, y_tr, X_va, y_va, seed: int, epochs: int = 30) -> tuple[RawEngine, dict]:
    """Arlo head on the frozen B3 encoder; ``hybrid.calibrate`` gives the saved 'validated' status (checked on val half B)."""
    import torch

    torch.manual_seed(seed)
    binary = TASKS[task].primitive == "noul"
    k = 2 if binary else len(TASKS[task].options)

    def feats(X):
        return enc.features(X, None if binary else np.tile(np.arange(k), (len(X), 1)))

    F_tr, F_va = feats(X_tr), feats(X_va)
    dec = ArloDecider(ArloConfig(hidden_size=F_tr.query.shape[1], dim=64, slots=8, refine_steps=2, heads=4, pointer_rank=32,
                                 option_attention=True), "binary" if binary else "choice", k, None, not binary)
    hist = fit_head(dec, F_tr, y_tr, F_va, y_va, epochs=epochs, seed=seed)
    hy = ArloHybrid(dec, Tolerances(alpha=ALPHA))
    status = hy.calibrate(F_va, y_va)
    return RawEngine("arlo_b3", k, lambda X: hy.logits(feats(X)),
                     {"validated": bool(status["validated"]), "reason": status["reason"], "epochs": hist["epochs_run"],
                      "best_epoch": hist["best_epoch"], "train_seconds": hist["train_seconds"],
                      "rhen_temperature": hy.cal.temperature}), status


@dataclass
class CalEngine:
    """Raw engine + temperature + split-conformal threshold, both fitted on the val split."""

    raw: RawEngine
    T: float
    q: float
    cal_scores: np.ndarray
    val_logloss: float

    @classmethod
    def fit(cls, raw: RawEngine, X_va: np.ndarray, y_va: np.ndarray) -> CalEngine:
        L = raw.logits(X_va)
        T = fit_temperature(L, y_va)
        Pv = softmax_np(L, T)
        sc = M.nonconformity(Pv, y_va)
        return cls(raw, T, M.conformal_quantile(sc, ALPHA), sc, M.log_loss(Pv, y_va))

    def probs(self, X: np.ndarray) -> np.ndarray:
        return softmax_np(self.raw.logits(X), self.T)

    def sets(self, Pm: np.ndarray) -> np.ndarray:
        return M.conformal_sets(Pm, self.q)


def select_engine(cands: dict[str, tuple[RawEngine, bool]], X_va, y_va) -> tuple[CalEngine, dict]:
    """Pre-registered rule: lowest validation log-loss after temperature scaling among ELIGIBLE candidates."""
    fitted = {n: (CalEngine.fit(r, X_va, y_va), ok) for n, (r, ok) in cands.items()}
    elig = {n: ce for n, (ce, ok) in fitted.items() if ok}
    if not elig:
        raise ValueError("no eligible candidate engines")
    choice = min(elig, key=lambda n: elig[n].val_logloss)
    rec = {"chosen": choice, "candidates": {n: {"val_logloss_T_scaled": ce.val_logloss, "temperature": ce.T, "eligible": ok,
                                                 **({"info": ce.raw.info} if ce.raw.info else {})}
                                            for n, (ce, ok) in fitted.items()}}
    return elig[choice], rec


# ------------------------------------------------------------------------------------------------ gates
def gate_score(name: str, Pm: np.ndarray, X: np.ndarray, S: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        if name == "rvz_low":
            return -X[:, FIX["rv21_z"]]
        if name == "rvz_abs":
            return np.abs(X[:, FIX["rv21_z"]])
        if name == "maxprob":
            return Pm.max(1)
        if name == "garch_agree":
            return -np.abs(np.log(X[:, FIX["garch_vol_20"]] / X[:, FIX["rv21"]]))
        if name == "conformal_size":
            return -S.sum(1) + 1e-3 * Pm.max(1)
    raise ValueError(name)


def fit_gates(Pv: np.ndarray, yv: np.ndarray, Xv: np.ndarray, Sv: np.ndarray) -> dict:
    """Threshold of every gate = (1 - GATE_COVERAGE) quantile of its val scores; choose the gate by val answered-row log-loss."""
    ll = -np.log(np.clip(Pv[np.arange(len(yv)), yv], 1e-12, 1.0))
    out = {}
    for g in GATE_NAMES:
        s = gate_score(g, Pv, Xv, Sv)
        if not np.isfinite(s).any():
            out[g] = {"threshold": float("nan"), "val_answer_rate": 0.0, "val_risk_answered": float("inf"),
                      "val_risk_all": float(ll.mean())}
            continue
        thr = float(np.nanquantile(s, 1.0 - GATE_COVERAGE))
        ans = np.isfinite(s) & (s >= thr)
        risk_ans = float(ll[ans].mean()) if ans.any() else float("inf")
        out[g] = {"threshold": thr, "val_answer_rate": float(ans.mean()), "val_risk_answered": risk_ans,
                  "val_risk_all": float(ll.mean())}
    chosen = min(GATE_NAMES, key=lambda g: out[g]["val_risk_answered"])
    return {"chosen": chosen, "gates": out}


# ------------------------------------------------------------------------------------------------ payoffs / policy
def payoff_matrix(pos: np.ndarray, y: np.ndarray, excess: np.ndarray, horizon: int, n_states: int,
                  weights: tuple = _W) -> np.ndarray:
    """payoff[o, s] = mean realised MV utility of exposure o over the next ``horizon`` days among rows in state s (train only)."""
    U = np.full((len(weights), len(pos)), np.nan)
    for j, p in enumerate(pos):
        x = excess[p + 1 : p + 1 + horizon]
        if len(x) == horizon:
            U[:, j] = [P.mv_utility(x, w, RISK_AVERSION) for w in weights]
    out = np.zeros((len(weights), n_states))
    for s in range(n_states):
        m = (y == s) & np.isfinite(U[0])
        out[:, s] = U[:, m].mean(1) if m.any() else 0.0
    return out


def make_policy(payoff: np.ndarray, fallback="hold", min_confidence: float = 0.0) -> P.UtilityPolicy:
    return P.UtilityPolicy(EXPOSURES, P.shift_nonnegative(payoff), P.Constraints(), min_confidence, fallback, 0.5)


@dataclass
class TaskPipeline:
    """One task's chain: calibrated engine -> conformal set -> gate -> policy."""

    task: str
    engine: CalEngine
    gate: str
    threshold: float
    payoff: np.ndarray

    def prepare(self, X: np.ndarray) -> dict:
        """Row-independent quantities (a fixed engine applied row by row): probabilities, sets, gate scores and answers."""
        Pm = self.engine.probs(X)
        S = self.engine.sets(Pm)
        s = gate_score(self.gate, Pm, X, S)
        return {"P": Pm, "S": S, "score": s, "answer": np.isfinite(s) & (s >= self.threshold)}

    def run(self, X: np.ndarray, states: list[dict], use_gate: bool = True, fallback="hold", prev0: float | None = None) -> list:
        """Sequential decisions: row ``i`` uses only ``X[i]``, ``states[i]`` and the previous decision (no future data)."""
        pol = make_policy(self.payoff, fallback)
        pre = self.prepare(X)
        prev, out = prev0, []
        for i in range(len(X)):
            d = pol.decide(pre["P"][i], states[i], prev, bool(pre["answer"][i]) if use_gate else True,
                           self.gate if np.isfinite(pre["score"][i]) else f"{self.gate} score missing")
            out.append(d)
            prev = d.target
        return out


def run_combined(pr1: TaskPipeline, pr4: TaskPipeline, X: np.ndarray, states: list[dict], use_gate: bool = True,
                 fallback="hold") -> tuple[list, list, list]:
    """Combined rule: both sub-policies see the combined previous position; exposure = min of the two targets."""
    pol1, pol4 = make_policy(pr1.payoff, fallback), make_policy(pr4.payoff, fallback)
    a, b = pr1.prepare(X), pr4.prepare(X)
    prev, d1, d4, dc = None, [], [], []
    for i in range(len(X)):
        x1 = pol1.decide(a["P"][i], states[i], prev, bool(a["answer"][i]) if use_gate else True, pr1.gate)
        x4 = pol4.decide(b["P"][i], states[i], prev, bool(b["answer"][i]) if use_gate else True, pr4.gate)
        c = P.combine([x1, x4], prev)
        prev = c.target
        d1.append(x1), d4.append(x4), dc.append(c)
    return d1, d4, dc


def tvt_targets(rv21: np.ndarray, sigma_star: float, answer: np.ndarray | None = None) -> np.ndarray:
    """Trailing-vol targeting w = min(1, sigma*/rv21); with ``answer`` the previous weight is held on abstained rows."""
    w = np.clip(sigma_star / rv21, 0.0, 1.0)
    return w if answer is None else gated_positions(w, answer, 0.5)


def gated_positions(w_engine: np.ndarray, answered: np.ndarray, initial: float = 0.5) -> np.ndarray:
    """Vectorised 'hold previous on abstain' path: pos_i = w_i if answered else pos_{i-1} (pos_-1 = initial)."""
    idx = np.where(answered, np.arange(len(w_engine)), -1)
    last = np.maximum.accumulate(idx)
    return np.where(last >= 0, w_engine[np.maximum(last, 0)], initial)


# ------------------------------------------------------------------------------------------------ simulated augmentation rows
def simulated_rows(seed: int, n: int = 2600, step: int = 5, start: int = 800) -> dict:
    """Simulated regime-market episodes (normal and heavier-tailed / 2x-vol regimes) with evidence and r1 labels.

    SYNTHETIC. The panel features come from the simulator's panel; VIX / term spread are absent (NaN, like a missing field)."""
    Xs, ys, flag = [], [], []
    for j, ood in enumerate((False, True)):
        rng = np.random.default_rng([seed, 1000 + j])
        sim = simulate_regime_market(n, rng, ood=ood)
        pos = np.arange(start, n - 1, step)
        ev, _ = build_evidence(MarketInputs(ret=sim["ret"], panel=sim["panel"]), pos, 500, 500, 1500)
        lab = real_labels(sim["ret"].to_numpy(), np.zeros(n), pos)["r1"]
        ok = np.isfinite(lab) & np.isfinite(ev["rv21_z"].to_numpy())
        Xs.append(ev[list(FEATURE_NAMES)].to_numpy()[ok])
        ys.append(lab[ok].astype(int))
        flag.append(np.full(int(ok.sum()), j))
    return {"X": np.vstack(Xs), "y": np.concatenate(ys), "regime": np.concatenate(flag)}


# ------------------------------------------------------------------------------------------------ market data / backtest
def market_data() -> tuple[pd.Series, pd.Series, pd.DatetimeIndex]:
    """Total market return and daily RF (decimal) from the pinned Fama-French factors (same construction as the tasks)."""
    from axiom.data import french

    f = french.daily_factors().dropna()
    ret = ((f["Mkt-RF"] + f["RF"]) / 100.0).rename("mkt")
    rf = (f["RF"] / 100.0).rename("rf")
    return ret, rf, ret.index


def daily_weights(index: pd.DatetimeIndex, dec_dates: list[str], targets: np.ndarray) -> pd.Series:
    """Target weight per day: the decision of date d is the target from the close of d on (held until the next decision)."""
    s = pd.Series(np.nan, index=index)
    pos = index.get_indexer(pd.DatetimeIndex(dec_dates))
    if (pos < 0).any():
        raise ValueError("decision date not in the market index")
    s.iloc[pos] = targets
    return s.ffill().fillna(0.0)


def run_strategy(ret: pd.Series, rf: pd.Series, weights: pd.Series, cost_bps: float, start: str, end: str) -> BT.BacktestResult:
    sl = slice(pd.Timestamp(start), pd.Timestamp(end))
    R, w = ret.loc[sl].to_frame(), weights.loc[sl]

    def fn(panel: pd.DataFrame) -> pd.DataFrame:  # precomputed past-only targets looked up by date (see module limits)
        return w.reindex(panel.index).to_frame("mkt")

    return BT.run_backtest(R, fn, rf=rf.loc[sl].to_numpy(), costs=BT.CostModel(cost_bps),
                           constraints=BT.Constraints(allow_short=False, max_leverage=1.0))


def drawdown_episodes(ret: pd.Series, min_depth: float = 0.10) -> list[dict]:
    """Drawdown episodes of a buy-and-hold curve DERIVED by rule: peak -> trough -> recovery, kept if depth >= ``min_depth``."""
    w = (1.0 + ret).cumprod()
    peak_v, peak_i = w.iloc[0], 0
    eps, cur = [], None
    vals, idx = w.to_numpy(), w.index
    for i in range(len(w)):
        if vals[i] >= peak_v:
            if cur is not None:
                cur["recovery"] = str(idx[i].date())
                eps.append(cur)
                cur = None
            peak_v, peak_i = vals[i], i
        else:
            dd = vals[i] / peak_v - 1.0
            if cur is None:
                cur = {"peak": str(idx[peak_i].date()), "trough": str(idx[i].date()), "depth": dd, "recovery": None}
            elif dd < cur["depth"]:
                cur["depth"], cur["trough"] = dd, str(idx[i].date())
    if cur is not None:
        eps.append(cur)
    return [e for e in eps if e["depth"] <= -min_depth]


def time_decision(pr: TaskPipeline, X: np.ndarray, states: list[dict], n: int = 200) -> dict:
    """Median/p95 microseconds of one full decision (engine forward + sets + gate + policy) for a single evidence row."""
    pol = make_policy(pr.payoff)
    ts = []
    for i in range(n):
        j = i % len(X)
        t0 = time.perf_counter()
        pre = pr.prepare(X[j : j + 1])
        pol.decide(pre["P"][0], states[j], 0.5, bool(pre["answer"][0]), pr.gate)
        ts.append((time.perf_counter() - t0) * 1e6)
    return {"median_us": float(np.median(ts)), "p95_us": float(np.quantile(ts, 0.95))}


def state_dicts(X: np.ndarray) -> list[dict]:
    return [evidence_dict(pd.Series(dict(zip(FEATURE_NAMES, row, strict=True)))) for row in X]


__all__ = ["load_examples", "fit_logreg", "fit_arlo", "pretrain_encoder", "select_engine", "fit_gates", "TaskPipeline",
           "run_combined", "payoff_matrix", "make_policy", "tvt_targets", "gated_positions", "simulated_rows", "market_data",
           "daily_weights", "run_strategy", "drawdown_episodes", "state_dicts", "time_decision"]
