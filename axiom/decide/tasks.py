"""Typed decision tasks with ground truth, written as JSONL in RHEN's decision format.

Line schema (RHEN ``DecisionExample``; extra keys ``id``, ``date``, ``horizon_days`` are ignored by its loader)::

    {"state": {<named numbers, no text>}, "questions": [{"question": str, "options": [...],
     "primitive": "noul"|"choice"|"score", "label": bool|int|float}], "split": ..., "task": ..., "id": ..., "date": ...}

noul: options ["Yes", "No"], label bool. choice: options are the fixed class names SHUFFLED per example (seeded), label =
index of the true name in that example's options. score: options are the ordered level names (not shuffled), label float.

Families
  S1 (synthetic) ``s1_regime``            choice {calm, transition, stressed, crisis}: the latent regime of a Markov-switching
                                          volatility simulator with known truth; splits train/val/test (same law) and
                                          ``test_ood`` (vol levels x2, Student-t(3) innovations, unseen in training).
  R1 (real)  ``r1_vol_high_next_20d``     noul: is next-20-day market realised vol above its past-only trailing 80th percentile?
  R2 (real)  ``r2_drawdown_10pct_next_60d`` noul: does a 10% peak-to-trough drawdown (peak at or after today) occur within 60 days?
  R3 (real)  ``r3_tail_risk_level``       score 0..4: quintile bucket of next-20-day realised vol among the past 1250 days.
  R4 (real)  ``r4_stance``                choice {risk_on, neutral, risk_off}: ex-post best of 100% / 50% / 0% market by next-21-day
                                          realised mean-variance utility  w*mean(excess) - (A/2) w^2 var(r), A = 4 (daily units).
Real market = Kenneth French Mkt-RF + RF (daily, US). Decision dates: every ``STEP``-th trading day from 1991.
Splits are by date (train <= 2009, val 2010-2016, test 2017+) with an EMBARGO: decision dates whose label window reaches the
first day of the next split are dropped. Label windows overlap between neighbouring decision dates (autocorrelated labels).
The R4 label is noisy by construction (a realised 21-day mean has a huge standard error); R2 is rare and clustered in few crises.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..core.paths import data_dir
from .evidence import FEATURE_NAMES, MarketInputs, build_evidence, evidence_dict

STEP = 3
HIST = 1250  # trailing window for the past-only vol reference distribution
SPLIT_DATES = ("2010-01-01", "2017-01-01")  # first day of val / test
DECISION_START = "1991-01-01"
RISK_AVERSION = 4.0
STANCE_W = (1.0, 0.5, 0.0)
OUT_DIR = data_dir() / "decisions"
REAL_DATASETS = ["french_F-F_Research_Data_Factors_daily.zip", "french_25_Portfolios_5x5_Daily.zip", "fred_VIXCLS.csv",
                 "fred_T10Y2Y.csv", "fred_BAMLH0A0HYM2.csv"]


@dataclass(frozen=True)
class TaskSpec:
    name: str
    primitive: str
    question: str
    options: tuple[str, ...]  # canonical class names (choice: shuffled per example; score: ordered levels)
    horizon: int  # label horizon in trading days (embargo length)
    synthetic: bool
    splits: tuple[str, ...]


REGIMES = ("calm", "transition", "stressed", "crisis")
STANCES = ("risk_on (100% market)", "neutral (50% market, 50% cash)", "risk_off (100% cash)")
LEVELS = ("very low", "low", "moderate", "high", "extreme")
_RS = ("train", "val", "test")
TASKS = {
    "s1_regime": TaskSpec("s1_regime", "choice", "Which volatility regime is the market currently in?", REGIMES, 0, True,
                          ("train", "val", "test", "test_ood")),
    "r1_vol_high_next_20d": TaskSpec(
        "r1_vol_high_next_20d", "noul",
        "Will next-20-day realised market volatility exceed its trailing 80th percentile?", ("Yes", "No"), 20, False, _RS),
    "r2_drawdown_10pct_next_60d": TaskSpec(
        "r2_drawdown_10pct_next_60d", "noul",
        "Will the market suffer a 10% peak-to-trough drawdown within the next 60 trading days?", ("Yes", "No"), 60, False,
        _RS),
    "r3_tail_risk_level": TaskSpec(
        "r3_tail_risk_level", "score", "How high will next-20-day realised volatility be relative to its past history?",
        LEVELS, 20, False, _RS),
    "r4_stance": TaskSpec(
        "r4_stance", "choice", "Which equity stance will have the best realised mean-variance utility over the next 21 days?",
        STANCES, 21, False, _RS),
}


# ------------------------------------------------------------------------------------------------ writing
def _line(spec: TaskSpec, split: str, i: int, state: dict, label_name, date: str | None, rng: random.Random,
          label_idx: int | None = None) -> dict:
    if spec.primitive == "choice":
        opts = list(spec.options)
        rng.shuffle(opts)
        label = opts.index(label_name)
    elif spec.primitive == "noul":
        opts, label = list(spec.options), bool(label_name)
    else:
        opts, label = list(spec.options), float(label_idx)
    q = {"question": spec.question, "options": opts, "primitive": spec.primitive, "label": label}
    out = {"state": state, "questions": [q], "split": split, "task": spec.name, "id": f"{spec.name}-{split}-{i}",
           "horizon_days": spec.horizon}
    if date:
        out["date"] = date
    return out


def write_jsonl(lines: list[dict], path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for ln in lines:
            fh.write(json.dumps(ln, sort_keys=True) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(x) for x in fh if x.strip()]


# ------------------------------------------------------------------------------------------------ real labels
def realised_vol20(ret: np.ndarray) -> np.ndarray:
    """v20[s] = annualised vol (%) over days s-19..s (NaN before s = 19); uses data up to s only."""
    return pd.Series(ret).rolling(20).std().to_numpy() * np.sqrt(252) * 100


def real_labels(ret: np.ndarray, rf: np.ndarray, positions: np.ndarray) -> dict:
    """Labels for the four real tasks at decision positions (NaN/-1 where the future window is incomplete).

    ``ret`` total market return (decimal), ``rf`` daily risk-free (decimal). All reference distributions are past-only."""
    n = len(ret)
    v20 = realised_vol20(ret)
    lw = np.concatenate([[0.0], np.cumsum(np.log1p(ret))])  # lw[i+1] log wealth after day i
    w = np.exp(lw)
    out = {k: np.full(len(positions), np.nan) for k in ("r1", "r2", "r3", "r4")}
    for j, p in enumerate(positions):
        p = int(p)
        past = v20[max(0, p - HIST + 1) : p + 1]
        past = past[np.isfinite(past)]
        if p + 20 < n:
            fut = v20[p + 20]
            out["r1"][j] = float(fut > np.quantile(past, 0.8))
            out["r3"][j] = float(min(4, int(np.floor(np.mean(past < fut) * 5))))
        if p + 60 < n:
            seg = w[p + 1 : p + 62]  # wealth after day p (today) ... p+60
            dd = seg / np.maximum.accumulate(seg) - 1.0
            out["r2"][j] = float(dd.min() <= -0.10)
        if p + 21 < n:
            x = ret[p + 1 : p + 22]
            ex = x - rf[p + 1 : p + 22]
            var = float(np.var(x, ddof=1))
            u = [wt * float(ex.mean()) - 0.5 * RISK_AVERSION * wt * wt * var for wt in STANCE_W]
            out["r4"][j] = float(np.argmax(u))
    return out


def real_inputs() -> tuple[MarketInputs, np.ndarray, list[str]]:
    from axiom.data import fred, french

    f = french.daily_factors().dropna()
    ret = ((f["Mkt-RF"] + f["RF"]) / 100.0).rename("mkt")
    rf = (f["RF"] / 100.0).to_numpy()
    panel = french.daily_table("25_Portfolios_5x5_Daily") / 100.0
    inp = MarketInputs(ret=ret, panel=panel, vix=fred.series("VIXCLS"), term_spread=fred.series("T10Y2Y"),
                       hy_spread=fred.series("BAMLH0A0HYM2"))
    return inp, rf, list(REAL_DATASETS)


def split_positions(index: pd.DatetimeIndex, positions: np.ndarray, horizon: int) -> dict[str, np.ndarray]:
    """Boolean masks by split with an embargo of ``horizon`` trading days before each split boundary."""
    b1 = int(index.searchsorted(pd.Timestamp(SPLIT_DATES[0])))
    b2 = int(index.searchsorted(pd.Timestamp(SPLIT_DATES[1])))
    return {
        "train": positions + horizon < b1,
        "val": (positions >= b1) & (positions + horizon < b2),
        "test": positions >= b2,
    }


def generate_real(out_dir: Path = OUT_DIR, step: int = STEP) -> dict:
    inp, rf, ds = real_inputs()
    idx = inp.ret.index
    start = int(idx.searchsorted(pd.Timestamp(DECISION_START)))
    positions = np.arange(start, len(idx), step)
    ev, diag = build_evidence(inp, positions)
    labs = real_labels(inp.ret.to_numpy(), rf, positions)
    key = {"r1_vol_high_next_20d": "r1", "r2_drawdown_10pct_next_60d": "r2", "r3_tail_risk_level": "r3", "r4_stance": "r4"}
    info = {"diagnostics": diag, "datasets": ds, "step": step, "files": {}, "label_series": {}}
    for task, k in key.items():
        spec = TASKS[task]
        y = labs[k]
        ok = np.isfinite(y)
        masks = split_positions(idx, positions, spec.horizon)
        info["label_series"][task] = {"dates": [str(d.date()) for d in ev.index[ok]], "label": y[ok].tolist()}
        for split in spec.splits:
            m = masks[split] & ok & np.isfinite(ev["rv21_z"].to_numpy())
            rng = random.Random(f"{task}/{split}")
            lines = []
            for i, j in enumerate(np.where(m)[0]):
                state = evidence_dict(ev.iloc[j])
                yy = y[j]
                if spec.primitive == "noul":
                    ln = _line(spec, split, i, state, bool(yy), str(ev.index[j].date()), rng)
                elif spec.primitive == "score":
                    ln = _line(spec, split, i, state, None, str(ev.index[j].date()), rng, label_idx=int(yy))
                else:
                    ln = _line(spec, split, i, state, spec.options[int(yy)], str(ev.index[j].date()), rng)
                lines.append(ln)
            path = out_dir / task / f"{split}.jsonl"
            sha = write_jsonl(lines, path)
            labs_split = np.array([_label_of(ln) for ln in lines])
            info["files"][f"{task}/{split}"] = {
                "path": path.relative_to(out_dir).as_posix(), "sha256": sha, "n": len(lines), "label_rate": _rate(spec, labs_split),
                "first_date": lines[0]["date"] if lines else None, "last_date": lines[-1]["date"] if lines else None}
    return info


def _label_of(ln: dict) -> float:
    return float(class_index(TASKS[ln["task"]], ln["questions"][0]))


def _rate(spec: TaskSpec, labs: np.ndarray):
    if len(labs) == 0:
        return None
    if spec.primitive == "noul":
        return float(labs.mean())
    k = len(spec.options)
    return [float(np.mean(labs == c)) for c in range(k)]


# ------------------------------------------------------------------------------------------------ synthetic S1
S1_VOL = np.array([0.08, 0.16, 0.30, 0.55])  # annualised vol per regime (train law)
S1_DRIFT = np.array([0.0004, 0.0, -0.0004, -0.0015])  # daily drift per regime
S1_P = np.array([
    [0.985, 0.012, 0.003, 0.000],
    [0.015, 0.960, 0.022, 0.003],
    [0.004, 0.025, 0.960, 0.011],
    [0.000, 0.012, 0.040, 0.948],
])
S1_BETAS = np.linspace(0.6, 1.4, 12)


def simulate_regime_market(n: int, rng: np.random.Generator, ood: bool = False, burn: int = 300) -> dict:
    """Markov-switching vol market: factor f_t = mu_s + sigma_s z_t, panel r_it = beta_i f_t + 0.01 e_it.

    OOD: vols x2 and Student-t(3) innovations rescaled to unit variance (both outside the training law)."""
    N = n + burn
    s = np.empty(N, int)
    s[0] = rng.choice(4)
    cum = np.cumsum(S1_P, axis=1)
    u = rng.random(N)
    for t in range(1, N):
        s[t] = min(int(np.searchsorted(cum[s[t - 1]], u[t])), 3)
    vol = S1_VOL * (2.0 if ood else 1.0) / np.sqrt(252)
    z = rng.standard_t(3, N) / np.sqrt(3.0) if ood else rng.standard_normal(N)
    f = S1_DRIFT[s] + vol[s] * z
    eps = rng.standard_normal((N, len(S1_BETAS))) * 0.01
    panel = f[:, None] * S1_BETAS[None, :] + eps
    sl = slice(burn, N)
    idx = pd.bdate_range("2000-01-03", periods=n)
    return {"ret": pd.Series(f[sl], index=idx), "panel": pd.DataFrame(panel[sl], index=idx), "regime": s[sl]}


def generate_s1(out_dir: Path = OUT_DIR, sizes: dict | None = None, seed: int = 11, step: int = 5, start: int = 800,
                refit_every: int = 500, fit_cap: int = 2500) -> dict:
    sizes = sizes or {"train": 3000, "val": 800, "test": 800, "test_ood": 800}
    spec = TASKS["s1_regime"]
    info = {"files": {}, "diagnostics": {}, "step": step, "seed": seed}
    for si, split in enumerate(spec.splits):
        rng = np.random.default_rng([seed, si])
        n = start + sizes[split] * step + 1
        sim = simulate_regime_market(n, rng, ood=(split == "test_ood"))
        positions = np.arange(start, n, step)[: sizes[split]]
        ev, diag = build_evidence(MarketInputs(ret=sim["ret"], panel=sim["panel"]), positions, refit_every, 500, fit_cap)
        lrng = random.Random(f"s1/{split}")
        lines = [
            _line(spec, split, i, evidence_dict(ev.iloc[i]), REGIMES[int(sim["regime"][p])], None, lrng)
            for i, p in enumerate(positions)
        ]
        path = out_dir / "s1_regime" / f"{split}.jsonl"
        sha = write_jsonl(lines, path)
        lab = np.array([_label_of(ln) for ln in lines])
        info["files"][f"s1_regime/{split}"] = {"path": path.relative_to(out_dir).as_posix(), "sha256": sha, "n": len(lines), "label_rate": _rate(spec, lab)}
        info["diagnostics"][split] = diag
    return info


def class_index(spec: TaskSpec, q: dict) -> int:
    """Canonical class index of a question's label (choice: look up the option name; noul: yes=1; score: round)."""
    if spec.primitive == "choice":
        return spec.options.index(q["options"][q["label"]])
    if spec.primitive == "noul":
        return int(bool(q["label"]))
    return int(round(float(q["label"])))


__all__ = ["TASKS", "TaskSpec", "FEATURE_NAMES", "generate_real", "generate_s1", "class_index", "read_jsonl"]
