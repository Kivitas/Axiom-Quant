"""Phase 5 / decision-engine inputs: typed decision tasks (synthetic + real), baselines, calibration, abstention.

SYNTHETIC record (synthetic=True):
  decide_data_synthetic - S1 ``s1_regime``: latent-regime classification from simulated Markov-switching volatility paths
                          with known truth; ID test and OOD test (vol x2, Student-t(3) noise); baselines, conformal, gates.
REAL-DATA record (synthetic=False; axiom.data only, pinned by SHA-256):
  decide_data_real      - R1 vol_high_next_20d, R2 drawdown_10pct_next_60d, R3 tail_risk_level (0-4), R4 stance;
                          French daily market factors + 25 portfolios, FRED VIXCLS / T10Y2Y / BAMLH0A0HYM2.

Datasets are written to data/decisions/<task>/<split>.jsonl (RHEN decision format; gitignored) and their SHA-256 / sizes /
label rates are recorded. Real splits are by date (train <= 2009, val 2010-2016, test 2017-) with an embargo equal to the
label horizon. Leakage: evidence at t uses data <= t (prefix-invariance is tested and re-checked on the real series
here); labels use the following 20/60/21 days; FRED series are lagged one day. Research, not investment advice.
Usage: PYTHONPATH=. python benchmarks/phase5_decide_data.py [--quick]
"""

from __future__ import annotations

import argparse
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from axiom.core.provenance import Provenance  # noqa: E402
from axiom.core.registry import record_run  # noqa: E402
from axiom.data.store import provenance_for  # noqa: E402
from axiom.decide import baselines as BL  # noqa: E402
from axiom.decide import evidence as EV  # noqa: E402
from axiom.decide import tasks as T  # noqa: E402

REAL_TASKS = ("r1_vol_high_next_20d", "r2_drawdown_10pct_next_60d", "r3_tail_risk_level", "r4_stance")


def _t(msg, t0):
    print(f"  [{time.time() - t0:6.1f}s] {msg}", flush=True)


def _confusion(task, split, root, model="logreg"):
    tr, te = BL.load_task(task, "train", root), BL.load_task(task, split, root)
    k = tr["n_classes"]
    P = BL.fit_predict(model, tr["X"], tr["y"], [te["X"]], k)[0]
    C = np.zeros((k, k), int)
    for a, b in zip(te["y"], P.argmax(1), strict=True):
        C[a, b] += 1
    return C.tolist()


def synthetic(quick: bool, out_root) -> dict:
    t0 = time.time()
    sizes = {"train": 600, "val": 200, "test": 200, "test_ood": 200} if quick else {
        "train": 3000, "val": 800, "test": 1000, "test_ood": 1000}
    seed = 11
    info = T.generate_s1(out_root, sizes, seed=seed)
    _t("S1 written", t0)
    B = 60 if quick else 300
    res = BL.run_task("s1_regime", ("test", "test_ood"), root=out_root, B=B, block=20, step=info["step"])
    _t("S1 baselines", t0)
    res["confusion_logreg"] = {s: _confusion("s1_regime", s, out_root) for s in ("test", "test_ood")}
    res["confusion_relative_logit"] = {s: _confusion("s1_regime", s, out_root, "relative_logit") for s in ("test", "test_ood")}
    cfg = {"quick": quick, "sizes": sizes, "seed": seed, "step_days": info["step"], "regimes": list(T.REGIMES),
           "vol_annual": T.S1_VOL.tolist(), "ood": "vol x2, Student-t(3) innovations rescaled to unit variance",
           "transition_matrix": T.S1_P.tolist(), "bootstrap_B": B, "block": 20, "alpha": 0.1,
           "refit_every": 500, "fit_cap": 2500}
    metrics = {"datasets": info["files"], "diagnostics": info["diagnostics"], "task": res}
    note = "S1 simulated markets: say nothing about real markets. Decision label = latent regime at the decision date."
    return record_run("decide_data_synthetic", cfg, metrics,
                      Provenance(synthetic=True, source="AXIOM Markov-switching volatility simulator (numpy)", seed=seed,
                                 note=note))


def leakage_check() -> dict:
    """Rebuild real evidence with ALL data after 2012-12-31 replaced by noise; evidence on/before that date must not move."""
    inp, _, _ = T.real_inputs()
    idx = inp.ret.index
    cut = int(idx.searchsorted(pd.Timestamp("2012-12-31"), side="right")) - 1
    pos = np.arange(int(idx.searchsorted(pd.Timestamp("2005-01-01"))), len(idx), 37)
    a, _ = EV.build_evidence(inp, pos)
    rng = np.random.default_rng(0)
    ret = inp.ret.copy()
    ret.iloc[cut + 1 :] = rng.normal(0, 0.05, len(ret) - cut - 1)
    panel = inp.panel.copy()
    panel.iloc[panel.index.searchsorted(idx[cut + 1]) :] = rng.normal(0, 0.05, panel.iloc[panel.index.searchsorted(
        idx[cut + 1]) :].shape)
    alt = {}
    for nm in ("vix", "term_spread", "hy_spread"):
        s = getattr(inp, nm).copy()
        s[s.index > idx[cut]] = 123.0
        alt[nm] = s
    b, _ = EV.build_evidence(EV.MarketInputs(ret, panel, **alt), pos)
    keep = pos <= cut
    d = np.abs(a.to_numpy()[keep] - b.to_numpy()[keep])
    return {"cut_date": str(idx[cut].date()), "n_checked": int(keep.sum()), "max_abs_diff": float(np.nanmax(d)),
            "nan_pattern_equal": bool(np.array_equal(np.isnan(a.to_numpy()[keep]), np.isnan(b.to_numpy()[keep]))),
            "changed_after_cut": bool(np.nanmax(np.abs(a.to_numpy()[~keep] - b.to_numpy()[~keep])) > 0)}


def real(quick: bool, out_root) -> dict:
    t0 = time.time()
    info = T.generate_real(out_root)
    _t("real datasets written", t0)
    leak = leakage_check()
    _t(f"leakage check max diff {leak['max_abs_diff']}", t0)
    B = 60 if quick else 300
    tasks = {t: BL.run_task(t, ("test",), root=out_root, B=B, block=20, step=info["step"]) for t in REAL_TASKS}
    _t("real baselines", t0)
    # label rates by calendar year (for the label-rate figure) and by split
    yearly = {}
    for t, ls in info["label_series"].items():
        d = pd.Series(ls["label"], index=pd.to_datetime(ls["dates"]))
        if T.TASKS[t].primitive == "score":
            d = (d >= 3).astype(float)  # share of levels 3-4 (high / extreme)
        elif T.TASKS[t].primitive == "choice":
            d = (d == 2).astype(float)  # share of risk_off
        g = d.groupby(d.index.year).mean()
        yearly[t] = {"years": [int(y) for y in g.index], "rate": g.round(4).tolist()}
    cfg = {"quick": quick, "step_days": info["step"], "split_first_days": list(T.SPLIT_DATES),
           "decision_start": T.DECISION_START, "sample_end": "2026-09-30 (French) / 2026-11 (FRED)", "history_days": T.HIST,
           "risk_aversion": T.RISK_AVERSION, "stance_weights": list(T.STANCE_W), "horizons": {t: T.TASKS[t].horizon
                                                                                          for t in REAL_TASKS},
           "garch": {"kind": "gjr", "dist": "normal", "refit_every": 250, "fit_cap": 5000, "first_fit": 500},
           "bootstrap_B": B, "block": 20, "alpha": 0.1, "datasets": info["datasets"],
           "yearly_rate_definitions": {"r1": "yes-rate", "r2": "yes-rate", "r3": "share of levels 3-4", "r4": "share risk_off"}}
    metrics = {"datasets": info["files"], "diagnostics": info["diagnostics"], "leakage_check": leak, "tasks": tasks,
               "yearly_rate": yearly}
    note = ("US market (Mkt-RF+RF) daily 1926-2026, decisions 1991-2026; leakage: evidence past-only (tested), labels forward "
            "20/60/21 days with embargo; few independent crises; VIX/T10Y2Y lagged 1 day; USREC not used.")
    return record_run("decide_data_real", cfg, metrics, provenance_for(T.REAL_DATASETS, note=note))


def run(quick: bool) -> list[dict]:
    root = T.OUT_DIR / ("quick" if quick else "")
    t0 = time.time()
    recs = [synthetic(quick, root), real(quick, root)]
    _t("done", t0)
    return recs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    for r in run(args.quick):
        print(r["name"], r["run_id"])
