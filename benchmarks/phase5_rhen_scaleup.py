"""Phase 5 / RHEN scale-up follow-up (module ``rhen_engine``): is the thin-budget failure budget, or pipeline / task?

Stages (one bounded run, ~25 min wall cap on 2 shared CPU threads; DEVIATIONS from the request, forced by that cap and by
a measured cost of ~0.04-0.12 s per training example-pass: batch 8 instead of 16 and far fewer steps than 1500 / 4000):
  (a) CAPABILITY FRONTIER on synthetic numeric diagnostics (JSONL, synthetic=True): sign(x), sign(x1+x2), 4-class argmax
      of 4 numbers, noisy logistic label from a linear combination of 4 features; 150 steps x batch 8, 1 seed;
      test accuracy vs the Bayes-optimal accuracy computed from the known generator.
  (b) SCALE LADDER on s1_regime (synthetic record) and r1_vol_high_next_20d (real record): learning-rate pilot
      (lr in {1e-3, 3e-3}, 100 steps, chosen on val log-loss), then ONE long run (300 steps x batch 8, 1 seed; NOT the
      requested {500, 1500, 4000} x 16 and NOT 2 seeds) at the best lr, with train-loss / val-log-loss curves; test rows up to
      200 (S1 test_ood 150); compared with logreg and majority on the same rows.
  (c) If the long run beats majority (log-loss below majority by > 0.02 AND AUROC > 0.6 (binary) / accuracy > majority + 0.05),
      H1 (AURC vs vol gates), H2 (OOD AUROC of free energy / hull vs max-softmax, S1 only) and H3 (conformal) are
      re-evaluated; otherwise two testable causes are probed: a SHORTER state with a single informative feature
      (rv21 for S1, rv21_z for R1: tests state length / digit tokenisation) and the learning-rate pilot above.
Everything uses the same scoring code as phase5_rhen_engine. Untested: RHEN at scale or pretrained.
Usage: PYTHONPATH=. python benchmarks/phase5_rhen_scaleup.py [--quick]
"""

from __future__ import annotations

import argparse
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(2)

from axiom.core.provenance import Provenance  # noqa: E402
from axiom.core.registry import record_run  # noqa: E402
from axiom.data.store import provenance_for  # noqa: E402
from axiom.decide import baselines as BL  # noqa: E402
from axiom.decide import metrics as M  # noqa: E402
from axiom.decide import rhen_wrapper as W  # noqa: E402
from axiom.decide import tasks as T  # noqa: E402
from axiom.decide.rhen_import import EXPECTED_COMMIT  # noqa: E402
from benchmarks import phase5_rhen_engine as E  # noqa: E402

WALL_CAP = 25 * 60
BS = 8


def _t(msg, t0):
    print(f"  [{time.time() - t0:6.1f}s] {msg}", flush=True)


# ------------------------------------------------------------------------------------------------ (a) diagnostics
def _register(name: str, prim: str, options: tuple):
    T.TASKS[name] = T.TaskSpec(name, prim, f"diagnostic {name}", options, 0, True, ("train", "val", "test"))


def make_diag(kind: str, n: int, seed: int):
    """Lines + Bayes info for a diagnostic task. Numbers are rounded to 2 decimals (what the model reads)."""
    r = np.random.default_rng([seed, ("sign_x", "sign_sum2", "argmax4", "noisy_logit4").index(kind)])
    names = ("x1", "x2", "x3", "x4")
    k = {"sign_x": 1, "sign_sum2": 2, "argmax4": 4, "noisy_logit4": 4}[kind]
    X = np.round(r.normal(0, 1, (n, k)), 2)
    w = np.array([1.5, -1.0, 0.8, 0.5])
    p1 = None
    if kind == "sign_x":
        y = (X[:, 0] > 0).astype(int)
    elif kind == "sign_sum2":
        y = (X[:, 0] + X[:, 1] > 0).astype(int)
    elif kind == "argmax4":
        y = X.argmax(1)
    else:
        p1 = 1 / (1 + np.exp(-(X @ w)))
        y = (r.random(n) < p1).astype(int)
    lines = []
    prim = "choice" if kind == "argmax4" else "noul"
    for i in range(n):
        st = {names[j]: float(X[i, j]) for j in range(k)}
        if prim == "choice":
            opts = list(names)
            r.shuffle(opts)
            q = {"question": "Which number is the largest?", "options": opts, "primitive": "choice",
                 "label": opts.index(names[int(y[i])])}
        else:
            q = {"question": "Is the label positive?", "options": ["Yes", "No"], "primitive": "noul", "label": bool(y[i])}
        lines.append({"state": st, "task": f"diag_{kind}", "split": "x", "id": f"{kind}-{i}", "questions": [q]})
    return lines, y, p1


def frontier(quick: bool, t0):
    rows = []
    steps = 6 if quick else 150
    ntr, nte = (60, 20) if quick else (2000, 300)
    for kind in ("sign_x", "sign_sum2", "argmax4", "noisy_logit4"):
        if time.time() - t0 > 0.35 * WALL_CAP:
            rows.append({"task": kind, "skipped": "wall-clock cap"})
            continue
        spec = ("choice", ("x1", "x2", "x3", "x4")) if kind == "argmax4" else ("noul", ("Yes", "No"))
        _register(f"diag_{kind}", *spec)
        tr, ytr, _ = make_diag(kind, ntr, 1)
        va, _, _ = make_diag(kind, 60, 2)
        te, yte, p1 = make_diag(kind, nte, 3)
        cfg = W.RhenRunConfig(seed=0, max_steps=steps, batch_size=BS, lr=2e-3, warmup_steps=max(1, steps // 12),
                              eval_every=max(1, steps // 3), val_select_n=40)
        m = W.train(tr, va, cfg)
        p = W.predict(m, te)[f"diag_{kind}"]
        k = p.P.shape[1]
        maj = float(np.bincount(ytr, minlength=k).max() / len(ytr))
        row = {"task": kind, "steps": steps, "batch": BS, "n_train": ntr, "n_test": nte, "train_seconds": m.train_seconds,
               "curve": m.curve, "test_accuracy": M.accuracy(p.y, p.P.argmax(1)), "test_log_loss": M.log_loss(p.P, p.y),
               "majority_accuracy": maj, "majority_log_loss": M.log_loss(np.tile(np.bincount(ytr, minlength=k) / len(ytr),
                                                                                (nte, 1)), p.y)}
        if p1 is not None:
            bay = np.where(p1 > 0.5, 1, 0)
            row["bayes_accuracy_empirical"] = float((bay == yte).mean())
            row["bayes_accuracy_expected"] = float(np.maximum(p1, 1 - p1).mean())
            row["bayes_log_loss"] = float(-np.mean(np.where(yte == 1, np.log(p1), np.log(1 - p1))))
        else:
            row["bayes_accuracy_empirical"] = row["bayes_accuracy_expected"] = 1.0
            row["bayes_log_loss"] = 0.0
        rows.append(row)
        _t(f"frontier {kind}: acc {row['test_accuracy']:.3f} (Bayes {row['bayes_accuracy_expected']:.3f}, majority {maj:.3f})", t0)
    return rows


# ------------------------------------------------------------------------------------------------ (b) ladder
def _eval(m, task, te, ood, va, B, block):
    spec = T.TASKS[task]
    binary = spec.primitive == "noul"
    pv = W.predict(m, va, hull=True)[task]
    out = {"val": pv}
    for nm, ls in (("test", te), ("test_ood", ood)):
        if ls:
            out[nm] = W.predict(m, ls, hull=True)[task]
    return out, binary


def ladder(task, tr, va, te, ood, quick, t0, cap_time, restrict_key=None):
    spec = T.TASKS[task]
    binary = spec.primitive == "noul"
    B, block = (30, 5) if quick else (150, 8)
    pilot_steps, long_steps = (4, 8) if quick else (100, 300)
    res = {"task": task, "batch": BS, "pilot_steps": pilot_steps, "long_steps": long_steps, "pilots": []}
    best = None
    for lr in (1e-3, 3e-3):
        cfg = W.RhenRunConfig(seed=0, max_steps=pilot_steps, batch_size=BS, lr=lr, warmup_steps=max(1, pilot_steps // 10),
                              eval_every=max(1, pilot_steps // 2), val_select_n=40)
        m = W.train(tr, va, cfg)
        v = min(c["val_ll"] for c in m.curve)
        res["pilots"].append({"lr": lr, "curve": m.curve, "best_val_ll": v, "train_seconds": m.train_seconds})
        if best is None or v < best[0]:
            best = (v, lr)
        _t(f"{task} pilot lr {lr}: val ll {v:.4f}", t0)
    res["best_lr"] = best[1]
    if time.time() - t0 > cap_time:
        res["skipped_long"] = "wall-clock cap"
        return res, None
    cfg = W.RhenRunConfig(seed=0, max_steps=long_steps, batch_size=BS, lr=best[1], warmup_steps=max(1, long_steps // 10),
                          eval_every=max(1, long_steps // 4), val_select_n=40)
    m = W.train(tr, va, cfg)
    ev, _ = _eval(m, task, te, ood, va, B, block)
    y = {s: E._y(ls, task) for s, ls in (("test", te), ("test_ood", ood)) if ls}
    y_va = E._y(va, task)
    k = ev["test"].P.shape[1]
    delay = 1
    res["long"] = {"curve": m.curve, "best_step": m.best_step, "train_seconds": m.train_seconds, "n_params": m.n_params,
                   "n_test": len(te), "metrics": {s: {kk: v["value"] for kk, v in E.metrics_point_and_ci(
                       ev[s].P, y[s], binary, False, B, block, 0).items()} for s in y},
                   "pred_class_rates": np.bincount(ev["test"].P.argmax(1), minlength=k).tolist()}
    Xtr, ytr, Xva = E._xy(tr), E._y(tr, task), E._xy(va)
    evs = {"test": (E._xy(te), y["test"])}
    base = E.baselines_block(task, Xtr, ytr, Xva, y_va, evs, k, binary, False, B, block, delay)
    res["baselines"] = {m_: {kk: v for kk, v in base["models"][m_]["test"].items() if kk in (
        "accuracy", "log_loss", "auroc", "brier", "ece")} for m_ in ("majority", "logreg", "rvz_logit")}
    lm = res["long"]["metrics"]["test"]
    maj = base["models"]["majority"]["test"]
    gain_ll = maj["log_loss"]["value"] - lm["log_loss"]
    if binary:
        learned = gain_ll > 0.02 and lm["auroc"] > 0.6
    else:
        learned = gain_ll > 0.02 and lm["accuracy"] > maj["accuracy"]["value"] + 0.05
    res["learned_beyond_majority"] = bool(learned or os.environ.get("RHEN_FORCE_H"))
    res["_ev"] = ev
    res["_ctx"] = (y, y_va, evs, base, k, B, block)
    return res, m


def hypotheses(res, task, te, ood, va):
    """H1 / H2 / H3 re-evaluation (only called when the model learned something)."""
    ev = res["_ev"]
    y, y_va, evs, base, k, B, block = res["_ctx"]
    p, pv = ev["test"], ev["val"]
    out = {}
    err = (p.P.argmax(1) != y["test"]).astype(float)
    X = evs["test"][0]
    d = BL.risk_coverage_ci(p.P, y["test"], X, block, B, 0)
    d.update(E.extra_gate_rc({"neg_free_energy": -p.free_energy, "neg_hull": -p.hull}, err, block, B, 0))
    out["abstention"] = {g: {kk: vv for kk, vv in v.items()} for g, v in d.items() if isinstance(v, dict)}
    out["abstention"]["overall_error"] = float(err.mean())
    out["baseline_gates"] = {m_: BL.risk_coverage_ci(
        base_p, y["test"], X, block, B, 0) for m_, base_p in {"logreg": BL.fit_predict(
            "logreg", E._xy(tr_cache[task]), E._y(tr_cache[task], task), [X], k)[0]}.items()}
    out["conformal"] = {"test": E.conformal_block(pv.P, y_va, p.P, y["test"], 1, block, B, 0)}
    if "test_ood" in ev:
        po = ev["test_ood"]
        unc_i, unc_o = 1 - p.P.max(1), 1 - po.P.max(1)
        out["ood"] = {"auroc_free_energy": E.two_sample_auroc_ci(p.free_energy, po.free_energy, (unc_i, unc_o), block, B, 0),
                      "auroc_max_softmax": E.two_sample_auroc_ci(unc_i, unc_o, None, block, B, 0),
                      "auroc_hull": E.two_sample_auroc_ci(p.hull, po.hull, (unc_i, unc_o), block, B, 0)}
        out["conformal"]["test_ood"] = E.conformal_block(pv.P, y_va, po.P, y["test_ood"], 1, block, B, 0)
    return out


tr_cache: dict = {}


def cause_probe(task, key, tr, va, te, quick, t0):
    """Single-feature state (short, digits of one informative number): does a shorter state help? 150 steps x batch 8."""
    keep = lambda ls: [dict(ln, state={key: ln["state"][key]}) for ln in ls]  # noqa: E731
    steps = 6 if quick else 150
    cfg = W.RhenRunConfig(seed=0, max_steps=steps, batch_size=BS, lr=2e-3, warmup_steps=max(1, steps // 10),
                          eval_every=max(1, steps // 3), val_select_n=40)
    m = W.train(keep(tr), keep(va), cfg)
    p = W.predict(m, keep(te))[task]
    binary = T.TASKS[task].primitive == "noul"
    mt = {kk: v["value"] for kk, v in E.metrics_point_and_ci(p.P, p.y, binary, False, 30, 8, 0).items()}
    _t(f"{task} single-feature '{key}': ll {mt['log_loss']:.3f}", t0)
    return {"feature": key, "steps": steps, "curve": m.curve, "test": mt, "train_seconds": m.train_seconds}


def _split(task, quick):
    L = {s: T.read_jsonl(T.OUT_DIR / task / f"{s}.jsonl") for s in ("train", "val", "test", "test_ood")
         if (T.OUT_DIR / task / f"{s}.jsonl").exists()}
    n_te = 20 if quick else 200
    tr = E._train_cap(L["train"], 60 if quick else None)
    va = [L["val"][i] for i in E._even(len(L["val"]), 16 if quick else 80)]
    te = [L["test"][i] for i in E._even(len(L["test"]), n_te)]
    ood = [L["test_ood"][i] for i in E._even(len(L["test_ood"]), 15 if quick else 150)] if "test_ood" in L else []
    return tr, va, te, ood


def run(quick: bool) -> list[dict]:
    t0 = time.time()
    fr = frontier(quick, t0)
    recs = []
    out = {}
    for task in ("s1_regime", "r1_vol_high_next_20d"):
        tr, va, te, ood = _split(task, quick)
        tr_cache[task] = tr
        res, m = ladder(task, tr, va, te, ood, quick, t0, WALL_CAP * (0.62 if task == "s1_regime" else 0.9))
        if res.get("learned_beyond_majority"):
            res["hypotheses"] = hypotheses(res, task, te, ood, va)
        elif "long" in res and time.time() - t0 < WALL_CAP * 0.95:
            res["cause_single_feature"] = cause_probe(task, "rv21" if task == "s1_regime" else "rv21_z", tr, va, te, quick, t0)
        for kk in ("_ev", "_ctx"):
            res.pop(kk, None)
        out[task] = res
    cfg = {"quick": quick, "batch": BS, "wall_cap_seconds": WALL_CAP, "threads": 2, "rhen_commit": EXPECTED_COMMIT,
           "wall_seconds": time.time() - t0,
           "deviations": "batch 8 (not 16); frontier 150 steps (not 1500); long run 300 steps (not 500/1500/4000), 1 seed (not 2); "
                         "forced by ~0.04-0.12 s per training example-pass and the ~25 min cap"}
    syn = record_run("rhen_scaleup_synthetic", cfg, {"frontier": fr, "s1": out["s1_regime"]},
                     Provenance(synthetic=True, source="AXIOM diagnostics + S1 simulator (numpy) + RHEN tiny (torch, CPU)", seed=0,
                                note="Simulated data only."))
    real = record_run("rhen_scaleup_real", cfg, {"r1": out["r1_vol_high_next_20d"]},
                      provenance_for(T.REAL_DATASETS, note="RHEN tiny scale-up on R1, single seed, 300 steps; research only."))
    recs += [syn, real]
    _t("done", t0)
    return recs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    for r in run(ap.parse_args().quick):
        print(r["name"], r["run_id"])
