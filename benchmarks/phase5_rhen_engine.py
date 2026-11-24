"""Phase 5 / RHEN as a decision engine on finance decision tasks: first MEASURED evidence (module ``rhen_engine``).

RHEN (github.com/Kivitas/RHEN, MIT, submodule third_party/rhen @ db66a9d) is a non-autoregressive decision engine (one forward
pass over a packed state + typed questions; temperature calibration, conformal sets, Helmholtz free-energy OOD score,
geometric abstention gate). Its README says it ships no trained weights and that calibration / coverage / latency are
unmeasured. Here a TINY config (3.9M parameters, CPU) is trained FROM SCRATCH with RHEN's own Trainer on our JSONL decision
tasks, with a very thin compute budget (tens of optimiser steps), and compared with the classical baselines of
``axiom.decide.baselines`` using the same scoring functions on the same examples.

PRE-REGISTERED HYPOTHESES (written before any run; the report states which HOLD and which FAIL)
  H1  RHEN is competitive with the baselines on SELECTIVE risk (AURC of its own max-prob gate) rather than raw accuracy:
      (a) its seed-mean AURC lies inside the 95% block-bootstrap CI of the best classical baseline's AURC on >= 3 of the 5
      tasks; (b) its relative AURC gap to the best baseline is smaller than its relative error gap on >= 3 of 5 tasks.
      Holds only if both (a) and (b) hold.
  H2  RHEN's free energy and geometric (hull) gate detect OOD inputs (s1 test_ood vs test) better than max-softmax:
      holds if the seed-mean AUROC(free energy) > AUROC(max-softmax uncertainty), the paired block-bootstrap 95% CI of the
      difference excludes 0 IN EVERY SEED, AND AUROC(free energy) has CI lower bound > 0.5 in every seed. Reported
      separately for the hull distance.
  H3  Conformal sets calibrated on val reach nominal coverage (1 - alpha = 0.90) on the test split and on test_ood: holds if
      the block-bootstrap 95% CI of the empirical coverage reaches 0.90 (upper bound >= 0.90 and lower bound >= 0.85)
      on test; for test_ood the same criterion is applied to split and to adaptive conformal separately (the split
      guarantee needs exchangeability, which OOD breaks: failure of split + success of adaptive is the interesting case).
  H4  (numeric rendering; hypothesis, not a claim) bucketised or quantile-rank renderings help RHEN relative to raw digits;
      holds on a task if the best non-raw rendering beats raw by more than the larger seed SD in AUROC (r1) / accuracy (s1),
      and 'matches logistic' if its seed-mean is within 0.02 of the logreg baseline.
  H5  Typed JOINT evaluation of r1..r4 questions in one pass is more accurate (mean per-task log-loss, seed-mean) and more
      self-consistent (|P_r1(yes) - P_r3(level 4)|, which are nearly the same event) than separate single-question models
      trained with the same number of optimiser steps. NOTE the joint model sees up to 4 labels per forward pass.
  Also measured (no pre-registered direction): option-permutation sensitivity on choice tasks (RHEN's max-deviation test).

Budget (per training run, tiny preset): ``steps`` optimiser steps x batch 4 on CPU, 2 threads, early-stopped / selected on a
validation subset; evaluation on evenly spaced SUBSAMPLES of val/test (the same rows are used for every model). This is far
below what the architecture needs; the results measure a thin-budget, untuned RHEN, not RHEN's potential.
Real-data record: French daily factors + FRED (axiom.data, SHA-256 pinned); splits train <= 2009 / val 2010-2016 / test 2017+.
Synthetic record: S1 simulated Markov-switching volatility market (no statement about real markets).
Usage: PYTHONPATH=. python benchmarks/phase5_rhen_engine.py [--quick]
"""

from __future__ import annotations

import argparse
import math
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

REAL = ("r1_vol_high_next_20d", "r2_drawdown_10pct_next_60d", "r3_tail_risk_level", "r4_stance")
ALPHA = 0.1
SEEDS_FULL = (0, 1, 2)
LR = 2e-3
# pilot configurations run by the author BEFORE the benchmark (not recorded elsewhere): counted in config["configs_tried"]
PILOTS = ["toy x>0 100 steps lr 2e-3 (loss falls, acc 1.0)", "r1 raw 60 steps lr 1e-3", "s1 raw 100 steps lr 1e-3",
          "s1 raw 100 steps lr 4e-3", "s1 bins 100 steps lr 1e-3"]


def _t(msg, t0):
    print(f"  [{time.time() - t0:6.1f}s] {msg}", flush=True)


def _even(n_total: int, n: int) -> np.ndarray:
    return np.unique(np.linspace(0, n_total - 1, min(n, n_total)).astype(int))


def agg(vals) -> dict:
    v = np.array([x for x in vals if x is not None and np.isfinite(x)], float)
    if len(v) == 0:
        return {"mean": None, "sd": None, "min": None, "max": None, "values": []}
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "min": float(v.min()),
            "max": float(v.max()), "values": v.tolist()}


def _xy(lines):
    from axiom.decide.evidence import evidence_vector

    X = np.array([evidence_vector(ln["state"]) for ln in lines])
    return X


def _y(lines, task):
    spec = T.TASKS[task]
    return np.array([T.class_index(spec, ln["questions"][0]) for ln in lines], int)


def _train_cap(lines, cap):
    return lines if cap is None or len(lines) <= cap else [lines[i] for i in _even(len(lines), cap)]


# ------------------------------------------------------------------------------------------------ metrics helpers
def metrics_point_and_ci(P, y, binary, ordinal, B, block, seed):
    return M.block_bootstrap(BL.eval_stat(P, y, binary, ordinal), len(y), block, B, seed)


def extra_gate_rc(conf_by_gate: dict, err, block, B, seed, grid=(0.2, 0.4, 0.6, 0.8, 1.0)) -> dict:
    out = {}
    for g, conf in conf_by_gate.items():
        def stat(idx, conf=conf):
            d = {"aurc": M.aurc(conf[idx], err[idx])}
            for c in grid:
                d[f"risk@{c}"] = M.risk_at_coverage(conf[idx], err[idx], c)
            return d

        res = M.block_bootstrap(stat, len(err), block, B, seed)
        cov, risk = M.risk_coverage_curve(conf, err)
        sel = np.unique(np.linspace(0, len(cov) - 1, min(40, len(cov))).astype(int))
        res["curve"] = {"coverage": cov[sel].round(4).tolist(), "risk": risk[sel].round(4).tolist()}
        out[g] = res
    return out


def coverage_ci(sets, y, block, B, seed):
    hit = sets[np.arange(len(y)), y].astype(float)
    size = sets.sum(1).astype(float)
    return M.block_bootstrap(lambda i: {"coverage": float(hit[i].mean()), "mean_size": float(size[i].mean())}, len(y), block,
                             B, seed)


def conformal_block(P_cal, y_cal, P_te, y_te, delay, block, B, seed, gamma=0.02):
    base = BL.conformal_eval(P_cal, y_cal, P_te, y_te, ALPHA, delay, gamma)
    sc = M.split_conformal(P_cal, y_cal, P_te, ALPHA)
    base["split_ci"] = coverage_ci(sc["sets"], y_te, block, B, seed)
    ac = M.adaptive_conformal(P_te, y_te, M.nonconformity(P_cal, y_cal), ALPHA, gamma, delay)
    base["adaptive_ci"] = coverage_ci(ac["sets"], y_te, block, B, seed)
    return base


def temperature_scale(P_cal, y_cal, P_list):
    """RHEN's own temperature fit (rhen.research.calibration.fit_temperature) on val, applied to every P in the list."""
    with W.rhen_session():
        from rhen.research.calibration import apply_temperature, fit_temperature

        T_ = fit_temperature(P_cal.tolist(), y_cal.tolist())
        out = [np.array([apply_temperature(p, T_) for p in P]) for P in P_list]
    return float(T_), out


def two_sample_auroc_ci(s_id, s_ood, diff_other=None, block=10, B=200, seed=0):
    """AUROC(ood > id) of a score, with block-bootstrap CI (each sample resampled separately); optional paired
    difference against another score ``diff_other = (id, ood)`` using the same resamples."""
    rng = np.random.default_rng(seed)

    def au(a, b):
        y = np.r_[np.zeros(len(a)), np.ones(len(b))]
        return M.auroc(np.r_[a, b], y)

    def draw(n):
        bl = max(1, min(block, n))
        nb = math.ceil(n / bl)
        st = rng.integers(0, n - bl + 1, nb)
        return (st[:, None] + np.arange(bl)[None, :]).ravel()[:n]

    pt = au(s_id, s_ood)
    ds, dd = [], []
    for _ in range(B):
        i, j = draw(len(s_id)), draw(len(s_ood))
        a = au(s_id[i], s_ood[j])
        if a is None:
            continue
        ds.append(a)
        if diff_other is not None:
            b = au(diff_other[0][i], diff_other[1][j])
            dd.append(a - b)
    out = {"value": pt, "lo": float(np.quantile(ds, 0.025)), "hi": float(np.quantile(ds, 0.975))}
    if diff_other is not None:
        out["diff_vs_other"] = {"value": pt - au(*diff_other), "lo": float(np.quantile(dd, 0.025)),
                                "hi": float(np.quantile(dd, 0.975))}
    return out


def roc_curve(s_id, s_ood, n=60):
    th = np.unique(np.quantile(np.r_[s_id, s_ood], np.linspace(0, 1, n)))
    return {"fpr": [float((s_id >= t).mean()) for t in th], "tpr": [float((s_ood >= t).mean()) for t in th]}


def gate_rates(tr, val_preds, te_preds, ood_preds):
    """RHEN's GeometricAbstentionGate with its DEFAULT thresholds, and a val-calibrated variant (95th pct of val values)."""
    with W.rhen_session():
        from rhen.rhen import GeometricAbstentionGate

        g = GeometricAbstentionGate()
        out = {"default_thresholds": {"free_energy": g.free_energy_threshold, "hull": g.hull_distance_threshold}}
        for nm, pr in (("test", te_preds), ("test_ood", ood_preds)):
            fired = [
                g.evaluate(p.tolist(), float(fe), None, None, None).decision == "Abstain"
                for p, fe in zip(pr.P, pr.free_energy, strict=True)
            ]
            out[f"default_fe_only_abstain_rate_{nm}"] = float(np.mean(fired))
            out[f"default_hull_abstain_rate_{nm}"] = float(np.mean(pr.hull > g.hull_distance_threshold))
        thr_fe = float(np.quantile(val_preds.free_energy, 0.95))
        thr_h = float(np.quantile(val_preds.hull, 0.95))
        out["calibrated"] = {"fe_threshold": thr_fe, "hull_threshold": thr_h}
        for nm, pr in (("test", te_preds), ("test_ood", ood_preds)):
            out["calibrated"][f"fe_abstain_rate_{nm}"] = float(np.mean(pr.free_energy > thr_fe))
            out["calibrated"][f"hull_abstain_rate_{nm}"] = float(np.mean(pr.hull > thr_h))
    return out


# ------------------------------------------------------------------------------------------------ one task, all seeds
def run_task_seeds(task, tr_lines, va_cal, ev: dict, seeds, steps, bs, renderings, cfg_extra, B, block, delay, t0,
                   order_check=False, hull=False, val_sel=40, ood_key="test_ood", keep_models=False):
    """Train RHEN per seed and rendering; evaluate on each split in ``ev`` ({name: lines}); returns per-seed records."""
    spec = T.TASKS[task]
    binary, ordinal = spec.primitive == "noul", spec.primitive == "score"
    y_cal = _y(va_cal, task)
    y_ev = {s: _y(ls, task) for s, ls in ev.items()}
    runs, models = {}, {}
    for rend in renderings:
        runs[rend] = []
        for sd in seeds:
            cfg = W.RhenRunConfig(seed=sd, max_steps=steps, batch_size=bs, lr=LR, warmup_steps=max(1, steps // 12),
                                  eval_every=max(1, steps // 3), val_select_n=val_sel, rendering=rend)
            m = W.train(tr_lines, va_cal, cfg)
            pv = W.predict(m, va_cal, hull=hull)[task]
            r = {"seed": sd, "rendering": rend, "n_params": m.n_params, "train_seconds": m.train_seconds,
                 "best_step": m.best_step, "curve": m.curve, "splits": {}}
            r["temperature"] = temperature_scale(pv.P, y_cal, [])[0]
            preds = {}
            for s, ls in ev.items():
                p = W.predict(m, ls, hull=hull, order_check=order_check and s == "test", seed=sd)[task]
                preds[s] = p
                _, (Pc_t, Pt) = temperature_scale(pv.P, y_cal, [pv.P, p.P])
                d = {"metrics": metrics_point_and_ci(p.P, y_ev[s], binary, ordinal, B, block, sd),
                     "metrics_temp_scaled": {k: v["value"] for k, v in
                                             metrics_point_and_ci(Pt, y_ev[s], binary, ordinal, 20, block, sd).items()},
                     "reliability": BL.reliability(p.P, y_ev[s], binary),
                     "conformal": conformal_block(pv.P, y_cal, p.P, y_ev[s], delay, block, B, sd),
                     "conformal_temp": BL.conformal_eval(Pc_t, y_cal, Pt, y_ev[s], ALPHA, delay),
                     "mean_max_prob": float(p.P.max(1).mean()), "pred_class_rates": np.bincount(
                         p.P.argmax(1), minlength=p.P.shape[1]).tolist(),
                     "free_energy_mean": float(np.nanmean(p.free_energy))}
                if order_check and s == "test":
                    ok = np.isfinite(p.perm_tv)
                    d["permutation"] = {"n": int(ok.sum()), "mean_tv": float(p.perm_tv[ok].mean()) if ok.any() else None,
                                        "max_tv": float(p.perm_tv[ok].max()) if ok.any() else None,
                                        "argmax_flip_rate": float(p.perm_flip[ok].mean()) if ok.any() else None}
                r["splits"][s] = d
            r["_preds"] = preds
            r["_val"] = pv
            runs[rend].append(r)
            if keep_models and rend == "raw" and sd == seeds[0]:
                models["raw0"] = m
            _t(f"{task} {rend} seed {sd}: best step {m.best_step}/{steps}, test "
               f"{'auroc' if binary else 'acc'} "
               f"{r['splits']['test']['metrics']['auroc' if binary else 'accuracy']['value']:.3f}", t0)
    return runs, models


def summarize_runs(runs, task, ev_keys, baselines_ref=None):
    """Aggregate per-seed records (drops the private ``_`` arrays)."""
    spec = T.TASKS[task]
    binary = spec.primitive == "noul"
    keys = ["accuracy", "log_loss", "brier", "ece"] + (["auroc", "balanced_accuracy"] if binary else ["macro_f1", "auroc_ovr"])
    if spec.primitive == "score":
        keys.append("mae_levels")
    out = {}
    for rend, rs in runs.items():
        o = {"seeds": [r["seed"] for r in rs], "n_params": rs[0]["n_params"], "train_seconds": agg(
            [r["train_seconds"] for r in rs]), "best_step": [r["best_step"] for r in rs], "temperature": [
                r["temperature"] for r in rs], "curves": [r["curve"] for r in rs], "splits": {}}
        for s in ev_keys:
            sp = {"per_seed": [{k: v for k, v in r["splits"][s].items()} for r in rs]}
            sp["agg"] = {k: agg([r["splits"][s]["metrics"][k]["value"] for r in rs]) for k in keys}
            sp["agg_temp_scaled"] = {k: agg([r["splits"][s]["metrics_temp_scaled"].get(k) for r in rs]) for k in keys}
            o["splits"][s] = sp
        out[rend] = o
    return out


# ------------------------------------------------------------------------------------------------ synthetic record
def synthetic(quick: bool):
    t0 = time.time()
    steps, seeds = (6, (0, 1)) if quick else (50, SEEDS_FULL)
    caps = {"train": 80, "val": 16, "test": 16, "ood": 16} if quick else {"train": None, "val": 80, "test": 150, "ood": 150}
    B, block = (30, 5) if quick else (150, 8)
    task = "s1_regime"
    L = {s: T.read_jsonl(T.OUT_DIR / task / f"{s}.jsonl") for s in ("train", "val", "test", "test_ood")}
    tr = _train_cap(L["train"], caps["train"])
    va = [L["val"][i] for i in _even(len(L["val"]), caps["val"])]
    te = [L["test"][i] for i in _even(len(L["test"]), caps["test"])]
    ood = [L["test_ood"][i] for i in _even(len(L["test_ood"]), caps["ood"])]
    ev = {"test": te, "test_ood": ood}
    # ---- sanity: toy task (loss goes down, determinism)
    sanity = toy_sanity(quick, t0)
    # ---- main + rendering study
    rends = ("raw",) if quick else ("raw", "sig2", "bins", "qrank")
    runs, models = run_task_seeds(task, tr, va, ev, seeds, steps, 4, ("raw",), {}, B, block, 1, t0, order_check=True,
                                  hull=True, keep_models=True)
    rr, _ = run_task_seeds(task, tr, va, ev, seeds[:2], steps, 4, tuple(r for r in rends if r != "raw"), {}, B, block, 1, t0,
                           hull=False) if len(rends) > 1 else ({}, {})
    runs.update(rr)
    # ---- OOD detection (H2), seed by seed
    ood_res = []
    for r in runs["raw"]:
        pt, po = r["_preds"]["test"], r["_preds"]["test_ood"]
        unc_id, unc_od = 1 - pt.P.max(1), 1 - po.P.max(1)
        d = {"seed": r["seed"],
             "auroc_free_energy": two_sample_auroc_ci(pt.free_energy, po.free_energy, (unc_id, unc_od), block, B, r["seed"]),
             "auroc_max_softmax": two_sample_auroc_ci(unc_id, unc_od, None, block, B, r["seed"]),
             "auroc_hull": two_sample_auroc_ci(pt.hull, po.hull, (unc_id, unc_od), block, B, r["seed"]),
             "roc": {"free_energy": roc_curve(pt.free_energy, po.free_energy), "max_softmax": roc_curve(unc_id, unc_od),
                     "hull": roc_curve(pt.hull, po.hull)},
             "gate_rates": gate_rates(None, r["_val"], pt, po),
             "mean_free_energy": {"test": float(np.mean(pt.free_energy)), "test_ood": float(np.mean(po.free_energy))}}
        ood_res.append(d)
    # abstention on test (risk-coverage) per seed 0 with RHEN P and extra gates
    r0 = runs["raw"][0]
    abst = {}
    for s in ev:
        p = r0["_preds"][s]
        X = _xy(ev[s])
        d = BL.risk_coverage_ci(p.P, _y(ev[s], task), X, block, B, 0)
        err = (p.P.argmax(1) != _y(ev[s], task)).astype(float)
        d.update(extra_gate_rc({"neg_free_energy": -p.free_energy, "neg_hull": -p.hull}, err, block, B, 0))
        abst[s] = d
    # ---- baselines on identical rows
    Xtr, ytr = _xy(tr), _y(tr, task)
    Xva, yva = _xy(va), _y(va, task)
    base = baselines_block(task, Xtr, ytr, Xva, yva, {s: (_xy(ev[s]), _y(ev[s], task)) for s in ev}, 4, False, False, B, block, 1)
    # ---- latency (first seed model)
    lat = W.latency_profile(models["raw0"], L["test"], n_single=40 if not quick else 8, n_batch=30 if not quick else 5)
    # ---- long-budget run (does the thin budget explain the failure?)
    long_run = None
    if not quick:
        cfg = W.RhenRunConfig(seed=0, max_steps=240, batch_size=4, lr=LR, warmup_steps=20, eval_every=60, val_select_n=40)
        m = W.train(tr, va, cfg)
        p = W.predict(m, te)[task]
        long_run = {"steps": 240, "best_step": m.best_step, "curve": m.curve, "train_seconds": m.train_seconds,
                    "test": {k: v["value"] for k, v in metrics_point_and_ci(p.P, _y(te, task), False, False, 30, block, 0).items()}}
        _t(f"long run best step {m.best_step}, test acc {long_run['test']['accuracy']:.3f}", t0)
    summ = summarize_runs(runs, task, ["test", "test_ood"])
    perm = {"per_seed": [r["splits"]["test"]["permutation"] for r in runs["raw"]]}
    cfg = {"quick": quick, "task": task, "steps": steps, "batch_size": 4, "lr": LR, "seeds": list(seeds), "preset": "tiny",
           "renderings": list(rends), "rendering_seeds": list(seeds[:2]), "eval_rows": {"val_cal": len(va), "test": len(te),
                                                                                   "test_ood": len(ood)},
           "train_rows": len(tr), "bootstrap_B": B, "block": block, "alpha": ALPHA, "threads": 2, "device": "cpu",
           "rhen_commit": EXPECTED_COMMIT, "configs_tried": PILOTS, "n_trainings_benchmark": _count(runs) + (1 if long_run else 0),
           "wall_seconds": time.time() - t0,
           "budget_note": "thin budget by design (CPU shared); eval on evenly spaced subsamples; val subset used for selection "
                          "overlaps the calibration subset"}
    metrics = {"sanity": sanity, "rhen": summ, "baselines": base, "ood": ood_res, "abstention_seed0": abst,
               "permutation": perm, "latency": lat, "long_run": long_run}
    return record_run("rhen_engine_synthetic", cfg, metrics,
                      Provenance(synthetic=True, source="AXIOM S1 Markov-switching simulator (numpy) + RHEN tiny (torch, CPU)",
                                 seed=0, note="Simulated markets only; says nothing about real markets or about RHEN at scale."))


def _count(runs):
    return sum(len(v) for v in runs.values())


def toy_sanity(quick, t0):
    """Learnable toy (label = sign of one number): loss must fall, probabilities deterministic, canonical mapping right."""
    rng = np.random.default_rng(0)

    def toy(n, seed):
        r = np.random.default_rng(seed)
        out = []
        for i in range(n):
            x = round(float(r.choice([-1, 1]) * r.uniform(0.3, 1)), 1)
            out.append({"state": {"x": x}, "task": "r1_vol_high_next_20d", "split": "train", "id": f"toy-{i}",
                        "questions": [{"question": "Is x positive?", "options": ["Yes", "No"], "primitive": "noul",
                                       "label": bool(x > 0)}]})
        return out

    del rng
    tr_, va_, te_ = toy(400, 0), toy(100, 1), toy(150, 2)
    cfg = W.RhenRunConfig(seed=0, max_steps=12 if quick else 100, lr=LR, eval_every=4 if quick else 20, val_select_n=60)
    m = W.train(tr_, va_, cfg)
    p = W.predict(m, te_)["r1_vol_high_next_20d"]
    p2 = W.predict(m, te_)["r1_vol_high_next_20d"]
    m2 = W.train(tr_, va_, cfg)
    p3 = W.predict(m2, te_)["r1_vol_high_next_20d"]
    out = {"curve": m.curve, "n_params": m.n_params, "train_seconds": m.train_seconds, "test_accuracy": M.accuracy(
        p.y, p.P.argmax(1)), "test_log_loss": M.log_loss(p.P, p.y), "max_abs_diff_repeat_predict": float(np.abs(p.P - p2.P).max()),
           "max_abs_diff_retrain_same_seed": float(np.abs(p.P - p3.P).max()), "steps": cfg.max_steps}
    _t(f"toy sanity: acc {out['test_accuracy']:.3f}, retrain diff {out['max_abs_diff_retrain_same_seed']:.2g}", t0)
    return out


def baselines_block(task, Xtr, ytr, Xva, yva, evs: dict, k, binary, ordinal, B, block, delay):
    models = BL.MODELS
    Xs = [Xva] + [v[0] for v in evs.values()]
    probs = {m: dict(zip(["val"] + list(evs), BL.fit_predict(m, Xtr, ytr, Xs, k), strict=True)) for m in models}
    out = {"models": {}, "gates": {}}
    for m in models:
        out["models"][m] = {}
        for s, (_X, y) in evs.items():
            P = probs[m][s]
            r = metrics_point_and_ci(P, y, binary, ordinal, B, block, 0)
            r["reliability"] = BL.reliability(P, y, binary)
            r["conformal"] = conformal_block(probs[m]["val"], yva, P, y, delay, block, B, 0)
            out["models"][m][s] = r
    for m in ("logreg", "hgb"):
        out["gates"][m] = {s: BL.risk_coverage_ci(probs[m][s], y, X, block, B, 0) for s, (X, y) in evs.items()}
    return out


# ------------------------------------------------------------------------------------------------ real record
def _dates(lines):
    return [ln["date"] for ln in lines]


def build_joint(per_task: dict[str, list[dict]], split: str) -> tuple[list[dict], dict]:
    """Join the task lines of one split on ``date``; one line per date carrying up to 4 tagged questions."""
    by_date: dict[str, dict] = {}
    state_mismatch = 0
    for t in REAL:
        for ln in per_task[t]:
            e = by_date.setdefault(ln["date"], {"state": ln["state"], "questions": [], "date": ln["date"], "task": "joint",
                                                "split": split})
            if e["state"] != ln["state"]:
                state_mismatch += 1
            e["questions"].append(dict(ln["questions"][0], task=t))
    lines = [by_date[d] for d in sorted(by_date)]
    return lines, {"n_dates": len(lines), "state_mismatches": state_mismatch,
                   "questions_per_line": float(np.mean([len(x["questions"]) for x in lines]))}


def real(quick: bool):
    t0 = time.time()
    steps, seeds = (6, (0, 1)) if quick else (50, SEEDS_FULL)
    B, block = (30, 4) if quick else (150, 8)
    stride_te, stride_va = (50, 40) if quick else (4, 6)
    train_cap = 80 if quick else None
    L = {t: {s: T.read_jsonl(T.OUT_DIR / t / f"{s}.jsonl") for s in ("train", "val", "test")} for t in REAL}
    te_dates = sorted({d for t in REAL for d in _dates(L[t]["test"])})[::stride_te]
    va_dates = sorted({d for t in REAL for d in _dates(L[t]["val"])})[::stride_va]
    sel = lambda lines, ds: [ln for ln in lines if ln["date"] in ds]  # noqa: E731
    te_set, va_set = set(te_dates), set(va_dates)
    per = {}
    out_tasks, rhen_runs = {}, {}
    rend_tasks = ("r1_vol_high_next_20d",)
    for t in REAL:
        spec = T.TASKS[t]
        binary, ordinal = spec.primitive == "noul", spec.primitive == "score"
        k = 2 if binary else len(spec.options)
        tr = _train_cap(L[t]["train"], train_cap)
        va, te = sel(L[t]["val"], va_set), sel(L[t]["test"], te_set)
        delay = max(1, math.ceil(spec.horizon / (T.STEP * stride_te)))
        rends = ("raw",) if quick or t not in rend_tasks else ("raw", "sig2", "bins", "qrank")
        runs, _ = run_task_seeds(t, tr, va, {"test": te}, seeds, steps, 4, ("raw",), {}, B, block, delay, t0,
                                 order_check=(spec.primitive == "choice"), hull=False)
        if len(rends) > 1:
            rr, _ = run_task_seeds(t, tr, va, {"test": te}, seeds[:2], steps, 4, rends[1:], {}, B, block, delay, t0)
            runs.update(rr)
        rhen_runs[t] = runs
        Xtr, ytr, Xva, yva = _xy(tr), _y(tr, t), _xy(va), _y(va, t)
        Xte, yte = _xy(te), _y(te, t)
        base = baselines_block(t, Xtr, ytr, Xva, yva, {"test": (Xte, yte)}, k, binary, ordinal, B, block, delay)
        r0 = runs["raw"][0]["_preds"]["test"]
        abst = {}
        for rs in runs["raw"]:
            p = rs["_preds"]["test"]
            err = (p.P.argmax(1) != yte).astype(float)
            d = BL.risk_coverage_ci(p.P, yte, Xte, block, B, rs["seed"])
            d.update(extra_gate_rc({"neg_free_energy": -p.free_energy}, err, block, B, rs["seed"]))
            abst[rs["seed"]] = {g: {kk: vv for kk, vv in v.items() if kk != "curve" or rs["seed"] == seeds[0]}
                                for g, v in d.items() if isinstance(v, dict)}
            abst[rs["seed"]]["overall_error"] = float(err.mean())
        out_tasks[t] = {"n": {"train": len(tr), "val_cal": len(va), "test": len(te)}, "n_classes": k,
                        "test_class_counts": np.bincount(yte, minlength=k).tolist(), "rhen": summarize_runs(runs, t, ["test"]),
                        "baselines": base, "abstention": abst, "delay": delay, "free_energy_range": [
                            float(np.nanmin(r0.free_energy)), float(np.nanmax(r0.free_energy))]}
        per[t] = (tr, va, te)
        _t(f"{t} done", t0)
    # ---- joint (H5)
    jtr, jinfo_tr = build_joint({t: _train_cap(L[t]["train"], train_cap) for t in REAL}, "train")
    jva, _ = build_joint({t: sel(L[t]["val"], va_set) for t in REAL}, "val")
    jte, jinfo_te = build_joint({t: sel(L[t]["test"], te_set) for t in REAL}, "test")
    joint = {"info": {"train": jinfo_tr, "test": jinfo_te}, "seeds": {}}
    sep_preds = {t: {r["seed"]: r["_preds"]["test"] for r in rhen_runs[t]["raw"]} for t in REAL}
    cons = {"separate": [], "joint": []}
    jdates = _dates(jte)
    for sd in seeds:
        cfg = W.RhenRunConfig(seed=sd, max_steps=steps, batch_size=4, lr=LR, warmup_steps=max(1, steps // 12),
                              eval_every=max(1, steps // 3), val_select_n=40)
        m = W.train(jtr, jva, cfg)
        pj = W.predict(m, jte)
        res = {"train_seconds": m.train_seconds, "best_step": m.best_step, "curve": m.curve, "tasks": {}}
        for t in REAL:
            spec = T.TASKS[t]
            binary, ordinal = spec.primitive == "noul", spec.primitive == "score"
            y = pj[t].y
            mj = metrics_point_and_ci(pj[t].P, y, binary, ordinal, B, block, sd)
            res["tasks"][t] = {"joint": {k: v["value"] for k, v in mj.items()}, "separate": {k: v["value"] for k, v in
                               metrics_point_and_ci(sep_preds[t][sd].P, y, binary, ordinal, B, block, sd).items()}}
            if not np.array_equal(sep_preds[t][sd].y, y):
                raise RuntimeError("joint and separate evaluation rows differ")  # same dates, same order by construction
        # self-consistency between r1 (vol high next 20d) and r3 (level 4 = top quintile of the same quantity)
        rows1 = {jdates[r]: i for i, r in enumerate(pj[REAL[0]].rows)}
        rows3 = {jdates[r]: i for i, r in enumerate(pj[REAL[2]].rows)}
        common = sorted(set(rows1) & set(rows3))
        pj1 = np.array([pj[REAL[0]].P[rows1[d], 1] for d in common])
        pj3 = np.array([pj[REAL[2]].P[rows3[d], 4] for d in common])
        d1 = {d: i for i, d in enumerate(_dates(per[REAL[0]][2]))}
        d3 = {d: i for i, d in enumerate(_dates(per[REAL[2]][2]))}
        ps1 = np.array([sep_preds[REAL[0]][sd].P[d1[d], 1] for d in common])
        ps3 = np.array([sep_preds[REAL[2]][sd].P[d3[d], 4] for d in common])
        cons["joint"].append(float(np.mean(np.abs(pj1 - pj3))))
        cons["separate"].append(float(np.mean(np.abs(ps1 - ps3))))
        res["consistency_mean_abs_diff"] = {"joint": cons["joint"][-1], "separate": cons["separate"][-1], "n_pairs": len(common)}
        joint["seeds"][sd] = res
        _t(f"joint seed {sd}: best step {m.best_step}", t0)
    # label agreement of the two nearly-identical events on the test rows
    y1 = {ln["date"]: T.class_index(T.TASKS[REAL[0]], ln["questions"][0]) for ln in per[REAL[0]][2]}
    y3 = {ln["date"]: int(T.class_index(T.TASKS[REAL[2]], ln["questions"][0]) == 4) for ln in per[REAL[2]][2]}
    cm = sorted(set(y1) & set(y3))
    joint["r1_vs_r3_level4_label_agreement"] = float(np.mean([y1[d] == y3[d] for d in cm]))
    joint["consistency"] = {"joint": agg(cons["joint"]), "separate": agg(cons["separate"])}
    joint["agg"] = {t: {"joint": {k: agg([joint["seeds"][s]["tasks"][t]["joint"][k] for s in seeds]) for k in joint["seeds"][
        seeds[0]]["tasks"][t]["joint"]}, "separate": {k: agg([joint["seeds"][s]["tasks"][t]["separate"][k] for s in seeds])
                                                     for k in joint["seeds"][seeds[0]]["tasks"][t]["separate"]}} for t in REAL}
    # ---- latency of a joint call (4 questions in one pass)
    lat_j = None
    if not quick:
        lat_j = W.latency_profile(m, jte, n_single=30, n_batch=20)
    cfg = {"quick": quick, "steps": steps, "batch_size": 4, "lr": LR, "seeds": list(seeds), "preset": "tiny",
           "rendering_seeds": list(seeds[:2]), "stride_test": stride_te, "stride_val_cal": stride_va, "bootstrap_B": B,
           "block": block, "alpha": ALPHA, "threads": 2, "device": "cpu", "rhen_commit": EXPECTED_COMMIT,
           "split_first_days": list(T.SPLIT_DATES), "datasets": T.REAL_DATASETS, "configs_tried": PILOTS,
           "n_trainings_benchmark": sum(_count(r) for r in rhen_runs.values()) + len(seeds), "wall_seconds": time.time() - t0,
           "n_rows": {"test_dates": len(te_dates), "val_cal_dates": len(va_dates)},
           "sample_note": "decision dates every 3rd trading day from 1991; test = 2017+ (evenly spaced subsample by date); "
                          "label windows overlap (20/60/21 days) so the effective sample is far smaller than n; leakage: "
                          "evidence past-only (see decide_data_real), RHEN weights trained from scratch on train only; the "
                          "val subset used for selection overlaps the conformal calibration subset; few independent crises"}
    metrics = {"tasks": out_tasks, "joint": joint, "joint_latency": lat_j}
    note = ("US market daily 1926-2026; decisions 1991-2026; RHEN tiny trained from scratch (no pretrained weights, no "
            "contamination possible); thin budget, untuned; research, not investment advice.")
    return record_run("rhen_engine_real", cfg, metrics, provenance_for(T.REAL_DATASETS, note=note))


def run(quick: bool) -> list[dict]:
    t0 = time.time()
    for t in ("s1_regime", *REAL):
        if not (T.OUT_DIR / t / "train.jsonl").exists():
            raise FileNotFoundError("decision datasets missing: run T.generate_real() / T.generate_s1() first")
    recs = [synthetic(quick), real(quick)]
    _t("done", t0)
    return recs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    for r in run(args.quick):
        print(r["name"], r["run_id"])
