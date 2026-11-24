"""Phase 5 / decision engine, wave B: the Arlo head on frozen encoders + RHEN calibration/abstention (hybrid).

SYNTHETIC record (synthetic=True):  arlo_head_synthetic - S1 ``s1_regime`` (4-class choice, ID test + OOD test).
REAL-DATA record (synthetic=False): arlo_head_real      - R1 (noul), R2 (noul, near chance), R4 (3-class choice); data pinned by
                                                          SHA-256 via axiom.data (the decision JSONL are built from it, wave A).
R3 (5-level score) is not run: the head implements only Choice and Noul (as the original Arlo).

Backbones: B2 = google/bert_uncased_L-2_H-128_A-2 (frozen, text rendering of the evidence; study of 4 numeric renderings on r1 and
s1), B3 = own numeric-token transformer pretrained by masked-value prediction on TRAIN states only (then frozen).
Budget (full run, 2 torch threads): 3 seeds (0,1,2); head <= 30 epochs (patience 8, batch 128, AdamW 2e-3); B3 pretraining 1200 steps
per (domain, seed). Seeds are the ONLY source of spread reported (data splits are fixed); a few independent market episodes.
Hypotheses H2/H3/H6/H7/H8 are pre-registered in the docstring of ``axiom.decide.arlo_head`` and evaluated here with the same
criteria. Everything is scored with ``axiom.decide.baselines`` / ``axiom.decide.metrics`` on canonical-order probabilities.
Usage: PYTHONPATH=. python benchmarks/phase5_arlo_head.py [--quick]
"""

from __future__ import annotations

import argparse
import math
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from axiom.core.provenance import Provenance  # noqa: E402
from axiom.core.registry import load_run, record_run  # noqa: E402
from axiom.data.store import provenance_for  # noqa: E402
from axiom.decide import baselines as BL  # noqa: E402
from axiom.decide import encoders as EN  # noqa: E402
from axiom.decide import metrics as M  # noqa: E402
from axiom.decide import tasks as T  # noqa: E402
from axiom.decide.arlo_head import ArloConfig, ArloDecider, count_params, fit_head, softmax_np  # noqa: E402
from axiom.decide.hybrid import ArloHybrid, Tolerances  # noqa: E402

REAL = ("r1_vol_high_next_20d", "r2_drawdown_10pct_next_60d", "r4_stance")
CKPT_DIR = EN.CACHE_DIR / "arlo_ckpt"
ALPHA = 0.1
ECOUNT = {"head_trainings": 0, "encoder_pretrainings": 0}


def _t(msg, t0):
    print(f"  [{time.time() - t0:6.1f}s] {msg}", flush=True)


def _sub(ex: dict, n: int) -> dict:
    return {k: (v[:n] if isinstance(v, (list, np.ndarray)) else v) for k, v in ex.items()}


def load_all(task: str, quick: bool) -> dict:
    spec = T.TASKS[task]
    sizes = {"train": 320, "val": 160, "test": 160, "test_ood": 160}
    d = {s: EN.load_examples(task, s) for s in spec.splits}
    return {s: (_sub(e, sizes[s]) if quick else e) for s, e in d.items()}


# ------------------------------------------------------------------------------------------------ evaluation of one head
def _gate_confs(P, X, seed):
    return BL.gate_scores(P, X, np.random.default_rng(seed))


def _auroc_ci(sid, sood, seed, B, block=20):
    """AUROC of OOD (positive) vs ID for a list of scores (dict name -> (id_scores, ood_scores)); block bootstrap of the
    two samples independently; also the CI of the difference energy - msp."""
    rng = np.random.default_rng(seed)

    def draw(n):
        nb = math.ceil(n / block)
        st = rng.integers(0, n - block + 1, nb)
        return (st[:, None] + np.arange(block)[None, :]).ravel()[:n]

    def au(a, b):
        return M.auroc(np.concatenate([a, b]), np.r_[np.zeros(len(a), int), np.ones(len(b), int)])

    pt = {k: au(*v) for k, v in sid.items()}
    names = list(sid)
    dr = {k: [] for k in names}
    diff = []
    for _ in range(B):
        i, j = draw(len(sid[names[0]][0])), draw(len(sid[names[0]][1]))
        a = {k: au(v[0][i], v[1][j]) for k, v in sid.items()}
        for k in names:
            dr[k].append(a[k])
        diff.append(a["energy"] - a["msp_calibrated"])
    ci = {k: [float(np.quantile(dr[k], 0.025)), float(np.quantile(dr[k], 0.975))] for k in names}
    return {"auroc": pt, "ci": ci, "diff_energy_minus_msp": pt["energy"] - pt["msp_calibrated"],
            "diff_ci": [float(np.quantile(diff, 0.025)), float(np.quantile(diff, 0.975))]}


def _roc(score_id, score_ood, n=40):
    s = np.r_[score_id, score_ood]
    y = np.r_[np.zeros(len(score_id)), np.ones(len(score_ood))]
    th = np.unique(np.quantile(s, np.linspace(0, 1, n)))
    return {"fpr": [float(np.mean(score_id >= t)) for t in th], "tpr": [float(np.mean(score_ood >= t)) for t in th], "n": len(y)}


def evaluate(dec, F, ex, spec, task, seed, full, quick, sets_eval, tag=None):
    """Calibrate on val, score on every eval split with the baselines' functions; ``full``: the whole hybrid analysis."""
    binary = spec.primitive == "noul"
    step = 5 if spec.synthetic else T.STEP
    delay = max(1, math.ceil(spec.horizon / step))
    Bb = 40 if quick else 100
    hy = ArloHybrid(dec, Tolerances(alpha=ALPHA))
    status = hy.calibrate(F["val"], ex["val"]["y"])
    out = {"validated": status["validated"], "status": status, "temperature": hy.cal.temperature, "q": hy.cal.q, "splits": {}}
    P_val = hy.probs(hy.logits(F["val"]))
    for s in sets_eval:
        y, X = ex[s]["y"], ex[s]["X"]
        L = hy.logits(F[s])
        P, Pr = hy.probs(L), softmax_np(L)
        n = len(y)
        r = {"calibrated": BL.eval_stat(P, y, binary)(np.arange(n)), "raw": {k: v for k, v in BL.eval_stat(Pr, y, binary)(
            np.arange(n)).items() if k in ("log_loss", "ece", "brier", "accuracy")}, "n": n}
        if full:
            r["conformal"] = BL.conformal_eval(P_val, ex["val"]["y"], P, y, ALPHA, delay)
            Sr = hy.conformal_sets(P)
            Sm = M.split_conformal(P_val, ex["val"]["y"], P, ALPHA)["sets"]
            Sa = hy.adaptive_sets(P, y, delay)
            r["rhen"] = {"split_coverage": M.coverage_report(Sr, y)["coverage"], "split_mean_size": M.coverage_report(Sr, y)[
                "mean_size"], "split_equals_metrics": bool(np.array_equal(Sr, Sm)),
                "adaptive_coverage": M.coverage_report(Sa, y)["coverage"], "adaptive_mean_size": M.coverage_report(Sa, y)["mean_size"]}
            if seed == 0:
                r["reliability"] = BL.reliability(P, y, binary)
                r["alpha_sweep"] = {str(a): BL.conformal_eval(P_val, ex["val"]["y"], P, y, a, delay) for a in (0.05, 0.1, 0.2)}
            dec_out = hy.decide(F[s], allow_unvalidated=True)
            err = (P.argmax(1) != y).astype(float)
            ans = dec_out["verdict"] == "ANSWER"
            cov = float(ans.mean())
            gates = _gate_confs(P, X, seed)
            E = dec_out["energy"]
            if E is not None:
                gates["neg_energy"] = -E
            gates["conformal_size"] = -dec_out["sets"].sum(1) + 1e-3 * P.max(1)
            rc = {}
            for g, c in gates.items():
                rc[g] = {"aurc": M.aurc(c, err), "risk_at_hybrid_coverage": M.risk_at_coverage(c, err, cov) if cov > 0 else None}
                if seed == 0:
                    cv, rk = M.risk_coverage_curve(c, err)
                    sel = np.unique(np.linspace(0, len(cv) - 1, min(40, len(cv))).astype(int))
                    rc[g]["curve"] = {"coverage": cv[sel].round(4).tolist(), "risk": rk.round(4)[sel].tolist()}
            r["abstention"] = {"gates": rc, "overall_error": float(err.mean()),
                               "hybrid": {"coverage": cov, "risk": float(err[ans].mean()) if ans.any() else None,
                                          "abstain_rate": float(1 - cov), "reasons": _count_reasons(dec_out["reasons"])}}
            if seed == 0:
                r["ci"] = M.block_bootstrap(BL.eval_stat(P, y, binary), n, 20, Bb, 0)
            r["_msp"] = P.max(1)
            r["_L"] = L
        out["splits"][s] = r
    if full and spec.synthetic and "test_ood" in sets_eval:
        te, oo = out["splits"]["test"], out["splits"]["test_ood"]
        Eid = hy.energy(hy.logits(F["test"]))
        Eood = hy.energy(hy.logits(F["test_ood"]))
        mid, mood = te["_msp"], oo["_msp"]
        raw_id, raw_ood = softmax_np(te["_L"]).max(1), softmax_np(oo["_L"]).max(1)
        sid = {"energy": (Eid, Eood), "msp_calibrated": (-mid, -mood), "msp_raw": (-raw_id, -raw_ood)}
        out["ood"] = _auroc_ci(sid, None, seed, Bb if seed == 0 else 10)
        if seed != 0:
            out["ood"].pop("ci"), out["ood"].pop("diff_ci")
        if seed == 0:
            out["ood"]["roc"] = {"energy": _roc(Eid, Eood), "msp_calibrated": _roc(-mid, -mood)}
        # hybrid verdict behaviour on ID vs OOD
        out["ood"]["abstain_rate"] = {"test": te["abstention"]["hybrid"]["abstain_rate"], "test_ood": oo["abstention"]["hybrid"][
            "abstain_rate"]}
    for s in out["splits"].values():
        for k in ("_msp", "_L"):
            s.pop(k, None)
    out["_hybrid"] = hy
    return out


def _count_reasons(rs):
    c = {}
    for r in rs:
        for x in r:
            key = "free_energy" if x.startswith("free_energy") else "empty_conformal_set" if x.startswith("empty") else (
                "outside_hull" if x.startswith("query") else "other")
            c[key] = c.get(key, 0) + 1
    return c


# ------------------------------------------------------------------------------------------------ one configuration
def train_eval(task, ex, F, enc_name, seed, *, K=8, attn=True, bank=None, train_bank=False, full=False, quick=False, ckpt=None):
    spec = T.TASKS[task]
    binary = spec.primitive == "noul"
    hid = F["train"].query.shape[1]
    torch.manual_seed(seed)
    dec = ArloDecider(ArloConfig(hidden_size=hid, dim=64, slots=K, refine_steps=2, heads=4, pointer_rank=32,
                                 option_attention=attn), "binary" if binary else "choice", 2 if binary else len(spec.options),
                      bank, train_bank)
    hist = fit_head(dec, F["train"], ex["train"]["y"], F["val"], ex["val"]["y"], epochs=3 if quick else 30, seed=seed)
    ECOUNT["head_trainings"] += 1
    sets_eval = ("test", "test_ood") if "test_ood" in ex else ("test",)
    ev = evaluate(dec, F, ex, spec, task, seed, full, quick, sets_eval)
    hy = ev.pop("_hybrid")
    if ckpt is not None:
        CKPT_DIR.mkdir(parents=True, exist_ok=True)
        path = CKPT_DIR / f"{task}_{enc_name}_s{seed}.pt"
        hy.save(path)
        ev["checkpoint_reload_status_equal"] = bool(ArloHybrid.load(path).status == hy.status)
    ev.update({"seed": seed, "n_params": count_params(dec), "train_seconds": hist["train_seconds"], "epochs_run": hist["epochs_run"],
               "best_epoch": hist["best_epoch"], "train_loss": hist["train_loss"], "val_loss": hist["val_loss"]})
    return ev, dec


def agg_key(task, enc, render, K, attn):
    return f"{task}|{enc}|{render}|K{K}|{'attn' if attn else 'indep'}"


def run_task_all(task, quick, seeds, hf, b3_cache, t0, out):
    spec = T.TASKS[task]
    ex = load_all(task, quick)
    binary = spec.primitive == "noul"
    choice = not binary
    runs = out["runs"]
    # ---- B2: text renderings
    modes = EN.RENDER_MODES if (task in ("r1_vol_high_next_20d", "s1_regime") and not quick) else (
        ("raw", "rank") if (task in ("r1_vol_high_next_20d", "s1_regime") and quick) else ("raw",))
    bank = hf.encode_options(list(spec.options)) if choice else None
    for mode in modes:
        rend = EN.Renderer(mode, ex["train"]["X"], ex["train"]["question"])
        F = {s: hf.features([rend.render(x) for x in e["X"]], e["opt_ids"]) for s, e in ex.items()}
        _t(f"{task} B2 {mode}: features {tuple(F['train'].states.shape)}", t0)
        key = agg_key(task, "B2_bert_tiny", mode, 8, True)
        runs[key] = {"task": task, "encoder": "B2_bert_tiny", "render": mode, "K": 8, "option_attention": True, "seeds": []}
        for sd in seeds:
            ev, _ = train_eval(task, ex, F, f"B2{mode}", sd, bank=bank, full=(mode == "raw"), quick=quick, ckpt=(mode == "raw" and sd == 0))
            runs[key]["seeds"].append(ev)
        _t(f"{task} B2 {mode} done", t0)
        if mode == "raw" and task == "s1_regime":  # K / option-attention ablations on B2 as well (cheap)
            for K, attn in ((1, True), (8, False)):
                k2 = agg_key(task, "B2_bert_tiny", mode, K, attn)
                runs[k2] = {"task": task, "encoder": "B2_bert_tiny", "render": mode, "K": K, "option_attention": attn, "seeds": [
                    train_eval(task, ex, F, "x", sd, K=K, attn=attn, bank=bank, quick=quick)[0] for sd in seeds]}
        if mode == "raw":
            out["_latency_B2"][task] = {"F": {"test": F["test"].take([0])}, "bank": bank, "ex": ex, "rend": rend}
        else:
            del F
    # ---- B3: numeric encoder
    domain = "s1" if spec.synthetic else "real"
    key = agg_key(task, "B3_numeric", "tokens", 8, True)
    runs[key] = {"task": task, "encoder": "B3_numeric", "render": "tokens", "K": 8, "option_attention": True, "seeds": []}
    abl = [(1, True)] + ([(8, False)] if choice else [])
    for K, attn in abl:
        runs[agg_key(task, "B3_numeric", "tokens", K, attn)] = {"task": task, "encoder": "B3_numeric", "render": "tokens", "K": K,
                                                              "option_attention": attn, "seeds": []}
    for sd in seeds:
        enc = b3_cache(domain, sd)
        F = {s: enc.features(e["X"], e["opt_ids"]) for s, e in ex.items()}
        ev, dec = train_eval(task, ex, F, "B3", sd, train_bank=choice, full=True, quick=quick, ckpt=(sd == 0))
        runs[key]["seeds"].append(ev)
        if sd == 0:
            out["_latency_B3"][task] = {"enc": enc, "dec": dec, "ex": ex}
        for K, attn in abl:
            ev2, _ = train_eval(task, ex, F, "x", sd, K=K, attn=attn, train_bank=choice, quick=quick)
            runs[agg_key(task, "B3_numeric", "tokens", K, attn)]["seeds"].append(ev2)
    _t(f"{task} B3 + ablations done", t0)


# ------------------------------------------------------------------------------------------------ summaries
def _col(runs_key, split, metric, kind="calibrated"):
    return [s["splits"][split][kind][metric] for s in runs_key["seeds"]]


def paired(a_seeds, b_seeds, split="test", metric="log_loss"):
    """mean and SE of the per-seed difference (a - b) of RAW (uncalibrated) test metric; SE = sd/sqrt(n) (n small)."""
    d = np.array([x["splits"][split]["raw"][metric] - y["splits"][split]["raw"][metric] for x, y in zip(a_seeds, b_seeds, strict=True)])
    se = float(d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else None
    return {"mean": float(d.mean()), "se": se, "n": len(d), "per_seed": d.tolist(),
            "holds": bool(d.mean() > 0 and se is not None and d.mean() >= 2 * se)}


def latency(enc_kind, objs, spec, quick):
    """Median / p95 per-decision CPU latency (batch of 1, 2 threads, torch.no_grad)."""
    torch.set_num_threads(2)
    n_rep = 30 if quick else 200
    ex = objs["ex"]
    binary = spec.primitive == "noul"
    row = {"X": ex["test"]["X"][:1], "oid": None if ex["test"]["opt_ids"] is None else ex["test"]["opt_ids"][:1]}

    def timeit(fn):
        for _ in range(10):
            fn()
        ts = []
        for _ in range(n_rep):
            t = time.perf_counter()
            fn()
            ts.append((time.perf_counter() - t) * 1e3)
        return {"median_ms": float(np.median(ts)), "p95_ms": float(np.quantile(ts, 0.95))}

    out = {}
    with torch.no_grad():
        if enc_kind == "B3":
            enc, dec = objs["enc"], objs["dec"]
            dec.eval()
            f1 = enc.features(row["X"], row["oid"])
            out["head_only_cached"] = timeit(lambda: dec.logits(f1))
            out["end_to_end"] = timeit(lambda: softmax_np(dec.logits(enc.features(row["X"], row["oid"])).numpy()))
        else:
            F, rend = objs["F"], objs["rend"]
            hf = objs["hf"]
            dec = objs["dec"]
            dec.eval()
            f1 = F["test"].take([0])
            out["head_only_cached"] = timeit(lambda: dec.logits(f1))
            prefix = rend.render(row["X"][0])
            out["end_to_end_shared"] = timeit(lambda: softmax_np(dec.logits(hf.features([rend.render(row["X"][0])], row["oid"])).numpy()))
            if not binary:  # ARLO-02: shared (one prefix forward, cached option bank) vs prefix recomputed per option
                names = list(spec.options)
                texts = [prefix + " ; option " + n for n in names]
                out["naive_sequential_N_forwards"] = timeit(lambda: [hf.encode_texts([t]) for t in texts])
                out["naive_batched_prefix_recomputed"] = timeit(lambda: hf.encode_texts(texts))
                out["shared_prefix_once"] = timeit(lambda: hf.encode_texts([prefix]))
                ntok = [int(hf.tok(t, return_tensors="pt")["input_ids"].shape[1]) for t in texts]
                np_ = int(hf.tok(prefix, return_tensors="pt")["input_ids"].shape[1])
                out["tokens"] = {"naive": int(sum(ntok)), "shared": np_, "n_options": len(names)}
                out["speedup_shared_vs_sequential"] = out["naive_sequential_N_forwards"]["median_ms"] / out["shared_prefix_once"]["median_ms"]
                out["speedup_shared_vs_batched"] = out["naive_batched_prefix_recomputed"]["median_ms"] / out["shared_prefix_once"]["median_ms"]
    return out


def classical_latency(task, quick):
    tr, te = BL.load_task(task, "train", T.OUT_DIR), BL.load_task(task, "test", T.OUT_DIR)
    cols = list(np.where(np.isfinite(tr["X"]).any(0))[0])
    m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
    m.fit(tr["X"][:, cols], tr["y"])
    x = te["X"][:1, cols]
    for _ in range(10):
        m.predict_proba(x)
    ts = []
    for _ in range(50 if quick else 300):
        t = time.perf_counter()
        m.predict_proba(x)
        ts.append((time.perf_counter() - t) * 1e3)
    return {"logreg_predict_proba_median_ms": float(np.median(ts)), "logreg_params": int(m[-1].coef_.size + m[-1].intercept_.size)}


def baseline_reference(rec_name, task, splits):
    r = load_run(rec_name)
    t = r["metrics"]["tasks"][task] if "tasks" in r["metrics"] else r["metrics"]["task"]
    ref = {"record_run_id": r["run_id"], "models": {}, "gate_model": t["gate_model"], "n_train": t["n_train"]}
    for m, v in t["models"].items():
        ref["models"][m] = {s: {k: v[s][k] for k in v[s] if isinstance(v[s][k], dict) and "value" in v[s][k]} for s in splits}
        ref["models"][m]["conformal"] = {s: v[s]["conformal"] for s in splits}
    ref["abstention"] = {s: {g: {k: a for k, a in gv.items() if k in ("aurc",)} for g, gv in t["abstention"][s].items()
                             if isinstance(gv, dict)} for s in splits}
    ref["abstention_overall_error"] = {s: t["abstention"][s]["overall_error"] for s in splits}
    return ref


def run(quick: bool = False) -> list[dict]:
    torch.set_num_threads(2)
    t0 = time.time()
    seeds = [0] if quick else [0, 1, 2]
    hf = EN.HFEncoder()
    _t(f"HF encoder {hf.model_id}@{hf.revision[:10]} params {hf.n_params}", t0)
    pre_info = {}
    b3_store = {}

    def b3_cache(domain, seed):
        if (domain, seed) not in b3_store:
            if domain == "s1":
                X = load_all("s1_regime", quick)["train"]["X"]
            else:
                dd = {}
                for t in REAL:
                    e = load_all(t, quick)["train"]
                    dd.update({d: x for d, x in zip(e["dates"], e["X"], strict=True)})
                X = np.array([dd[k] for k in sorted(dd)])
            torch.manual_seed(seed)
            enc = EN.NumericTokenEncoder()
            pre_info[f"{domain}|{seed}"] = enc.pretrain(X, steps=60 if quick else 1200, seed=seed)
            pre_info[f"{domain}|{seed}"]["curve"] = pre_info[f"{domain}|{seed}"]["curve"][:: (1 if quick else 3)]
            ECOUNT["encoder_pretrainings"] += 1
            b3_store[(domain, seed)] = enc
            _t(f"B3 pretrain {domain} seed {seed}: masked mse {pre_info[f'{domain}|{seed}']['final_masked_mse']:.3f} vs "
               f"marginal {pre_info[f'{domain}|{seed}']['marginal_mse']:.3f}", t0)
        return b3_store[(domain, seed)]

    recs = {}
    for name, tasks in (("syn", ("s1_regime",)), ("real", REAL)):
        out = {"runs": {}, "_latency_B2": {}, "_latency_B3": {}}
        for task in tasks:
            run_task_all(task, quick, seeds, hf, b3_cache, t0, out)
        recs[name] = out
    # ---- latency + parameter table
    lat = {"syn": {}, "real": {}}
    for name, tasks in (("syn", ("s1_regime",)), ("real", ("r1_vol_high_next_20d", "r4_stance"))):
        for task in tasks:
            spec = T.TASKS[task]
            o3 = recs[name]["_latency_B3"][task]
            lat[name][task] = {"B3": latency("B3", o3, spec, quick), "classical": classical_latency(task, quick)}
            o2 = dict(recs[name]["_latency_B2"][task])
            o2["hf"] = hf
            # B2 head: retrain one raw-render head quickly for timing only? reuse the seed-0 checkpoint instead
            ck = ArloHybrid.load(CKPT_DIR / f"{task}_B2raw_s0.pt")
            o2["dec"] = ck.dec
            o2["ex"] = o2["ex"]
            lat[name][task]["B2"] = latency("B2", o2, spec, quick)
    # ---- bootstrap CIs of seed-0 test metrics are not recomputed here: point values + seed spread are reported
    ref_s = baseline_reference("decide_data_synthetic", "s1_regime", ("test", "test_ood"))
    ref_r = {t: baseline_reference("decide_data_real", t, ("test",)) for t in REAL}
    # logreg max-softmax OOD AUROC reference on S1
    tr, te, oo = (BL.load_task("s1_regime", s, T.OUT_DIR) for s in ("train", "test", "test_ood"))
    Pt, Po = BL.fit_predict("logreg", tr["X"], tr["y"], [te["X"], oo["X"]], 4)
    msp_logreg = M.auroc(np.r_[-Pt.max(1), -Po.max(1)], np.r_[np.zeros(len(Pt), int), np.ones(len(Po), int)])
    pre_clean = {k: v for k, v in pre_info.items()}
    out_recs = []
    total = {"head_trainings": ECOUNT["head_trainings"], "encoder_pretrainings": ECOUNT["encoder_pretrainings"]}
    common = {"quick": quick, "seeds": seeds, "alpha": ALPHA, "hf_model": hf.model_id, "hf_revision": hf.revision,
              "hf_params": hf.n_params, "b3": {"d": 64, "layers": 2, "heads": 4, "bins": 16, "pretrain_steps": 60 if quick else 1200,
                                               "mask_rate": 0.25}, "head": {"dim": 64, "slots": 8, "refine_steps": 2, "heads": 4,
                                                                           "pointer_rank": 32, "epochs": 3 if quick else 30,
                                                                           "patience": 8, "lr": 2e-3, "batch": 128},
              "tolerances": {"ece_max": 0.10, "cov_se_mult": 2.0, "alpha": ALPHA, "ood_fpr": 0.05},
              "render_modes": list(EN.RENDER_MODES), "torch_threads": 2,
              "budget_note": "3 seeds; head <= 30 epochs (patience 8); B3 pretraining 1200 steps per (domain, seed); ~8-10 min total",
              "configs_tried_total": total, "dropped_task": "r3_tail_risk_level (score primitive not implemented by the head)"}
    for name, rec_name, tasks, ref in (("syn", "arlo_head_synthetic", ("s1_regime",), {"s1_regime": ref_s}),
                                      ("real", "arlo_head_real", REAL, ref_r)):
        out = recs[name]
        runs = out["runs"]
        metrics = {"runs": runs, "baselines": ref, "latency": lat[name], "pretrain": {k: v for k, v in pre_clean.items() if (
            k.startswith("s1") if name == "syn" else k.startswith("real"))}, "ablations": {}, "n_param_table": {}}
        for task in tasks:
            k_main = agg_key(task, "B3_numeric", "tokens", 8, True)
            metrics["n_param_table"][task] = {"head_B3": runs[k_main]["seeds"][0]["n_params"],
                                              "head_B2": runs[agg_key(task, "B2_bert_tiny", "raw", 8, True)]["seeds"][0]["n_params"],
                                              "bert_tiny_frozen": hf.n_params,
                                              "b3_encoder_frozen": int(sum(p.numel() for p in recs[name]["_latency_B3"][task][
                                                  "enc"].parameters()))}
            if T.TASKS[task].primitive == "choice":
                metrics["ablations"][task] = {"option_attention_B3": paired(runs[agg_key(task, "B3_numeric", "tokens", 8, False)]["seeds"],
                                                                            runs[k_main]["seeds"])}
                if task == "s1_regime":
                    metrics["ablations"][task]["option_attention_B2"] = paired(
                        runs[agg_key(task, "B2_bert_tiny", "raw", 8, False)]["seeds"], runs[agg_key(task, "B2_bert_tiny", "raw", 8, True)]["seeds"])
            metrics["ablations"].setdefault(task, {})["slots_K1_vs_K8_B3"] = paired(runs[agg_key(task, "B3_numeric", "tokens", 1, True)]["seeds"],
                                                                                    runs[k_main]["seeds"])
            if task == "s1_regime":
                metrics["ablations"][task]["slots_K1_vs_K8_B2"] = paired(runs[agg_key(task, "B2_bert_tiny", "raw", 1, True)]["seeds"],
                                                                         runs[agg_key(task, "B2_bert_tiny", "raw", 8, True)]["seeds"])
        if name == "syn":
            metrics["msp_logreg_ood_auroc"] = msp_logreg
        cfg = dict(common, tasks=list(tasks), data_note=("S1 simulated markets (known truth); OOD = vol x2 + Student-t(3). Says nothing about "
                                                         "real markets.") if name == "syn" else (
            "REAL US market (French Mkt-RF+RF daily, 25 portfolios, FRED VIX/T10Y2Y/HY OAS lagged 1d); decisions 1991-2026, train<=2009, "
            "val 2010-2016, test 2017+, embargo = label horizon; overlapping labels and few independent crises; B2 weights are "
            "pretrained on TEXT (not market data) so carry no market leakage."))
        if name == "syn":
            prov = Provenance(synthetic=True, source="AXIOM Markov-switching volatility simulator (numpy) + Arlo head (torch)",
                              seed=0, note="seeds 0..2; S1 simulated: no statement about real markets")
        else:
            prov = provenance_for(list(T.REAL_DATASETS))
        for s in (out["_latency_B2"], out["_latency_B3"]):
            s.clear()
        out_recs.append(record_run(rec_name, cfg, _strip(metrics), prov))
    return out_recs


def _strip(o):
    if isinstance(o, dict):
        return {k: _strip(v) for k, v in o.items() if not k.startswith("_")}
    if isinstance(o, (list, tuple)):
        return [_strip(v) for v in o]
    return o


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    recs = run(a.quick)
    for r in recs:
        print(r["name"], r["run_id"])
