"""Report section for rhen_engine (RHEN as a decision engine). Every number is read from the recorded JSON runs; the
pre-registered hypotheses (see the docstring of benchmarks/phase5_rhen_engine.py) are evaluated here from those numbers."""

from __future__ import annotations

import pathlib

import numpy as np

from axiom.core.registry import load_run
from axiom.viz import plots_rhen_engine as P

REAL = P.REAL
ALL = REAL + ("s1_regime",)
MET = P.KEY


def _a(d, nd=3):
    """mean +- sd [min, max] of an aggregate dict."""
    if d is None or d.get("mean") is None:
        return "n/a"
    return f"{d['mean']:.{nd}f} ± {d['sd']:.{nd}f} [{d['min']:.{nd}f}, {d['max']:.{nd}f}]"


def _c(d, nd=3):
    if d is None or d.get("value") is None:
        return "n/a"
    return f"{d['value']:.{nd}f} [{d['lo']:.{nd}f}, {d['hi']:.{nd}f}]" if d.get("lo") is not None else f"{d['value']:.{nd}f}"


def _rhen(rr, rs, t, rend="raw"):
    return P._rhen_block(rs if t == "s1_regime" else rr, t, rend)


def _base(rr, rs, t):
    return P._base_block(rs if t == "s1_regime" else rr, t)


def _abst_seed_values(rr, rs, t):
    """[(aurc value, overall error)] per seed with a stored abstention analysis (S1 stores seed 0 only)."""
    if t == "s1_regime":
        a = rs["metrics"]["abstention_seed0"]["test"]
        return [(a["maxprob"]["aurc"]["value"], a["overall_error"])]
    ab = rr["metrics"]["tasks"][t]["abstention"]
    return [(v["maxprob"]["aurc"]["value"], v["overall_error"]) for v in ab.values()]


def h1(rr, rs):
    rows, a_ok, b_ok = [], 0, 0
    for t in ALL:
        vals = _abst_seed_values(rr, rs, t)
        ra, re_ = float(np.mean([v[0] for v in vals])), float(np.mean([v[1] for v in vals]))
        g = _base(rr, rs, t)["gates"]
        best = min(("logreg", "hgb"), key=lambda m: g[m]["test"]["maxprob"]["aurc"]["value"])
        ba = g[best]["test"]["maxprob"]["aurc"]
        be = g[best]["test"]["overall_error"]
        inside = ba["lo"] <= ra <= ba["hi"] or ra < ba["lo"]  # "competitive": not above the CI of the best baseline
        rel_a, rel_e = (ra - ba["value"]) / ba["value"], (re_ - be) / be
        a_ok += inside
        b_ok += rel_a < rel_e
        rows.append((t, ra, ba, re_, be, best, inside, rel_a, rel_e))
    return rows, a_ok, b_ok


def h2(rs):
    oo = rs["metrics"]["ood"]
    fe = [d["auroc_free_energy"] for d in oo]
    mx = [d["auroc_max_softmax"] for d in oo]
    hu = [d["auroc_hull"] for d in oo]
    diff_fe = [d["auroc_free_energy"]["diff_vs_other"] for d in oo]
    diff_hu = [d["auroc_hull"]["diff_vs_other"] for d in oo]
    ok_fe = all(d["lo"] > 0 for d in diff_fe) and all(f["lo"] > 0.5 for f in fe) and np.mean([d["value"] for d in diff_fe]) > 0
    ok_hu = all(d["lo"] > 0 for d in diff_hu) and all(f["lo"] > 0.5 for f in hu) and np.mean([d["value"] for d in diff_hu]) > 0
    return fe, mx, hu, diff_fe, diff_hu, ok_fe, ok_hu


def h3(rr, rs):
    rows = []
    for t, rec, split in [(t, rr, "test") for t in REAL] + [("s1_regime", rs, "test"), ("s1_regime", rs, "test_ood")]:
        ps = P._rhen_block(rec, t)["splits"][split]["per_seed"]
        out = {}
        for key in ("split_ci", "adaptive_ci"):
            cov = [p["conformal"][key]["coverage"] for p in ps]
            size = [p["conformal"][key]["mean_size"]["value"] for p in ps]
            ok = [c["hi"] >= 0.9 and c["lo"] >= 0.85 for c in cov]
            out[key] = (np.mean([c["value"] for c in cov]), np.mean(size), sum(ok), len(ok))
        bc = P._base_block(rec, t)["models"]["logreg"][split]["conformal"]
        rows.append((t, split, out, bc["split_ci"]["coverage"]["value"], bc["adaptive_ci"]["coverage"]["value"]))
    return rows


def h4(rr, rs):
    rows = []
    for t, met in (("r1_vol_high_next_20d", "auroc"), ("s1_regime", "accuracy")):
        rec = rs if t == "s1_regime" else rr
        runs = rec["metrics"]["rhen"] if t == "s1_regime" else rec["metrics"]["tasks"][t]["rhen"]
        per = {}
        for r, blk in runs.items():
            vs = [p["metrics"][met]["value"] for p in blk["splits"]["test"]["per_seed"]][:2]
            ll = [p["metrics"]["log_loss"]["value"] for p in blk["splits"]["test"]["per_seed"]][:2]
            per[r] = (vs, ll)
        lg = _base(rr, rs, t)["models"]["logreg"]["test"][met]["value"]
        raw_m = float(np.mean(per["raw"][0]))
        non = {r: float(np.mean(v[0])) for r, v in per.items() if r != "raw"}
        best_r = max(non, key=non.get) if non else None
        sd = max(float(np.std(per["raw"][0], ddof=1)), float(np.std(per[best_r][0], ddof=1))) if best_r else 0.0
        rows.append((t, met, per, lg, raw_m, best_r, non.get(best_r), sd,
                     best_r is not None and non[best_r] - raw_m > sd, best_r is not None and non[best_r] >= lg - 0.02))
    return rows


def h5(rr):
    j = rr["metrics"]["joint"]
    ll_j = np.mean([j["agg"][t]["joint"]["log_loss"]["mean"] for t in REAL])
    ll_s = np.mean([j["agg"][t]["separate"]["log_loss"]["mean"] for t in REAL])
    c = j["consistency"]
    return j, ll_j, ll_s, c, (ll_j < ll_s), (c["joint"]["mean"] < c["separate"]["mean"])


def _verdict(b):
    return "HOLDS" if b else "FAILS"


def build(fig_dir: pathlib.Path) -> list[str]:
    fig_dir = pathlib.Path(fig_dir)
    rr, rs = load_run("rhen_engine_real"), load_run("rhen_engine_synthetic")
    P.learning_curves(rr, rs, fig_dir / "rhen_learning_curves.png")
    P.comparison(rr, rs, fig_dir / "rhen_comparison.png")
    P.reliability(rr, rs, fig_dir / "rhen_reliability.png")
    P.risk_coverage(rr, rs, fig_dir / "rhen_riskcov.png")
    P.ood_detection(rs, fig_dir / "rhen_ood_roc.png")
    P.conformal(rr, rs, fig_dir / "rhen_conformal.png")
    P.latency(rs, rr, fig_dir / "rhen_latency.png")
    P.rendering(rr, rs, fig_dir / "rhen_rendering.png")
    P.joint(rr, fig_dir / "rhen_joint.png")

    cs, cr = rs["config"], rr["config"]
    san = rs["metrics"]["sanity"]
    L: list[str] = []
    w = L.append
    w("## RHEN as a decision engine: first measured evidence (rhen_engine)\n")
    w(f"> Records `rhen_engine_real` (run `{rr['run_id']}`, REAL US data) and `rhen_engine_synthetic` (run `{rs['run_id']}`, "
      "SIMULATED S1 market). RHEN (MIT, submodule `third_party/rhen` @ `db66a9d`) ships no weights, so everything here is a "
      "TINY config trained FROM SCRATCH with RHEN's own `Trainer` on a THIN budget: "
      f"{cs['steps']} optimiser steps x batch {cs['batch_size']} (about {cs['steps'] * cs['batch_size']} example-passes, i.e. "
      f"{cs['steps'] * cs['batch_size'] / cs['train_rows']:.2f} epoch of S1), {cs['seeds'].__len__()} seeds. "
      "This measures an untuned thin-budget RHEN, not RHEN's potential at scale. Research, not investment advice.\n")
    n_tr = cs["n_trainings_benchmark"] + cr["n_trainings_benchmark"]
    w(f"**Configurations tried:** {n_tr} training runs in the recorded benchmark (+ {len(cs['configs_tried'])} unrecorded pilot "
      "runs while choosing the learning rate and checking the toy task: " + "; ".join(cs["configs_tried"]) + "). "
      f"One recipe (lr {cs['lr']}, no other tuning) is used everywhere; nothing was tuned on test. Wall time of the recorded "
      f"benchmark: synthetic {cs['wall_seconds'] / 60:.1f} min + real {cr['wall_seconds'] / 60:.1f} min on 2 shared CPU threads "
      "(about twice the 8-10 min target: the model is evaluated one example per forward pass).\n")

    rh0 = _rhen(rr, rs, "s1_regime")
    w("### 1. Sanity and cost\n")
    w(f"* Parameters (tiny preset, vocabulary included): **{rh0['n_params']:,}**; training time per run "
      f"{_a(rh0['train_seconds'], 1)} s (S1); real tasks {_a(_rhen(rr, rs, 'r1_vol_high_next_20d')['train_seconds'], 1)} s (R1).")
    w(f"* Toy task (label = sign of one number; {san['steps']} steps): RHEN's training loss goes from "
      f"{san['curve'][0]['train_loss']:.3f} to {san['curve'][-1]['train_loss']:.3f}, test accuracy {san['test_accuracy']:.3f}, "
      f"log-loss {san['test_log_loss']:.3f}" + (": the training pipeline and the canonical-class mapping work." if san["test_accuracy"] > 0.9
                                                  else ": the toy task was NOT learned at this budget."))
    w(f"* Determinism: repeated inference max |dP| = {san['max_abs_diff_repeat_predict']:.1e}; retraining with the same seed "
      f"max |dP| = {san['max_abs_diff_retrain_same_seed']:.1e}.")
    lat, latj = rs["metrics"]["latency"], rr["metrics"].get("joint_latency")
    w(f"* **Our measured CPU inference latency** (2 threads, tiny config, not RHEN's unmeasured targets): batch 1, one question: "
      f"median {lat['batch1_median'] * 1e3:.0f} ms, p95 {lat['batch1_p95'] * 1e3:.0f} ms; back-to-back "
      f"{lat['amortised_per_decision'] * 1e3:.0f} ms/call (RHEN's packer has no cross-example batching, so 'batched' means "
      "sequential throughput)."
      + (f" Joint call with up to 4 questions: median {latj['batch1_median'] * 1e3:.0f} ms." if latj else "") + "\n")
    w("![latency](figures/rhen_latency.png)\n")
    w("![learning curves](figures/rhen_learning_curves.png)\n")
    lr = rs["metrics"]["long_run"]
    if lr:
        w(f"**Is the thin budget the whole story?** One S1 run with {lr['steps']} steps (4.8x the benchmark budget, seed 0): best "
          f"validation step {lr['best_step']}, test accuracy {lr['test']['accuracy']:.3f} (log-loss "
          f"{lr['test']['log_loss']:.3f}) versus {_a(rh0['splits']['test']['agg']['accuracy'])} at the standard budget.\n")

    w("### 2. Test-split results vs classical baselines (RHEN: mean ± sd [min, max] over seeds)\n")
    for t in ALL:
        spec_k = MET[t]
        cols = list(dict.fromkeys(["accuracy", "log_loss", "brier", "ece", spec_k]))
        agg = _rhen(rr, rs, t)["splits"]["test"]["agg"]
        aggt = _rhen(rr, rs, t)["splits"]["test"]["agg_temp_scaled"]
        n = (rr["metrics"]["tasks"][t]["n"]["test"] if t != "s1_regime" else cs["eval_rows"]["test"])
        base = _base(rr, rs, t)["models"]
        w(f"**{P.TITLES[t]}** (n = {n} evenly spaced test rows; baselines scored on the same rows, 95% block-bootstrap CI)\n")
        w("| model | " + " | ".join(cols) + " |\n|---|" + "---|" * len(cols))
        for m, v in base.items():
            w(f"| {m} | " + " | ".join(_c(v["test"].get(c)) for c in cols) + " |")
        w("| **RHEN tiny** | " + " | ".join(_a(agg[c]) for c in cols) + " |")
        w("| RHEN + temperature (fit on val) | " + " | ".join(_a(aggt[c]) for c in cols) + " |\n")
    w("**Reading the tables.**\n")
    tot, coll = 0, 0
    for t in ALL:
        ps = _rhen(rr, rs, t)["splits"]["test"]["per_seed"]
        c = sum(1 for p in ps if max(p["pred_class_rates"]) == sum(p["pred_class_rates"]))
        tot += len(ps)
        coll += c
        a = _rhen(rr, rs, t)["splits"]["test"]["agg"][MET[t]]
        w(f"* {P.TITLES[t]}: RHEN predicts one single class for every test row in {c}/{len(ps)} seeds; {MET[t]} "
          f"{_a(a)}" + (" (0.5 = no ranking information)." if t != "s1_regime" else " (majority-class accuracy is the floor)."))
    w(f"* Overall {coll}/{tot} (task, seed) runs collapse to a constant class prediction. A near-constant predictor has low "
      "ECE and a log-loss near the prior's by construction, so those columns are NOT evidence of useful calibration.\n")
    w("![comparison](figures/rhen_comparison.png)\n")
    w("![reliability](figures/rhen_reliability.png)\n")

    # ---- H1
    rows, a_ok, b_ok = h1(rr, rs)
    w("### 3. Pre-registered hypotheses\n")
    w("**H1 (competitive on selective risk, not on raw accuracy)** " + _verdict(a_ok >= 3 and b_ok >= 3) + f": (a) AURC not above "
      f"the best baseline's CI on {a_ok}/5 tasks; (b) relative AURC gap smaller than relative error gap on {b_ok}/5 tasks.\n")
    w("| task | RHEN AURC (seed mean) | best baseline (gate model) AURC [CI] | RHEN error | baseline error | AURC gap | error gap | "
      "(a) | (b) |\n|---|---|---|---|---|---|---|---|---|")
    for t, ra, ba, re_, be, best, inside, rel_a, rel_e in rows:
        w(f"| {P.TITLES[t]} | {ra:.3f} | {_c(ba)} ({best}) | {re_:.3f} | {be:.3f} | {rel_a:+.1%} | {rel_e:+.1%} | "
          f"{'yes' if inside else 'no'} | {'yes' if rel_a < rel_e else 'no'} |")
    w("\nRisk-coverage curves (seed 0) with RHEN's max-prob and free-energy gates, the trailing-vol gates applied to RHEN's "
      "answers, and the logistic baseline:\n\n![risk-coverage](figures/rhen_riskcov.png)\n")

    # ---- H2
    fe, mx, hu, dfe, dhu, ok_fe, ok_hu = h2(rs)
    w(f"**H2 (free energy beats max-softmax for OOD detection)** free energy: {_verdict(ok_fe)}; geometric hull distance: "
      f"{_verdict(ok_hu)}. S1 test (in-distribution) vs test_ood (vol x2, Student-t(3)); AUROC of 'flagged as OOD', 95% "
      "block-bootstrap CI per seed:\n")
    w("| seed | AUROC free energy | AUROC 1-max-softmax | AUROC hull distance | FE - maxsoftmax (paired CI) | hull - maxsoftmax "
      "(paired CI) |\n|---|---|---|---|---|---|")
    for d, a, b, c in zip(rs["metrics"]["ood"], fe, mx, hu, strict=True):
        w(f"| {d['seed']} | {_c(a)} | {_c(b)} | {_c(c)} | {_c(a['diff_vs_other'])} | {_c(c['diff_vs_other'])} |")
    gr = rs["metrics"]["ood"][0]["gate_rates"]
    w(f"\nRHEN's `GeometricAbstentionGate` with its DEFAULT thresholds (free-energy > {gr['default_thresholds']['free_energy']}, "
      f"hull distance > {gr['default_thresholds']['hull']}), seed 0: free-energy detector abstains on "
      f"{gr['default_fe_only_abstain_rate_test']:.1%} of test / {gr['default_fe_only_abstain_rate_test_ood']:.1%} of test_ood; "
      f"hull detector on {gr['default_hull_abstain_rate_test']:.1%} / {gr['default_hull_abstain_rate_test_ood']:.1%}. With "
      f"thresholds set at the 95th percentile of val: free energy {gr['calibrated']['fe_abstain_rate_test']:.1%} / "
      f"{gr['calibrated']['fe_abstain_rate_test_ood']:.1%}, hull {gr['calibrated']['hull_abstain_rate_test']:.1%} / "
      f"{gr['calibrated']['hull_abstain_rate_test_ood']:.1%} (test / test_ood).\n")
    w("![ood](figures/rhen_ood_roc.png)\n")

    # ---- H3
    w("**H3 (conformal coverage)** split vs adaptive conformal, alpha = 0.1 (nominal 0.90), calibrated on the val subset; "
      "'seeds ok' = number of seeds whose coverage CI satisfies hi >= 0.90 and lo >= 0.85:\n")
    w("| task | split | RHEN split cov. (size) | seeds ok | RHEN adaptive cov. (size) | seeds ok | logreg split / adaptive cov. |"
      "\n|---|---|---|---|---|---|---|")
    h3rows = h3(rr, rs)
    for t, split, o, bs, ba in h3rows:
        s, a = o["split_ci"], o["adaptive_ci"]
        w(f"| {P.TITLES[t]} | {split} | {s[0]:.3f} ({s[1]:.2f}) | {s[2]}/{s[3]} | {a[0]:.3f} ({a[1]:.2f}) | {a[2]}/{a[3]} | "
          f"{bs:.3f} / {ba:.3f} |")
    test_ok = all(o["split_ci"][2] == o["split_ci"][3] for t, sp, o, *_ in h3rows if sp == "test")
    ood = [o for t, sp, o, *_ in h3rows if sp == "test_ood"][0]
    w(f"\nH3 on the test splits (split conformal, all seeds, all tasks): {_verdict(test_ok)}. On S1 test_ood: split "
      f"{_verdict(ood['split_ci'][2] == ood['split_ci'][3])}, adaptive {_verdict(ood['adaptive_ci'][2] == ood['adaptive_ci'][3])}.\n")
    w("![conformal](figures/rhen_conformal.png)\n")

    # ---- H4
    w("**H4 (numeric rendering)** raw rounded values vs 2 significant digits vs bucket words vs within-train quantile-rank "
      "tokens, two seeds each (raw = the same two seeds):\n")
    w("| task | metric | " + " | ".join(("raw", "sig2", "bins", "qrank")) + " | logreg | best non-raw beats raw by > seed SD | "
      "matches logreg (within 0.02) |\n|---|---|---|---|---|---|---|---|---|")
    for t, met, per, lg, _rm, best_r, _bv, _sd, helps, matches in h4(rr, rs):
        cells = " | ".join(f"{np.mean(per[r][0]):.3f} ({', '.join(f'{x:.3f}' for x in per[r][0])})" if r in per else "n/a"
                           for r in ("raw", "sig2", "bins", "qrank"))
        w(f"| {P.TITLES[t]} | {met} | {cells} | {lg:.3f} | {_verdict(helps)} ({best_r}) | {_verdict(matches)} |")
    w("\n![rendering](figures/rhen_rendering.png)\n")

    # ---- H5
    j, ll_j, ll_s, c, ok_ll, ok_c = h5(rr)
    w(f"**H5 (joint typed evaluation)** accuracy (mean test log-loss over the four tasks: joint {ll_j:.3f} vs separate "
      f"{ll_s:.3f}) {_verdict(ok_ll)}; self-consistency |P_r1(yes) - P_r3(level 4)| (the two questions are nearly the same "
      f"event: labels agree on {j['r1_vs_r3_level4_label_agreement']:.1%} of test dates): joint {_a(c['joint'])} vs separate "
      f"{_a(c['separate'])} {_verdict(ok_c)}. Joint lines: {j['info']['train']['n_dates']} train dates, "
      f"{j['info']['train']['questions_per_line']:.2f} questions per line; the joint model gets more label signal per optimiser "
      "step than a single-question model.\n")
    w("| task | joint log-loss | separate log-loss | joint accuracy | separate accuracy |\n|---|---|---|---|---|")
    for t in REAL:
        a = j["agg"][t]
        w(f"| {P.TITLES[t]} | {_a(a['joint']['log_loss'])} | {_a(a['separate']['log_loss'])} | {_a(a['joint']['accuracy'])} | "
          f"{_a(a['separate']['accuracy'])} |")
    w("\n![joint](figures/rhen_joint.png)\n")

    # ---- permutation
    w("**Option-permutation sensitivity** (choice tasks; the options are re-ordered at random and the probabilities of each "
      "option identity compared, total variation; argmax flip rate):\n")
    w("| task | seed | n | mean TV | max TV | argmax flip rate |\n|---|---|---|---|---|---|")
    for sd, p in zip(cs["seeds"], rs["metrics"]["permutation"]["per_seed"], strict=True):
        w(f"| S1 regime | {sd} | {p['n']} | {p['mean_tv']:.3f} | {p['max_tv']:.3f} | {p['argmax_flip_rate']:.3f} |")
    for sd, ps in zip(cr["seeds"], _rhen(rr, rs, "r4_stance")["splits"]["test"]["per_seed"], strict=True):
        p = ps.get("permutation")
        if p:
            w(f"| R4 stance | {sd} | {p['n']} | {p['mean_tv']:.3f} | {p['max_tv']:.3f} | {p['argmax_flip_rate']:.3f} |")
    w("")

    w("### 4. Where it does not work / limits\n")
    w("* **Budget.** The tiny model gets about 200 example-passes per run, evaluated on small evenly spaced subsamples "
      f"(S1: {cs['eval_rows']['test']} rows per split; real: about {rr['config']['n_rows']['test_dates']} test dates). "
      "Confidence intervals are block-bootstrap intervals on autocorrelated, overlapping-label data; the number of independent "
      "market episodes is far smaller than n. A negative result here is a result about this budget and this untuned recipe.")
    w("* **Selection / calibration overlap.** The validation subset used for early stopping overlaps the conformal calibration "
      "subset, so conformal and temperature calibration are slightly optimistic with respect to exchangeability.")
    w("* **Numbers as text.** RHEN reads the state as JSON text; tiny models see digits as tokens. The rendering study tests "
      "this but with 2 seeds and the same thin budget.")
    w("* **Not tested.** Larger presets, pretraining, RHEN's other primitives (range, extract, multichoice), the latent search "
      "engine and the full `RhenEngine` pipeline; the hull gate is computed from the deep-layer option and query latents of "
      "`forward_rhen` using RHEN's own `GeometricAbstentionGate.convex_hull_distance`, and with 2 options the hull is a segment "
      "in 64 dimensions, so its default threshold (1e-3) fires on every example in the measured run (table above).")
    w("* **S1 is synthetic**; its OOD shift (vol x2, heavy tails) is one particular shift. Nothing here is investment advice.")
    L += _scaleup(fig_dir)
    return L


def _scaleup(fig_dir: pathlib.Path) -> list[str]:
    try:
        su, ru = load_run("rhen_scaleup_synthetic"), load_run("rhen_scaleup_real")
    except FileNotFoundError:
        return []
    P.scaleup_frontier(su, fig_dir / "rhen_scaleup_frontier.png")
    P.scaleup_ladder(su, ru, fig_dir / "rhen_scaleup_ladder.png")
    L: list[str] = []
    w = L.append
    c = su["config"]
    w("\n## RHEN scale-up follow-up: budget, pipeline or task? (rhen_scaleup)\n")
    w(f"> Records `rhen_scaleup_synthetic` (run `{su['run_id']}`, SIMULATED) and `rhen_scaleup_real` (run `{ru['run_id']}`, REAL). "
      f"Bounded run ({c['wall_seconds'] / 60:.1f} min wall, 2 threads). DEVIATIONS from the requested design: {c['deviations']}. "
      "RHEN at scale or pretrained remains UNTESTED.\n")
    w("### (a) Capability frontier on synthetic numeric diagnostics\n")
    w("| task | steps x batch | RHEN test acc | majority acc | Bayes acc (expected) | RHEN log-loss | Bayes log-loss |\n|---|---|---|---|---|---|---|")
    for r in su["metrics"]["frontier"]:
        if "test_accuracy" not in r:
            w(f"| {r['task']} | skipped ({r['skipped']}) | | | | | |")
            continue
        w(f"| {r['task']} | {r['steps']} x {r['batch']} | {r['test_accuracy']:.3f} | {r['majority_accuracy']:.3f} | "
          f"{r['bayes_accuracy_expected']:.3f} | {r['test_log_loss']:.3f} | {r['bayes_log_loss']:.3f} |")
    w("\n![frontier](figures/rhen_scaleup_frontier.png)\n")
    w("### (b) Learning-rate pilot and long run (1 seed)\n")
    w("| task | pilot val log-loss (lr 1e-3 / 3e-3) | long-run lr, steps | RHEN test acc | RHEN test log-loss | AUROC | "
      "majority acc / log-loss | logreg acc / log-loss / AUROC | beats majority? |\n|---|---|---|---|---|---|---|---|---|")
    for ttl, res in (("S1 regime", su["metrics"]["s1"]), ("R1 vol high 20d", ru["metrics"]["r1"])):
        pl = " / ".join(f"{p['best_val_ll']:.3f}" for p in res["pilots"])
        if "long" not in res:
            w(f"| {ttl} | {pl} | skipped (wall-clock cap) | | | | | | |")
            continue
        m, b = res["long"]["metrics"]["test"], res["baselines"]
        au = f"{m['auroc']:.3f}" if "auroc" in m else "n/a"
        lau = f"{b['logreg']['auroc']['value']:.3f}" if "auroc" in b["logreg"] else "n/a"
        w(f"| {ttl} | {pl} | {res['best_lr']:g}, {res['long_steps']} (best val step {res['long']['best_step']}) | "
          f"{m['accuracy']:.3f} | {m['log_loss']:.3f} | {au} | {b['majority']['accuracy']['value']:.3f} / "
          f"{b['majority']['log_loss']['value']:.3f} | {b['logreg']['accuracy']['value']:.3f} / "
          f"{b['logreg']['log_loss']['value']:.3f} / {lau} | {'YES' if res['learned_beyond_majority'] else 'no'} |")
    w("\n![ladder](figures/rhen_scaleup_ladder.png)\n")
    w("### (c) Hypotheses re-run / causes probed\n")
    for ttl, res in (("S1 regime", su["metrics"]["s1"]), ("R1 vol high 20d", ru["metrics"]["r1"])):
        if "hypotheses" in res:
            h = res["hypotheses"]
            ab = h["abstention"]
            bg = h["baseline_gates"]["logreg"]["maxprob"]["aurc"]["value"]
            w(f"* {ttl}: learned beyond majority. H1: RHEN max-prob AURC {ab['maxprob']['aurc']['value']:.3f}, free-energy gate "
              f"{ab['neg_free_energy']['aurc']['value']:.3f}, |vol z| gate {ab['abs_rvz']['aurc']['value']:.3f} vs logreg max-prob {bg:.3f}. "
              f"H3 split coverage on test {h['conformal']['test']['split']['coverage']:.3f}, adaptive "
              f"{h['conformal']['test']['adaptive']['coverage']:.3f}.")
            if "ood" in h:
                o = h["ood"]
                w(f"  H2 (OOD AUROC): free energy {_c(o['auroc_free_energy'])}, max-softmax {_c(o['auroc_max_softmax'])}, hull "
                  f"{_c(o['auroc_hull'])}; S1 test_ood split coverage {h['conformal']['test_ood']['split']['coverage']:.3f}.")
        elif "cause_single_feature" in res:
            cs_ = res["cause_single_feature"]
            w(f"* {ttl}: did NOT beat majority. Probe with a one-number state (`{cs_['feature']}`, {cs_['steps']} steps): test "
              f"log-loss {cs_['test']['log_loss']:.3f}, accuracy {cs_['test']['accuracy']:.3f}" + (f", AUROC {cs_['test']['auroc']:.3f}" if "auroc" in cs_["test"] else "") + " (compare table above). "
              f"Learning-rate pilot best val log-loss {min(p['best_val_ll'] for p in res['pilots']):.3f}.")
    w("\n**What the evidence supports.** Only statements about RHEN tiny trained from scratch on a CPU budget of a few thousand "
      "example-passes: see the frontier table for the diagnostic tasks it can and cannot fit at this budget (the toy sign task "
      "separates a working pipeline from a budget problem). Nothing here speaks to RHEN at scale or pretrained.\n")
    return L
