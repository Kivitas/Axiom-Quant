"""Report section for the Arlo head (records arlo_head_synthetic / arlo_head_real). Every number is read from recorded runs."""

from __future__ import annotations

import math
import pathlib

import numpy as np

from axiom.core.registry import load_run
from axiom.viz import plots_arlo_head as P

REAL = ("r1_vol_high_next_20d", "r2_drawdown_10pct_next_60d", "r4_stance")
BIN = ("r1_vol_high_next_20d", "r2_drawdown_10pct_next_60d")
VOLGATES = ("abs_rvz", "low_vol", "garch_agree")


def _ms(v, nd=3):
    v = [x for x in v if x is not None]
    if not v:
        return "n/a"
    return f"{np.mean(v):.{nd}f} ± {np.std(v, ddof=1):.{nd}f}" if len(v) > 1 else f"{v[0]:.{nd}f}"


def _c(d, nd=3):
    return "n/a" if not d or d.get("value") is None else (f"{d['value']:.{nd}f} [{d['lo']:.{nd}f}, {d['hi']:.{nd}f}]" if d.get("lo") is not None
                                                          else f"{d['value']:.{nd}f}")


def _runs(rec, task, enc, render, K=8, attn=True):
    return rec["metrics"]["runs"][P.key(task, enc, render, K, attn)]["seeds"]


def _vals(seeds, split, metric, kind="calibrated"):
    return [s["splits"][split][kind].get(metric) for s in seeds]


def _table(rec, task, split="test"):
    b = rec["metrics"]["baselines"][task]
    binary = task in BIN
    cols = ["accuracy", "log_loss", "brier", "ece"] + (["auroc", "balanced_accuracy"] if binary else ["macro_f1", "auroc_ovr"])
    L = ["| model | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for m in ("majority", "logreg", "hgb", "rv21_logit", "relative_logit"):
        v = b["models"][m][split]
        L.append(f"| {m} (recorded baseline, CI) | " + " | ".join(_c(v.get(c)) for c in cols) + " |")
    for k, enc in P.main_keys(task):
        s = rec["metrics"]["runs"][k]["seeds"]
        L.append(f"| **head {P.ENC[enc][0]}, T-scaled** (seed mean ± sd, n={len(s)}) | " + " | ".join(
            _ms(_vals(s, split, c)) for c in cols) + " |")
    return L


def hypotheses(syn, real) -> dict:
    """Evaluate the pre-registered criteria (docstring of axiom.decide.arlo_head) from the records."""
    h = {}
    # H6 on r1
    t = "r1_vol_high_next_20d"
    lr = real["metrics"]["baselines"][t]["models"]["logreg"]["test"]
    lat = real["metrics"]["latency"][t]
    rows = {}
    for k, enc, lk in (("B3_numeric", "tokens", "B3"), ("B2_bert_tiny", "raw", "B2")):
        s = _runs(real, t, k, enc)
        au, ll = np.mean(_vals(s, "test", "auroc")), np.mean(_vals(s, "test", "log_loss"))
        ms = lat[lk]["end_to_end" if lk == "B3" else "end_to_end_shared"]["median_ms"]
        rows[lk] = {"auroc": au, "log_loss": ll, "latency_ms": ms, "q_auc": bool(au >= lr["auroc"]["value"] - 0.03),
                    "q_ll": bool(ll <= lr["log_loss"]["value"] + 0.05), "q_lat": bool(ms <= 5.0)}
        rows[lk]["holds"] = rows[lk]["q_auc"] and rows[lk]["q_ll"] and rows[lk]["q_lat"]
    h["H6"] = {"per_encoder": rows, "logreg": {"auroc": lr["auroc"]["value"], "log_loss": lr["log_loss"]["value"]},
               "holds": any(r["holds"] for r in rows.values())}
    # H7 / H8
    a_s, a_r = syn["metrics"]["ablations"], real["metrics"]["ablations"]
    h["H7"] = {"s1_regime": a_s["s1_regime"]["option_attention_B3"], "r4_stance": a_r["r4_stance"]["option_attention_B3"],
               "s1_regime_B2": a_s["s1_regime"].get("option_attention_B2")}
    h["H7"]["holds"] = bool(h["H7"]["s1_regime"]["holds"] and h["H7"]["r4_stance"]["holds"])
    h["H8"] = {"s1_regime": a_s["s1_regime"]["slots_K1_vs_K8_B3"], "r1_vol_high_next_20d": a_r["r1_vol_high_next_20d"]["slots_K1_vs_K8_B3"],
               "r4_stance": a_r["r4_stance"]["slots_K1_vs_K8_B3"], "s1_regime_B2": a_s["s1_regime"].get("slots_K1_vs_K8_B2")}
    h["H8"]["holds"] = sum(bool(h["H8"][t]["holds"]) for t in ("s1_regime", "r1_vol_high_next_20d", "r4_stance")) >= 2
    # H2a, H2b on S1
    ood = {}
    for k, enc in P.main_keys("s1_regime"):
        seeds = syn["metrics"]["runs"][k]["seeds"]
        o0 = seeds[0]["ood"]
        ood[enc] = {"auroc_energy": o0["auroc"]["energy"], "auroc_msp": o0["auroc"]["msp_calibrated"], "auroc_msp_raw": o0["auroc"]["msp_raw"],
                    "diff": o0["diff_energy_minus_msp"], "diff_ci": o0["diff_ci"],
                    "seed_diffs": [s["ood"]["diff_energy_minus_msp"] for s in seeds],
                    "holds": bool(o0["diff_energy_minus_msp"] > 0 and o0["diff_ci"][0] > 0)}
    h["H2a"] = {"per_encoder": ood, "msp_logreg": syn["metrics"]["msp_logreg_ood_auroc"], "holds": all(v["holds"] for v in ood.values())}
    cov = {}
    for k, enc in P.main_keys("s1_regime"):
        seeds = syn["metrics"]["runs"][k]["seeds"]
        n = {s: seeds[0]["splits"][s]["n"] for s in ("test", "test_ood")}
        se = {s: math.sqrt(0.09 / n[s]) for s in n}
        g = {s: {typ: float(np.mean([x["splits"][s]["rhen"][f"{typ}_coverage"] for x in seeds])) for typ in ("split", "adaptive")} for s in n}
        cov[enc] = {"coverage": g, "split_ok_id": bool(g["test"]["split"] >= 0.9 - 2 * se["test"]),
                    "split_loses_ood": bool(g["test_ood"]["split"] < 0.9 - 2 * se["test_ood"]),
                    "adaptive_closer_ood": bool(abs(g["test_ood"]["adaptive"] - 0.9) < abs(g["test_ood"]["split"] - 0.9))}
        cov[enc]["holds"] = cov[enc]["split_ok_id"] and cov[enc]["split_loses_ood"] and cov[enc]["adaptive_closer_ood"]
    h["H2b"] = {"per_encoder": cov, "holds": all(v["holds"] for v in cov.values())}
    # H3 on r1 (and others for information)
    h3 = {}
    for t in REAL:
        for k, enc in P.main_keys(t):
            seeds = real["metrics"]["runs"][k]["seeds"]
            ab = [s["splits"]["test"]["abstention"] for s in seeds]
            hy = [a["hybrid"]["risk"] for a in ab]
            best = [min(a["gates"][g]["risk_at_hybrid_coverage"] for g in VOLGATES if a["gates"][g]["risk_at_hybrid_coverage"] is not None)
                    for a in ab]
            h3[(t, enc)] = {"hybrid_risk": float(np.mean(hy)), "best_vol_gate_risk": float(np.mean(best)),
                            "coverage": float(np.mean([a["hybrid"]["coverage"] for a in ab])),
                            "overall_error": float(np.mean([a["overall_error"] for a in ab])), "holds": bool(np.mean(hy) < np.mean(best))}
    h["H3"] = {"detail": h3, "holds": all(v["holds"] for (t, _), v in h3.items() if t == "r1_vol_high_next_20d")}
    return h


def _gate_risk(ab):
    return lambda n: _ms([a["gates"][n]["risk_at_hybrid_coverage"] for a in ab])


def _hl(b):
    return "HOLDS" if b else "FAILS"


def build(fig_dir: pathlib.Path) -> list[str]:
    fig_dir = pathlib.Path(fig_dir)
    syn, real = load_run("arlo_head_synthetic"), load_run("arlo_head_real")
    h = hypotheses(syn, real)
    cr = real["config"]
    figs = {}

    def f(name):
        figs[name] = fig_dir / f"arlo_{name}.png"
        return figs[name]

    P.learning_curves(syn, f("lc_synth"), ["s1_regime"])
    P.learning_curves(real, f("lc_real"), list(REAL))
    P.comparison(syn, f("cmp_synth"), ["s1_regime"], "test")
    P.comparison(real, f("cmp_real"), list(REAL), "test")
    P.ablations(syn, f("abl_synth"), ["s1_regime"])
    P.ablations(real, f("abl_real"), list(REAL))
    P.render_study(syn, f("render_s1"), "s1_regime")
    P.render_study(real, f("render_r1"), "r1_vol_high_next_20d")
    P.reliability(syn, f("rel_synth"), ["s1_regime"])
    P.reliability(real, f("rel_real"), list(REAL))
    P.risk_coverage(real, f("rc_real"), list(REAL))
    P.risk_coverage(syn, f("rc_synth"), ["s1_regime"], "test_ood")
    P.ood_roc(syn, f("ood_roc"))
    P.conformal(syn, f("conf_synth"), ["s1_regime"], ("test", "test_ood"))
    P.conformal(real, f("conf_real"), list(REAL))
    P.arlo02_latency(syn, f("latency_synth"))
    P.arlo02_latency(real, f("latency_real"))

    L = ["## Arlo decision head on frozen encoders + RHEN calibration (Phase 5, wave B)\n"]
    w = L.append
    tot = cr["configs_tried_total"]
    w(f"> Records `arlo_head_synthetic` (run `{syn['run_id']}`, SIMULATED S1: says nothing about real markets) and `arlo_head_real` "
      f"(run `{real['run_id']}`, REAL US data, test 2017+). **Counted configurations:** {tot['head_trainings']} head trainings "
      f"(= task x encoder x rendering x K x option-attention x seed) and {tot['encoder_pretrainings']} B3 pretrainings; seeds "
      f"{cr['seeds']}. Budget: head <= {cr['head']['epochs']} epochs with early stopping (patience {cr['head']['patience']}), B3 pretraining "
      f"{cr['b3']['pretrain_steps']} steps per (domain, seed), 2 CPU threads. Seeds are the only source of spread: the data splits are "
      "fixed and there are few independent market episodes. Every model outputs canonical-order probabilities and is scored with "
      "`baselines.eval_stat` / `conformal_eval` / `risk_coverage_ci`-style functions on the same splits as the recorded classical baselines.\n")
    w("The head is a standalone MIT port of Arlo's Choice/Noul (`axiom/decide/arlo_head.py`, provenance in `NOTICE.md`; the relicensing "
      "statement is UNVERIFIED by the assistant). The backbone runs once; hidden states are cached (fix of ARLO-02). "
      f"Backbones: **B2** `{cr['hf_model']}` @ `{cr['hf_revision'][:12]}` ({cr['hf_params']:,} frozen parameters, reads a text rendering of "
      "the evidence) and **B3** an own numeric-token transformer pretrained by masked-value prediction on TRAIN states only. "
      f"R3 is not run: {cr['dropped_task']}.\n")

    w("### Pre-registered hypotheses: outcome\n")
    w("| id | claim (criterion pre-registered in `arlo_head.py`) | outcome | evidence |\n|---|---|---|---|")
    h6 = h["H6"]
    ev6 = "; ".join(f"{k}: AUROC {v['auroc']:.3f}, log-loss {v['log_loss']:.3f}, latency {v['latency_ms']:.1f} ms" for k, v in h6["per_encoder"].items())
    w(f"| H6 | r1: head within 0.03 AUROC and 0.05 log-loss of logreg at <= 5 ms/decision | **{_hl(h6['holds'])}** | logreg AUROC "
      f"{h6['logreg']['auroc']:.3f}, log-loss {h6['logreg']['log_loss']:.3f}; {ev6} |")
    h7 = h["H7"]
    w(f"| H7 | option-set attention beats independent scoring on s1 AND r4 (>= 2 SE) | **{_hl(h7['holds'])}** | s1: {h7['s1_regime']['mean']:+.4f} "
      f"(SE {h7['s1_regime']['se']:.4f}); r4: {h7['r4_stance']['mean']:+.4f} (SE {h7['r4_stance']['se']:.4f}) (log-loss, independent minus attention) |")
    h8 = h["H8"]
    w(f"| H8 | K=8 beats K=1 on a majority of s1, r1, r4 (>= 2 SE) | **{_hl(h8['holds'])}** | " + "; ".join(
        f"{t.split('_')[0]}: {h8[t]['mean']:+.4f} (SE {h8[t]['se']:.4f})" for t in ("s1_regime", "r1_vol_high_next_20d", "r4_stance")) + " |")
    a = h["H2a"]
    w(f"| H2a | free energy beats max-softmax for the S1 shift (CI of the AUROC difference excludes 0) | **{_hl(a['holds'])}** | " + "; ".join(
        f"{P.ENC[e][0]}: energy {v['auroc_energy']:.3f} vs msp {v['auroc_msp']:.3f}, diff {v['diff']:+.3f} [{v['diff_ci'][0]:+.3f}, {v['diff_ci'][1]:+.3f}]"
        for e, v in a["per_encoder"].items()) + f"; logreg msp {a['msp_logreg']:.3f} |")
    b = h["H2b"]
    w(f"| H2b | split conformal covers on S1 test, loses coverage on test_ood; adaptive closer to 0.90 on test_ood | **{_hl(b['holds'])}** | " + "; ".join(
        f"{P.ENC[e][0]}: split {v['coverage']['test']['split']:.3f} -> {v['coverage']['test_ood']['split']:.3f}, adaptive "
        f"{v['coverage']['test']['adaptive']:.3f} -> {v['coverage']['test_ood']['adaptive']:.3f}" for e, v in b["per_encoder"].items()) + " |")
    d3 = h["H3"]["detail"]
    w(f"| H3 | hybrid abstention has lower selective error than the best volatility gate at its own coverage (r1) | **{_hl(h['H3']['holds'])}** | " + "; ".join(
        f"{P.ENC[e][0]}: hybrid {v['hybrid_risk']:.3f} vs best vol gate {v['best_vol_gate_risk']:.3f} at coverage {v['coverage']:.2f}"
        for (t, e), v in d3.items() if t == "r1_vol_high_next_20d") + " |")
    w("\nSE = standard error of the mean of the per-seed paired differences (3 seeds, so these tests have little power; a FAIL means "
      "'criterion not met', not 'proven equal')."
      + (" **H8 is not robust.** Its verdict here combines a simulated result from 2026-12-26 that is just above the 2 SE threshold with a "
         "real-data result (r1) recorded before the 0.3.0 corrections. When the real-data study was run again on revised input files, the r1 "
         "advantage disappeared (-0.0110, SE 0.0193), and so did the r4 result for H7 (+0.0006, SE 0.0004); see "
         "[BENCHMARK_REGENERATION.md](BENCHMARK_REGENERATION.md)." if h8["holds"] else "") + "\n")

    w("### Head quality vs the classical baselines (test, 95% block-bootstrap CIs for baselines; seed mean ± sd for heads)\n")
    w("**S1 (simulated 4-class regime)**\n")
    L.extend(_table(syn, "s1_regime"))
    w("\n![S1 comparison](figures/arlo_cmp_synth.png)\n")
    for t in REAL:
        b0 = real["metrics"]["baselines"][t]
        w(f"\n**{t}** (train n={b0['n_train']})\n")
        L.extend(_table(real, t))
    w("\n![real comparison](figures/arlo_cmp_real.png)\n")
    w("### Learning curves\n\n![S1](figures/arlo_lc_synth.png)\n\n![real](figures/arlo_lc_real.png)\n")
    w("B3 pretraining (masked-value prediction on train states, MSE in probit-rank units; 1.0 = predicting the marginal):\n")
    w("| domain | seed | masked MSE | marginal MSE | train states | seconds |\n|---|---|---|---|---|---|")
    for rec in (syn, real):
        for k, v in rec["metrics"]["pretrain"].items():
            w(f"| {k.split('|')[0]} | {k.split('|')[1]} | {v['final_masked_mse']:.3f} | {v['marginal_mse']:.3f} | {v['n_train_states']} | {v['seconds']:.1f} |")

    w("\n### Numeric-rendering study (HYPOTHESIS: a text encoder reads numbers poorly)\n")
    for rec, t, fig in ((syn, "s1_regime", "render_s1"), (real, "r1_vol_high_next_20d", "render_r1")):
        met = "accuracy" if t == "s1_regime" else "auroc"
        w(f"**{t}** (test, T-scaled head, seed mean ± sd; B3 numeric-native for comparison)\n")
        w(f"| input | {met} | log loss | ece |\n|---|---|---|---|")
        for m in ("raw", "digits2", "bucket", "rank"):
            s = _runs(rec, t, "B2_bert_tiny", m)
            w(f"| B2 {m} | {_ms(_vals(s, 'test', met))} | {_ms(_vals(s, 'test', 'log_loss'))} | {_ms(_vals(s, 'test', 'ece'))} |")
        s = _runs(rec, t, "B3_numeric", "tokens")
        w(f"| B3 numeric tokens | {_ms(_vals(s, 'test', met))} | {_ms(_vals(s, 'test', 'log_loss'))} | {_ms(_vals(s, 'test', 'ece'))} |")
        lr = rec["metrics"]["baselines"][t]["models"]["logreg"]["test"]
        w(f"| logreg (baseline) | {_c(lr[met])} | {_c(lr['log_loss'])} | {_c(lr['ece'])} |\n")
        w(f"![rendering {t}](figures/arlo_{fig}.png)\n")

    w("### Ablations (K slots, option-set attention)\n\n![synthetic](figures/arlo_abl_synth.png)\n\n![real](figures/arlo_abl_real.png)\n")
    w("| task | ablation | mean diff (test log-loss, ablation - full) | SE | per-seed | criterion met |\n|---|---|---|---|---|---|")
    for rec in (syn, real):
        for t, d in rec["metrics"]["ablations"].items():
            for nm, v in d.items():
                se = "n/a" if v["se"] is None else f"{v['se']:.4f}"
                w(f"| {t} | {nm} | {v['mean']:+.4f} | {se} | {', '.join(f'{x:+.3f}' for x in v['per_seed'])} | {v['holds']} |")

    w("\n### Hybrid: calibration, conformal sets, abstention, `validated` status\n")
    w("Temperature scaling (RHEN `RhenCalibrator`) and the conformal quantile are fitted on val; the status is checked on the second "
      "half of val with a first-half fit against pre-set tolerances (ECE <= 0.10, coverage >= 0.90 - 2 binomial SE) and saved in the "
      "checkpoint (reload checked: equal status after `ArloHybrid.load`).\n")
    w("| task | encoder | seeds validated | val check ECE (2nd half) | val check coverage | test ECE raw -> T-scaled | reload status equal (seed 0) |\n"
      "|---|---|---|---|---|---|---|")
    for rec, tasks in ((syn, ["s1_regime"]), (real, list(REAL))):
        for t in tasks:
            for k, enc in P.main_keys(t):
                ss = rec["metrics"]["runs"][k]["seeds"]
                ch = [s["status"]["checks"]["val"] for s in ss]
                w(f"| {t} | {P.ENC[enc][0]} | {sum(s['validated'] for s in ss)}/{len(ss)} | {_ms([c['ece'] for c in ch])} | "
                  f"{_ms([c['coverage'] for c in ch])} | {_ms(_vals(ss, 'test', 'ece', 'raw'))} -> {_ms(_vals(ss, 'test', 'ece'))} | "
                  f"{ss[0].get('checkpoint_reload_status_equal')} |")
    w("\n![reliability S1](figures/arlo_rel_synth.png)\n\n![reliability real](figures/arlo_rel_real.png)\n")
    w("**Conformal coverage (alpha = 0.1)**: RHEN split conformal and RHEN adaptive conformal (label delay = horizon/step), seed means. "
      "Split sets equal `metrics.split_conformal` exactly in every run: "
      f"{all(s['splits'][sp]['rhen']['split_equals_metrics'] for rec in (syn, real) for r in rec['metrics']['runs'].values() for s in r['seeds'] if 'rhen' in s['splits']['test'] for sp in s['splits'])}.\n")
    w("| task | split | encoder | split coverage | split size | adaptive coverage | adaptive size |\n|---|---|---|---|---|---|---|")
    for rec, tasks, splits in ((syn, ["s1_regime"], ("test", "test_ood")), (real, list(REAL), ("test",))):
        for t in tasks:
            for k, enc in P.main_keys(t):
                ss = rec["metrics"]["runs"][k]["seeds"]
                for sp in splits:
                    rr = [s["splits"][sp]["rhen"] for s in ss]
                    w(f"| {t} | {sp} | {P.ENC[enc][0]} | {_ms([r['split_coverage'] for r in rr])} | {_ms([r['split_mean_size'] for r in rr], 2)} | "
                      f"{_ms([r['adaptive_coverage'] for r in rr])} | {_ms([r['adaptive_mean_size'] for r in rr], 2)} |")
    w("\n![conformal S1](figures/arlo_conf_synth.png)\n\n![conformal real](figures/arlo_conf_real.png)\n")
    w("**OOD detection on S1 (test_ood positive, seed 0 with 95% block-bootstrap CIs)**\n")
    w("| encoder | AUROC free energy | AUROC max-softmax (T-scaled) | AUROC max-softmax (raw) | diff energy - msp [CI] | hybrid abstain rate test -> test_ood |\n|---|---|---|---|---|---|")
    for k, enc in P.main_keys("s1_regime"):
        o = syn["metrics"]["runs"][k]["seeds"][0]["ood"]
        w(f"| {P.ENC[enc][0]} | {o['auroc']['energy']:.3f} [{o['ci']['energy'][0]:.3f}, {o['ci']['energy'][1]:.3f}] | "
          f"{o['auroc']['msp_calibrated']:.3f} [{o['ci']['msp_calibrated'][0]:.3f}, {o['ci']['msp_calibrated'][1]:.3f}] | {o['auroc']['msp_raw']:.3f} | "
          f"{o['diff_energy_minus_msp']:+.3f} [{o['diff_ci'][0]:+.3f}, {o['diff_ci'][1]:+.3f}] | {o['abstain_rate']['test']:.2f} -> {o['abstain_rate']['test_ood']:.2f} |")
    w(f"\nReference: logreg max-softmax AUROC {syn['metrics']['msp_logreg_ood_auroc']:.3f}.\n\n![OOD ROC](figures/arlo_ood_roc.png)\n")
    w("**Abstention (test)**: the hybrid's verdict (ANSWER/ABSTAIN from RHEN's `GeometricAbstentionGate`: free energy, empty conformal set, "
      "convex-hull distance) against the volatility-based gates of `baselines.py`, all evaluated on the SAME head's errors, at the coverage the "
      "hybrid itself keeps. Seed means; the error of answering everything is shown for reference.\n")
    w("| task | encoder | coverage kept | overall error | hybrid risk | abs_rvz | low_vol | garch_agree | maxprob | random |\n|---|---|---|---|---|---|---|---|---|---|")
    for rec, tasks in ((real, list(REAL)), (syn, ["s1_regime"])):
        for t in tasks:
            for k, enc in P.main_keys(t):
                ab = [s["splits"]["test"]["abstention"] for s in rec["metrics"]["runs"][k]["seeds"]]
                g = _gate_risk(ab)
                w(f"| {t} | {P.ENC[enc][0]} | {_ms([a['hybrid']['coverage'] for a in ab], 2)} | {_ms([a['overall_error'] for a in ab])} | "
                  f"{_ms([a['hybrid']['risk'] for a in ab])} | {g('abs_rvz')} | {g('low_vol')} | {g('garch_agree')} | {g('maxprob')} | {g('random')} |")
    w("\n![risk coverage real](figures/arlo_rc_real.png)\n\n![risk coverage S1 OOD](figures/arlo_rc_synth.png)\n")

    w("**AURC (lower is better), test, seed mean ± sd, on the same head's errors**\n")
    gl = ("maxprob", "conformal_size", "neg_energy", "abs_rvz", "low_vol", "garch_agree", "random")
    w("| task | encoder | " + " | ".join(gl) + " |\n|---|---|" + "---|" * len(gl))
    for rec, tasks in ((real, list(REAL)), (syn, ["s1_regime"])):
        for t in tasks:
            for k, enc in P.main_keys(t):
                ab = [s_["splits"]["test"]["abstention"]["gates"] for s_ in rec["metrics"]["runs"][k]["seeds"]]
                w(f"| {t} | {P.ENC[enc][0]} | " + " | ".join(_ms([g[x]["aurc"] for g in ab if x in g]) for x in gl) + " |")
    w("")
    w("### Parameters, training time and latency (batch of 1, 2 CPU threads, median ms)\n")
    w("| task | head | params | train s (mean) | B3 end-to-end | B3 head only | B2 end-to-end | B2 head only | logreg predict | logreg params |\n"
      "|---|---|---|---|---|---|---|---|---|---|")
    for rec in (syn, real):
        for t, v in rec["metrics"]["latency"].items():
            npt = rec["metrics"]["n_param_table"][t]
            ts = np.mean([s["train_seconds"] for s in rec["metrics"]["runs"][P.key(t, "B3_numeric", "tokens")]["seeds"]])
            w(f"| {t} | B3 head / B2 head | {npt['head_B3']:,} / {npt['head_B2']:,} | {ts:.1f} | {v['B3']['end_to_end']['median_ms']:.2f} | "
              f"{v['B3']['head_only_cached']['median_ms']:.2f} | {v['B2']['end_to_end_shared']['median_ms']:.2f} | "
              f"{v['B2']['head_only_cached']['median_ms']:.2f} | {v['classical']['logreg_predict_proba_median_ms']:.2f} | {v['classical']['logreg_params']} |")
    w(f"\nFrozen backbone parameters (not trained): tiny BERT {real['metrics']['n_param_table'][REAL[0]]['bert_tiny_frozen']:,}; B3 encoder "
      f"{real['metrics']['n_param_table'][REAL[0]]['b3_encoder_frozen']:,}. A later comparison with the standalone RHEN worker's numbers is left to the orchestrator.\n")
    w("**ARLO-02 saving (measured, B2, one decision, choice tasks)**: ")
    parts = []
    for rec in (syn, real):
        for t, v in rec["metrics"]["latency"].items():
            b2 = v["B2"]
            if "tokens" in b2:
                parts.append(f"{t}: {b2['tokens']['naive']} tokens (prefix recomputed for {b2['tokens']['n_options']} options) vs {b2['tokens']['shared']} "
                             f"(prefix once); latency {b2['naive_sequential_N_forwards']['median_ms']:.1f} ms (N forwards), "
                             f"{b2['naive_batched_prefix_recomputed']['median_ms']:.1f} ms (one batch) vs {b2['shared_prefix_once']['median_ms']:.1f} ms "
                             f"-> x{b2['speedup_shared_vs_sequential']:.1f} / x{b2['speedup_shared_vs_batched']:.1f}")
    w("; ".join(parts) + ". The option texts here stand in for the original's prefix+option sequences; the tiny BERT is bidirectional so this "
      "measures compute, not equal outputs.\n\n![ARLO-02 S1](figures/arlo_latency_synth.png)\n\n![ARLO-02 real](figures/arlo_latency_real.png)\n")

    w("### Where it does not work / limits\n")
    r1 = h["H6"]
    best = max(r1["per_encoder"].items(), key=lambda kv: kv[1]["auroc"])
    sm = syn["metrics"]["baselines"]["s1_regime"]["models"]["logreg"]["test"]["accuracy"]["value"]
    s_acc = np.mean(_vals(_runs(syn, "s1_regime", "B3_numeric", "tokens"), "test", "accuracy"))
    w(f"- No claim that the head beats the classical numeric baselines is supported. r1: best head ({best[0]}) AUROC {best[1]['auroc']:.3f} vs "
      f"logreg {r1['logreg']['auroc']:.3f} (H6 {_hl(r1['holds'])}: it matches, well inside the baselines' wide CIs, on a task whose signal is "
      f"trailing volatility; B2 with raw numbers is unstable, see the rendering table). S1: B3 accuracy {s_acc:.3f} vs logreg {sm:.3f}. On r2 and r4 "
      "(near chance / noisy) there is nothing learnable above the baselines' level and the majority class is hard to beat; what the hybrid adds "
      "there is calibrated probabilities, conformal sets and an explicit verdict, not accuracy.")
    w("- H3 is close to vacuous on the binary tasks: the verdict almost never abstains (free energy is undefined for the Noul head and empty "
      "conformal sets are rare), so 'hybrid risk' equals the risk of answering everything; the informative comparison is the AURC table "
      "below and the risk-coverage curves of the head's own max-probability and conformal-size gates against the volatility gates.")
    w("- Head training overfits fast on the real tasks (validation loss rises after 0-6 epochs, see learning curves); early stopping on the "
      "small val split picks the epoch, and several runs are unstable across seeds (large seed sd for B2 raw on r1).")
    w("- A frozen text encoder reads numbers through word-pieces; the rendering study above shows whether any rendering closes the gap to the "
      "numeric-native B3 (see the table: differences within seed spread are not evidence). B3 itself is tiny and pretrained on a few thousand "
      "states; its masked-value loss only shows it learned the marginal/correlation structure of the 15 evidence numbers.")
    w("- All hypothesis tests use 3 seeds on fixed splits: SEs are of the seed mean only and understate the uncertainty from the few independent "
      "market episodes; real-data CIs for the baselines are block-bootstrap CIs and the head's seed spread is not comparable to them.")
    w("- The `validated` status is only as good as the tolerances (pre-set, ECE <= 0.10, binomial coverage) and the small, autocorrelated, "
      "time-ordered val split; a PASS is not a guarantee under shift (S1 test_ood shows coverage loss). The free-energy detector is defined only "
      "for the choice head (not the binary Noul head); the hull detector uses the head's steered query vs the option vectors and its threshold "
      "is a val quantile, so about 5% of in-distribution states are flagged by construction.")
    w("- R3 (5-level score) is not covered (only Choice and Noul are implemented). B2 weights are public (pretrained on text, not on market "
      "data); Hugging Face model id and revision are in the record config. S1 is a simulator: its OOD result says nothing about real regime shifts.")
    return L
