"""Report section for decide_data (decision-engine inputs). Every number is read from the recorded JSON runs."""

from __future__ import annotations

import pathlib

from axiom.core.registry import load_run
from axiom.viz import plots_decide_data as P

REAL = ("r1_vol_high_next_20d", "r2_drawdown_10pct_next_60d", "r3_tail_risk_level", "r4_stance")
MET = {"r1_vol_high_next_20d": "auroc", "r2_drawdown_10pct_next_60d": "auroc", "r3_tail_risk_level": "auroc_ovr",
       "r4_stance": "auroc_ovr", "s1_regime": "accuracy"}


def _c(d, nd=3):
    return "n/a" if d is None or d.get("value") is None else (
        f"{d['value']:.{nd}f} [{d['lo']:.{nd}f}, {d['hi']:.{nd}f}]" if d.get("lo") is not None else f"{d['value']:.{nd}f}")


def _table(task_res, split, binary, ordinal=False):
    cols = ["accuracy", "log_loss", "brier", "ece"] + (["auroc", "balanced_accuracy", "f1_yes"] if binary else
                                                      ["macro_f1", "auroc_ovr"] + (["mae_levels"] if ordinal else []))
    L = ["| model | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for m, v in task_res["models"].items():
        L.append(f"| {m} | " + " | ".join(_c(v[split].get(c)) for c in cols) + " |")
    return L


def build(fig_dir: pathlib.Path) -> list[str]:
    fig_dir = pathlib.Path(fig_dir)
    rr, rs = load_run("decide_data_real"), load_run("decide_data_synthetic")
    real, syn = rr["metrics"]["tasks"], rs["metrics"]["task"]
    P.label_rates(rr, fig_dir / "decide_label_rates.png")
    rt = [(t, "test") for t in REAL]
    st = [("s1_regime", "test"), ("s1_regime", "test_ood")]
    P.reliability(rr, fig_dir / "decide_reliability_real.png", rt)
    P.reliability(rs, fig_dir / "decide_reliability_synth.png", st)
    P.risk_coverage(rr, fig_dir / "decide_riskcov_real.png", rt)
    P.risk_coverage(rs, fig_dir / "decide_riskcov_synth.png", st)
    P.baseline_forest(rr, fig_dir / "decide_baselines_real.png", rt, MET)
    P.baseline_forest(rs, fig_dir / "decide_baselines_synth.png", st, MET)

    L = ["## Decision-engine inputs: typed tasks, evidence, baselines (decide_data)\n"]
    w = L.append
    w(f"> Records `decide_data_real` (run `{rr['run_id']}`, REAL US data) and `decide_data_synthetic` (run `{rs['run_id']}`, "
      "SIMULATED, says nothing about markets). Datasets are JSONL in RHEN's decision format under `data/decisions/`.\n")
    w("| task | split | n | label rate / class counts | SHA-256 |\n|---|---|---|---|---|")
    for rec in (rs, rr):
        for k, v in rec["metrics"]["datasets"].items():
            lr = v["label_rate"]
            lr = f"{lr:.3f}" if isinstance(lr, float) else "[" + ", ".join(f"{x:.2f}" for x in lr) + "]"
            w(f"| {k.split('/')[0]} | {k.split('/')[1]} | {v['n']} | {lr} | `{v['sha256'][:12]}` |")
    lk = rr["metrics"]["leakage_check"]
    w(f"\nNo-look-ahead check on the real series: all data after {lk['cut_date']} replaced by noise; evidence at "
      f"{lk['n_checked']} earlier dates changed by at most {lk['max_abs_diff']:g} (NaN pattern identical: "
      f"{lk['nan_pattern_equal']}); evidence after the cut did change ({lk['changed_after_cut']}).\n")
    w("### Label rates over time\n\n![label rates](figures/decide_label_rates.png)\n")
    w("### Real tasks: baselines on the time-ordered test split (95% moving-block bootstrap CIs)\n")
    for t in REAL:
        r = real[t]
        w(f"**{t}** (train n={r['n_train']}, test n={r['n']['test']}, test class counts {r['base_rate']['test']})\n")
        L.extend(_table(r, "test", r["n_classes"] == 2 and t != "r3_tail_risk_level", t == "r3_tail_risk_level"))
        w("")
    w("![baselines real](figures/decide_baselines_real.png)\n")
    w("### Calibration and conformal sets (real, test)\n\n![reliability real](figures/decide_reliability_real.png)\n")
    w("| task | model | split-conformal coverage (target 0.90) | mean set size | adaptive coverage | adaptive set size |\n"
      "|---|---|---|---|---|---|")
    for t in REAL:
        m = real[t]["gate_model"]
        c = real[t]["models"][m]["test"]["conformal"]
        w(f"| {t} | {m} | {c['split']['coverage']:.3f} | {c['split']['mean_size']:.2f} | {c['adaptive']['coverage']:.3f} "
          f"| {c['adaptive']['mean_size']:.2f} |")
    w("\nSplit conformal is calibrated on the earlier validation block and applied to a later period, so exchangeability is "
      "violated; adaptive conformal (labels revealed after the horizon) tracks the target better at the cost of larger sets.\n")
    w("### Abstention gates: risk-coverage (real, test)\n\n![risk coverage real](figures/decide_riskcov_real.png)\n")
    w("| task | overall error | " + " | ".join(f"AURC {g}" for g in ("maxprob", "abs_rvz", "low_vol", "garch_agree", "random")) +
      " |\n|---|---|" + "---|" * 5)
    for t in REAL:
        a = real[t]["abstention"]["test"]
        w(f"| {t} | {a['overall_error']:.3f} | " + " | ".join(_c(a[g]["aurc"]) for g in
                                                           ("maxprob", "abs_rvz", "low_vol", "garch_agree", "random")) + " |")
    w("\nA gate helps only if its AURC CI lies clearly below the random gate's (about the overall error).\n")
    w("### Synthetic S1 (known truth): in-distribution vs shifted test\n")
    for s in ("test", "test_ood"):
        w(f"**{s}** (n={syn['n'][s]})\n")
        L.extend(_table(syn, s, False))
        w("")
    w("![baselines synthetic](figures/decide_baselines_synth.png)\n")
    w("![reliability synthetic](figures/decide_reliability_synth.png)\n")
    w("![risk coverage synthetic](figures/decide_riskcov_synth.png)\n")
    cf = syn["models"]["logreg"]
    w("Conformal for logreg: " + "; ".join(
        f"{s}: split coverage {cf[s]['conformal']['split']['coverage']:.3f} (size {cf[s]['conformal']['split']['mean_size']:.2f}),"
        f" adaptive {cf[s]['conformal']['adaptive']['coverage']:.3f} (size {cf[s]['conformal']['adaptive']['mean_size']:.2f})"
        for s in ("test", "test_ood")) + ".\n")
    w("### Where it does not work / limits\n")
    r1, r2, r4 = real[REAL[0]], real[REAL[1]], real[REAL[3]]
    w(f"- R1 (vol regime) is informative (best AUROC {_c(r1['models']['rvz_logit']['test']['auroc'])} for trailing-vol z-score alone) "
      f"and flexible models do not beat the trivial vol logits. R2 (10% drawdown in 60d) is close to chance: AUROC "
      f"{_c(r2['models']['logreg']['test']['auroc'])} for logreg, and accuracy of every learned model is below the majority "
      f"baseline's {_c(r2['models']['majority']['test']['accuracy'])}. R4 (stance) is noisy by construction: majority accuracy "
      f"{_c(r4['models']['majority']['test']['accuracy'])} beats all learned models.")
    w("- Few independent crises: the test block holds a handful of volatility episodes; labels of neighbouring decision dates "
      "(3 days apart) overlap by 20-60 days, so effective sample sizes are far below n. Block-bootstrap CIs account for serial "
      "dependence but not for the small number of regimes; all CIs are wide.")
    w("- Label leakage risks: evidence is past-only (tested), but label definitions use windows after the decision date; "
      "thresholds for R1/R3 use only past data. The embargo equals the label horizon between splits. Selecting the gate model "
      "on validation and any tuning on the single test period is not independent evidence.")
    w("- The stance label is the ex-post best of three positions by a realised 21-day mean-variance utility (risk aversion 4): "
      "it is dominated by realised mean noise; 'neutral' is rarely best. S1 is a simulator: the regime is the latent state at "
      "the decision date, not a forecast, and absolute-level baselines fail badly under the 2x-volatility OOD shift.")
    w("- Only the market return, 25 portfolios, VIX, 10Y-2Y and HY spread are used (HY from late 2023 only, in the state when "
      "available but not in the classical vector). TimesFM is not used. kNN with unsmoothed probabilities has large log loss.")
    return L
