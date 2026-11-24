"""Report section for the decision pipeline (records ``decision_pipeline_*``). Every number is read from a recorded run."""

from __future__ import annotations

import pathlib

import numpy as np

from axiom.core.registry import load_run
from axiom.viz import plots_decision_pipeline as P


def _f(x, nd=3):
    return "n/a" if x is None else f"{x:.{nd}f}"


def _ci(v, nd=2):
    return "n/a" if v is None else f"[{v[0]:.{nd}f}, {v[1]:.{nd}f}]"


def _pc(x, nd=1):
    return "n/a" if x is None else f"{x * 100:.{nd}f}%"


def _cd(d, scale=1.0, nd=2):
    if not d or d.get("value") is None:
        return "n/a"
    lo = "?" if d.get("lo") is None else f"{d['lo'] * scale:.{nd}f}"
    hi = "?" if d.get("hi") is None else f"{d['hi'] * scale:.{nd}f}"
    return f"{d['value'] * scale:.{nd}f} [{lo}, {hi}]"


def build(fig_dir: pathlib.Path) -> list[str]:
    bt, ab = load_run("decision_pipeline_backtest"), load_run("decision_pipeline_abstention")
    aug, sim = load_run("decision_pipeline_augmentation"), load_run("decision_pipeline_sim_rows")
    au = load_run("decision_pipeline_audit")
    fig_dir = pathlib.Path(fig_dir)
    P.equity_curves(bt, fig_dir / "dpipe_equity.png")
    P.drawdowns(bt, fig_dir / "dpipe_drawdown.png")
    P.exposure(bt, fig_dir / "dpipe_exposure.png")
    P.sharpe_ci(bt, fig_dir / "dpipe_sharpe.png")
    P.abstention(ab, fig_dir / "dpipe_abstention.png")
    P.augmentation(aug, fig_dir / "dpipe_augmentation.png")
    P.audit_overhead(au, fig_dir / "dpipe_audit.png")
    m, cfg = bt["metrics"], bt["config"]
    st = m["strategies"]
    L = ["## Decision pipeline: engine -> calibration -> conformal -> abstention -> policy, paper-traded on real data (Phase 5 capstone)", ""]
    L += [f"*Records: `decision_pipeline_backtest` (real), `decision_pipeline_abstention` (real), `decision_pipeline_augmentation` (real "
          f"evaluation; training also used {int(np.mean(aug['config']['n_synthetic_rows_in_training_per_seed']))} SYNTHETIC rows per seed), "
          "`decision_pipeline_sim_rows` (SYNTHETIC), `decision_pipeline_audit` (real decisions). "
          f"Real data: pinned Fama-French daily factors (US market, Mkt-RF + RF) and the evidence datasets; test window "
          f"{cfg['start']} to {cfg['end']} ({cfg['n_decisions']} decisions, every {cfg['decision_step_days']} trading days, positions held "
          "in between), train <= 2009, validation 2010-2016. This is paper trading on a historical sample, not a live record.*", ""]
    L += ["### 1. Rules fixed before looking at test results", "",
          "* **Engine** per task chosen by validation log-loss after temperature scaling among {logistic regression, Arlo-style head on the "
          "frozen numeric-token encoder B3 (eligible only if its saved `validated` status is true)}. **RHEN trained from scratch is not a "
          "candidate**: in the earlier `rhen_engine` / `rhen_scaleup` studies it did not learn the 15-number state on a CPU budget.",
          f"* **Calibration / conformal**: temperature and split-conformal (alpha = {cfg['alpha']}) on validation.",
          f"* **Gate**: candidates trailing-vol z-score (two signs), max-prob, GARCH agreement, conformal-set size; threshold = validation "
          f"quantile giving {int(cfg['gate_coverage_val'] * 100)}% coverage; gate chosen by the answered-row validation log-loss.",
          f"* **Policy**: exposure grid {cfg['exposures']}, no shorting, leverage <= 1; score(option) = sum_s P(s) payoff[option, s] with payoffs "
          f"estimated on TRAIN (realised mean-variance utility, A = {cfg['risk_aversion']}); ABSTAIN holds the previous position (sensitivity: 50%). "
          "Combined rule = minimum of the r1 and r4 exposures.",
          f"* **Baselines**: buy & hold; trailing-vol targeting w = min(1, sigma*/rv21), sigma* = {cfg['tvt_sigma_star_ann_pct']:.1f}% (train-period vol).",
          f"* **Costs**: {cfg['primary_cost_bps']:.0f} bps primary, 0 and 20 bps sensitivity. **Configurations evaluated on test: "
          f"{cfg['true_number_of_test_configurations']}** (plus selection trials on validation: {cfg['selection_trials_on_val']}).", ""]
    # engine table
    L += ["| task | candidate | eligible | val log-loss (T-scaled) | temperature | test log-loss (report only) | chosen |", "|---|---|---|---|---|---|---|"]
    for t, s in m["engine_selection"].items():
        for n, c in s["candidates"].items():
            L.append(f"| {t} | {n} | {c['eligible']} | {_f(c['val_logloss_T_scaled'], 4)} | {_f(c['temperature'], 2)} | "
                     f"{_f(c['test_logloss_report_only'], 4)} | {'**yes**' if n == s['chosen'] else ''} |")
    L += ["", "| task | gate chosen on val | val risk (answered) | val risk (all) | threshold |", "|---|---|---|---|---|"]
    for t, s in m["engine_selection"].items():
        g = s["gates"]["chosen"]
        gg = s["gates"]["gates"][g]
        L.append(f"| {t} | {g} | {_f(gg['val_risk_answered'], 4)} | {_f(gg['val_risk_all'], 4)} | {_f(gg['threshold'], 3)} |")
    L.append("")
    # backtest table
    L += ["### 2. Paper-trading results (net of 5 bps, real US market)", "",
          "| strategy | CAGR | ann. vol | Sharpe [boot 95% CI] | HAC SE | max DD | turnover/yr | mean exposure | dSharpe vs B&H [CI] | dSharpe vs TVT [CI] | DSR (N=" +
          f"{m['n_trials']}) | EXECUTE/ABSTAIN/BLOCKED |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, s in st.items():
        vb = "-" if s["vs_bh"] is None else f"{s['vs_bh']['sharpe_diff']:.2f} {_ci(s['vs_bh']['ci'])}"
        vt = "-" if s["vs_tvt"] is None else f"{s['vs_tvt']['sharpe_diff']:.2f} {_ci(s['vs_tvt']['ci'])}"
        oc = s["outcome_counts"]
        L.append(f"| {P.LAB[k]} | {_pc(s['cagr'])} | {_pc(s['ann_vol'])} | {s['sharpe']:.2f} {_ci(s['sharpe_boot_ci'])} | {s['sharpe_se_hac']:.2f} | "
                 f"{_pc(s['max_drawdown'])} | {s['turnover_per_year']:.1f} | {s['mean_exposure']:.2f} | {vb} | {vt} | "
                 f"{_f(m['dsr_over_all_configs'][k]['dsr'], 2)} | " + ("-" if oc is None else f"{oc['EXECUTE']}/{oc['ABSTAIN']}/{oc['BLOCKED']}") + " |")
    L += ["", "Cost sensitivity (net Sharpe):", "", "| strategy | 0 bps | 5 bps | 20 bps | CAGR 20 bps |", "|---|---|---|---|---|"]
    for k, s in st.items():
        L.append(f"| {P.LAB[k]} | {s['cost_0bps']['sharpe']:.2f} | {s['sharpe']:.2f} | {s['cost_20bps']['sharpe']:.2f} | {_pc(s['cost_20bps']['cagr'])} |")
    pb = m["pbo"]
    ds = m["dsr_over_all_configs"]
    best = max(st, key=lambda k: st[k]["sharpe"])
    ref = {k: st[k] for k in ("bh", "tvt")}
    beats = [k for k in st if k not in ("bh", "tvt") and ((st[k]["vs_bh"] or {}).get("ci_excludes_zero") and st[k]["vs_bh"]["sharpe_diff"] > 0)]
    beats_t = [k for k in st if k not in ("bh", "tvt") and ((st[k]["vs_tvt"] or {}).get("ci_excludes_zero") and st[k]["vs_tvt"]["sharpe_diff"] > 0)]
    L += ["", f"**Multiple testing.** {m['n_trials']} configurations were evaluated on the test period; the highest net Sharpe is "
          f"`{best}` ({st[best]['sharpe']:.2f}); its Deflated Sharpe (PSR against the expected maximum of {m['n_trials']} trials, trial "
          f"variance {m['dsr_var_sr_per_period_trials']:.2e} per period) is {_f(ds[best]['dsr'], 2)}. PBO (CSCV, S={pb['S']}, "
          f"{pb['n_combos']} combos) = {_f(pb['pbo'], 2)} over the {pb['n_strategies']} strategies (they are highly correlated variants of one exposure signal, "
          "so PBO is a rough guide only).", ""]
    L += ["**Verdict (computed from the table).** " +
          (f"Strategies whose paired Sharpe-difference CI vs buy-and-hold excludes zero on the positive side: {', '.join(P.LAB[k] for k in beats)}. "
           if beats else "No strategy has a Sharpe-difference CI vs buy-and-hold that excludes zero on the positive side. ") +
          (f"Versus trailing-vol targeting: {', '.join(P.LAB[k] for k in beats_t)}. " if beats_t else
           "No engine-based strategy beats trailing-vol targeting with a CI excluding zero. ") +
          f"Buy-and-hold: Sharpe {ref['bh']['sharpe']:.2f}, max DD {_pc(ref['bh']['max_drawdown'])}; trailing-vol targeting: Sharpe "
          f"{ref['tvt']['sharpe']:.2f}, max DD {_pc(ref['tvt']['max_drawdown'])}.", ""]
    # episodes
    L += ["### 3. Episodes derived from the data (buy-and-hold drawdown >= 10%, peak -> trough -> recovery)", "",
          "| peak | trough | depth | " + " | ".join(P.LAB[k] for k in ("bh", "tvt", "eng_r1", "eng_r1_abs", "eng_r4", "combined_abs")) + " |",
          "|---|---|---|" + "---|" * 6]
    for e in m["episodes"]:
        r = e["peak_to_trough_return"]
        L.append(f"| {e['episode']['peak']} | {e['episode']['trough']} | {_pc(e['episode']['depth'])} | " +
                 " | ".join(_pc(r[k]) for k in ("bh", "tvt", "eng_r1", "eng_r1_abs", "eng_r4", "combined_abs")) + " |")
    L += ["", "(Net return peak to trough of each strategy; episodes are picked by the drawdown rule, not by hand; a handful of independent events.)", ""]
    for f, c in (("dpipe_equity", "Equity curves net of costs"), ("dpipe_drawdown", "Drawdowns"), ("dpipe_exposure", "Exposure over time with abstention shading"),
                 ("dpipe_sharpe", "Sharpe with bootstrap CIs and paired differences")):
        L += [f"![{c}](figures/{f}.png)", ""]
    # RQ4
    q = ab["metrics"]
    L += ["### 4. RQ4: is abstaining worth it?", "",
          f"Utility = realised mean-variance (A = {q['r1']['risk_aversion']}, daily units) of the policy exposure over the next 20/21 days, in "
          "units of 1e-4 per window; block bootstrap (blocks of 10 consecutive decisions, 95% CI). 'selection' = utility on answered rows minus "
          "all rows (same engine exposures); 'net' = overall utility of the gated strategy (fallback = hold) minus ungated, i.e. net of the cost "
          "of idling; p = fraction of 500 random gates of equal size that do at least as well.", ""]
    for t in ("r1", "r4"):
        L += [f"**{t}** (n={q[t]['n']}; ungated mean utility {q[t]['overall']['utility_engine_mean'] * 1e4:.2f}e-4)", "",
              "| gate | answered | selection effect [CI] | p vs random | net effect [CI] | p vs random | AURC gap log-loss [CI] |", "|---|---|---|---|---|---|---|"]
        for g, v in q[t]["gates"].items():
            L.append(f"| {g}{' *' if v['is_task_gate'] else ''} | {_pc(v['answer_rate_test'], 0)} | {_cd(v['selection_effect'], 1e4)} | "
                     f"{_f(v['p_selection_vs_random'], 3)} | {_cd(v['net_effect_after_idle_cost'], 1e4)} | {_f(v['p_net_vs_random'], 3)} | "
                     f"{_cd(v['aurc_gap_logloss'], 1, 4)} |")
        L.append("")
    pos = [(t, g) for t in ("r1", "r4") for g, v in q[t]["gates"].items()
           if v["net_effect_after_idle_cost"]["lo"] is not None and v["net_effect_after_idle_cost"]["lo"] > 0]
    sel_pos = [(t, g) for t in ("r1", "r4") for g, v in q[t]["gates"].items()
               if v["selection_effect"]["lo"] is not None and v["selection_effect"]["lo"] > 0]
    L += ["(* = gate chosen on validation. AURC gap = area under the risk-coverage curve of the per-row log-loss minus the random-gate value "
          "(= overall mean); negative = the gate helps forecasts.)", "",
          "**Selection effect** (answered-day utility above all-day utility) with a CI excluding zero: " +
          (", ".join(f"{t}/{g}" for t, g in sel_pos) if sel_pos else "none") + ". A small p vs random for the NET effect only says the gate beats "
          "random abstention, which itself hurts because it freezes positions at random; it is not evidence of a gain over not abstaining.", "",
          "**Verdict.** " + (f"Net-of-idle-cost utility gains whose CI excludes zero: {', '.join(f'{t}/{g}' for t, g in pos)}." if pos else
                             "No gate has a net-of-idle-cost utility gain whose bootstrap CI excludes zero (null result)."), "",
          "![RQ4](figures/dpipe_abstention.png)", ""]
    # RQ3
    ra = aug["metrics"]
    runs = ra["runs"]
    L += ["### 5. RQ3: does simulated-regime augmentation help on REAL data?", "",
          f"Task r1. Engines trained on real train rows only vs real + about {int(np.mean(ra['n_synthetic_rows_per_seed']))} SIMULATED rows per seed "
          "(`simulate_regime_market`, normal plus 2x-vol Student-t(3) regimes; synthetic, in the separate record `decision_pipeline_sim_rows`; "
          f"VIX/term-spread are missing for them; the simulated r1 label rate is {np.mean([x['label_rate'] for x in sim['metrics']['per_seed']]):.2f}). Temperature and conformal quantile are fitted on the REAL validation split in both arms and everything "
          f"is evaluated on the REAL test split ({len(set(r['seed'] for r in runs))} seeds; seeds vary the heads and the simulated draws).", "",
          "| engine | group (n) | condition | log-loss | ECE | coverage (target 0.90) | mean set size |", "|---|---|---|---|---|---|---|"]
    engines = sorted({r["engine"] for r in runs})
    for eng in engines:
        for g, n in ra["groups"].items():
            for cond in ("real_only", "real_plus_sim"):
                rr = [r["groups"][g] for r in runs if r["engine"] == eng and r["condition"] == cond]

                def ms(k, rr=rr):
                    v = [x[k] for x in rr]
                    return f"{np.mean(v):.3f} ± {np.std(v, ddof=1) if len(v) > 1 else 0:.3f}"

                L.append(f"| {eng} | {g} ({n}) | {cond} | {ms('log_loss')} | {ms('ece')} | {ms('coverage')} | {ms('mean_set_size')} |")
    L.append("")
    d_ll = {}
    for eng in engines:
        a = {r["seed"]: r["groups"]["all"]["log_loss"] for r in runs if r["engine"] == eng and r["condition"] == "real_only"}
        b = {r["seed"]: r["groups"]["all"]["log_loss"] for r in runs if r["engine"] == eng and r["condition"] == "real_plus_sim"}
        d = np.array([b[s] - a[s] for s in a])
        d_ll[eng] = (d.mean(), d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan"))
    L += ["Paired change (real + simulated minus real only; mean over seeds ± SE of the mean over seeds):", "",
          "| engine | group | d log-loss | d ECE | d coverage |", "|---|---|---|---|---|"]
    for eng in engines:
        for g in ra["groups"]:
            row = []
            for k in ("log_loss", "ece", "coverage"):
                a_ = {r["seed"]: r["groups"][g][k] for r in runs if r["engine"] == eng and r["condition"] == "real_only"}
                b_ = {r["seed"]: r["groups"][g][k] for r in runs if r["engine"] == eng and r["condition"] == "real_plus_sim"}
                d_ = np.array([b_[x] - a_[x] for x in a_])
                row.append(f"{d_.mean():+.3f} ± {d_.std(ddof=1) / np.sqrt(len(d_)):.3f}")
            L.append(f"| {eng} | {g.split('(')[0]} | " + " | ".join(row) + " |")
    L.append("")
    L += ["**Verdict.** Mean paired change of the overall real-test log-loss from adding simulated rows (positive = worse): " +
          "; ".join(f"{e}: {v[0]:+.4f} (SE {v[1]:.4f})" for e, v in d_ll.items()) + ". Differences within about 2 SE are not distinguishable from "
          f"zero with {len(set(r['seed'] for r in runs))} seeds; the logistic-regression arm is deterministic given the data, so its seed spread reflects only the simulated draws.", "",
          "![RQ3](figures/dpipe_augmentation.png)", ""]
    # audit
    a = au["metrics"]
    tt = a["tamper_tests"]
    L += ["### 6. Audit trail (RHEN ActionCard + ActionStagingEngine + MerkleActionLedger)", "",
          f"{a['n_logged']} decisions of the combined+gate strategy were staged as HMAC-SHA256-signed ActionCards (per-run random key, never stored or logged; "
          "RHEN imported only via `load_rhen`) and appended to the Merkle ledger. Untouched trail verifies: "
          f"{a['verify_untouched']['ok']}; inclusion proofs verified for {a['inclusion_proofs_sample']['n']} sampled leaves: "
          f"{a['inclusion_proofs_sample']['all_verified']}. Tamper tests (each must FAIL verification): ", "",
          "| tamper | detected |", "|---|---|"]
    for k in ("modify_payload", "drop_entry", "reorder", "modify_status", "truncate", "old_proof_vs_reordered_root"):
        L.append(f"| {k} | {tt[k]['detected']} |")
    L += ["", "Measured per-decision overhead (wall clock, shared CPU; RHEN's own README performance claims are not used here):", "",
          "| ledger size | stage (mean us) | stage (last 100, us) | verify HMAC (us) | proof generate (us) | proof verify (us) |", "|---|---|---|---|---|---|"]
    for n in sorted(a["overhead_by_ledger_size"], key=int):
        o = a["overhead_by_ledger_size"][n]
        L.append(f"| {n} | {o['stage_us_mean']:.0f} | {o['stage_us_last_100_mean']:.0f} | {o['verify_hmac_us']:.0f} | "
                 f"{o['proof_generate_us_median']:.0f} | {o['proof_verify_us_median']:.0f} |")
    L += ["", f"For scale, one full pipeline decision (engine forward, sets, gate, policy) takes a median of {a['pipeline_decision_us']['median_us']:.0f} us. "
          "RHEN rebuilds the whole Merkle tree on every append, so staging cost grows with ledger size (see table). The ledger and cards live in one "
          "process: it is tamper-EVIDENT against someone holding an earlier root, not tamper-proof against a compromised process, and an ephemeral key "
          "means a stored trail cannot be re-verified after the run.", "", "![audit overhead](figures/dpipe_audit.png)", ""]
    L += ["### Where it does not work / limits", "",
          f"* The test period ({cfg['start']} to {cfg['end']}, {len(m['episodes'])} derived drawdown episodes) offers very few independent events; Sharpe CIs are wide and block "
          "bootstraps reflect serial dependence, not the scarcity of episodes. Labels and utility windows overlap.",
          f"* The pre-registered policy (payoffs estimated on the 1991-2009 train rows, which contain two large bear markets) de-risks heavily: mean exposure "
          f"{st['eng_r1']['mean_exposure']:.2f} (r1), {st['eng_r4']['mean_exposure']:.2f} (r4), {st['combined']['mean_exposure']:.2f} (combined) against "
          f"{st['tvt']['mean_exposure']:.2f} for trailing-vol targeting, with turnover {st['eng_r1']['turnover_per_year']:.1f}/yr for r1. In a test period "
          "dominated by a rising market this costs return; lower drawdown comes mostly from lower exposure, not from demonstrated timing skill. "
          "Next-20-day volatility IS predictable, but that is already captured by trailing volatility.",
          "* Trailing-vol targeting is the strong simple baseline and carries almost all of the volatility-timing information; "
          "the engines add nothing demonstrable beyond it unless stated in the verdict above.",
          "* 12 configurations on one test sample, plus selection on validation: apply the Deflated Sharpe, not the raw Sharpe.",
          "* Stance (r4) labels are noisy by construction; r2 (10% drawdown in 60 days) is near chance and is not used.",
          "* Simulated augmentation uses a toy regime simulator; it is not market data and may hurt (see RQ3 table).",
          "* A closure-precomputed weight series passes the backtest engine's prefix check trivially; the causal guarantee comes from the pipeline-level "
          "prefix-invariance test, from past-only evidence, and from train/val-only fitting.",
          "* Costs: proportional bps on traded notional only (no market impact, financing, taxes); the market is a frictionless index return.",
          "* The audit trail is a software ledger; RHEN performance claims remain UNVERIFIED except for the overhead measured above.", ""]
    return L
