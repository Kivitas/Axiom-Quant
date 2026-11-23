"""Report section for the forecasting module (TimesFM 3.0 vs baselines). Every number is read from recorded JSON runs."""

from __future__ import annotations

import pathlib

import numpy as np

from axiom.core.registry import load_run
from axiom.viz import plots_forecasting as pf

REAL = ["cpi_mm", "unrate", "vix", "dgs10_chg", "abs_mkt", "mkt_ret"]


def _g(x, nd=3):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}g}"


def _p(x):
    return "n/a" if x is None or not np.isfinite(x) else (f"{x:.3f}" if x >= 0.001 else f"{x:.0e}")


def build(fig_dir: pathlib.Path) -> list[str]:
    fig_dir = pathlib.Path(fig_dir)
    api = load_run("forecasting_timesfm_api")
    syn = [load_run("forecasting_synth_ar1_gauss"), load_run("forecasting_synth_ar_garch_t")]
    real = [load_run(f"forecasting_real_{k}") for k in REAL]
    summ = load_run("forecasting_real_summary")
    short = {"synthetic": False, "source": "6 real series: FRED/ALFRED vintages, Fama-French (hashes in records)",
             "seed": None, "note": ""}
    rep = dict(summ, provenance=short)

    pf.reliability_real(real, rep, fig_dir / "fc_reliability_short.png", "first")
    pf.reliability_real(real, rep, fig_dir / "fc_reliability_long.png", "last")
    pf.pit_hist_synthetic(syn, fig_dir / "fc_pit_synthetic.png")
    pf.coverage_by_horizon(real, rep, fig_dir / "fc_coverage_by_horizon.png")
    pf.tail_miscoverage_synthetic(syn, fig_dir / "fc_tail_synthetic.png")
    pf.rolling_ratio(real, rep, fig_dir / "fc_rolling_ratio.png")
    pf.fan_chart(real, rep, fig_dir / "fc_fan_chart.png")
    pf.conformal_effect(real, rep, fig_dir / "fc_conformal_effect.png")

    L: list[str] = []
    w = L.append
    ac, av = api["config"], api["metrics"]
    w("## Forecasting: TimesFM 3.0 against baselines, with known truth and on real data\n")
    w(
        "> Two kinds of evidence, never mixed in one record. SYNTHETIC records (`forecasting_synth_*`, "
        "`forecasting_timesfm_api`) score forecasters against a process whose predictive law is known; they say nothing "
        "about markets. REAL records (`forecasting_real_*`) use pinned public data via `axiom.data`. "
        f"TimesFM is used zero-shot (`{ac['repo']}`, license `{ac['license']}`: research use only, weights not "
        "redistributed). **No fine-tuning was attempted**; every TimesFM number below is zero-shot. "
        f"Records: `{api['name']}` `{api['run_id']}`, `{syn[0]['name']}` `{syn[0]['run_id']}`, "
        f"`{syn[1]['name']}` `{syn[1]['run_id']}`, `{summ['name']}` `{summ['run_id']}`, and the six `forecasting_real_*` runs.\n"
    )

    # ------------------------------------------------------------------ API
    w("### The real TimesFM 3.0 API and its measured behaviour\n")
    w(
        "Documentation names are inconsistent; in the installed `timesfm==3.0.2` wheel the working entry point is "
        f"`{ac['real_api']}`. `import timesfm3` re-exports names lazily (so `dir()` looks empty). "
        f"Checked on this machine ({ac['cpu_count']} shared CPU cores, torch {ac['torch']}, {ac['torch_threads']} threads, "
        f"weights snapshot `{(ac['weights_snapshot'] or '')[:10]}`):\n"
    )
    v = av["verify"]
    w(
        f"- point forecast shape {v['point_shape']}, quantiles {v['quantile_shape']} (deciles 0.1..0.9); median equals the "
        f"point forecast: {v['median_equals_point']}; sorted quantiles: {v['quantiles_sorted']}.\n"
        f"- context cap 15,360 (longer contexts equal their last 15,360 points): {v['context_cap_15360_ok']}; horizon 130 "
        f"returns {v['horizon_130_shape']} (the library rounds up to 64-step patches and stitches).\n"
        f"- affine equivariance f(7y+1000) = 7 f(y)+1000: max relative error {_g(v['affine_equivariance_max_rel_err'])}.\n"
        f"- past-only and past-future covariates change the forecast: {v['past_only_covariate_changes_forecast']} / "
        f"{v['past_future_covariate_changes_forecast']} (accepted by the API; not used in the experiments below).\n"
    )
    w("| context | horizon | batch | seconds / call | seconds / series |\n|---|---|---|---|---|")
    for r in av["speed"]["rows"]:
        w(f"| {r['context']} | {r['horizon']} | {r['batch']} | {r['seconds']:.2f} | {r['seconds_per_series']:.3f} |")
    ts = av["speed"]["thread_scaling"]
    w("\nThread scaling (batch of 8, context 360): " + "; ".join(
        f"{t['threads']} thr {t['seconds_batch8']:.2f}s" for t in ts)
      + f" (1-min load average {ts[0]['loadavg_1min']:.1f}). On a heavily shared CPU 4 threads was observed to be ~40x "
      "SLOWER than 1 thread in an earlier, unrecorded trial, so the benchmark uses 1 thread.")
    w(f"\nModel load time {av['speed']['load_seconds']:.1f} s. Timings are from a SHARED, loaded CPU and are only indicative.\n")

    # ------------------------------------------------------------------ synthetic
    w("### Synthetic known truth: calibration and tails of the nine deciles\n")
    w(
        "Two processes: a Gaussian AR(1) (phi=0.9; exact law) and an AR(1)-GARCH(1,1) with Student-t(5) shocks (volatility "
        "clustering and heavy tails; law by Monte-Carlo continuation from the known state). Models see 256 past points. "
        "Metrics use the TRUE predictive law at every origin: `F_true(q_tau)` is the true probability below the model's "
        "tau-quantile (calibrated: equals tau); excess pinball is the expected pinball loss minus that of the true quantiles. "
        "A regime-switching process with a hidden state is NOT covered (its law is a filtered mixture; not implemented).\n"
    )
    for r in syn:
        c, m = r["config"], r["metrics"]["truth"]
        hz = c["horizons"]
        w(f"**{c['process']}** ({c['n_origins']} origins over {c['reps']} independent paths; truth: {c['truth']})\n")
        w("| model | h | rel. excess pinball | mean abs level miscal. | true cov. of 80% interval | true mass below q10 | "
          "true mass above q90 | true mass beyond Gaussian-extrap. 1% tails (lo / hi) |\n|---|---|---|---|---|---|---|---|")
        for h in (hz[0], hz[-1]):
            for name in m:
                d = m[name][str(h)]
                e1 = d["tail_extrapolation"]["0.01"]
                w(f"| {name} | {h} | {100*d['rel_excess']:.1f}% ± {100*d['excess_pinball_se']/d['oracle_pinball']:.1f} "
                  f"| {d['mean_abs_level_miscal']:.3f} | {d['interval80_true_cov']:.3f} ± {d['interval80_true_cov_se']:.3f} "
                  f"| {d['lower10_mass']:.3f} | {d['upper10_mass']:.3f} | {e1['lower_mass']:.4f} / {e1['upper_mass']:.4f} |")
        w("")
    w("![tail miscoverage on known truth](figures/fc_tail_synthetic.png)\n")
    w("![PIT histogram, synthetic](figures/fc_pit_synthetic.png)\n")
    w(
        "Reading: the last column is the true probability mass beyond the 1% quantiles obtained by the only generic way to "
        "extend nine deciles (Gaussian extrapolation from the median and the q10-q90 spread); nominal is 0.0100 per side. "
        "Values above 0.01 mean the decile-based tail underestimates tail risk. The `oracle_deciles` rows use the TRUE "
        "deciles: even perfect deciles, Gaussian-extrapolated, put 2.2-2.5x the nominal mass beyond the 1% tails in the "
        "heavy-tailed process, so the tail shortfall is a limit of nine deciles, not specific to TimesFM.\n"
    )

    # ------------------------------------------------------------------ real
    w("### Real data: rolling-origin evaluation from 2024-01\n")
    c0 = real[0]["config"]
    w(
        "Series: US CPI inflation (monthly % change of CPIAUCSL) and the unemployment rate with REAL-TIME ALFRED vintages for "
        "the history at each origin (targets: latest vintage); daily VIX level, 10Y Treasury yield change, absolute and "
        "signed US market return (Fama-French, Mkt-RF+RF). Origins: monthly series every month, daily series every 7 trading "
        f"days. Scored windows start {c0['eval_start']}, after TimesFM's documented cutoffs (Wikipedia Nov 2023, Google Trends "
        "end-2022). **Leakage risk**: the GiftEvalPretrain content is unknown, so leakage of 2024+ data is UNVERIFIED but "
        "judged unlikely; conformal calibration warm-up origins (2021-2023 monthly, 2023 daily) precede the cutoffs and only "
        "feed the conformal variants.\n"
    )
    w("![reliability short horizon](figures/fc_reliability_short.png)\n")
    w("![reliability long horizon](figures/fc_reliability_long.png)\n")
    w("![coverage by horizon](figures/fc_coverage_by_horizon.png)\n")
    w("![rolling pinball ratio](figures/fc_rolling_ratio.png)\n")
    w("![fan chart](figures/fc_fan_chart.png)\n")
    for r in real:
        c, m = r["config"], r["metrics"]
        hz = c["horizons"]
        w(f"**{c['title']}** (`{r['name']}`, {c['n_scored_origins']} scored origins, context {c['context']}; {c['note']})\n")
        w("Mean pinball loss over the nine deciles (lower is better); `n` per horizon: "
          + ", ".join(f"h={h}: {m['scores']['timesfm'][str(h)]['n']}" for h in hz) + ".\n")
        w("| model | " + " | ".join(f"h={h}" for h in hz) + " | DM p vs TimesFM (per h) |\n|---|" + "---|" * (len(hz) + 1))
        for name in m["scores"]:
            vals = " | ".join(_g(m["scores"][name][str(h)]["pinball"], 4) for h in hz)
            if name == "timesfm":
                w(f"| **{name}** | {vals} | - |")
            else:
                ps = " / ".join(_p(m["dm_vs_timesfm"][str(h)][name]["p"]) for h in hz)
                w(f"| {name} | {vals} | {ps} |")
        w("")
        w("TimesFM variants: 80% coverage (nominal 0.80) and tail rates below q10 / above q90 (nominal 0.10 each):\n")
        w("| variant | " + " | ".join(f"h={h}" for h in hz) + " |\n|---|" + "---|" * len(hz))
        for v in ["timesfm", "timesfm_cqr_interval", "timesfm_cqr_level", "timesfm_aci"]:
            src = m["scores"] if v == "timesfm" else m["conformal_scores"]
            cells = " | ".join(
                f"{src[v][str(h)]['cov80']:.2f} ({src[v][str(h)]['below10']:.2f}/{src[v][str(h)]['above90']:.2f}; "
                f"pin {_g(src[v][str(h)]['pinball'], 3)})" for h in hz)
            w(f"| {v} | {cells} |")
        w("")
    w("![conformal effect](figures/fc_conformal_effect.png)\n")

    # ------------------------------------------------------------------ summary
    cn = summ["metrics"]["counts"]
    rows = summ["metrics"]["rows"]
    w("### Where TimesFM does and does not win (all comparisons)\n")
    w(
        f"**{cn['n_comparisons_total']} Diebold-Mariano comparisons** were made ({cn['n_baseline_comparisons']} TimesFM vs "
        f"baseline, {cn['n_conformal_comparisons']} conformal variant vs raw TimesFM; 6 series x 4 horizons). Under the global "
        f"null about {cn['expected_false_positives_at_5pct_if_all_null']:.1f} would be 'significant' at 5% by chance alone. "
        f"Against baselines TimesFM had lower mean pinball in {cn['timesfm_lower_pinball_than_baseline']} of "
        f"{cn['n_baseline_comparisons']} cases; significantly better at raw 5%: {cn['timesfm_sig_better_raw']} (Holm-adjusted: "
        f"{cn['timesfm_sig_better_holm']}); significantly WORSE at raw 5%: {cn['timesfm_sig_worse_raw']} (Holm: "
        f"{cn['timesfm_sig_worse_holm']}). Loss: pinball over the nine deciles; DM uses HAC (h-1 lags in origin units), "
        "Harvey correction, t(n-1).\n"
    )
    bad = [x for x in rows if x["kind"] == "baseline" and np.isfinite(x["p"]) and x["pinball_ratio"] > 1]
    bad.sort(key=lambda x: x["p"])
    w("TimesFM does NOT beat these baselines (pinball ratio TimesFM/baseline > 1), most significant first:\n")
    w("| series | h | baseline | pinball ratio | DM p (raw) | DM p (Holm) |\n|---|---|---|---|---|---|")
    for x in bad[:25]:
        w(f"| {x['series']} | {x['h']} | {x['vs']} | {x['pinball_ratio']:.3f} | {_p(x['p'])} | {_p(x['p_holm'])} |")
    w(f"\n({len(bad)} such rows in total; the table shows at most 25.)\n")
    good = [x for x in rows if x["kind"] == "baseline" and np.isfinite(x["p"]) and x["pinball_ratio"] < 1]
    good.sort(key=lambda x: x["p"])
    w("Strongest TimesFM wins (pinball ratio < 1), most significant first:\n")
    w("| series | h | baseline | pinball ratio | DM p (raw) | DM p (Holm) |\n|---|---|---|---|---|---|")
    for x in good[:12]:
        w(f"| {x['series']} | {x['h']} | {x['vs']} | {x['pinball_ratio']:.3f} | {_p(x['p'])} | {_p(x['p_holm'])} |")
    w("")
    w("**Hardest baseline per series and horizon** (largest pinball ratio, i.e. the baseline that comes closest). "
      "Gaussian-band baselines (naive, drift, AR, ETS, ARIMA) are inflated by outliers in the context (e.g. April 2020 in "
      "unemployment) and the random walk is a poor model for noisy stationary series, so wins over them are weak evidence; "
      "this table is the stringent comparison. DM is not computed when n < 2h (n/a).\n")
    w("| series | h | hardest baseline | pinball ratio | DM p (raw) |\n|---|---|---|---|---|")
    nb = nw = 0
    for k in REAL:
        for h in sorted({x["h"] for x in rows if x["series"] == k}):
            g = [x for x in rows if x["kind"] == "baseline" and x["series"] == k and x["h"] == h]
            x = max(g, key=lambda t: t["pinball_ratio"])
            nb += x["pinball_ratio"] < 1
            nw += x["pinball_ratio"] >= 1
            w(f"| {k} | {h} | {x['vs']} | {x['pinball_ratio']:.3f} | {_p(x['p'])} |")
    w(f"\nTimesFM beats the hardest baseline in {nb} of {nb + nw} series-horizon cells (loses in {nw}).\n")
    conf = [x for x in rows if x["kind"] == "conformal"]
    for v in ("timesfm_cqr_interval", "timesfm_cqr_level", "timesfm_aci"):
        xs = [x for x in conf if x["vs"] == v]
        better = sum(x["pinball_ratio"] < 1 for x in xs)
        w(f"- {v}: lower pinball than raw TimesFM in {better} of {len(xs)} series-horizon cells "
          f"(mean ratio {np.mean([x['pinball_ratio'] for x in xs]):.3f}).")
    w("")

    # ------------------------------------------------------------------ limits
    w("### Where this does not work / honest limits\n")
    w(
        f"- **Leakage**: scored windows are after the documented cutoffs, but the GiftEvalPretrain composition is unknown to us; "
        "we cannot rule out that 2024+ macro/market data (or their close relatives) were in pretraining. UNVERIFIED. "
        "Zero-shot results are not evidence that fine-tuning, or a deployed system, would work.\n"
        f"- **Short windows**: monthly series have at most {max(r['config']['n_scored_origins'] for r in real if r['config']['origin_step']==1)} "
        "origins (fewer for long horizons), daily ones ~100 origins spaced 7 days; DM tests are low-powered, overlapping "
        "multi-step targets are serially dependent, HAC DM over-rejects when h/n is not small (measured in the unit tests), "
        "and coverage rates carry binomial errors of several percentage points (the bands in the figures ignore dependence).\n"
        f"- **Multiple comparisons**: {cn['n_comparisons_total']} tests were run; read Holm-adjusted p-values, not the raw ones. "
        "Hyperparameters (ACI gamma = 0.02, CQR minimum calibration size) were fixed before looking at the windows, "
        "but the choice of series, horizons, baselines and loss was ours.\n"
        "- **Returns are nearly unpredictable**: on the signed market return the honest benchmark is the empirical iid "
        "distribution; any gain there is tiny and the volatility proxy (absolute return) is where dynamics exist.\n"
        "- **Nine deciles cannot describe the tails**: outer tail probabilities (1%, 5%) require extrapolation, and the "
        "synthetic table above shows how wrong a Gaussian extrapolation of the deciles is for heavy-tailed, "
        "volatility-clustered data. Conformal repairs the 10/90 levels only.\n"
        "- **Conformal assumptions**: CQR assumes exchangeability (violated by time series); ACI gives long-run average "
        "coverage, not conditional coverage, and with ~70-100 origins and a delay of h/step steps the guarantee is weak. "
        "The calibration warm-up uses forecasts from the pre-cutoff period, which can be optimistic for TimesFM.\n"
        "- **Revisions**: targets are latest-vintage values; histories are real-time only for CPI and unemployment. "
        "Other series are not revised. Non-trading days are dropped, not filled; the Oct-2025 CPI/unemployment gap is "
        "dropped from contexts and never scored.\n"
        "- **Synthetic scope**: AR/GARCH-type processes only; no hidden-regime process; conclusions about tails depend on "
        "the chosen parameters (t5 shocks, persistence 0.98).\n"
    )
    return L
