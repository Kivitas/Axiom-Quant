"""Report section for the path-signature module. Every number is read from recorded JSON runs."""

from __future__ import annotations

import pathlib

import numpy as np

from axiom.core.registry import load_run
from axiom.viz import plots_signatures as ps


def _f(x, nd=3):
    return "n/a" if x is None else f"{x:.{nd}g}"


def build(fig_dir: pathlib.Path) -> list[str]:
    fig_dir = pathlib.Path(fig_dir)
    val, syn, real = (load_run(n) for n in ("sig_validation", "sig_synthetic_classification", "sig_real_regime"))
    ps.levy_area_illustration(val, fig_dir / "sig_levy_area.png")
    ps.factorial_decay(val, fig_dir / "sig_factorial_decay.png")
    ps.dim_runtime(val, fig_dir / "sig_dim_runtime.png")
    ps.synthetic_accuracy(syn, fig_dir / "sig_synthetic_accuracy.png")
    ps.scale_study(syn, fig_dir / "sig_scale_study.png")
    ps.confusion_grid(syn, fig_dir / "sig_confusion_synthetic.png")
    real_ok = "error" not in real["metrics"]
    if real_ok:
        ps.real_auc(real, fig_dir / "sig_real_auc.png")
        ps.real_auc_diff(real, fig_dir / "sig_real_auc_diff.png")
        ps.real_confusion(real, fig_dir / "sig_real_confusion.png")

    v, s = val["metrics"], syn["metrics"]
    L: list[str] = []
    w = L.append
    w("## Path signatures: iterated-integral features, validation and regime classification\n")
    w(
        "> Parts 1-2 are SIMULATED (synthetic) and validate the implementation against exact identities and, where "
        f"installed, iisignature. Part 3 is also simulated (labels are the generating models). Part 4 uses REAL data "
        f"(French library daily returns). Records: `{val['name']}` `{val['run_id']}`, `{syn['name']}` `{syn['run_id']}`, "
        f"`{real['name']}` `{real['run_id']}`.\n"
    )
    w("### Implementation and validation\n")
    w(
        "From-scratch numpy tensor algebra (levels 1..N flattened), signature of a linear segment as the tensor "
        "exponential, vectorised Chen-identity tree reduction over segments and paths, tensor-log log-signature "
        "(optional Lyndon-word basis), time augmentation, lead-lag, basepoint, truncated and Goursat-PDE signature kernels, "
        "expected signature.\n"
    )
    w("| identity | max error |\n|---|---|")
    labels = {
        "line_equals_exp_increment": "straight line: S = exp(increment)",
        "chen_identity": "Chen: S(x*y) = S(x) (x) S(y)",
        "circle_area_rel": f"circle: Levy area vs pi r^2 (n={v['circle']['n']} vertices; relative; polygon error)",
        "reparametrisation_repeat_points": "invariance to repeated points",
        "path_then_reverse_is_trivial": "path followed by reverse: S = 1",
        "tree_like_excursion": "tree-like excursion leaves S unchanged",
        "shuffle_product_relative": "shuffle-product identity (5 word pairs)",
        "homogeneity_c_pow_k": "S_k(c x) = c^k S_k(x)",
        "logsig_line_higher_levels": "log-signature of a line: higher levels vanish",
        "factorial_bound_max_ratio_minus_1": "||S_k|| <= L^k/k!: excess over bound (0 = holds)",
    }
    for k, lab in labels.items():
        w(f"| {lab} | {v['identity_errors'][k]:.2e} |")
    w("")
    if v.get("iisignature"):
        i = v["iisignature"]
        w(
            f"Cross-check against `iisignature` {i['version']} (installed by the worker; not in the original environment): "
            f"signature levels 1-5 agree to {i['sig_max_level_scaled_diff']:.1e} (max abs diff / max level magnitude), expanded log-signature "
            f"to {i['logsig_expanded_max_abs_diff']:.1e} (max abs), Lyndon log-signature dimension {i['lyndon_dim_ours_vs_theirs'][0]} "
            f"vs {i['lyndon_dim_ours_vs_theirs'][1]}.\n"
        )
    kp = v["kernel_pde_convergence"]
    w(
        f"Goursat-PDE kernel (second-order scheme) on a straight segment vs the exact I0(2)={kp['exact_I0_2']:.6f}: errors "
        + ", ".join(f"{e:.1e} (r={r})" for r, e in zip(kp["r"], kp["abs_err"]))
        + f" (observed order ~{np.log2(kp['abs_err'][-2] / kp['abs_err'][-1]):.1f}); vs depth-12 truncated kernel on random paths: "
        f"relative difference {v['kernel_pde_vs_truncated']['rel_diff']:.1e}.\n"
    )
    w("![Levy area](figures/sig_levy_area.png)\n")
    w("![Factorial decay](figures/sig_factorial_decay.png)\n")
    dm = v["dimensions"]
    w(
        "**Feature dimension** (levels 1..N): "
        + "; ".join(
            f"d={d[1:]}: " + ", ".join(f"N={n}: {sd}" for n, sd in zip(dm[d]["depth"][:6], dm[d]["sig_dim"][:6]))
            for d in dm
        )
        + ".\n"
    )
    rt = v["runtime"]
    w(
        f"Runtime ({rt['batch']} paths, L={rt['length']}, d={rt['d']}): depths {rt['depth']} take "
        + ", ".join(f"{x * 1e3:.1f} ms" for x in rt["ours_seconds"])
        + (
            " (this code) vs " + ", ".join(f"{x * 1e3:.1f} ms" for x in rt["iisignature_seconds"]) + " (iisignature)"
            if "iisignature_seconds" in rt
            else ""
        )
        + ". Cost grows ~d x per depth (the tensor size), linearly in L.\n"
    )
    w("![Dimension and runtime](figures/sig_dim_runtime.png)\n")

    # ---------------------------------------------------------------- synthetic
    w("### Synthetic model classification (labels known)\n")
    c = syn["config"]
    w(
        f"Four generating models, one-step variance matched to sigma^2={c['sigma2_annual']} per year (daily steps): GBM; Heston "
        f"(kappa=4, theta=0.04, xi=0.8, rho=-0.7, stationary-gamma initial variance, 4 Euler substeps/day); rough Bergomi (H=0.1, "
        f"eta={c['rbergomi']['eta']}, rho=-0.7, 250 burn-in steps); exact OU log-price (kappa={c['ou_kappa']}/yr, half-life ~"
        f"{np.log(2) / c['ou_kappa'] * 252:.0f} days). Measured E[r^2]/target on the training windows: "
        + ", ".join(f"{k} {x:.2f}" for k, x in s["calib_E_r2_over_target"].items())
        + " (not exactly 1: finite-sample/heavy tails and Euler truncation). "
        f"{s['n_cls']} train and {s['n_cls']} test windows per class, independent seeds; test set has {4 * s['n_cls']} windows. "
        f"Features: signature of the cumulative return path (time-augmented, or lead-lag + time) at depths {s['depths']}, vs 11 standard "
        "features (vol, skew, excess kurtosis, autocorrelation of returns and |returns| at lags 1-3, leverage correlation at lags 1-2). "
        "All standardised on the training set then arcsinh-compressed; ridge-penalised logistic regression (C=0.05, fixed in advance) and "
        f"histogram gradient boosting. **{s['n_tried']} classifier fits were evaluated** (feature set x window x classifier, incl. the scale study). "
        "Accuracy CIs are Wilson 95% intervals on the test set (chance 0.25).\n"
    )
    hdr = "| window | baseline (std feats) logistic | baseline GBM | best signature (logistic) | best signature (GBM) | signature + baseline (GBM) |\n|---|---|---|---|---|---|"
    w(hdr)
    res = s["results"]
    for win in s["windows"]:
        rr = [r for r in res if r["window"] == win]
        bl = next(r for r in rr if r["features"] == "baseline_standard" and r["clf"] == "logreg")
        bg = next(r for r in rr if r["features"] == "baseline_standard" and r["clf"] == "gbm")
        bs = max(
            (r for r in rr if r["features"].startswith("sig_") and "+" not in r["features"] and r["clf"] == "logreg"),
            key=lambda r: r["acc"],
        )
        bsg = max(
            (r for r in rr if r["features"].startswith("sig_") and "+" not in r["features"] and r["clf"] == "gbm"),
            key=lambda r: r["acc"],
        )
        cb = next(r for r in rr if r["features"] == "sig_lead_lag_d3+baseline" and r["clf"] == "gbm")
        fm = lambda r: f"{r['acc']:.3f} [{r['ci'][0]:.3f},{r['ci'][1]:.3f}]"  # noqa: E731
        w(f"| {win} | {fm(bl)} | {fm(bg)} | {fm(bs)} ({bs['features']}) | {fm(bsg)} ({bsg['features']}) | {fm(cb)} |")
    w("")
    w("![Synthetic accuracy](figures/sig_synthetic_accuracy.png)\n")
    w("![Confusion matrices](figures/sig_confusion_synthetic.png)\n")
    w(
        "**Scale (amplitude) invariance.** Signature level k scales as c^k under path rescaling, so raw signature features are not scale invariant "
        "(a classifier trained at x1 and tested on rescaled paths fails), whereas a window-std-normalised path restores invariance at the price of "
        "discarding the volatility level (here uninformative by construction, since models are variance-matched):\n"
    )
    w("| test path scale | " + " | ".join(dict.fromkeys(r["features"] for r in s["scale"])) + " |")
    names = list(dict.fromkeys(r["features"] for r in s["scale"]))
    w("|---|" + "---|" * len(names))
    for cc in sorted({r["c"] for r in s["scale"]}):
        w(
            f"| x{cc:g} | "
            + " | ".join(
                f"{next(r for r in s['scale'] if r['c'] == cc and r['features'] == n)['acc']:.3f}" for n in names
            )
            + " |"
        )
    w("")
    w("![Scale study](figures/sig_scale_study.png)\n")

    # ---------------------------------------------------------------- real
    w("### Real data: next-20-day volatility regime\n")
    if not real_ok:
        w(f"Real data were unavailable: `{real['metrics']['error']}`. No real-data result is claimed.\n")
    else:
        r = real["metrics"]
        d = r["data_info"]
        w(
            f"**Data:** Kenneth French daily returns, 5 of the 25 size/value portfolios ({', '.join(d['columns'][:-1])}) plus the market "
            f"(Mkt-RF + RF), {r['first_date']} to {r['last_date']}, {d['n_rows_after_dropna']} days ({d['n_dropped_nan']} row dropped for a missing value; "
            "no filling). Returns in percent. **Label** at day t: 1 if the market's realised vol over t+1..t+20 exceeds the 80th percentile of its "
            f"own past-only distribution (rv20 over the previous {r['LOOK']} days, ending at t). **Features** use days <= t only. Samples every "
            f"{r['stride']} days; expanding-window evaluation in ~10-year test blocks from 1950 (train on everything earlier) with an embargo equal to the "
            f"label horizon ({r['H']} days: every training label ends before the test block starts). Pooled out-of-sample n={r['n_oos']} "
            f"(prevalence {r['oos_prevalence']:.3f}). AUC CIs: moving-block bootstrap ({r['B']} resamples, blocks of {r['block']} samples = "
            f"{r['block'] * r['stride']} days); the paired difference to the `rv_only` baseline uses the same resamples. "
            f"**Tried:** {r['n_feature_sets']} feature sets ({r['n_signature_sets']} signature-based; windows {r['windows']}, "
            f"{len(r['sig_defs'])} path/depth configurations x {{raw, +trailing-vol, vol-normalised+trailing-vol}}), {r['n_models_scored']} scored models "
            "incl. gradient boosting and a no-fit rule, so the best-of-N is selection-biased (the CIs do not account for that).\n"
        )
        w("| features | dim | AUC [95% block-bootstrap CI] | AUC - AUC(rv_only) [95% CI] |\n|---|---|---|---|")
        for x in sorted(r["results"], key=lambda z: -z["auc"]):
            w(
                f"| {x['features']} | {x['dim']} | {x['auc']:.3f} [{x['ci'][0]:.3f}, {x['ci'][1]:.3f}] | "
                f"{x['auc_minus_rv_only']:+.3f} [{x['diff_ci'][0]:+.3f}, {x['diff_ci'][1]:+.3f}] |"
            )
        w("")
        sigs = [x for x in r["results"] if x["features"].startswith(("sig", "signorm"))]
        alone = [x for x in sigs if "+rv" not in x["features"]]
        comb = [x for x in sigs if "+rv" in x["features"]]
        nb = sum(1 for x in comb if x["diff_ci"][0] > 0)
        w(
            f"**Reading.** Signature features alone (no volatility inputs) beat `rv_only` in {sum(1 for x in alone if x['diff_ci'][0] > 0)} of {len(alone)} "
            f"cases (median paired AUC difference {np.median([x['auc_minus_rv_only'] for x in alone]):+.3f}). Signature + trailing-vol features had a paired "
            f"95% CI strictly above 0 in {nb} of {len(comb)} cases (median difference {np.median([x['auc_minus_rv_only'] for x in comb]):+.3f}; best "
            f"{max(x['auc_minus_rv_only'] for x in comb):+.3f}); given the {r['n_models_scored']} comparisons and no multiplicity correction, treat "
            "any such win as suggestive at most. "
            "Trailing realised volatility already carries most of the predictable signal: volatility clustering is the dominant, well-known effect.\n"
        )
        har = next(x for x in r["results"] if x["features"] == "rv_har")
        combs = [x for x in comb if "auc_minus_rv_har" in x]
        w(
            f"**Stronger baseline.** A multi-scale trailing-vol model `rv_har` (log rv over 1, 5, 10, 20, 60, 120 days plus the trailing q80; "
            f"{har['dim']} features) reaches AUC {har['auc']:.3f} [{har['ci'][0]:.3f}, {har['ci'][1]:.3f}] vs {next(x for x in r['results'] if x['features'] == 'rv_only')['auc']:.3f} for `rv_only`. "
            f"Against `rv_har`, signature+vol sets have median paired AUC difference {np.median([x['auc_minus_rv_har'] for x in combs]):+.3f} "
            f"(best {max(x['auc_minus_rv_har'] for x in combs):+.3f}) and a paired CI strictly above 0 in "
            f"{sum(1 for x in combs if x['diff_har_ci'][0] > 0)} of {len(combs)} cases. Much of the signature gain over `rv_only` is therefore "
            "the multi-horizon volatility timing that a richer trailing-vol model already provides.\n"
        )
        w("![Real AUC](figures/sig_real_auc.png)\n")
        w("![Real AUC difference](figures/sig_real_auc_diff.png)\n")
        w("![Real confusion](figures/sig_real_confusion.png)\n")
    w("### Where it does not work / limits\n")
    w(
        "- Daily data are not tick data: the 'high-frequency signature' use case in the plan is NOT tested here. Real-data inputs are 20-120 daily "
        "returns, so the path is mostly noise and the signature mostly re-encodes realised variance, skew and cross-asset covariance already "
        "obtainable by classical estimators.\n"
        "- The synthetic task is a model-identification game on variance-matched models; accuracy there says signatures can capture "
        "leverage/vol-clustering/mean reversion, not that real regimes are separable. Models were my choice; results depend on the parameters.\n"
        "- Raw signatures are not scale invariant (c^k); depth grows the dimension as d^N so d=13 lead-lag multi-asset features were limited to depth 2; "
        "a depth-3+ signature of a 6-asset path needs regularisation, and the ridge strength was fixed, not tuned.\n"
        "- Real-data evaluation: overlapping 20-day labels (handled by embargo and block bootstrap), one market history (1926-2026) with a few "
        "crisis clusters dominating the high-vol label, French portfolios are as-published today (look-ahead in portfolio construction/revisions is "
        "UNVERIFIED), no transaction-cost or trading evaluation, and a multiplicity-uncorrected search over feature sets.\n"
    )
    return L
