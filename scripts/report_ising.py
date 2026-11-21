"""Report section for the statistical-mechanics "market" module (Ising / Potts). No number is typed by hand:
everything is read from benchmarks/results/ising_*.json and potts3.json."""

from __future__ import annotations

import pathlib

import numpy as np

from axiom.core.registry import load_run
from axiom.viz import plots_ising as P


def _g(x, nd=3):
    return f"{x:.{nd}g}"


def _fit_row(name, f, exact, sign=1):
    s = sign * f["slope"]
    z = (s - exact) / f["slope_err"]
    return f"| {name} | {s:.3f} ± {f['slope_err']:.3f} | {exact:.3f} | {z:+.1f} | {f['chi2']:.1f}/{f['dof']} |"


def build(fig_dir: pathlib.Path) -> list[str]:
    fig_dir = pathlib.Path(fig_dir)
    names = ("ising_validation", "ising_autocorr", "ising_phase", "ising_fss", "potts3", "ising_hysteresis", "ising_quench")
    val, ac, ph, fss, pt, hy, qu = (load_run(n) for n in names)
    P.ising_phase_diagram(ph, fig_dir / "ising_phase_diagram.png")
    P.ising_binder(fss, fig_dir / "ising_binder.png")
    P.ising_collapse(fss, fig_dir / "ising_collapse.png")
    P.ising_fss(fss, fig_dir / "ising_fss.png")
    P.ising_autocorr(ac, fig_dir / "ising_autocorr.png")
    P.ising_hysteresis(hy, fig_dir / "ising_hysteresis.png")
    P.ising_quench(qu, fig_dir / "ising_quench.png")
    P.potts_binder(pt, fig_dir / "potts_binder.png")

    L: list[str] = []
    w = L.append
    w("## Statistical mechanics of a lattice \"market\" (2-D Ising / Potts)\n")
    w(
        "> **Model analogy, not evidence.** Spins are liquidity providers (-1) versus aggressive takers (+1); the temperature T is a "
        "stand-in for macro uncertainty; the field h is a news / order-flow imbalance; the magnetisation m is the net liquidity "
        "imbalance. The mapping of T to macro uncertainty is an analogy chosen for intuition. **No real data are used and nothing is "
        "calibrated to any market.** All data below are simulated (synthetic).\n"
    )
    w("| record | run id | code version | seed |\n|---|---|---|---|")
    for r in (val, ac, ph, fss, pt, hy, qu):
        w(f"| {r['name']} | `{r['run_id']}` | `{r['code_version'][:12]}` | {r['provenance']['seed']} |")

    # ---- validation
    v = val["metrics"]
    w("\n### 1. Validation against exact results\n")
    w(
        "Samplers (checkerboard single-spin Metropolis, a pure-python sequential Metropolis, Swendsen-Wang cluster) are compared with "
        "brute-force enumeration of the partition function on 3x3 and 4x4 periodic lattices (with and without a field) and on the 3x3 "
        "Potts model (q=3 and q=2). z = (sampler mean - exact)/(20-block standard error).\n"
    )
    w("| lattice / sampler | conditions | max abs z (energy, abs m) |\n|---|---|---|")
    groups: dict[tuple, list] = {}
    for r in v["rows"]:
        groups.setdefault((r["model"], r["L"], r["algo"], r["q"]), []).append(r)
    for (model, Lg, algo, q), rows in groups.items():
        lab = f"{model}{' q=' + str(q) if model == 'potts' else ''} L={Lg}, {algo}"
        w(f"| {lab} | {len(rows)} | {max(max(abs(x['z_e']), abs(x['z_m'])) for x in rows):.2f} |")
    w(
        f"\n{v['n_comparisons']} comparisons: rms z = {v['rms_z']:.2f} (expect about 1), fraction with |z| > 2: {v['frac_abs_z_gt_2']:.3f} "
        f"(expect about 0.05), fraction with |z| > 3: {v['frac_abs_z_gt_3']:.3f}, largest |z| = {v['max_abs_z']:.2f}. Closed forms checked in code: "
        f"Tc = 2/ln(1+sqrt2) = {v['tc_ising']:.6f}; Onsager energy at Tc = {v['onsager_energy_at_tc']:.6f} vs -sqrt2 = {v['minus_sqrt2']:.6f}; "
        f"q=3 Potts Tc = 1/ln(1+sqrt3) = {v['tc_potts3']:.6f}.\n"
    )

    # ---- autocorrelation
    a = ac["metrics"]["algos"]
    w("### 2. Critical slowing down: Metropolis vs Swendsen-Wang at Tc\n")
    w("![Autocorrelation](figures/ising_autocorr.png)\n")
    w("| algorithm | L | tau_int(abs m) [sweeps] | wall-clock per sweep per replica [us] | wall-clock per independent sample [us] |\n|---|---|---|---|---|")
    for algo in ("metropolis", "sw"):
        for r in a[algo]["rows"]:
            w(f"| {algo} | {r['L']} | {r['tau_absm']:.2f} ± {r['tau_absm_err']:.2f} | {1e6 * r['sec_per_sweep']:.1f} | {1e6 * r['sec_per_indep_sample']:.1f} |")
    w(
        f"\nFitted dynamic exponents tau ~ L^z over the sizes shown: Metropolis z = {a['metropolis']['z_fit']:.2f} ± {a['metropolis']['z_fit_err']:.2f}, "
        f"Swendsen-Wang z = {a['sw']['z_fit']:.2f} ± {a['sw']['z_fit_err']:.2f}. (Literature values of roughly 2.1-2.2 for Metropolis and "
        "roughly 0.2-0.3 for Swendsen-Wang are UNVERIFIED here; our fit uses only a few small sizes and is not a precision estimate of z.) "
        "Ratio of wall-clock cost per independent sample, Metropolis / Swendsen-Wang: "
        + ", ".join(f"L={k}: {x:.2f}" for k, x in ac["metrics"]["cost_ratio_metropolis_over_sw"].items())
        + ". A ratio below 1 means the plain Metropolis is cheaper: in this numpy implementation cluster labelling has a large constant cost, "
        "so the cluster algorithm only pays off for the larger lattices, even though its tau grows far more slowly with L.\n"
    )

    # ---- phase diagram
    m = ph["metrics"]
    w("### 3. Phase diagram of the lattice market\n")
    w("![Phase diagram](figures/ising_phase_diagram.png)\n")
    T = np.array(m["T"])
    sel = [i for i, t in enumerate(T) if t < m["tc"] + 0.5]
    w("| T | Onsager m | " + " | ".join(f"|m| L={Lk}" for Lk in m["per_L"]) + " |\n|---|---|" + "---|" * len(m["per_L"]))
    for i in sel:
        w(f"| {T[i]:.4f} | {m['onsager_m'][i]:.3f} | " + " | ".join(f"{d['absm'][i]:.3f} ± {d['absm_err'][i]:.3f}" for d in m["per_L"].values()) + " |")
    w(
        "\nBelow Tc the finite-lattice |m| follows the Onsager curve closely away from Tc; the transition is rounded for finite L and |m| "
        "stays positive above Tc (in the disordered phase it decays roughly like 1/L, so it is nonzero for any finite L). Rounding shrinks with L, "
        "consistent with a sharp transition only in the L -> infinity limit.\n"
    )

    # ---- Binder + FSS
    f = fss["metrics"]
    ex = f["exact"]
    est = f["tc_estimate"]
    w("### 4. Binder cumulant, finite-size scaling and collapse\n")
    w("![Binder cumulants](figures/ising_binder.png)\n")
    w("| size pair | crossing T | bootstrap s.e. |\n|---|---|---|")
    for c in f["binder_crossings"]:
        w(f"| {c['L1']}, {c['L2']} | {c['Tc']:.4f} | {c['err']:.4f} |")
    w(
        f"\nTc estimate from pairs {est['pairs_used']}: **{est['Tc']:.4f} ± {est['total_err']:.4f}** (statistical {est['stat_err']:.4f} (mean pair error, the pairs are "
        f"correlated because they share lattices) and systematic {est['syst_err']:.4f} (half-range over pairs, corrections to scaling)); exact "
        f"Onsager Tc = {est['onsager']:.4f}, deviation {est['z_vs_onsager']:+.2f} sigma. Pairs with the smallest sizes cross lower, as expected from corrections to scaling.\n"
    )
    w("![Finite-size scaling](figures/ising_fss.png)\n")
    w(
        "Exponents are fitted by weighted least squares on log-log data (slope error inflated by sqrt(chi2/dof) when chi2/dof > 1) and "
        "compared with the exact 2-D Ising values gamma/nu = 7/4, beta/nu = 1/8, 1/nu = 1 (exact results; the comparison is not a test of the "
        "values, only of our simulation and fit).\n"
    )
    w("| quantity | fit L-range | fitted | exact | deviation (sigma) | chi2/dof |\n|---|---|---|---|---|---|")
    for key, lab in (("fit_all_L", "all L"), ("fit_L_ge_16", "L >= 16")):
        ff = f.get(key)
        if not ff:
            continue
        rng = f"{lab} ({min(ff['L_used'])}-{max(ff['L_used'])})"
        for qn, nm, exv, sg in (("chi_max", "gamma/nu from chi_max", ex["gamma_over_nu"], 1),
                                ("chi_at_tc", "gamma/nu from chi(Tc)", ex["gamma_over_nu"], 1),
                                ("absm_at_tc", "beta/nu from |m|(Tc)", ex["beta_over_nu"], -1)):
            r = _fit_row(nm, ff[qn], exv, sg)
            w(r.replace("| " + nm + " |", f"| {nm} | {rng} |", 1))
    ef = f["energy_fit"]
    w(
        f"\nEnergy at Tc: fit e_L = e_inf + a/L gives e_inf = {ef['e_inf']:.4f} ± {ef['e_inf_err']:.4f} vs exact -sqrt2 = {ef['exact']:.4f}, "
        f"a = {ef['a']:.3f}, chi2/dof = {ef['chi2']:.1f}/{ef['dof']}.\n"
    )
    w("![Scaling collapse](figures/ising_collapse.png)\n")
    cl = f["collapse"]
    w(
        f"Collapse quality with the exact exponents (nu=1, beta/nu=1/8): the relative spread of |m| L^(beta/nu) across the larger sizes at fixed "
        f"x = (T - Tc) L has mean {100 * cl['mean_rel_spread']:.1f}% and maximum {100 * cl['max_rel_spread']:.1f}% over the grid.\n"
    )

    # ---- Potts
    p = pt["metrics"]
    pe = p["tc_estimate"]
    w("### 5. q = 3 Potts model\n")
    w("![Potts Binder](figures/potts_binder.png)\n")
    w("| size pair | crossing T | bootstrap s.e. |\n|---|---|---|")
    for c in p["binder_crossings"]:
        w(f"| {c['L1']}, {c['L2']} | {c['Tc']:.4f} | {c['err']:.4f} |")
    w(
        f"\nEstimate **{pe['Tc']:.4f} ± {pe['total_err']:.4f}** (stat {pe['stat_err']:.4f}, syst {pe['syst_err']:.4f}) vs the exact Tc = 1/ln(1+sqrt3) = "
        f"{pe['exact']:.4f}: {pe['z_vs_exact']:+.2f} sigma. The grid spacing used T = Tc + x/L^1.2 (1/nu = 6/5 is an UNVERIFIED literature value that only "
        "sets the grid width, not the result).\n"
    )

    # ---- hysteresis
    h = hy["metrics"]
    hc = hy["config"]
    w("### 6. Hysteresis: abrupt switching vs smooth response\n")
    w("![Hysteresis](figures/ising_hysteresis.png)\n")
    w(
        f"L = {hc['L']}, field swept h = {hc['h_max']} -> -{hc['h_max']} -> {hc['h_max']} in {hc['n_steps_per_branch']} steps per branch with "
        f"{hc['sweeps_per_step']} Metropolis sweeps per step, {hc['replicas']} replicas; m is averaged over the sweeps at each field. "
        "'Abruptness' is the largest change of m over a field window of about 0.05 as a fraction of the full m swing; coercive field is "
        "the |h| at which the descending branch crosses m = 0.\n"
    )
    w("| regime | T | coercive field |h_c| | loop area | abruptness |\n|---|---|---|---|---|")
    for nme, lp in h["loops"].items():
        co = np.array(lp["coercive_field"], float)
        w(f"| {nme.replace('_', ' ')} | {lp['T']:.3f} | {np.nanmean(co):.3f} ± {np.nanstd(co, ddof=1) / np.sqrt(np.sum(~np.isnan(co))):.3f} | "
          f"{np.mean(lp['loop_area']):.3f} | {np.mean(lp['abruptness']):.2f} |")
    w("\nSweep-rate dependence at T below Tc (coercive field and abruptness):\n")
    w("| sweeps per field step | coercive field |h_c| | abruptness |\n|---|---|---|")
    for k, r in h["rate_scan_below_Tc"].items():
        co = np.array(r["coercive_field"], float)
        w(f"| {k} | {np.nanmean(co):.3f} | {np.mean(r['abruptness']):.2f} |")
    w(
        "\nBelow Tc the magnetisation stays on the metastable branch until nucleation of the reversed phase, then flips within a few field steps "
        "(a flash-crash-like regime change in the analogy); the switching field depends on the sweep rate, so it is a dynamical (non-equilibrium) "
        "property of the Metropolis dynamics, not a thermodynamic constant. Above Tc the response is reversible with a negligible loop. At Tc itself "
        "the response is steep but the loop is small (critical, reversible-looking at this rate); do not read the table's abruptness at Tc as a first-order jump.\n"
    )

    # ---- quench
    qc = qu["metrics"]["cases"]
    w("### 7. Quench of the temperature across Tc\n")
    w("![Quench](figures/ising_quench.png)\n")
    w("| case | T0 -> T1 | h | mean abs m before | mean abs m, last 50 sweeps | replicas with abs m > 0.8 at the end | first time mean abs m crosses threshold (sweeps) |\n|---|---|---|---|---|---|---|")
    for k, c in qc.items():
        fp = c["first_passage_sweeps"]
        thr = c["first_passage_threshold"]
        w(f"| {k} | {c['T0']} -> {c['T1']} | {c['h']} | {c['mean_abs_m_pre']:.3f} | {c['mean_abs_m_final']:.3f} | {c['n_replicas_ordered']} / {len(c['m'][0])} | "
          f"{'not reached' if np.isnan(fp) else f'{fp:g}'} ({'>=' if c['T1'] < m['tc'] else '<='} {thr}) |")
    w(
        "\nCooling from the disordered state with h = 0 orders only by slow domain coarsening: some replicas stall in striped metastable states "
        "(m near 0 although locally ordered), others order within the run. A small bias field selects a sign and orders every replica quickly. "
        "Heating from the ordered state melts the order within a few sweeps. Metropolis sweeps are used as an artificial time unit.\n"
    )

    # ---- limits
    w("### Where it does not work / limits\n")
    w(
        "* **Analogy only.** The lattice has no prices, no order book and no calibration to data; T as macro uncertainty and h as news are "
        "interpretive labels. The results show what a ferromagnet does, not what a market does.\n"
        "* **Finite size.** All lattices are at most L = 64 (Potts: 48). The transition is rounded, estimates of Tc from small-size Binder crossings "
        "are biased low (corrections to scaling), and the chi_max and chi(Tc) exponent fits depend on the L-range used (see the table: the fits "
        "with all sizes and with L >= 16 differ by amounts comparable to their quoted errors, so the L-range dependence is a real systematic "
        "uncertainty on top of the quoted slope errors). Pair-crossing errors are correlated because neighbouring pairs share a lattice.\n"
        "* **Autocorrelation.** Errors use 20-block jackknife/blocking; they are reliable only if blocks exceed the autocorrelation time, which holds for "
        "the cluster algorithm here (tau of a few sweeps) but is marginal for Metropolis near Tc at the larger sizes, which is why Metropolis was used for dynamics "
        "and small-size checks only. The Z exponent fit uses three or four small sizes.\n"
        "* **Equilibrium vs dynamics.** Phase diagram, Binder and scaling results are equilibrium averages obtained with cluster moves, which are not a "
        "physical time evolution. Hysteresis and quench results are properties of single-spin Metropolis dynamics, depend on sweep rate, system size and "
        "replicas (few replicas, no error model beyond the spread shown), and carry no implication for real execution or liquidity dynamics.\n"
        "* **Not tested.** First-order behaviour of Potts q > 4, the field-driven transition below Tc in the thermodynamic limit, and any "
        "calibration are outside this module.\n"
    )
    return L
