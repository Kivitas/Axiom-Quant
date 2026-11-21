"""Markdown section + figures for the Fokker-Planck module. Every number is read from benchmarks/results/fp_*.json."""

from __future__ import annotations

import pathlib

from axiom.core.registry import load_run
from axiom.viz import plots_fokker_planck as P

NAMES = ("fp_ou", "fp_convergence", "fp_positivity", "fp_absorbing", "fp_double_well", "fp_shock", "fp_montecarlo")
LAB = {"central": "central", "chang_cooper": "Chang-Cooper"}


def build(fig_dir: pathlib.Path) -> list[str]:
    fig_dir = pathlib.Path(fig_dir)
    r = {n: load_run(n) for n in NAMES}
    P.shock_surface(r["fp_shock"], fig_dir / "fp_shock_surface.png")
    P.shock_heatmap(r["fp_shock"], fig_dir / "fp_shock_heatmap.png")
    P.convergence(r["fp_convergence"], fig_dir / "fp_convergence.png")
    P.stationary(r["fp_double_well"], fig_dir / "fp_stationary.png")
    P.mc_overlay(r["fp_montecarlo"], fig_dir / "fp_montecarlo.png")
    P.positivity(r["fp_positivity"], fig_dir / "fp_positivity.png")

    L: list[str] = []
    w = L.append
    w("## Fokker-Planck: density evolution (central vs Chang-Cooper)\n")
    w(
        "Solves dp/dt = -d/dx[mu p] + 1/2 d^2/dx^2[sigma^2 p] with a conservative cell-centred finite-volume scheme, "
        "Crank-Nicolson in time, reflecting (zero-flux) or absorbing boundaries, and two interchangeable face fluxes: "
        "plain central differences and the exponentially fitted Chang-Cooper flux. "
        "**All data are simulated; the shock experiment is a model analogy and says nothing about real interest rates.**\n"
    )
    w("| record | run id | code version | seed |\n|---|---|---|---|")
    for n in NAMES:
        x = r[n]
        w(f"| {x['name']} | `{x['run_id']}` | `{x['code_version'][:12]}` | {x['provenance']['seed']} |")

    # ---- OU
    o, oc = r["fp_ou"]["metrics"], r["fp_ou"]["config"]
    w("\n### Validation 1: Ornstein-Uhlenbeck against the exact Gaussian\n")
    w(
        f"dX = {oc['kappa']}({oc['theta']} - X)dt + {oc['s']}dW, X0 ~ N({oc['x0']}, {oc['sd0']}^2), T = {oc['T']}, "
        f"{oc['n']} cells on {oc['domain']}, {oc['nt']} CN steps. Exact mean {o['exact_mean']:.5f}, variance {o['exact_var']:.5f}; "
        f"stationary N({o['stationary_mean']:.2f}, {o['stationary_var']:.4f}).\n"
    )
    w("| scheme | L1 error (transient) | mean error | variance rel. error | stationary L1 | stationary variance rel. error | max mass drift |\n|---|---|---|---|---|---|---|")
    for s, v in o["per_scheme"].items():
        w(
            f"| {LAB[s]} | {v['l1_error_transient']:.2e} | {v['mean_error']:.2e} | {v['var_rel_error']:.2e} | "
            f"{v['stationary_l1_error']:.2e} | {v['stationary_var_rel_error']:.2e} | {v['max_mass_drift']:.1e} |"
        )
    # ---- convergence
    c = r["fp_convergence"]["metrics"]
    w("\n### Validation 2: measured convergence orders (fitted, not assumed)\n")
    w("![Convergence](figures/fp_convergence.png)\n")
    w("| scheme | slope in h | pairwise orders in h | slope in dt (CN) | pairwise orders in dt | slope in dt (CN + Rannacher) |\n|---|---|---|---|---|---|")
    for s, v in c.items():
        w(
            f"| {LAB[s]} | {v['slope_h']:.2f} | {', '.join(f'{q:.2f}' for q in v['pairwise_order_h'])} | {v['slope_dt']:.2f} | "
            f"{', '.join(f'{q:.2f}' for q in v['pairwise_order_dt'])} | {v['slope_dt_rannacher']:.2f} |"
        )
    w(
        "\nSpace errors are against the exact OU cell averages; time errors are against the same scheme and grid at a much finer step, "
        "so they isolate the time discretisation.\n"
    )
    # ---- absorbing
    a = r["fp_absorbing"]
    w("### Validation 3: absorbing boundaries and mass\n")
    w(
        f"Reflecting boundaries conserve mass to round-off (largest drift over all runs in this section: "
        f"{max(max(v['max_mass_drift'] for v in o['per_scheme'].values()), max(rw[k]['max_mass_drift'] for rw in r['fp_positivity']['metrics']['rows'] for k in rw if isinstance(rw[k], dict) and 'max_mass_drift' in rw[k])):.1e}). "
        f"With absorbing walls the mass is the survival probability; versus the exact cosine series (driftless, D = {a['config']['D']}, walls at ±{a['config']['b']}) "
        f"the worst absolute survival error is {a['metrics']['worst_abs_error'][-1]:.1e} at n = {a['config']['n_levels'][-1]}, "
        f"fitted order in h {a['metrics']['slope_h']:.2f}.\n"
    )
    # ---- double well
    d = r["fp_double_well"]["metrics"]
    w("### Validation 4: double-well stationary density\n")
    w("![Stationary density](figures/fp_stationary.png)\n")
    ev = d["evolved"]
    w(
        f"mu = -U'(x), U = x^4/4 - x^2/2, s = {ev['s']}: evolving from N(-1, 0.2^2) to t = {ev['T']:g} ({ev['n']} cells) gives "
        f"L1 distance to exp(-2U/s^2)/Z of {ev['per_scheme']['chang_cooper']['l1_vs_exact']:.1e} (Chang-Cooper) and "
        f"{ev['per_scheme']['central']['l1_vs_exact']:.1e} (central). Left panel above. Right panel: the *discrete* zero-flux solution on a coarse grid at low noise.\n"
    )
    w("| n | max cell Peclet | central L1 vs exact | central min density | Chang-Cooper L1 vs exact | Chang-Cooper min density |\n|---|---|---|---|---|---|")
    for rw in d["discrete_vs_n"]["rows"]:
        w(
            f"| {rw['n']} | {rw['max_cell_peclet']:.1f} | {rw['central']['l1_vs_exact']:.2e} | {rw['central']['min_density']:.1e} | "
            f"{rw['chang_cooper']['l1_vs_exact']:.2e} | {rw['chang_cooper']['min_density']:.1e} |"
        )
    # ---- positivity
    p = r["fp_positivity"]
    w("\n### Positivity: where the plain central scheme fails\n")
    w("![Negativity](figures/fp_positivity.png)\n")
    w(
        f"Time evolution of the double-well drift (s = {p['config']['s']}, {p['config']['nt']} steps to T = {p['config']['T']}). "
        "Minimum density over all cells and all steps (negative = failure):\n"
    )
    w("| n | max Pe | central CN | central backward Euler | Chang-Cooper CN | Chang-Cooper backward Euler |\n|---|---|---|---|---|---|")
    for rw in p["metrics"]["rows"]:
        w(
            f"| {rw['n']} | {rw['max_cell_peclet']:.1f} | {rw['central_theta0.5']['min_density']:.1e} | "
            f"{rw['central_theta1.0']['min_density']:.1e} | {rw['chang_cooper_theta0.5']['min_density']:.1e} | "
            f"{rw['chang_cooper_theta1.0']['min_density']:.1e} |"
        )
    w(
        "\nA value of 0 means the minimum was the (non-negative) initial/untouched tail; magnitudes below about 1e-15 times the peak density are indistinguishable from round-off. Chang-Cooper with backward Euler is "
        "non-negative by construction. Crank-Nicolson is not strictly positivity-preserving for either flux, because the explicit half step "
        "has a time-step condition; any negative value shown for Chang-Cooper CN is that effect and is reported as measured.\n"
    )
    # ---- MC
    m = r["fp_montecarlo"]["metrics"]
    mc = r["fp_montecarlo"]["config"]
    w("### Validation 5: agreement with Monte Carlo of the SDE\n")
    w("![FP vs Monte Carlo](figures/fp_montecarlo.png)\n")
    w(
        f"Euler-Maruyama, {m['N_paths']:,} paths, dt = {mc['em_dt']:.4g}, seed {r['fp_montecarlo']['provenance']['seed']}, shock scenario at t = {mc['T_mc']:g}. "
        f"Chi-square of histogram counts against N x (FP bin mass): chi2 = {m['chi2']:.1f} on {m['dof']} dof "
        f"(chi2/dof = {m['chi2_over_dof']:.2f}, p = {m['chi2_pvalue']:.2f}; bins with expected count < {mc['min_expected_count_per_bin']} pooled). "
        f"L1 distance between histogram and FP bin masses {m['l1_observed']:.4f}, versus {m['l1_null_mean']:.4f} expected from pure multinomial sampling noise "
        f"(95th percentile {m['l1_null_p95']:.4f}, {mc['null_draws']} seeded draws). Mean: FP {m['fp_mean']:.4f}, MC {m['mc_mean']:.4f} "
        f"({m['mean_diff_in_se']:+.2f} s.e.); variance: FP {m['fp_var']:.4f}, MC {m['mc_var']:.4f}. "
        "A significant chi-square would indicate a discretisation error larger than sampling noise; the Euler weak error (O(dt)) is included in what is tested.\n"
    )
    # ---- shock
    s = r["fp_shock"]["metrics"]
    sc = r["fp_shock"]["config"]
    w("### Application: macro rate shock (a MODEL ANALOGY)\n")
    w(
        f"A scalar state in the double-well potential U = x^4/4 - x^2/2 (drift -U'(x)), started in the left well at t = 0 with volatility {sc['s_pre']}. "
        f"At t_s = {sc['t_shock']:g} the drift is tilted (+{sc['tilt']} added) and volatility jumps to {sc['s_post']}. "
        "This is an analogy for a regime shock to a mean-reverting state with two attractors; **it is not calibrated to, and does not describe, any real rate or market.**\n"
    )
    w("![Density surface](figures/fp_shock_surface.png)\n")
    w("![Density heatmap and moments](figures/fp_shock_heatmap.png)\n")
    pre, fin, eq = s["pre_shock_moments"], s["final_moments"], s["post_shock_equilibrium_moments"]
    w("| quantity | just before shock | at T = %g | post-shock equilibrium (discrete) |\n|---|---|---|---|" % sc["T"])
    for k, lab in (("mean", "mean"), ("var", "variance"), ("mass_left", "mass in left well (x<0)"), ("mass_right", "mass in right well (x>=0)")):
        w(f"| {lab} | {pre[k]:.4f} | {fin[k]:.4f} | {eq[k]:.4f} |")
    w(
        f"\nBimodality (local maxima above 5% of the peak) first appears at t = {s['first_bimodal_time_after_shock']:.2f}, i.e. "
        f"{(s['first_bimodal_time_after_shock'] or 0) - sc['t_shock']:.2f} after the shock; peak number of modes {s['peak_modes']}. "
        f"Minimum density over the run: Chang-Cooper {s['series']['chang_cooper']['min_density']:.1e}, central {s['series']['central']['min_density']:.1e}; "
        f"mass drift {s['series']['chang_cooper']['max_mass_drift']:.1e} / {s['series']['central']['max_mass_drift']:.1e}. "
        "The wells are split at x = 0, a fixed convention (after the tilt the barrier top moves slightly).\n"
    )
    # ---- limits
    w("### Where it does not work / limits\n")
    w(
        "- The plain central-difference flux produces negative densities once the cell Peclet number exceeds about 2 (table above); it also "
        "has a discrete equilibrium with negative entries there. Use Chang-Cooper (or refine until Pe < 2) for any strongly drift-dominated problem.\n"
        "- Positivity of Chang-Cooper is guaranteed only with backward Euler; with Crank-Nicolson small negative undershoots can appear at large dt.\n"
        "- One space dimension only; no jumps (pure diffusion), no mixed or state-dependent boundary behaviour beyond zero flux / absorbing. "
        "A Dirac initial condition is not supported directly: a narrow Gaussian must be resolved by a few cells.\n"
        "- The domain is truncated: reflecting walls make tail mass pile up there if the density reaches them (the examples keep it ~0 at the walls); "
        "absorbing walls are second order only because of the ghost-cell closure.\n"
        "- Coefficient jumps in time must be declared as breakpoints; an undeclared jump degrades Crank-Nicolson to lower order.\n"
        "- The Monte Carlo check has Euler-Maruyama weak error O(dt) and sampling noise; it validates the FP solution only up to that resolution. "
        "The shock experiment is a stylised analogy with arbitrary parameters.\n"
    )
    return L
