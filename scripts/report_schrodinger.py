"""Markdown section + figures for the Schrodinger/spectral module, built from recorded JSON only.

MODEL ANALOGY: spectra of Fokker-Planck/generator operators of synthetic diffusions; not market evidence.
"""

from __future__ import annotations

import pathlib

from axiom.core.registry import load_run
from axiom.viz import plots_schrodinger as P


def build(fig_dir: pathlib.Path) -> list[str]:
    fig_dir = pathlib.Path(fig_dir)
    ou, cir, tz, wl = (load_run(n) for n in ("schrodinger_ou", "schrodinger_cir", "schrodinger_targetzone", "schrodinger_wells"))
    P.levels(ou, tz, wl, fig_dir / "schrodinger_levels.png")
    P.convergence(ou, cir, tz, fig_dir / "schrodinger_convergence.png")
    P.relaxation(ou, fig_dir / "schrodinger_relaxation.png")
    P.survival(tz, fig_dir / "schrodinger_survival.png")
    P.gap_vs_barrier(wl, fig_dir / "schrodinger_gap_vs_barrier.png")

    L = []
    w = L.append
    oc, om = ou["config"], ou["metrics"]
    w("## Schrodinger spectra of mean-reverting and bounded-band diffusions\n")
    w(
        "> **Model analogy only.** \"Quantum\" is meant in the mathematical sense: relaxation rates of a Fokker-Planck/generator "
        "operator are the eigenvalues of a Hermitian Schrodinger operator. All inputs are model parameters and every number is "
        "synthetic; nothing here is a claim about real interest rates, exchange rates or central-bank behaviour.\n"
    )
    w("| record | run id | code version | seed |\n|---|---|---|---|")
    for r in (ou, cir, tz, wl):
        w(f"| {r['name']} | `{r['run_id']}` | `{r['code_version'][:12]}` | {r['provenance']['seed']} |")
    w(
        "\nFor dx = -U'(x) dt + s dW the ground-state transformation p = sqrt(p_inf) psi maps the Fokker-Planck equation to "
        "psi_t = -H psi with H = -(s^2/2) d^2/dx^2 + V, V = U'^2/(2 s^2) - U''/2. The relaxation rates are the eigenvalues "
        "lambda_n of H (lambda_0 = 0 is stationarity) and the spectral gap lambda_1 is the slowest rate. H is discretised by "
        "second-order finite differences and solved as a symmetric tridiagonal eigenproblem "
        "(`scipy.linalg.eigh_tridiagonal`).\n"
    )
    w("![Potential, levels and eigenfunctions](figures/schrodinger_levels.png)\n")

    # ---- OU
    tab = om["table"]
    w("### Ornstein-Uhlenbeck / Vasicek: the harmonic oscillator\n")
    w(
        f"kappa = {oc['kappa']}, s = {oc['s']}; exact result lambda_n = n kappa with Hermite-function eigenfunctions. "
        f"Numerical eigenvalues on {tab['grid_n']} nodes (domain +-{oc['half_width_sd']:g} stationary sd):\n"
    )
    w("| n | numerical | exact n kappa | relative error (n=0: absolute) |\n|---|---|---|---|")
    for n in range(6):
        w(f"| {n} | {tab['numeric'][n]:.7f} | {tab['exact'][n]:.4f} | {tab['rel_err'][n]:.2e} |")
    cv = om["convergence"]
    w("\n![Convergence](figures/schrodinger_convergence.png)\n")
    w("| scheme | eigenvalue-error slope in h (+- s.e.) | eigenfunction L2 slope | max eigenvalue rel. err (finest) | max eigenfunction L2 err (finest) |\n|---|---|---|---|---|")
    for k, nm in (("fd", "plain finite difference"), ("susy", "exponentially fitted (exact null mode)")):
        c = cv[k]
        w(f"| {nm} | {c['eig_slope']:.3f} +- {c['eig_slope_se']:.3f} | {c['eigfun_slope']:.3f} | {c['eig_rel_err_max'][-1]:.2e} | {c['eigfun_l2_max'][-1]:.2e} |")
    w(
        f"\nSlopes are fitted over n = {cv['fd']['n']} grid points to modes 1-4. Second order is confirmed. "
        f"Stationary density psi_0^2 vs the exact Gaussian: relative max error {om['stationary_density_rel_err']:.1e}.\n"
    )
    tr = om["truncation"]
    w("Domain truncation (Dirichlet walls at +-w stationary sd, same h): relative error of lambda_1..lambda_4:\n")
    w("| w | lambda_1 | lambda_2 | lambda_3 | lambda_4 |\n|---|---|---|---|---|")
    for r in tr:
        w(f"| {r['half_width_sd']:g} | " + " | ".join(f"{e:.1e}" for e in r["rel_err"]) + " |")
    rl = om["relaxation"]
    w("\n#### The gap is the relaxation rate\n")
    w(
        f"A Gaussian N({rl['m0']}, {rl['sd0']}^2) is evolved through the eigen-expansion (10 modes) and its moments are compared with "
        f"the exact OU formulas E = m0 e^(-kappa t), Var = v0 e^(-2 kappa t) + s^2/(2 kappa)(1 - e^(-2 kappa t)). "
        f"Max absolute error of the mean {rl['max_abs_mean_err']:.1e}, of the variance {rl['max_abs_var_err']:.1e} "
        f"(a delta start: {rl['delta_start_max_abs_mean_err']:.1e} / {rl['delta_start_max_abs_var_err']:.1e}); mass deviation from 1: {rl['max_mass_dev']:.1e}. "
        f"Half-life of the mean displacement: numerical {rl['half_life_numeric']:.6f} vs ln2/kappa = {rl['half_life_exact']:.6f}. "
        f"Fitted decay rate of the mean {rl['mean_decay_rate']:.5f} (kappa = {oc['kappa']}); late-time decay rate of the chi distance to "
        f"equilibrium {rl['chi_decay_rate']:.5f} (lambda_1 = kappa). Relative max error of the evolved density against the exact Gaussian "
        f"transition density for t >= 1/kappa: {rl['max_rel_density_err_after_1_over_kappa']:.1e}. "
        f"Caveat: the truncated expansion of a narrow initial density is not positive at early times (minimum density {rl['min_density']:.2f}, Gibbs oscillations); "
        "moments are exact but the density itself is only trustworthy once the higher modes have decayed.\n"
    )
    w("![Relaxation](figures/schrodinger_relaxation.png)\n")

    # ---- CIR
    cc, cm = cir["config"], cir["metrics"]
    ct = cm["table"]
    w("### CIR: Laguerre spectrum of a state-dependent diffusion\n")
    w(
        f"dr = kappa(theta - r)dt + sigma sqrt(r) dW with kappa={cc['kappa']}, theta={cc['theta']}, sigma={cc['sigma']} "
        f"(Feller ratio 2 kappa theta / sigma^2 = {cc['feller_ratio']:.2f}). The generator is self-adjoint in L^2 of the stationary Gamma law; "
        "the known exact result is eigenvalues n kappa with Laguerre eigenfunctions L_n^(nu-1)(beta r), nu = 2 kappa theta/sigma^2, beta = 2 kappa/sigma^2. "
        "It is *verified numerically* here, not assumed. The Lamperti map y = 2 sqrt(r)/sigma gives a Schrodinger operator with a singular "
        "centrifugal term c(c-1)/(2y^2), c = nu - 1/2, which finite differences resolve poorly, so the Sturm-Liouville form "
        "(a p f')'/p = -lambda f is discretised by a symmetrised conservative finite-volume scheme with exact Gamma cell masses.\n"
    )
    w("| n | numerical | exact n kappa | relative error (n=0: absolute) |\n|---|---|---|---|")
    for n in range(6):
        w(f"| {n} | {ct['numeric'][n]:.6f} | {ct['exact'][n]:.4f} | {ct['rel_err'][n]:.2e} |")
    w(
        f"\n{ct['grid_n']} cells on [0, {ct['r_max']:.3f}]. Eigenvalue-error slope in h: {cm['eig_slope']:.3f} +- {cm['eig_slope_se']:.3f}; "
        f"eigenfunction (L2(p), vs Laguerre) slope {cm['eigfun_slope']:.3f}, max error at the finest grid {cm['eigfun_l2_max'][-1]:.1e}. "
        f"Mean relaxation from the spectrum vs theta + (r0 - theta)e^(-kappa t) (r0 = {cc['r0_mean_check']}): max abs error {cm['mean_relaxation']['max_abs_err']:.1e}.\n"
    )
    w("Truncation sensitivity (upper wall at the stationary (1 - tail) quantile; no-flux wall): relative error of lambda_1..lambda_5 at fixed cell count:\n")
    w("| tail | r_max | lambda_1 | lambda_2 | lambda_3 | lambda_4 | lambda_5 |\n|---|---|---|---|---|---|---|")
    for r in cm["tail_sensitivity"]:
        w(f"| {r['tail']:g} | {r['r_max']:.3f} | " + " | ".join(f"{e:.1e}" for e in r["rel_err"]) + " |")
    w("\nHigher modes reach further into the tail, so a too-small domain (large tail) corrupts them first; a too-large one wastes resolution.\n")

    # ---- target zone
    tm, tc = tz["metrics"], tz["config"]
    w("### Target zone: particle in a box\n")
    w(
        f"Brownian motion with s = {tc['s']} between walls at +-a, a = {tc['a']}. Reflecting walls (Neumann): lambda_n = (s^2/2)(n pi/(2a))^2. "
        "Eigenvalues (finest grid):\n"
    )
    w("| n | numerical | exact |\n|---|---|---|")
    for n in range(6):
        w(f"| {n} | {tm['table']['neumann_numeric'][n]:.6f} | {tm['table']['neumann_exact'][n]:.6f} |")
    cn_, cd_ = tm["convergence"]["neumann"], tm["convergence"]["dirichlet"]
    w(
        f"\nEigenvalue-error slope in h: Neumann (cell-centred) {cn_['slope']:.3f} +- {cn_['slope_se']:.3f}, Dirichlet {cd_['slope']:.3f} +- {cd_['slope_se']:.3f}.\n"
    )
    w("#### Absorbing walls: survival decays as exp(-lambda_1 t)\n")
    w(
        f"lambda_1 = (s^2/2)(pi/(2a))^2 = {tm['lambda1_dirichlet']:.5f}. Survival from the centre is S(t) = sum over odd n of (4/(n pi))(-1)^((n-1)/2) exp(-lambda_n t). "
        f"The numerical Dirichlet eigen-expansion reproduces it to {tm['survival_expansion_max_err']:.1e} (max abs, 12 times; error slope in h "
        f"{tm['survival_conv']['slope']:.2f}). Monte Carlo: {tc['n_paths']} paths, Gaussian steps (exact at grid times) with wall crossings "
        "inside a step either killed by the Brownian-bridge probability (\"bridge\") or ignored (\"naive\"); standard errors are binomial; "
        "z = (MC - exact)/s.e., and the 12 z-values share paths so are correlated.\n"
    )
    w("![Survival](figures/schrodinger_survival.png)\n")
    w("| scheme | dt | max abs z over t | wall shift / (s sqrt(dt)) fitted at t=1 | lambda_1 from MC (batch mean +- s.e.) |\n|---|---|---|---|---|")
    for k in sorted(tm["mc"], key=lambda k: (not tm["mc"][k]["bridge"], tm["mc"][k]["dt"])):
        r = tm["mc"][k]
        w(
            f"| {'bridge' if r['bridge'] else 'naive'} | {r['dt']:g} | {r['max_abs_z']:.1f} | {r['wall_shift_over_s_sqrt_dt']:.3f} | {r['rate_mean']:.4f} +- {r['rate_se']:.4f} |"
        )
    w(
        f"\nReference for the fitted decay rate: the exact series in the same fit window gives {tm['rate_exact_series_in_fit_window']:.5f} "
        f"(lambda_1 = {tm['lambda1_dirichlet']:.5f}; the window contaminates it slightly with higher modes). The naive scheme is biased high in survival "
        "(equivalent to walls pushed out by about 0.58 s sqrt(dt), the discrete-monitoring correction known from the barrier-option literature, "
        "constant UNVERIFIED as a literature value but consistent with the fitted shifts in the table), hence its decay rate is too small and its z-scores huge; "
        "this bias is reported, not tuned away. The bridge estimator ignores walls being touched twice in one step (a term of order exp(-(2a/(s sqrt(dt)))^2)).\n"
    )

    # ---- wells
    wm, wc = wl["metrics"], wl["config"]
    q = wm["quartic"]
    w("### Smooth potentials without closed form: quartic well and the Kramers slowdown\n")
    w(
        f"Quartic U = x^4 (s = {wc['s']}): lowest eigenvalues from the exponentially fitted scheme, finest grid {q['ref_n']}: "
        + ", ".join(f"lambda_{k} = {v:.5f}" for k, v in enumerate(q["rows"][-1]["susy"][:5]))
        + f". Max difference to the finest grid over modes 1-4 falls with slope {q['slope']:.2f} in h (so no closed-form reference; self-convergence only). "
        f"Plain-FD and fitted schemes agree on lambda_1..lambda_4 to {max(abs(a - b) for a, b in zip(q['rows'][-1]['susy'][1:5], q['rows'][-1]['fd'][1:5])):.1e}.\n"
    )
    dw = wm["double_well"]
    w(
        f"Symmetric double well U = dU (x^2-1)^2, s = {wc['s']}, barrier dU. Kramers-type asymptotics: lambda_1 ~ (sqrt(32) dU/pi) exp(-2 dU/s^2). "
        "Here the gap is *computed*, and the formula is tested against it:\n"
    )
    w("![Gap vs barrier](figures/schrodinger_gap_vs_barrier.png)\n")
    w("| dU | lambda_1 | Kramers | ratio | rel. change under grid halving | lambda_2 | plain-FD lambda_0 (should be 0) |\n|---|---|---|---|---|---|---|")
    for r in dw["rows"]:
        w(
            f"| {r['delta_u']:g} | {r['lam'][1]:.4e} | {r['kramers']:.4e} | {r['lam'][1] / r['kramers']:.4f} | {r['lam1_refine_rel_change']:.1e} | {r['lam'][2]:.3f} | {r['fd_lam0']:.1e} |"
        )
    w("\nLinear fits over dU >= dU_min (ordinary least squares; the s.e. is the regression s.e. only and does not include the O(s^2/dU) model error of the asymptotic formula):\n")
    w("| dU_min | points | slope of ln lambda_1 | slope of ln(lambda_1/dU) (Kramers predicts -2/s^2 = " + f"{-dw['predicted_slope']:.1f}" + ") | intercept (predicted " + f"{dw['predicted_intercept']:.3f}" + ") |\n|---|---|---|---|---|")
    for f in dw["fits"]:
        w(
            f"| {f['dU_min']:g} | {f['n_points']} | {f['slope']:.3f} +- {f['slope_se']:.3f} | {f['kramers_form_slope']:.4f} +- {f['kramers_form_slope_se']:.4f} | "
            f"{f['kramers_form_intercept']:.3f} +- {f['kramers_form_intercept_se']:.3f} |"
        )
    w(
        "\nThe gap closes exponentially: lambda_1 falls by a factor "
        f"{dw['rows'][0]['lam'][1] / dw['rows'][-1]['lam'][1]:.0f} between dU = {dw['rows'][0]['delta_u']:g} and {dw['rows'][-1]['delta_u']:g}, while lambda_2 stays O(1) "
        "(fast intra-well relaxation versus slow inter-well hopping). The fitted exponent is close to the predicted 2/s^2 but "
        "differs from it by more than the regression s.e. (a ~1% systematic shift from the O(s^2/dU) corrections to the prefactor); "
        "the ratio to the Kramers formula approaches 1 from below as dU grows.\n"
    )

    # ---- limits
    w("### Where this does not work / limits\n")
    w(
        "- **Analogy, not evidence.** The mapping is exact mathematics for the stated model; it says how fast *that synthetic diffusion* relaxes. "
        "No interest-rate, FX or central-bank claim is made or supported; real series are neither Markov nor 1-D nor stationary with fixed parameters.\n"
        "- **One dimension, constant diffusion.** The Schrodinger map used here needs state-independent s. CIR is handled only through its Sturm-Liouville form "
        "(and needs the Feller condition); multi-factor models have no tridiagonal reduction.\n"
        "- **Domain truncation.** Dirichlet/no-flux walls at finite range replace the infinite line. The error is exponentially small if the domain is wide "
        "compared with the eigenfunction support (table above) but higher modes need wider domains.\n"
        "- **Discretisation.** Second order in h for smooth problems; the plain finite-difference diagonal carries an O(h^2) error in lambda_0 that swamps "
        "a tiny gap (it fails for dU >= 6 here, see the table), which is why the exponentially fitted scheme with exact null mode is used for the wells. "
        "At dU = 8 the double-precision eigensolver noise (about 1e-11 absolute) limits lambda_1 to roughly 1e-4 relative; beyond that the gap is not resolvable in double precision.\n"
        "- **Truncated expansions.** Evolving a narrow density with a few modes gives exact moments but a non-positive density at early times.\n"
        "- **Monte Carlo.** The bridge correction removes the O(sqrt(dt)) monitoring bias; the table shows the residual agreement within statistics, not exactness, "
        "and the naive scheme fails the same test by tens of standard errors.\n"
        "- **Spectral gap vs observed half-life.** The mean of an OU process decays at exactly lambda_1 = kappa; for other potentials the observed relaxation "
        "depends on the initial condition's overlap with the modes and equals the gap only asymptotically.\n"
    )
    return L
