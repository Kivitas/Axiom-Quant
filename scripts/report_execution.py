"""Report section for the execution module. Every number is read from recorded JSON runs (all SIMULATED)."""

from __future__ import annotations

import pathlib

from axiom.core.registry import load_run
from axiom.viz import plots_execution as pe


def _f(x, nd=3):
    return "n/a" if x is None else f"{x:.{nd}g}"


def build(fig_dir: pathlib.Path) -> list[str]:
    fig_dir = pathlib.Path(fig_dir)
    names = ["exec_ac_validation", "exec_ac_montecarlo", "exec_ac_nonlinear", "exec_ow", "exec_ac_dp", "exec_hjb_solution",
             "exec_hjb_simulation", "exec_mfg_equilibrium", "exec_mfg_convergence"]
    val, mc, nl, ow, dp, hs, hm, eq, cv = (load_run(n) for n in names)
    pe.ac_trajectories_frontier(val, fig_dir / "exec_ac_trajectories_frontier.png")
    pe.ac_mc_distributions(mc, fig_dir / "exec_ac_mc_distributions.png")
    pe.ac_nonlinear(nl, fig_dir / "exec_ac_nonlinear.png")
    pe.ow_profiles(ow, fig_dir / "exec_ow_profiles.png")
    pe.ac_convergence(val, dp, fig_dir / "exec_ac_convergence.png")
    pe.hjb_surfaces(hs, fig_dir / "exec_hjb_surfaces.png")
    pe.hjb_pnl(hm, fig_dir / "exec_hjb_pnl.png")
    pe.hjb_convergence(hs, fig_dir / "exec_hjb_convergence.png")
    pe.mfg_equilibrium(eq, fig_dir / "exec_mfg_equilibrium.png")
    pe.mfg_convergence(cv, eq, fig_dir / "exec_mfg_convergence.png")

    L: list[str] = []
    w = L.append
    w("## Execution: Almgren-Chriss, transient impact, HJB market making, mean-field execution game\n")
    w("> ALL data in this section are SIMULATED (synthetic). No real limit-order-book or trade data was available (public exchange "
      "feeds are blocked in this environment), so NOTHING here is calibrated to, or evidence about, real market impact; parameter "
      "values are illustrative and economic readings are model analogies. Records: "
      + ", ".join(f"`{r['name']}` `{r['run_id']}`" for r in (val, mc, nl, ow, dp, hs, hm, eq, cv)) + ".\n")

    # ---------------- AC
    p = val["config"]["params"]
    vm = val["metrics"]
    w("### 1. Almgren-Chriss (linear permanent g=gamma v, temporary h=eta v + fixed cost)\n")
    w(f"X={p['X']:g} shares, T={p['T']:g}, N={p['N']}, sigma={p['sigma']}, gamma={p['gamma']:g}, eta={p['eta']:g}, eps={p['eps']}. "
      "Optimal path x_j = X sinh(kappa(T-t_j))/sinh(kappa T) with the exact discrete kappa (cosh(kappa tau) = 1 + tau^2 lambda sigma^2/(2 eta_t)).\n")
    w("![AC trajectories and frontier](figures/exec_ac_trajectories_frontier.png)\n")
    w("| lambda | kappa T | max traj. diff vs scipy (/X) | objective gap vs scipy | FOC residual | E formula rel.err | Var formula rel.err | continuous closed form vs quad |\n|---|---|---|---|---|---|---|---|")
    for r in vm["rows"]:
        w(f"| {r['lam']:.0e} | {r['kappa_T']:.3g} | {r['traj_vs_scipy_maxrel']:.2e} | {r['objective_rel_gap']:.1e} | {r['foc_residual']:.1e} | "
          f"{r['E_rel_err_formula']:.1e} | {r['V_rel_err_formula']:.1e} | {r['cont_rel_err']:.1e} |")
    w(f"\nLimits: lambda=1e-14 deviates from TWAP by {vm['limit_lambda_to_0_maxdev_from_twap_rel']:.1e} (relative to X); lambda=1e6 sells "
      f"{vm['limit_lambda_inf_first_trade_fraction']:.8f} of X in the first interval (immediate liquidation). All 50 random perturbations of the closed-form "
      f"path raised the objective at every lambda: {all(r['perturbation_all_worse'] for r in vm['rows'])}. Discrete-to-continuous gap at N=400: "
      f"E {vm['N_convergence'][-1]['E_rel']:.1e}, Var {vm['N_convergence'][-1]['V_rel']:.1e} (first order in tau).\n")
    w("![discrete/continuous and DP convergence](figures/exec_ac_convergence.png)\n")
    w("**Monte Carlo shortfall** (price process simulated step by step, independent of the closed-form algebra):\n")
    w("| lambda | paths | E closed | E MC (se) | z | Var closed | Var MC (se) | z |\n|---|---|---|---|---|---|---|---|")
    for r in mc["metrics"]["rows"]:
        w(f"| {r['lam']:.0e} | {r['n_paths']} | {r['E_closed']:.6g} | {r['mean_mc']:.6g} ({r['mean_se']:.2g}) | {r['z_mean']:+.2f} | "
          f"{r['V_closed']:.4g} | {r['var_mc']:.4g} ({r['var_se']:.2g}) | {r['z_var']:+.2f} |")
    w("\n![MC distributions](figures/exec_ac_mc_distributions.png)\n")
    w("**Nonlinear temporary impact** h(v)=eta_b |v|^beta (eta_b matched to the linear cost at the TWAP rate), direct Newton optimisation:\n")
    w("| lambda | beta | rel. L2 dev. from linear closed form | max dev (/X) | E | Var | scaled gradient | min Hessian eig (scaled) |\n|---|---|---|---|---|---|---|---|")
    for r in nl["metrics"]["rows"]:
        w(f"| {r['lam']:.0e} | {r['beta']:g} | {r['rel_L2_vs_linear_closed']:.2e} | {r['max_dev_vs_linear_closed_rel']:.2e} | {r['E']:.5g} | "
          f"{r['V']:.4g} | {r['grad_rel']:.1e} | {r['hessian_min_eig_scaled']:.2g} |")
    w("\nbeta=1 reproduces the closed form to round-off; beta=0.5 front-loads/back-loads differently and the gap grows with risk aversion.\n")
    w("![nonlinear impact](figures/exec_ac_nonlinear.png)\n")
    w("**Obizhaeva-Wang-style transient impact** (exponential decay rate rho, risk neutral): block trades at both ends plus a constant interior rate; "
      "discrete closed form checked against direct SLSQP optimisation:\n")
    w("| rho | N | max diff closed vs direct | cost (optimal) | cost (TWAP) | end block (continuum 1/(rho T+2)) | interior rate (continuum) |\n|---|---|---|---|---|---|---|")
    for r in ow["metrics"]["rows"]:
        w(f"| {r['rho']:g} | {r['N']} | {r['maxdiff_closed_vs_direct']:.1e} | {r['cost_closed']:.5g} | {r['cost_twap']:.5g} | "
          f"{r['end_block']:.4f} ({r['end_block_continuum']:.4f}) | {r['interior_rate_per_time']:.4f} ({r['interior_rate_continuum']:.4f}) |")
    w("\n![OW profiles](figures/exec_ow_profiles.png)\n")
    d = dp["metrics"]["rows"]
    w("**Tabular DP check:** DP over a holdings grid reproduces the closed-form objective with relative error "
      + ", ".join(f"{x['rel_err']:.1e} (M={x['grid']})" for x in d) + "; the DP error decays with the grid but is not monotone.\n")

    # ---------------- HJB
    hp = hs["config"]["params"]
    hm_ = hs["metrics"]
    res = hm_["residual"]
    w("### 2. HJB market making (Avellaneda-Stoikov, exponential utility, Poisson fills A e^{-k delta})\n")
    w(f"A={hp['A']}, k={hp['k']}, gamma={hp['gamma']}, sigma={hp['sigma']}, T={hp['T']}, |q|<={hp['Q']}. Exact reduction to an ODE system for theta(t,q), integrated "
      f"with RK4 ({hs['config']['nt']} steps). **Equation residual** (theta_t by 4th-order differences of the solution, suprema by independent scalar optimisation, "
      f"{res['n_checked']} (t,q) points): max |res| = {res['max_abs']:.2e} (relative {res['max_rel']:.2e}). RK4 solution vs a {hs['config']['ref_nt']}-step reference: {hm_['rk4_vs_ref_nt_err']:.1e}.\n")
    w("![HJB surfaces](figures/exec_hjb_surfaces.png)\n")
    w(f"**Versus the closed-form AS approximation** at t=0: the HJB reservation offset per unit inventory is {hm_['reservation_slope_ratio_t0']:.2f} times the AS value "
      f"-gamma sigma^2 (T-t) (so the approximation overstates the inventory skew in this unit-size, finite-intensity setting); the interior spread differs from the AS spread by at most "
      f"{100 * hm_['max_rel_diff_spread_vs_as_t0_interior']:.1f}% (relative) at t=0.\n")
    w("![HJB convergence](figures/exec_hjb_convergence.png)\n")
    cvv = hm_["convergence"]
    w("Time-grid errors: RK4 " + ", ".join(f"nt={x['nt']}: " + ("unstable" if x["err_max"] is None else f"{x['err_max']:.1e}") for x in cvv["rk4"])
      + "; explicit-Euler backward induction " + ", ".join(f"nt={x['nt']}: {x['err_max']:.1e}" for x in cvv["euler"])
      + " (first order). Inventory truncation: theta(0,0) = " + ", ".join(f"{x['theta00']:.4f} (Q={x['Q']})" for x in hm_["Q_truncation"]) + ".\n")
    s_, n_ = hm["metrics"]["hjb"], hm["metrics"]["naive"]
    w(f"**Simulation vs naive symmetric quoting** ({hm['config']['n_paths']} paths, same fill model; naive half-spread {hm['metrics']['naive_delta']:.3f} = mean HJB half-spread):\n")
    w("| | HJB | naive |\n|---|---|---|")
    for lab, k in (("mean PnL", "mean_pnl"), ("std PnL", "std_pnl"), ("Sharpe-like (mean/std)", "sharpe_like"), ("std terminal inventory", "std_qT"),
                   ("RMS inventory", "rms_inventory"), ("certainty equivalent (gamma=0.1)", "certainty_equiv")):
        w(f"| {lab} | {s_[k]:.4g} +/- {s_[k + '_se']:.2g} | {n_[k]:.4g} +/- {n_[k + '_se']:.2g} |")
    w(f"\nSimulated certainty equivalent of the HJB strategy vs the HJB value theta(0,0) = {hm['metrics']['theta_00']:.4f}: z = {hm['metrics']['ce_hjb_minus_theta00_z']:+.2f} "
      "(standard errors shown, +/- = 1 s.e.). The simulation allows at most one fill per side and time step of 1e-3, which puts it slightly below the continuous-time value (LIMITATIONS 60). Mean PnL is statistically similar to naive quoting by construction of the matched spread; the gain is lower variance and inventory risk.\n")
    w("![PnL and inventory](figures/exec_hjb_pnl.png)\n")

    # ---------------- MFG
    mp = eq["config"]["params"]
    em = eq["metrics"]
    w("### 3. Mean-field game of execution (price impact from the average trading rate)\n")
    w(f"Cost J = E[int (-a nu^2 + b nubar q - phi q^2) dt - zeta q_T^2], a={mp['a']}, phi={mp['phi']}, zeta={mp['zeta']}, T={mp['T']}, idiosyncratic inventory noise s={mp['s']}, "
      f"initial inventories N({mp['q0_mean']}, {mp['q0_sd']}^2). LQ structure gives nu*(t,q) = psi(t)(q - qbar) + nubar with qbar'' + (b/2a) qbar' - (phi/a) qbar = 0, qbar(0)=Q0, qbar'(T) = -(zeta/a) qbar(T) "
      f"(derived in `axiom/execution/mfg.py`; Riccati closed form vs RK4 max error {em['riccati_vs_rk4_maxerr']:.1e}). Fixed-point iteration (omega=0.7) on a "
      f"{eq['config']['nq']}-cell grid, {eq['config']['nt']} steps, coupled backward upwind HJB and the conservative Fokker-Planck solver.\n")
    w("| b | iterations | max err qbar vs closed form | max err nubar | mass-weighted rms feedback error | mass drift | initial rate (single: %.3f) | t_half | gain vs no-feedback path | min perturbation gap |\n|---|---|---|---|---|---|---|---|---|---|" % em["rows"][0]["initial_rate"])
    for r in em["rows"]:
        w(f"| {r['b']:g} | {r['iterations']} | {r['qbar_maxerr_vs_closed']:.1e} | {r['nubar_maxerr_vs_closed']:.1e} | {r['feedback_rms_err_mass_weighted']:.1e} | "
          f"{r['max_mass_drift']:.0e} | {r['initial_rate']:.3f} | {_f(r['t_half'])} | {r['gain_from_accounting_for_crowd']:.3g} | {r['perturbation_min_gap']:.1e} |")
    w("\n![MFG equilibrium](figures/exec_mfg_equilibrium.png)\n")
    red = em["ac_reduction_closed_form"]
    w("**Reduction to Almgren-Chriss** (b=0): the equilibrium mean path equals the AC trajectory with kappa = sqrt(phi/a) as zeta grows: max deviation "
      + ", ".join(f"{x['maxdev_vs_AC']:.1e} (zeta={x['zeta']:g})" for x in red)
      + " (finite zeta is a soft liquidation constraint, hence an O(1/zeta) gap). The identification is a=eta, phi=lambda sigma^2 (running penalty plays the role of AC's variance term).\n")
    w("**Crowding:** as b grows the equilibrium initial rate and the speed of liquidation increase relative to the single-trader (b=0) optimum, "
      f"from |rate| {abs(em['crowding']['rate0'][0]):.3f} at b=0 to {abs(em['crowding']['rate0'][-1]):.3f} at b={em['crowding']['b'][-1]:g}; a trader who ignores the crowd loses "
      "value (right panel; non-negative gain is a necessary best-response property that is checked).\n")
    w("![MFG convergence](figures/exec_mfg_convergence.png)\n")
    g = cv["metrics"]["grid_rows"]
    w("Grid refinement (b=2): max error in qbar " + ", ".join(f"{x['qbar_err']:.1e} ({x['nq']}x{x['nt']})" for x in g)
      + " (about first order: upwind HJB); mass conserved to round-off. Fixed-point damping:\n")
    w("| b | omega | iterations (cap 60) | converged to 1e-9 | diverged |\n|---|---|---|---|---|")
    for x in cv["metrics"]["damping"]:
        w(f"| {x['b']:g} | {x['omega']} | {x['iterations']} | {x['converged']} | {x['diverged']} |")

    w("\n### Where this does not work / limits\n")
    w("- **Synthetic only.** No real order-book or trade data was used (none is available here). No impact parameter is calibrated; none of these results is a statement about real market impact, costs or market-maker profits.\n"
      "- **Linear-quadratic structure.** AC uses deterministic open-loop schedules and linear impact; the MFG's quasi-closed form exists only because the model is LQ with impact linear in the average rate, "
      "no common noise, and symmetric players. beta=0.5 and OW are solved numerically in a risk-neutral/convex setting only.\n"
      "- **Fill-model assumptions.** The market maker faces exponential-intensity Poisson fills of unit size, constant volatility, no adverse selection, no fees; the naive benchmark is matched on mean half-spread, "
      "so the comparison shows risk control, not a free lunch. The AS closed-form approximation visibly mismatches the exact HJB skew here.\n"
      "- **Numerics.** RK4 for the HJB ODE is unstable for very coarse steps (nt<=10); the MFG HJB scheme is first order and explicit in the Hamiltonian (restricting the terminal penalty zeta/step size); undamped fixed-point iteration diverges at strong coupling (b=24) and converges slowly at b=12.\n")
    return L
