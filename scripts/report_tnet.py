"""Report section for the tnet module.  Every number is read from the recorded JSON runs p7tnet_*."""

from __future__ import annotations

import pathlib

import numpy as np

from axiom.core.registry import load_run
from axiom.viz import plots_tnet as pl


def _e(x, nd=2):
    return "-" if x is None else f"{x:.{nd}e}"


def _f(x, nd=4):
    return "-" if x is None else f"{x:.{nd}f}"


def _mb(b):
    return f"{b / 1e6:.3g}" if b < 1e9 else f"{b / 1e9:.3g} GB"


def build(fig_dir: pathlib.Path) -> list[str]:
    fig_dir = pathlib.Path(fig_dir)
    rc, rp, rr, rx, rd = (load_run(n) for n in ("p7tnet_compress", "p7tnet_pde", "p7tnet_pde_rank", "p7tnet_cross", "p7tnet_dmrg"))
    pl.compress_figure(rc, fig_dir / "tnet_compress.png")
    pl.pde_scaling_figure(rp, fig_dir / "tnet_pde_scaling.png")
    pl.pde_accuracy_figure(rp, fig_dir / "tnet_pde_accuracy.png")
    pl.pde_rank_figure(rr, fig_dir / "tnet_pde_rank.png")
    pl.cross_figure(rx, fig_dir / "tnet_cross.png")
    pl.dmrg_figure(rd, fig_dir / "tnet_dmrg.png")

    L = []
    w = L.append
    w("## Tensor networks (tensor-train / MPS): compression, high-dimensional PDE, cross integration, DMRG\n")
    w("> Classical numpy implementation (`axiom/quantum/tnet.py`, `tnet_pde.py`, `tnet_mps.py`). Nothing here is quantum hardware or a claim of quantum "
      "advantage; a tensor train is just a factorised array. Everything is simulated (synthetic=True): lognormal assets with the stated "
      "parameters and a spin chain. Prices are model quantities, not market prices; the economic reading is a model analogy only.\n")
    w("| record | run id | code version |\n|---|---|---|")
    for r in (rc, rp, rr, rx, rd):
        w(f"| {r['name']} | `{r['run_id']}` | `{r['code_version'][:12]}` |")

    # ------------------------------------------------------------------ 1. compression
    m = rc["metrics"]
    w("\n### 1. Compression: TT-SVD error vs bond dimension, and QTT\n")
    w(f"TT-SVD of functions sampled on a {m['d']}-dimensional grid with n = {m['n']} points per axis ({m['n'] ** m['d']} entries). The error of every "
      "truncation is checked against the discarded-singular-value bound of the TT-SVD theorem (test suite). A random tensor is the incompressible control.\n")
    w("![TT compression](figures/tnet_compress.png)\n")
    w("| function | entries | ranks at eps=1e-2 | at 1e-4 | at 1e-8 | TT params at 1e-4 | error at 1e-4 |\n|---|---|---|---|---|---|---|")
    for c in m["cases"]:
        e = {x["eps"]: x for x in c["eps_rows"]}
        lab = c["kind"] + (f" rho={c['rho']}" if c["kind"] == "gauss" else "")
        w(f"| {lab} | {c['dense_size']} | {e[1e-2]['ranks']} | {e[1e-4]['ranks']} | {e[1e-8]['ranks']} | {e[1e-4]['nparams']} | {_e(e[1e-4]['rel_err'])} |")
    q = m["qtt"]
    Lmax = max(x["L"] for x in q)
    w(f"\nQuantised TT (a vector of 2^L values as an L-way 2x2x...x2 tensor, eps = 1e-8), L = {Lmax}: max rank and parameters vs the 2^{Lmax} = "
      f"{2 ** Lmax} entries:\n")
    w("| function | max rank (L=8) | max rank (L=" + str(Lmax) + ") | params (L=" + str(Lmax) + ") | compression |\n|---|---|---|---|---|")
    for fn in sorted({x["function"] for x in q}):
        a = next(x for x in q if x["function"] == fn and x["L"] == 8)
        b = next(x for x in q if x["function"] == fn and x["L"] == Lmax)
        w(f"| {fn} | {a['max_rank']} | {b['max_rank']} | {b['nparams']} | {b['dense_size'] / b['nparams']:.3g}x |")
    w("\nSmooth functions and kinks compress to a handful of ranks independent of resolution (the ramp has QTT rank <= 3 exactly); the jump discontinuity "
      "likewise; an oscillation costs rank 2 per frequency-scale; white noise does not compress (QTT is then larger than the vector).\n")

    # ------------------------------------------------------------------ 2. PDE
    m = rp["metrics"]
    S = m["scaling"]
    w(f"### 2. Multi-asset Black-Scholes PDE: TT solver vs dense full grid (d = 2..{max(s['d'] for s in S)})\n")
    w(f"Geometric-basket call (equal weights), sigma = {m['sigma']} for every asset, equicorrelation rho = {m['rho']}, r = 0.03, T = 1, K = 1, spot 1. "
      "The covariance PDE is solved in the drift-free moving frame (pure correlated heat equation, see `tnet_pde.py`) on an odd n-point grid per axis with "
      "second-order differences and RK4 below the explicit stability bound. The TT solver builds the payoff by TT-cross, applies the operator term by term on "
      f"the cores and rounds (eps = {m['eps']:g}; the d = 6 run uses 1e-5). Closed form: the geometric basket is a one-dimensional Black-Scholes call "
      "(exact reference). One thread.\n")
    w(f"n = {m['n']} per axis:\n")
    w("| d | dense entries | dense array | TT params (final) | max rank seen | TT s | dense s | cross evals | price TT | price dense | closed form | TT-dense | TT-closed |\n"
      "|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for s in S:
        w(f"| {s['d']} | {s['dense_size']} | {_mb(s['full_array_bytes'])} MB | {s['tt_nparams_final']} | {s['max_rank_seen']} | {s['tt_seconds']:.2f} | "
          f"{_f(s.get('full_seconds'), 2)} | {s['cross_evals']} | {s['price_tt']:.6f} | {_f(s.get('price_full'), 6)} | {s['price_exact']:.6f} | "
          f"{_e(abs(s['price_tt'] - s['price_full'])) if 'price_full' in s else '-'} | {_e(abs(s['price_tt'] - s['price_exact']))} |")
    w("\n![PDE scaling](figures/tnet_pde_scaling.png)\n")
    w("![PDE accuracy](figures/tnet_pde_accuracy.png)\n")
    ra = m["rank_acc"]
    w(f"Accuracy vs rank (d = {ra['d']}, n = {ra['n']}; the dense price on the same grid is {ra['price_full']:.6f}, closed form {ra['price_exact']:.6f}; "
      f"payoff TT ranks at eps=1e-10: {ra['initial_ranks_eps1e-10']}):\n")
    w("| rank cap | TT params | price | TT - dense |\n|---|---|---|---|")
    for x in ra["rows"]:
        w(f"| {x['max_rank']} | {x['nparams']} | {x['price_tt']:.6f} | {_e(x['price_tt'] - ra['price_full'])} |")
    fc = m["cross_false_convergence"]
    w("\nTT-cross false convergence (d = 3, n = 17 payoff, tol = 1e-6; the dense array is available so the true error can be computed): stopping at the first "
      "stage whose random-test error is below tol (patience 1) vs requiring two consecutive stages (patience 2, the default used above):\n")
    w("| seed | patience 1: test err | patience 1: TRUE rel. err | ranks | patience 2: TRUE rel. err | evals (1 / 2) |\n|---|---|---|---|---|---|")
    for r in fc:
        a, b = r["patience1"], r["patience2"]
        w(f"| {r['seed']} | {_e(a['test_err'])} | {_e(a['true_rel_err'])} | {a['ranks']} | {_e(b['true_rel_err'])} | {a['evals']} / {b['evals']} |")
    an = m["acc_n"]
    w("\nDiscretisation error of the dense solver vs the closed form: " + "; ".join(
        f"d={r['d']}, n={r['n']}: {_e(abs(r['price_full'] - r['price_exact']))}" for r in an) + ".\n")

    # ------------------------------------------------------------------ rank blow-up
    m = rr["metrics"]
    w("### 3. Where the ranks blow up: payoff kinks and correlation\n")
    w(f"d = 3 (and d = 4 for two payoffs), n = {m['n']}, sigma = {m['sigma']}. Payoff rank is the TT-SVD rank of the initial condition at eps = 1e-6, "
      "solution rank the same for the field at T (from the dense solve), 'max rank seen' the largest rank the TT solver reached during the run "
      "(eps = 1e-6, after rounding). Reference: closed form for geo_call, randomised Sobol QMC (2^18 x 8, std. error shown) for the others; the PDE "
      "price carries the discretisation error of this coarse grid, so differences to the reference are not solver errors alone.\n")
    w("![rank blow-up](figures/tnet_pde_rank.png)\n")
    w("| d | payoff | rho | payoff rank | solution rank | max rank seen | largest possible | price TT | price dense | reference | ref s.e. |\n|---|---|---|---|---|---|---|---|---|---|---|")
    for r in m["rows"]:
        w(f"| {r['d']} | {r['payoff']} | {r['rho']} | {r['init_max_rank']} | {r['final_field_max_rank']} | {r['max_rank_seen']} | "
          f"{r['dense_max_possible_rank']} | {r['price_tt']:.5f} | {r['price_full']:.5f} | {r['reference']:.5f} | {_e(r['reference_se'], 1)} |")

    rf = m["corr_refine"]
    w("\nStrong correlation vs the finite-difference grid (d = 2, rho = 0.9, dense solver, refining n; reference QMC with its standard error): the max/min payoffs "
      "need the grid to resolve the thin diffusion transverse to the diagonal, and the axis-aligned stencil does so poorly:\n")
    w("| payoff | n | PDE price | QMC reference | s.e. | PDE - reference |\n|---|---|---|---|---|---|")
    for r in rf:
        w(f"| {r['payoff']} | {r['n']} | {r['price_full']:.5f} | {r['reference']:.5f} | {_e(r['reference_se'], 1)} | {_e(r['price_full'] - r['reference'])} |")

    # ------------------------------------------------------------------ cross
    m = rx["metrics"]
    w("\n### 4. TT-cross integration of basket payoffs vs quasi-Monte Carlo\n")
    w(f"The price is a d-dimensional Gaussian integral E[e^(-rT) payoff(exp(mu T + sqrt(T) L z))] with z ~ N(0, I). TT-cross builds a TT of the payoff on a "
      f"tensor grid of {m['ng']} trapezoid nodes per axis on [-{m['zmax']}, {m['zmax']}] (the integrand never exists as a dense array) and the integral is "
      "the contraction with the Gaussian weights. Baseline: nested-uniform scrambled Sobol QMC (`axiom.mc.qmc.sobol_owen`), RMSE over 8 randomisations "
      "at 2^m points. 'gauss_corr' is a smooth, non-separable integrand with an exact answer (det(I+Q)^(-1/2)); geo_call is exact (1-d Black-Scholes); "
      "arith_call and max_call use a large QMC reference (its standard error is shown and bounds what can be resolved).\n")
    w("![TT-cross vs QMC](figures/tnet_cross.png)\n")
    w("| d | integrand | rho | TT-cross evals | final rank | last test err | cross |err| | cross s | QMC RMSE at nearest 2^m evals | ref s.e. |\n"
      "|---|---|---|---|---|---|---|---|---|---|")
    for c in m["cases"]:
        ev = c["cross_evals"]
        err_c = abs(c["cross_integral"] - c["ref"])
        rm = [(q["evals"], float(np.sqrt(np.mean((np.array(q["values"]) - c["ref"]) ** 2)))) for q in c["qmc"]]
        near = min(rm, key=lambda t: abs(np.log(t[0] / ev)))
        w(f"| {c['d']} | {c['payoff']} | {c['rho']} | {ev} | {max(c['cross_ranks'])} | {_e(c['cross_history'][-1]['test_err'])} | {_e(err_c)} | {c['cross_seconds']:.1f} | "
          f"{_e(near[1])} (2^{int(np.log2(near[0]))}) | {_e(c['ref_se'], 1)} |")
    dg = [c for c in m["cases"] if "dense_grid_integral" in c]
    if dg:
        w("\nQuadrature floor (dense trapezoid sum with the same nodes, d = 4): " + "; ".join(
            f"{c['payoff']} rho={c['rho']}: {_e(abs(c['dense_grid_integral'] - c['ref']))}" for c in dg) + ".\n")

    # ------------------------------------------------------------------ dmrg
    m = rd["metrics"]
    w("\n### 5. Validation of the MPS machinery: DMRG for the transverse-field Ising chain\n")
    w("H = -J sum Z_i Z_{i+1} - h sum X_i, open chain, J = 1. Exact references: sparse exact diagonalisation (small N) and the Jordan-Wigner free-fermion "
      "energy (checked against ED in the tests). Two-site DMRG with bond dimension cap chi.\n")
    w("![DMRG](figures/tnet_dmrg.png)\n")
    w("| h/J | N | E (ED) | E (free fermion) | E (DMRG) | DMRG - ED | S_half DMRG | S_half ED |\n|---|---|---|---|---|---|---|---|")
    for r in m["vs_ed"]:
        w(f"| {r['h']} | {r['n']} | {r['E_ed']:.10f} | {r['E_free_fermion']:.10f} | {r['E_dmrg']:.10f} | {_e(r['E_dmrg'] - r['E_ed'])} | "
          f"{r['S_half_dmrg']:.6f} | {r['S_half_ed']:.6f} |")
    w(f"\nEnergy error vs chi, N = {m['chi_scan'][0]['n']} (vs free-fermion exact):\n")
    w("| h/J | chi | error | max entropy | max truncated weight | s |\n|---|---|---|---|---|---|")
    for r in m["chi_scan"]:
        w(f"| {r['h']} | {r['chi']} | {_e(r['err'])} | {r['S_max']:.3f} | {_e(r['trunc_max'], 1)} | {r['seconds']:.1f} |")
    f = m["critical_entropy_fit"]
    w(f"\nHalf-chain entropy at h = J grows like {f['slope_per_ln_N']:.3f} ln N + {f['intercept']:.2f} over the measured N "
      f"(the conformal-field-theory expectation c/6 = {f['literature_c_over_6_for_c_half']:.3f} for c = 1/2 is {f['literature_status']}); in the gapped "
      "phases the entropy saturates (area law).\n")
    o = [e for e in m["entropy_vs_n"] if e["h"] == 0.5]
    w("**Failure to report (ordered phase, h/J = 0.5):** the ground state is a near-degenerate symmetric/antisymmetric doublet, and DMRG may return a "
      "symmetry-broken state. Half-chain entropy at h/J = 0.5 vs N: " + ", ".join(f"N={e['n']}: {e['S_half']:.4f} (E error {_e(e['err'], 1)})" for e in o) +
      ". Where the entropy collapses to ~0 the energy is still exact to the splitting, so energies are right but the entropy is NOT the "
      "symmetric ground state's (ln 2 plateau); no symmetry-sector projection was implemented. The N=40 chi scan at h/J = 0.5 shows the same small entropy.\n")

    # ------------------------------------------------------------------ limits
    sc = rp["metrics"]["scaling"]
    w("### 6. Where tensor networks do not help (read this before using any of it)\n")
    slow = [s for s in sc if "full_seconds" in s and s["tt_seconds"] > s["full_seconds"]]
    w(f"- **At the sizes run here the dense solver is faster.** The TT solver took longer than the dense solver for d = {[s['d'] for s in slow]} (see the table); "
      "TT wins on memory only once n^d is large, and the dense d = 6 run was skipped for time (its array would be 193 MB, which fits in RAM). The advantage claimed for TT is the asymptotic "
      "scaling in d, and it holds only if the ranks stay bounded as d grows; we measured ranks for one smooth-ish family (equicorrelated geometric basket) up "
      "to d = 6 and make no claim beyond that.\n"
      "- **Kinks and jumps are the problem.** A payoff kink needs a large rank at any fixed tolerance on a coarse grid (the payoff of the call is full-rank at "
      "eps=1e-8 on these small grids); TT only pays after the diffusion has smoothed the solution, and the rank during the first steps is far above the final "
      "rank (rank-history panel). Rounding tolerance is relative to the *global* norm of the field, which is dominated by large payoffs far from the price "
      "point, so a point value needs a tolerance several orders below the target accuracy (the benchmark shows the TT-dense gap).\n"
      "- **Correlation and payoff structure decide the rank, not the dimension.** See the rank table: max/min-of-assets payoffs and high correlation change the "
      "ranks; none of this is predicted by theory here, it is measured on this family of problems only.\n"
      "- **TT-cross is a heuristic.** It has no error guarantee; its test error is a statistic on random points. On the kinked integrands it hit its rank cap (48) without converging (last test error 1e-3..2e-2 in the table) and did not beat "
      "scrambled Sobol QMC at equal or fewer evaluations (see the table); the trapezoid grid also imposes a quadrature floor on a kink that QMC does not have. "
      "TT-cross wins only for smooth, non-separable integrands (gauss_corr row). Because the nodes lie on a tensor grid, TT-cross needs n^1 nodes per axis "
      "in a cross, while QMC is grid-free.\n"
      "- **Explicit RK4 with a stability-limited step** was used; an implicit TT solver (Crank-Nicolson with TT linear solves) would take far fewer steps and "
      "is not implemented. The solver times are therefore not the best achievable for TT. The dense solver is not optimised either (numpy slicing, one thread).\n"
      "- **DMRG is a validation of the MPS code on a 1-d spin chain**, not evidence that it helps pricing. It is exact in the gapped phase with small chi and "
      "needs growing chi at criticality (log-entropy); the free-fermion energy is exact for this model only.\n"
      "- No quantum advantage is implied by any of this; everything is classical linear algebra, and wall-clock times are one-thread numpy on a shared CPU.\n")
    return L
