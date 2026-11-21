"""Phase 2 benchmark: Schrodinger/spectral analysis of mean-reverting and bounded-band diffusions.

MODEL ANALOGY ONLY: eigenvalues of a Fokker-Planck / generator operator; everything here is synthetic and says
nothing about real markets. Records: schrodinger_ou, schrodinger_cir, schrodinger_targetzone, schrodinger_wells.
Usage:  PYTHONPATH=. python benchmarks/phase2_schrodinger.py [--quick]
"""

from __future__ import annotations

import argparse
import time

import numpy as np
from scipy.optimize import brentq

from axiom.core.provenance import Provenance
from axiom.core.registry import record_run
from axiom.core.rng import spawn
from axiom.pde import schrodinger as S


def PROV(seed, note=""):
    return Provenance(synthetic=True, source="AXIOM simulators (numpy/scipy)", seed=seed, note=note)


def _slope(h, err):
    h, err = np.log(np.asarray(h, float)), np.log(np.asarray(err, float))
    if len(h) < 3:
        return float(np.polyfit(h, err, 1)[0]), float("nan")
    (m, c), cov = np.polyfit(h, err, 1, cov=True)
    return float(m), float(np.sqrt(cov[0, 0]))


def _l2_to_exact(x, h, num, exact):
    ex = exact / np.sqrt((exact**2).sum() * h)
    sgn = np.sign((ex * num).sum()) or 1.0
    return float(np.sqrt(((sgn * ex - num) ** 2).sum() * h))


# ------------------------------------------------------------------------------------------ OU / Vasicek
def ou_bench(quick: bool):
    kappa, s, m0, sd0 = 0.8, 0.5, 0.3, 0.02
    ns = [100, 200, 400, 800] if quick else [100, 200, 400, 800, 1600, 3200]
    n_eigs, modes = 10, 4
    schemes = {"fd": lambda n: S.ou_spectrum(kappa, s, n, n_eigs), "susy": None}
    L = 9 * s / np.sqrt(2 * kappa)

    def susy(n):
        return S.solve_susy(lambda x: kappa * x**2 / 2, -L, L, n, s, n_eigs)

    schemes["susy"] = susy
    conv = {}
    for name, fn in schemes.items():
        hs, rel, ef = [], [], []
        for n in ns:
            sp = fn(n)
            hs.append(sp.h)
            rel.append([abs(sp.eigenvalues[k] / (k * kappa) - 1) for k in range(1, modes + 1)])
            ef.append([
                _l2_to_exact(sp.x, sp.h, sp.psi[:, k], S.ou_exact_eigenfunction(k, kappa, s, sp.x))
                for k in range(1, modes + 1)
            ])
        rel, ef = np.array(rel), np.array(ef)
        sl, sl_se = _slope(hs, rel.max(axis=1))
        sle, sle_se = _slope(hs, ef.max(axis=1))
        conv[name] = dict(
            n=ns, h=hs, eig_rel_err=rel.tolist(), eig_rel_err_max=rel.max(axis=1).tolist(), eig_slope=sl,
            eig_slope_se=sl_se, eigfun_l2_err=ef.tolist(), eigfun_l2_max=ef.max(axis=1).tolist(), eigfun_slope=sle,
            eigfun_slope_se=sle_se,
        )  # fmt: skip
    sp = S.ou_spectrum(kappa, s, ns[-1], n_eigs)
    table = dict(
        n=list(range(8)),
        numeric=sp.eigenvalues[:8].tolist(),
        exact=[k * kappa for k in range(8)],
        rel_err=[abs(sp.eigenvalues[k] / (k * kappa) - 1) if k else abs(sp.eigenvalues[0]) for k in range(8)],
        grid_n=ns[-1],
    )
    # stationary density: psi_0^2 vs exact N(0, s^2/(2 kappa))
    sd = s / np.sqrt(2 * kappa)
    p_exact = np.exp(-(sp.x**2) / (2 * sd**2)) / np.sqrt(2 * np.pi) / sd
    pinf_err = float(np.abs(S.stationary_density(sp) - p_exact).max() / p_exact.max())

    # truncation of the domain
    trunc = []
    for w in (3.0, 4.0, 5.0, 6.0, 9.0):
        Lw = w * sd
        nn = int(round(2 * Lw / (2 * L / (ns[-1] + 1)))) - 1  # same h
        tsp = S.solve_susy(lambda x: kappa * x**2 / 2, -Lw, Lw, nn, s, 6)
        trunc.append(dict(half_width_sd=w, rel_err=[abs(tsp.eigenvalues[k] / (k * kappa) - 1) for k in range(1, 5)]))

    # relaxation through the eigen-expansion (Gaussian start N(m0, sd0^2)) vs exact OU moments
    x, h = sp.x, sp.h
    v0 = sd0**2
    p0 = np.exp(-((x - m0) ** 2) / (2 * v0)) / np.sqrt(2 * np.pi * v0)
    t = np.linspace(0.0, 8.0 / kappa, 41)
    P = S.evolve_density(sp, p0, t)
    mass, mean, var = S.density_moments(x, h, P)
    em, ev = S.ou_exact_moments(t, kappa, s, m0, v0)
    # exact Gaussian transition density at the same times
    dens_err = np.array([
        np.abs(P[i] - np.exp(-((x - em[i]) ** 2) / (2 * ev[i])) / np.sqrt(2 * np.pi * ev[i])).max()
        / (1 / np.sqrt(2 * np.pi * ev[i]))
        for i in range(len(t))
    ])  # fmt: skip
    # half-life of the mean displacement from the spectral solution
    tf = np.linspace(0, 3.0 / kappa, 20001)
    _, mf, _ = S.density_moments(x, h, S.evolve_density(sp, p0, tf))
    half = brentq(lambda tt: np.interp(tt, tf, mf) - 0.5 * m0, 0, 3.0 / kappa)
    # decay rate of the mean from log-slope
    sel = (t >= 0.5 / kappa) & (t <= 5.0 / kappa)
    rate_mean = float(-np.polyfit(t[sel], np.log(mean[sel]), 1)[0])
    # chi distance to equilibrium sqrt(h sum (p - p_inf)^2 / p_inf), late-time decay rate
    pinf = S.stationary_density(sp)
    chi = np.sqrt(h * ((P - pinf[None, :]) ** 2 / np.maximum(pinf[None, :], 1e-300)).sum(axis=1))
    sel2 = (t >= 3.0 / kappa) & (t <= 7.0 / kappa)
    rate_chi = float(-np.polyfit(t[sel2], np.log(chi[sel2]), 1)[0])
    relax = dict(
        m0=m0, sd0=sd0, t=t, mean=mean, mean_exact=em, var=var, var_exact=ev, mass=mass,
        max_abs_mean_err=float(np.abs(mean - em).max()), max_abs_var_err=float(np.abs(var - ev).max()),
        max_mass_dev=float(np.abs(mass - 1).max()), max_rel_density_err_after_1_over_kappa=float(dens_err[t >= 1 / kappa].max()),
        min_density=float(P.min()), half_life_numeric=float(half), half_life_exact=float(np.log(2) / kappa),
        mean_decay_rate=rate_mean, chi=chi, chi_decay_rate=rate_chi, chi_fit_window_kappa_t=[3.0, 7.0],
    )  # fmt: skip
    # delta start: moments are exact through the first n_eigs-1 modes
    pd = np.zeros_like(x)
    j = int(np.argmin(np.abs(x - m0)))
    pd[j] = 1 / h
    _, md, vd = S.density_moments(x, h, S.evolve_density(sp, pd, t))
    emd, evd = S.ou_exact_moments(t, kappa, s, x[j], 0.0)
    relax["delta_start_max_abs_mean_err"] = float(np.abs(md - emd).max())
    relax["delta_start_max_abs_var_err"] = float(np.abs(vd - evd).max())

    step = max(1, len(x) // 400)
    snap = dict(
        x=x[::step], V=sp.V[::step], eigenvalues=sp.eigenvalues[:6], psi=sp.psi[::step, :6].T,
        psi_exact=np.array([S.ou_exact_eigenfunction(k, kappa, s, x[::step]) for k in range(6)]), stationary_sd=sd,
    )  # fmt: skip
    return record_run(
        "schrodinger_ou",
        dict(kappa=kappa, s=s, half_width_sd=9.0, grid_n=ns, n_eigs=n_eigs, modes_in_error=modes),
        dict(table=table, convergence=conv, stationary_density_rel_err=pinf_err, truncation=trunc, relaxation=relax,
             snapshot=snap),
        PROV(None, "deterministic: finite-difference / exponentially fitted eigenproblem, no randomness"),
    )  # fmt: skip


# ------------------------------------------------------------------------------------------ CIR
def cir_bench(quick: bool):
    kappa, theta, sigma = 1.2, 0.04, 0.2
    ns = [100, 200, 400, 800] if quick else [100, 200, 400, 800, 1600, 3200]
    modes = 4
    hs, rel, ef = [], [], []
    for n in ns:
        c = S.cir_spectrum(kappa, theta, sigma, n, 6)
        hs.append(float(c.faces[1] - c.faces[0]))
        rel.append([abs(c.eigenvalues[k] / (k * kappa) - 1) for k in range(1, modes + 1)])
        row = []
        for k in range(1, modes + 1):
            e = S.cir_exact_eigenfunction(k, kappa, theta, sigma, c.r)
            e = e / np.sqrt((c.mass * e**2).sum())
            sg = np.sign((c.mass * e * c.f[:, k]).sum())
            row.append(float(np.sqrt((c.mass * (sg * e - c.f[:, k]) ** 2).sum())))
        ef.append(row)
    rel, ef = np.array(rel), np.array(ef)
    sl, sl_se = _slope(hs, rel.max(axis=1))
    sle, sle_se = _slope(hs, ef.max(axis=1))
    c = S.cir_spectrum(kappa, theta, sigma, ns[-1], 8)
    table = dict(
        n=list(range(8)), numeric=c.eigenvalues.tolist(), exact=[k * kappa for k in range(8)],
        rel_err=[abs(c.eigenvalues[k] / (k * kappa) - 1) if k else abs(c.eigenvalues[0]) for k in range(8)],
        grid_n=ns[-1], r_max=float(c.faces[-1]),
    )  # fmt: skip
    tails = []
    for tail in (1e-8, 1e-12, 1e-16, 1e-20, 1e-30):
        ct = S.cir_spectrum(kappa, theta, sigma, ns[-1], 6, tail=tail)
        tails.append(dict(tail=tail, r_max=float(ct.faces[-1]),
                          rel_err=[abs(ct.eigenvalues[k] / (k * kappa) - 1) for k in range(1, 6)]))  # fmt: skip
    # mean relaxation from the spectrum vs theta + (r0 - theta) e^{-kappa t}
    r0 = 0.12
    t = np.linspace(0, 6 / kappa, 31)
    c6 = S.cir_spectrum(kappa, theta, sigma, ns[-1], 6)
    mean = S.cir_mean_from_spectrum(c6, r0, t)
    exact = theta + (r0 - theta) * np.exp(-kappa * t)
    step = max(1, len(c.r) // 400)
    snap = dict(
        r=c.r[::step], eigenvalues=c.eigenvalues[:5],
        f=c.f[::step, :5].T,
        f_exact=np.array([
            S.cir_exact_eigenfunction(k, kappa, theta, sigma, c.r[::step])
            / np.sqrt((c.mass * S.cir_exact_eigenfunction(k, kappa, theta, sigma, c.r) ** 2).sum())
            for k in range(5)
        ]),
    )  # fmt: skip
    return record_run(
        "schrodinger_cir",
        dict(kappa=kappa, theta=theta, sigma=sigma, feller_ratio=2 * kappa * theta / sigma**2, grid_n=ns,
             modes_in_error=modes, r0_mean_check=r0),
        dict(table=table, eig_rel_err=rel.tolist(), eig_rel_err_max=rel.max(axis=1).tolist(), h=hs, n=ns, eig_slope=sl,
             eig_slope_se=sl_se, eigfun_l2_err=ef.tolist(), eigfun_l2_max=ef.max(axis=1).tolist(), eigfun_slope=sle,
             eigfun_slope_se=sle_se, tail_sensitivity=tails,
             mean_relaxation=dict(t=t, mean=mean, exact=exact, max_abs_err=float(np.abs(mean - exact).max())),
             snapshot=snap),
        PROV(None, "deterministic: conservative finite-volume Sturm-Liouville eigenproblem for the CIR generator"),
    )  # fmt: skip


# ------------------------------------------------------------------------------------------ target zone
def targetzone_bench(quick: bool):
    a, s, x0 = 1.0, 1.0, 0.0
    horizon = 3.0
    ns = [100, 200, 400, 800] if quick else [100, 200, 400, 800, 1600]
    nmod = 5
    conv = {}
    for bc in ("neumann", "dirichlet"):
        hs, rel = [], []
        for n in ns:
            nn = n if bc == "neumann" else n + 1  # Dirichlet: n+1 even intervals keep x0 = 0 a node
            sp = S.solve_schrodinger(lambda x: 0 * x, -a, a, nn, s, nmod + 1, bc)
            ex = S.box_eigenvalues_exact(a, s, nmod + 1, bc)
            if bc == "neumann":
                rel.append([abs(sp.eigenvalues[k] / ex[k] - 1) for k in range(1, nmod + 1)])
            else:
                rel.append([abs(sp.eigenvalues[k] / ex[k] - 1) for k in range(nmod)])
            hs.append(sp.h)
        rel = np.array(rel)
        sl, se = _slope(hs, rel.max(axis=1))
        conv[bc] = dict(n=ns, h=hs, eig_rel_err=rel.tolist(), eig_rel_err_max=rel.max(axis=1).tolist(), slope=sl,
                        slope_se=se)  # fmt: skip
    nfine = ns[-1]
    spn = S.solve_schrodinger(lambda x: 0 * x, -a, a, nfine, s, 6, "neumann")
    table = dict(
        n=list(range(6)), neumann_numeric=spn.eigenvalues.tolist(), neumann_exact=S.box_eigenvalues_exact(a, s, 6).tolist(),
        grid_n=nfine,
    )  # fmt: skip
    lam1 = float(S.box_eigenvalues_exact(a, s, 1, "dirichlet")[0])

    # survival: eigen-expansion (numerical Dirichlet), exact series, Monte Carlo
    spd = S.solve_schrodinger(lambda x: 0 * x, -a, a, 1599 if not quick else 399, s, 60, "dirichlet")
    # report times on the common time grid (multiples of the coarsest dt) so that discrete kill times
    # introduce no O(dt) read-out bias: tau is a multiple of dt, S(m dt) = P(tau > (m + 1/2) dt)
    tg = 0.008 * np.round(np.linspace(0.25, horizon, 12) / 0.008)
    s_exact = S.box_survival_exact(tg, a, s, x0)
    s_exp = S.box_survival_expansion(spd, x0, tg)
    n_paths = 20_000 if quick else 400_000
    dts = [8e-3] if quick else [8e-3, 4e-3, 2e-3]
    n_batch = 10 if quick else 20
    mc = {}
    rngs = spawn(20_260_101, 2 * len(dts))
    for i, dt in enumerate(dts):
        for j, bridge in enumerate((True, False)):
            tau = S.simulate_exit_times(a, s, x0, horizon, dt, n_paths, rngs[2 * i + j], bridge)
            surv = np.array([(tau > t + 0.5 * dt).mean() for t in tg])
            se = np.sqrt(surv * (1 - surv) / n_paths)
            # effective wall shift for the naive scheme: a_eff with S_exact(t; a_eff) = S_mc  (one value at t = 1)
            ia = int(np.argmin(np.abs(tg - 1.0)))
            a_eff = brentq(lambda aa, ia=ia, sv=surv: S.box_survival_exact(tg[ia], aa, s, x0)[0] - sv[ia], 0.8 * a, 1.2 * a)
            # decay rate lambda_1 per independent batch (log-linear fit on t in [0.8, 3])
            tb = 0.008 * np.round(np.linspace(0.8, horizon, 12) / 0.008)
            rates = []
            for b in np.array_split(np.arange(n_paths), n_batch):
                sb = np.array([(tau[b] > t + 0.5 * dt).mean() for t in tb])
                rates.append(-np.polyfit(tb, np.log(sb), 1)[0])
            rates = np.array(rates)
            mc[f"{'bridge' if bridge else 'naive'}_dt{dt:g}"] = dict(
                dt=dt, bridge=bridge, survival=surv, se=se, bias=surv - s_exact, z=(surv - s_exact) / se, max_abs_z=float(np.abs((surv - s_exact) / se).max()),
                wall_shift_over_s_sqrt_dt=float((a_eff - a) / (s * np.sqrt(dt))),
                rate_mean=float(rates.mean()), rate_se=float(rates.std(ddof=1) / np.sqrt(n_batch)),
            )  # fmt: skip
    # exact-series decay rate sanity: the fit window contaminates lambda_1 slightly (higher modes, 3rd harmonic)
    tb = 0.008 * np.round(np.linspace(0.8, horizon, 12) / 0.008)
    rate_exact_window = float(-np.polyfit(tb, np.log(S.box_survival_exact(tb, a, s, x0)), 1)[0])
    surv_conv = dict(
        n=[], err=[],
    )
    for n in ([100, 200, 400, 800] if quick else [100, 200, 400, 800, 1600]):
        sp_ = S.solve_schrodinger(lambda x: 0 * x, -a, a, n + 1, s, 60 if n > 60 else n, "dirichlet")
        surv_conv["n"].append(n)
        surv_conv["err"].append(float(np.abs(S.box_survival_expansion(sp_, x0, tg) - s_exact).max()))
    surv_conv["slope"], surv_conv["slope_se"] = _slope([2 * a / (n + 2) for n in surv_conv["n"]], surv_conv["err"])
    step = max(1, len(spn.x) // 300)
    snap = dict(x=spn.x[::step], eigenvalues=spn.eigenvalues[:5], psi=spn.psi[::step, :5].T, a=a)
    return record_run(
        "schrodinger_targetzone",
        dict(a=a, s=s, x0=x0, horizon=horizon, n_paths=n_paths, dts=dts, n_batches=n_batch, grid_n=ns,
             mc_scheme="Gaussian steps (exact at grid times) + Brownian-bridge wall-crossing kill vs naive monitoring"),
        dict(convergence=conv, table=table, lambda1_dirichlet=lam1, t=tg, survival_exact=s_exact,
             survival_expansion=s_exp, survival_expansion_max_err=float(np.abs(s_exp - s_exact).max()), mc=mc,
             rate_exact_series_in_fit_window=rate_exact_window, survival_conv=surv_conv, snapshot=snap),
        PROV(20_260_101, "Monte Carlo survival: Gaussian steps with bridge kill (bias allowance: double-wall term) vs naive"),
    )  # fmt: skip


# ------------------------------------------------------------------------------------------ wells
def wells_bench(quick: bool):
    s = 1.0
    # --- quartic single well U = x^4 (no closed form)
    ns = [250, 500, 1000, 2000] if quick else [500, 1000, 2000, 4000, 8000]
    quart = []
    for n in ns:
        sp = S.solve_susy(lambda x: x**4, -4.0, 4.0, n, s, 6)
        spf = S.diffusion_spectrum(lambda x: 4 * x**3, lambda x: 12 * x**2, s, -4.0, 4.0, n, 6)
        quart.append(dict(n=n, h=float(sp.h), susy=sp.eigenvalues.tolist(), fd=spf.eigenvalues.tolist()))
    ref = np.array(quart[-1]["susy"])
    diffs = [np.abs(np.array(q["susy"])[1:5] - ref[1:5]).max() for q in quart[:-1]]
    qslope, qslope_se = _slope([q["h"] for q in quart[:-1]], diffs)

    # --- symmetric double well U = dU (x^2 - 1)^2: gap vs barrier height
    dus = [1.0, 2.0, 4.0, 6.0] if quick else [1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    n_fine = 2000 if quick else 4000
    rows = []
    for du in dus:
        U = lambda x, du=du: du * (x**2 - 1) ** 2  # noqa: E731
        sp = S.solve_susy(U, -2.5, 2.5, n_fine, s, 4)
        sp2 = S.solve_susy(U, -2.5, 2.5, n_fine // 2, s, 4)
        # plain finite-difference scheme for the same problem
        fd = S.diffusion_spectrum(
            lambda x, du=du: 4 * du * x * (x**2 - 1), lambda x, du=du: du * (12 * x**2 - 4), s, -2.5, 2.5, n_fine, 4
        )
        rows.append(dict(
            delta_u=du, lam=sp.eigenvalues.tolist(), lam1_coarse=float(sp2.eigenvalues[1]),
            lam1_refine_rel_change=float(abs(sp.eigenvalues[1] / sp2.eigenvalues[1] - 1)),
            lam0_abs=float(abs(sp.eigenvalues[0])), kramers=S.kramers_gap(du, s), fd_lam0=float(fd.eigenvalues[0]),
            fd_lam1=float(fd.eigenvalues[1]),
        ))  # fmt: skip
    du = np.array([r["delta_u"] for r in rows])
    lam1 = np.array([r["lam"][1] for r in rows])
    fits = []
    for dmin in (2.0, 3.0, 4.0):
        sel = du >= dmin
        if sel.sum() < 3:
            continue
        # (i) ln lam1 = c - m dU
        (m, c), cov = np.polyfit(du[sel], np.log(lam1[sel]), 1, cov=True)
        # (ii) Kramers form: ln(lam1 / dU) = c' - m' dU, prediction c' = ln(sqrt(32)/pi), m' = 2/s^2
        (m2, c2), cov2 = np.polyfit(du[sel], np.log(lam1[sel] / du[sel]), 1, cov=True)
        fits.append(dict(
            dU_min=dmin, n_points=int(sel.sum()), slope=float(m), slope_se=float(np.sqrt(cov[0, 0])),
            kramers_form_slope=float(m2), kramers_form_slope_se=float(np.sqrt(cov2[0, 0])),
            kramers_form_intercept=float(c2), kramers_form_intercept_se=float(np.sqrt(cov2[1, 1])),
        ))  # fmt: skip
    # snapshot of the levels for the picture
    dsnap = 3.0
    spd = S.solve_susy(lambda x: dsnap * (x**2 - 1) ** 2, -2.0, 2.0, 2000, s, 4)
    xs = spd.x[::5]
    Vs = (4 * dsnap * xs * (xs**2 - 1)) ** 2 / (2 * s**2) - dsnap * (12 * xs**2 - 4) / 2
    snap = dict(x=xs, V=Vs, eigenvalues=spd.eigenvalues, psi=spd.psi[::5, :4].T, delta_u=dsnap)
    return record_run(
        "schrodinger_wells",
        dict(s=s, quartic_U="x^4", quartic_domain=[-4.0, 4.0], quartic_n=ns, double_well_U="dU (x^2-1)^2",
             double_well_domain=[-2.5, 2.5], double_well_n=n_fine, delta_u=dus),
        dict(quartic=dict(rows=quart, ref_n=ns[-1], err_vs_finest_max_over_modes=diffs, slope=qslope, slope_se=qslope_se),
             double_well=dict(rows=rows, fits=fits, predicted_slope=2.0 / s**2,
                              predicted_intercept=float(np.log(np.sqrt(32.0) / np.pi))),
             snapshot=snap),
        PROV(None, "deterministic eigenproblems; Kramers formula is a known asymptotic, tested here, not assumed"),
    )  # fmt: skip


def run(quick: bool) -> list[dict]:
    out = []
    for fn in (ou_bench, cir_bench, targetzone_bench, wells_bench):
        t0 = time.time()
        rec = fn(quick)
        print(f"{rec['name']:24s} run_id={rec['run_id']}  {time.time() - t0:6.1f}s")
        out.append(rec)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    run(ap.parse_args().quick)
