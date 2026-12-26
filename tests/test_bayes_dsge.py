"""Tests for the from-scratch HMC/NUTS sampler, its diagnostics, and the small NK DSGE model.

All data are simulated; every statistical check is seeded and uses standard-error based tolerances.
"""

import numpy as np
import pytest
from scipy.stats import multivariate_normal as mvn

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

from axiom.bayes import diagnostics as dg  # noqa: E402
from axiom.bayes import hmc as H  # noqa: E402
from axiom.bayes import nuts as N  # noqa: E402
from axiom.macro import dsge as D  # noqa: E402

TH0 = np.array([1.5, 0.15, 1.5, 0.125, 0.7, 0.6, 0.5, 0.4, 0.5, 0.15, 0.15, 0.5, 2.5, 2.0])


def chains_of(sampler, target, d, n_chains=4, n=800, warm=400, **kw):
    out = []
    for c in range(n_chains):
        out.append(sampler(target, np.random.default_rng(100 + c).standard_normal(d), n, warm, seed=c, **kw))
    return out


def zscores(rs, mean, var=None):
    x = np.array([r.samples for r in rs])  # (chains, n, d)
    z = []
    for j in range(x.shape[2]):
        e = dg.ess_mean(x[:, :, j])
        z.append((x[:, :, j].mean() - mean[j]) / (x[:, :, j].std(ddof=1) / np.sqrt(e)))
    return np.array(z)


# ------------------------------------------------------------------------------------------- leapfrog
def test_leapfrog_time_reversible_and_energy_error_second_order():
    cov = H.correlated_gaussian(3, 0.7, 2.0)
    t = H.gaussian_target(cov)
    met = H.Metric.unit(3)
    rng = np.random.default_rng(0)
    q0, p0 = rng.standard_normal(3), rng.standard_normal(3)
    # reversibility to rounding error
    q1, p1, _, _, _ = H.integrate(q0, p0, 0.1, 50, t, met)
    q2, p2, _, _, _ = H.integrate(q1, -p1, 0.1, 50, t, met)
    assert np.max(np.abs(q2 - q0)) < 1e-10 and np.max(np.abs(-p2 - p0)) < 1e-10
    # energy error at fixed trajectory length scales as eps^2: log-log slope in [1.8, 2.2]
    eps = np.array([0.4, 0.2, 0.1, 0.05, 0.025])
    err = []
    for e in eps:
        _, _, lp1, _, dmax = H.integrate(q0, p0, e, int(round(2.0 / e)), t, met)
        err.append(dmax)
    slope = np.polyfit(np.log(eps), np.log(err), 1)[0]
    assert 1.8 < slope < 2.2


def test_leapfrog_preserves_volume():
    P = jnp.array([[2.0, 0.5], [0.5, 1.0]])

    def U_grad(q):
        return P @ q + 0.3 * jnp.sin(q)  # non-quadratic potential gradient

    def flow(z, eps=0.2, L=7):
        q, p = z[:2], z[2:]
        for _ in range(L):
            p = p - 0.5 * eps * U_grad(q)
            q = q + eps * p
            p = p - 0.5 * eps * U_grad(q)
        return jnp.concatenate([q, p])

    z = jnp.array([0.3, -0.4, 0.5, 0.2])
    assert abs(float(jnp.linalg.det(jax.jacfwd(flow)(z))) - 1.0) < 1e-10


# ------------------------------------------------------------------------------------------- samplers
def test_nuts_and_hmc_standard_normal_moments():
    t = H.gaussian_target(np.eye(5))
    for rs in (chains_of(N.nuts, t, 5), chains_of(H.hmc, t, 5, traj_len=2.0)):
        assert np.max(np.abs(zscores(rs, np.zeros(5)))) < 4.0
        x = np.array([r.samples for r in rs])
        v = x.var(axis=(0, 1))
        ev = np.array([dg.ess_var(x[:, :, j]) for j in range(5)])
        assert np.all(np.abs(v - 1) < 5 * np.sqrt(2 / ev))


def test_dual_averaging_responds_to_target_acceptance():
    # Final eps is the dual-averaging *average* iterate, which is deliberately conservative (Hoffman & Gelman), so the
    # realised acceptance sits above delta; we test monotone response and a sane range, not equality.
    t = H.gaussian_target(H.correlated_gaussian(8, 0.5, 3.0))
    lo = H.hmc(t, np.zeros(8), 1500, 600, seed=3, traj_len=1.5, delta=0.6)
    hi = H.hmc(t, np.zeros(8), 1500, 600, seed=3, traj_len=1.5, delta=0.9)
    assert hi.step_size < lo.step_size
    assert 0.55 < lo.accept.mean() < hi.accept.mean() < 1.0


def test_dense_metric_adaptation_learns_covariance():
    cov = H.correlated_gaussian(6, 0.9, 4.0)
    t = H.gaussian_target(cov)
    r = N.nuts(t, np.zeros(6), 200, 600, seed=4, metric="dense")
    err = np.linalg.norm(r.inv_metric - cov) / np.linalg.norm(cov)
    assert err < 0.35  # windowed estimate from ~300 draws, regularised: coarse but must capture the correlation
    rd = N.nuts(t, np.zeros(6), 200, 600, seed=4, metric="diag")
    assert r.n_leapfrog.mean() < rd.n_leapfrog.mean()  # dense metric needs shorter trajectories


def test_conjugate_posterior_matches_exact():
    rng = np.random.default_rng(5)
    J, tau, sig = 8, 1.0, 1.0
    mu = rng.standard_normal()
    th = mu + tau * rng.standard_normal(J)
    y = th + sig * rng.standard_normal(J)
    m, C = H.hier_normal_exact(y, tau, sig)
    t = H.hier_normal_target(J, tau, sig).bind(jnp.asarray(y))
    rs = chains_of(N.nuts, t, J + 1)
    assert np.max(np.abs(zscores(rs, m))) < 4.0
    x = np.concatenate([r.samples for r in rs])
    assert np.linalg.norm(np.cov(x.T) - C) / np.linalg.norm(C) < 0.15


def test_banana_known_moments():
    # At the default delta = 0.8 this target gives dozens of divergences and too small a variance (LIMITATIONS 19): over
    # 24 seeds 7 were off by more than 20%. A small step removes both, so exactness is judged there, in Monte Carlo errors.
    t = H.banana_target()
    rs = chains_of(N.nuts, t, 2, n=1500, warm=500, delta=0.99)
    x = np.array([r.samples for r in rs])[:, :, 0]
    assert sum(r.n_div for r in rs) <= 10  # of 6000 transitions
    assert abs(x.mean()) < 4 * 10.0 / np.sqrt(dg.ess_mean(x))
    se = np.sqrt(2.0) * 100.0 / np.sqrt(dg.ess_mean(x**2))  # x ~ N(0, 100): Var(x^2) = 2 * 100^2
    assert se < 12.0  # precise enough for the next line to mean something
    assert abs((x**2).mean() - 100.0) < 4 * se


def test_funnel_centered_diverges_noncentered_does_not():
    # One centred chain may see no divergence (seed 1 sees none), so judge the pathology over several chains.
    centred = [N.nuts(H.funnel_target(10, centered=True), np.zeros(10), 1000, 500, seed=s) for s in range(1, 9)]
    rn = N.nuts(H.funnel_target(10, centered=False), np.zeros(10), 1000, 500, seed=1)
    assert sum(r.n_div for r in centred) > 0
    assert np.mean([r.samples[:, 0].var() for r in centred]) < 0.75 * 9.0  # the neck and mouth are under-explored
    assert rn.n_div == 0
    # non-centred variable v is exactly N(0, 9)
    v = rn.samples[:, 0]
    assert abs(v.var() - 9.0) < 0.35 * 9.0


def test_logistic_regression_vs_laplace_and_rwm():
    rng = np.random.default_rng(6)
    n, d = 300, 3
    X = np.column_stack([np.ones(n), rng.standard_normal((n, d - 1))])
    beta = np.array([0.3, 1.0, -0.7])
    y = (rng.random(n) < 1 / (1 + np.exp(-X @ beta))).astype(float)
    t = H.logistic_for(X, y)
    rs = chains_of(N.nuts, t, d)
    xs = np.array([r.samples for r in rs])
    # Laplace approximation (n = 300, nearly Gaussian posterior): agreement within a fraction of a posterior sd
    from scipy.optimize import minimize

    f = lambda b: -t(b)[0]  # noqa: E731
    mode = minimize(f, np.zeros(d), jac=lambda b: -t(b)[1], method="BFGS").x
    Cl = np.linalg.inv(-t.hessian(mode))
    sd = np.sqrt(np.diag(Cl))
    assert np.all(np.abs(xs.mean(axis=(0, 1)) - mode) < 0.25 * sd)
    assert np.all(np.abs(xs.std(axis=(0, 1), ddof=1) / sd - 1) < 0.15)
    # independent sampler: RWM
    rw = H.rwm(t, mode, 30000, 3000, seed=2)
    assert np.all(np.abs(rw.samples.mean(0) - xs.mean(axis=(0, 1))) < 0.2 * sd)


# ------------------------------------------------------------------------------------------- diagnostics
def test_rhat_ess_known_answers():
    rng = np.random.default_rng(0)
    iid = rng.standard_normal((4, 1000))
    assert abs(dg.split_rhat(iid) - 1) < 0.01 and dg.rhat(iid) < 1.02
    assert 0.8 * 4000 < dg.ess_bulk(iid) < 1.25 * 4000
    shifted = iid + np.array([0, 0, 0, 1.0])[:, None]
    assert dg.rhat(shifted) > 1.1
    # AR(1): tau = (1 + r)/(1 - r)
    r, n = 0.9, 2000
    x = np.zeros((4, n))
    e = rng.standard_normal((4, n))
    for t in range(1, n):
        x[:, t] = r * x[:, t - 1] + e[:, t]
    ess_true = 4 * n * (1 - r) / (1 + r)
    assert abs(dg.ess_mean(x) / ess_true - 1) < 0.2
    assert dg.ess_tail(iid) > 0.6 * 4000 * 0.5
    en = rng.standard_normal(5000)
    assert abs(dg.ebfmi(en) - 2.0) < 0.15  # iid energies: E[(dE)^2]/Var = 2


def test_ebfmi_flags_funnel():
    r = N.nuts(H.funnel_target(10, centered=True), np.zeros(10), 1500, 500, seed=2)
    rn = N.nuts(H.funnel_target(10, centered=False), np.zeros(10), 1500, 500, seed=2)
    assert dg.ebfmi(r.energy) < dg.ebfmi(rn.energy)


@pytest.mark.slow
def test_sbc_conjugate_uniform_ranks():
    rng = np.random.default_rng(11)
    J, tau, sig, L, nb = 6, 1.0, 1.0, 63, 8
    tgt = H.hier_normal_target(J, tau, sig)
    ranks = {"mu": [], "theta0": []}
    for k in range(60):
        mu = rng.standard_normal()
        th = mu + tau * rng.standard_normal(J)
        y = th + sig * rng.standard_normal(J)
        r = N.nuts(tgt.bind(jnp.asarray(y)), np.zeros(J + 1), 252, 150, seed=k, metric="diag")
        ranks["mu"].append(dg.sbc_rank(mu, dg.thin_to(r.samples[:, 0], L)))
        ranks["theta0"].append(dg.sbc_rank(th[0], dg.thin_to(r.samples[:, 1], L)))
    for v in ranks.values():
        assert dg.sbc_uniformity(np.array(v), L, nb)["p_value"] > 0.001


# ------------------------------------------------------------------------------------------- DSGE solution
def prior_draws(n, seed=0):
    return D.sample_prior(np.random.default_rng(seed), n)


def test_qz_solution_satisfies_model_equations():
    for th in prior_draws(6):
        sol = D.solve_qz(th)
        assert sol["eu"] == [1, 1]
        assert D.model_residuals(th, sol) < 1e-11


def test_closed_form_matches_qz_irfs():
    for th in prior_draws(8, seed=2):
        sol = D.solve_qz(th)
        ir = np.asarray(D.irf(jnp.asarray(th), 15))
        y = sol["impact"].copy()
        for h in range(15):
            for j in range(3):
                qz = np.array([y[0, j], 4 * y[1, j], 4 * y[2, j]])
                assert np.max(np.abs(qz - ir[h, :, j])) < 1e-10
            y = sol["G1"] @ y


def test_no_persistence_closed_form():
    th = TH0.copy()
    th[[4, 5, 6, 7]] = 0.0
    C = D.static_solution(th[0], th[1], th[2], th[3], th[8], th[9], th[10])
    ir = np.asarray(D.irf(jnp.asarray(th), 3))
    scale = np.array([1.0, 4.0, 4.0])[:, None]
    np.testing.assert_allclose(ir[0], C * scale, atol=1e-12)
    np.testing.assert_allclose(ir[1:], 0.0, atol=1e-12)  # no propagation without persistence
    # independent check of the algebra: plug into the three equations
    x, p, i = C[0], C[1], C[2]
    sig, kap, ph, px = th[0], th[1], th[2], th[3]
    dm = np.array([th[8], 0, 0])
    sm = np.array([0, th[9], 0])
    mm = np.array([0, 0, th[10]])
    np.testing.assert_allclose(x, -(1 / sig) * i + dm, atol=1e-12)
    np.testing.assert_allclose(p, kap * x + sm, atol=1e-12)
    np.testing.assert_allclose(i, ph * p + px * x + mm, atol=1e-12)


def test_irf_signs_textbook():
    ir = np.asarray(D.irf(jnp.asarray(TH0), 12))
    # contractionary policy shock: rate up, output and inflation down on impact and the effect dies out
    assert ir[0, 2, 2] > 0 and ir[0, 0, 2] < 0 and ir[0, 1, 2] < 0
    assert np.all(ir[:, 0, 2] <= 1e-12) and np.all(ir[:, 1, 2] <= 1e-12)
    assert abs(ir[-1, 0, 2]) < 0.05 * abs(ir[0, 0, 2])
    # positive demand shock raises output, inflation and the rate; cost-push raises inflation and lowers output
    assert ir[0, 0, 0] > 0 and ir[0, 1, 0] > 0 and ir[0, 2, 0] > 0
    assert ir[0, 1, 1] > 0 and ir[0, 0, 1] < 0 and ir[0, 2, 1] > 0


@pytest.mark.parametrize("rho_i", [0.0, 0.7])
def test_taylor_principle_boundary_matches_analytic(rho_i):
    kap, beta = 0.15, D.BETA
    mism = []
    for phi_x in (0.0, 0.5, 2.0):
        for phi_pi in np.arange(0.22, 2.0, 0.05):  # grid avoids the exact boundary, where a root sits on |z| = 1
            th = TH0.copy()
            th[[1, 2, 3, 4]] = [kap, phi_pi, phi_x, rho_i]
            eu = D.solve_qz(th)["eu"]
            qz_det = eu == [1, 1]
            cf_det = bool(D.stable_root(*th[:5])[2])
            an = D.taylor_principle_holds(kap, phi_pi, phi_x, beta)
            if not (qz_det == cf_det == an):
                mism.append((phi_x, round(phi_pi, 3), eu, cf_det, an))
    assert not mism, mism


def test_indeterminacy_region_has_multiple_stable_roots():
    th = TH0.copy()
    th[[2, 3, 4]] = [0.5, 0.0, 0.0]
    eu = D.solve_qz(th)["eu"]
    assert eu == [1, 0]
    assert int(D.stable_root(*th[:5])[1]) >= 2


def test_fevd_and_variance_decomposition_consistent():
    f = D.fevd(TH0, (1, 8, 200))
    for _h, m in f.items():
        np.testing.assert_allclose(m.sum(axis=1), 1.0, atol=1e-12)
    # long-horizon FEVD = unconditional variance shares
    uv = np.asarray(D.unconditional_variance(jnp.asarray(TH0)))
    np.testing.assert_allclose(f[200], uv / uv.sum(axis=1, keepdims=True), atol=2e-3)
    y = D.simulate(TH0, 200000, np.random.default_rng(0), burn=100)
    # simulated variance of annualised inflation within 5% of the Lyapunov value (persistent AR: loose, justified)
    assert abs(y[:, 1].var() / uv[1].sum() - 1) < 0.05


# ------------------------------------------------------------------------------------------- Kalman filter
def _brute_force_ll(th, y, mask=None):
    T, R, Z, d, valid = (np.asarray(v) for v in D.obs_matrices(jnp.asarray(th)))
    S = R @ R.T
    P0 = np.asarray(D.lyapunov(jnp.asarray(T), jnp.asarray(S)))
    n = len(y)
    G = [Z @ np.linalg.matrix_power(T, h) @ P0 @ Z.T for h in range(n)]
    big = np.block([[G[i - j] if i >= j else G[j - i].T for j in range(n)] for i in range(n)])
    mean = np.tile(d, n)
    idx = np.ones(n * 3, bool) if mask is None else mask.ravel() > 0
    return mvn(mean[idx], big[np.ix_(idx, idx)]).logpdf(y.ravel()[idx])


def test_kalman_likelihood_equals_joint_gaussian_with_and_without_missing():
    y = D.simulate(TH0, 9, np.random.default_rng(0))
    assert float(D.loglik(jnp.asarray(TH0), jnp.asarray(y))) == pytest.approx(_brute_force_ll(TH0, y), rel=1e-10)
    mask = np.ones_like(y)
    mask[2, 2] = 0
    mask[5:7, :] = 0
    got = float(D.loglik(jnp.asarray(TH0), jnp.asarray(y), jnp.asarray(mask)))
    assert got == pytest.approx(_brute_force_ll(TH0, y, mask), rel=1e-10)


def test_kalman_matches_statsmodels_if_available():
    pytest.importorskip("statsmodels")
    from statsmodels.tsa.statespace.kalman_filter import KalmanFilter

    y = D.simulate(TH0, 40, np.random.default_rng(1))
    T, R, Z, d, _ = (np.asarray(v) for v in D.obs_matrices(jnp.asarray(TH0)))
    kf = KalmanFilter(3, 5, 3)
    kf.bind(y)
    kf.design, kf.obs_intercept, kf.transition, kf.selection, kf.state_cov = Z, d, T, R, np.eye(3)
    kf.obs_cov = 1e-12 * np.eye(3)
    kf.initialize_stationary()
    ll = kf.loglikeobs().sum()  # independent implementation (cross-check only)
    assert ll == pytest.approx(float(D.loglik(jnp.asarray(TH0), jnp.asarray(y))), rel=1e-6)


def test_posterior_gradient_matches_finite_differences():
    y = D.simulate(TH0, 60, np.random.default_rng(2))
    tg = D.posterior_target(y)
    u = D.to_unconstrained(TH0) + 0.05
    v, g = tg(u)
    fd = np.array([(tg(u + 1e-6 * e)[0] - tg(u - 1e-6 * e)[0]) / 2e-6 for e in np.eye(14)])
    assert np.max(np.abs(fd - g)) < 1e-4 * max(1.0, np.max(np.abs(g)))


def test_indeterminate_parameters_get_wall_not_nan():
    th = TH0.copy()
    th[[2, 3, 4]] = [0.5, 0.0, 0.0]
    y = D.simulate(TH0, 40, np.random.default_rng(3))
    ll = float(D.loglik(jnp.asarray(th), jnp.asarray(y)))
    assert ll <= -1e9 and np.isfinite(ll)


@pytest.mark.slow
def test_recovery_of_well_identified_parameters_large_sample():
    y = D.simulate(TH0, 400, np.random.default_rng(4))
    tg = D.posterior_target(y)
    u0 = D.to_unconstrained(TH0)
    um, _ = D.map_estimate(tg, u0 * 0 + D.to_unconstrained(TH0) + 0.2)
    M = H.laplace_inv_metric(tg, um)
    th_hat = np.asarray(D.to_theta(jnp.asarray(um))[0])
    sd_u = np.sqrt(np.diag(M))
    # compare in unconstrained coordinates, z = (u_hat - u_true) / laplace sd; identified params only
    ident = [D.NAMES.index(k) for k in ("rho_i", "sd_s", "sd_m", "rho_d", "gamma", "pi_a")]
    z = (um - u0)[ident] / sd_u[ident]
    assert np.all(np.abs(z) < 4.0), (z, th_hat)
