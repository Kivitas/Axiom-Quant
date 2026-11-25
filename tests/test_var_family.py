"""Tests for the VAR family (own numpy implementations, validated against known truth / statsmodels / exact identities).

No network: everything is simulated with fixed seeds. Tolerances come from standard errors or exact identities.
"""

import numpy as np
import pytest
from scipy import stats

from axiom.econometrics import bvar as Bv
from axiom.econometrics import local_projections as LP
from axiom.econometrics import svar as S
from axiom.econometrics import var as V
from axiom.macro import scenarios as SC

A_DEMO = np.array([[[0.5, 0.1, 0.0], [0.0, 0.4, 0.1], [0.1, 0.0, 0.3]], [[0.1, 0, 0], [0, 0.1, 0], [0, 0.05, 0.1]]])
S_DEMO = np.array([[1.0, 0.3, 0.2], [0.3, 1.0, 0.1], [0.2, 0.1, 1.0]])
C_DEMO = np.array([0.1, 0.2, 0.0])


@pytest.fixture(scope="module")
def demo():
    rng = np.random.default_rng(11)
    return V.simulate_var(A_DEMO, C_DEMO, 400, rng, sigma=S_DEMO)


# ----------------------------------------------------------------------------------------- VAR vs statsmodels
def test_var_matches_statsmodels(demo):
    sm = pytest.importorskip("statsmodels.tsa.api")
    r = V.fit_var(demo, 2)
    m = sm.VAR(demo).fit(2)
    assert np.allclose(r.coefs, m.coefs, atol=1e-10)
    assert np.allclose(r.intercept, m.intercept, atol=1e-10)
    assert np.allclose(r.sigma, m.sigma_u, atol=1e-10)
    P = V.cholesky_impact(r.sigma)
    assert np.allclose(V.irf(r.coefs, 10), m.irf(10).irfs, atol=1e-10)
    assert np.allclose(V.irf(r.coefs, 10, P), m.irf(10).orth_irfs, atol=1e-10)
    fe = V.fevd(r.coefs, P, 9)  # (H+1, var, shock)
    assert np.allclose(fe.transpose(1, 0, 2), m.fevd(10).decomp, atol=1e-10)
    assert np.allclose(fe.sum(axis=2), 1.0)
    ic = r.info()
    assert np.isclose(ic["aic"], m.aic) and np.isclose(ic["bic"], m.bic) and np.isclose(ic["hq"], m.hqic)
    mu, lo, hi = V.forecast(r, 6, 0.1)
    assert np.allclose(mu, m.forecast(demo[-2:], 6), atol=1e-10)
    _, slo, shi = m.forecast_interval(demo[-2:], 6, alpha=0.1)
    assert np.allclose(lo, slo, atol=1e-8) and np.allclose(hi, shi, atol=1e-8)
    g = m.test_causality(0, [1], kind="wald")
    mine = V.granger_wald(r, 0, 1)
    assert np.isclose(mine["wald"], g.test_statistic) and np.isclose(mine["p_chi2"], g.pvalue)


def test_loglik_matches_statsmodels(demo):
    sm = pytest.importorskip("statsmodels.tsa.api")
    r = V.fit_var(demo, 2)
    assert np.isclose(r.loglik(), sm.VAR(demo).fit(2).llf, rtol=1e-10)


# ----------------------------------------------------------------------------------------- recovery, stability
def test_parameter_recovery_within_standard_errors():
    rng = np.random.default_rng(5)
    y = V.simulate_var(A_DEMO, C_DEMO, 20000, rng, sigma=S_DEMO)
    r = V.fit_var(y, 2)
    B_true = np.vstack([C_DEMO[None], A_DEMO[0].T, A_DEMO[1].T])
    z = (r.stacked() - B_true) / r.coef_se()
    # 21 independent-ish coefficients: a 4.5-sigma bound has false-failure probability ~1e-4 for the whole set
    assert np.abs(z).max() < 4.5
    assert abs(np.mean(z**2) - 1) < 0.5  # standardised errors have unit second moment


def test_stability_check():
    stable = V.fit_var(V.simulate_var(A_DEMO, C_DEMO, 300, np.random.default_rng(1), sigma=S_DEMO), 2)
    assert stable.is_stable()
    A = np.array([[[1.05, 0.0], [0.0, 0.3]]])
    y = V.simulate_var(A, np.zeros(2), 150, np.random.default_rng(2), sigma=np.eye(2), burn=0)
    assert not V.fit_var(y, 1).is_stable()
    # companion eigenvalue modulus equals the AR coefficient in the scalar case
    r = V.fit_var(
        np.random.default_rng(3).standard_normal((200, 1)).cumsum(0) * 0
        + np.random.default_rng(3).standard_normal((200, 1)),
        1,
    )
    assert np.max(np.abs(r.eigenvalues())) < 1


def test_lag_selection_recovers_true_order():
    # lag-2 coefficients must be clearly non-zero for consistent IC selection (the weak A_2 of the demo VAR is NOT
    # detected by BIC at T=400: that is correct statistics, not a bug)
    A = np.array([[[0.4, 0.1], [0.0, 0.3]], [[0.3, 0.0], [0.2, 0.25]]])
    y = V.simulate_var(A, np.zeros(2), 1500, np.random.default_rng(12), sigma=np.eye(2))
    sel = V.select_lag(y, 6)
    assert sel["best"]["bic"] == 2 and sel["best"]["hq"] == 2 and sel["best"]["aic"] >= 2


def test_input_validation():
    with pytest.raises(ValueError):
        V.fit_var(np.array([[1.0, np.nan]] * 20), 1)
    with pytest.raises(ValueError):
        V.fit_var(np.random.default_rng(0).standard_normal((5, 3)), 2)
    with pytest.raises(ValueError):
        S.SignRestriction(0, 0, 2, (0,))


def test_ma_coefficients_closed_form_ar1():
    a = 0.6
    Phi = V.ma_coefficients(np.array([[[a]]]), 8)
    assert np.allclose(Phi[:, 0, 0], a ** np.arange(9))


def test_granger_size_and_power():
    rng = np.random.default_rng(21)
    A0 = np.array([[[0.5, 0.0], [0.0, 0.5]]])  # no Granger causality in either direction
    A1 = np.array([[[0.5, 0.0], [0.4, 0.5]]])  # variable 0 Granger-causes variable 1
    pv0, pv1 = [], []
    for _ in range(300):
        y = V.simulate_var(A0, np.zeros(2), 150, rng, sigma=np.eye(2))
        pv0.append(V.granger_wald(V.fit_var(y, 1), 1, 0)["p_chi2"])
        y = V.simulate_var(A1, np.zeros(2), 150, rng, sigma=np.eye(2))
        pv1.append(V.granger_wald(V.fit_var(y, 1), 1, 0)["p_chi2"])
    rej = np.mean(np.array(pv0) < 0.05)
    se = np.sqrt(0.05 * 0.95 / 300)
    assert abs(rej - 0.05) < 4 * se + 0.01  # Wald (chi2) is slightly oversized in T=150; allow 4 se plus 1pp
    assert np.mean(np.array(pv1) < 0.05) > 0.95  # strong power against a real effect


# ----------------------------------------------------------------------------------------- bootstrap coverage
def test_bootstrap_irf_band_coverage():
    sys_ = S.recursive_system()
    rng = np.random.default_rng(7)
    H = 8
    true = V.irf(sys_["coefs"], H, sys_["impact"])
    reps, hit = 60, np.zeros((H + 1, 3, 3))
    for _ in range(reps):
        y = V.simulate_var(sys_["coefs"], sys_["intercept"], 250, rng, impact=sys_["impact"])
        r = V.fit_var(y, 1)
        bt = V.bootstrap_irf(r, H, 199, rng, level=0.90)
        hit += (bt["lo"] <= true) & (true <= bt["hi"])
    cov = hit / reps
    # impact-zero entries (triangular structure) are exactly covered; look at the free, nonzero entries
    mask = np.abs(true) > 1e-9
    pooled = cov[mask].mean()
    # nominal 0.90; percentile bootstrap undercovers somewhat in T=250 with persistent roots (documented limit): measured
    # pooled coverage must be in a window whose lower end is 0.90 minus ~4 binomial standard errors on the pooled mean (+ bias slack)
    assert 0.80 < pooled < 0.97, pooled


# ----------------------------------------------------------------------------------------- BVAR exactness
def _chain_rule_loglik(y, p, pr):
    n = y.shape[1]
    tot = 0.0
    for t in range(p, y.shape[0]):
        if t == p:  # prior predictive: no data rows yet
            om = np.diag(pr.omega_diag)
            post = Bv.BVARPosterior(pr.b0, om, pr.psi, pr.d, p, n, 0, 0.0, pr, y[:t])
        else:
            post = Bv.posterior(y[:t], p, pr)
        x = np.concatenate([y[t - p : t][::-1].reshape(-1), [1.0]])
        tot += post.predictive_logpdf(y[t], x)
    return tot


@pytest.mark.parametrize("lam,p", [(0.1, 1), (0.5, 2), (3.0, 2)])
def test_marginal_likelihood_equals_chain_rule_of_predictives(demo, lam, p):
    """Exact identity of the conjugate model: ln p(Y) = sum_t ln p(y_t | y_<t) (independent code paths)."""
    y = demo[:60]
    s2 = Bv._scale_variances(y, p)
    pr = Bv.minnesota_prior(s2, p, lam)
    post = Bv.posterior(y, p, pr)
    assert np.isclose(post.log_ml, _chain_rule_loglik(y, p, pr), rtol=0, atol=1e-8)


def test_marginal_likelihood_univariate_brute_force_integration():
    """n = 1, p = 1: integrate the likelihood against the NIW prior by quadrature over (sigma^2) analytically in beta."""
    rng = np.random.default_rng(9)
    y = V.simulate_var(np.array([[[0.5]]]), np.zeros(1), 8, rng, sigma=np.eye(1), burn=50)
    pr = Bv.minnesota_prior(
        np.array([1.0]), 1, lam=0.7, d=4.0, const_var=1.0
    )  # n=1: d > n+1 = 2; a tight-ish constant keeps the quadrature grid adequate
    post = Bv.posterior(y, 1, pr)
    Yt, X = Bv._design(y, 1)
    yy = Yt[:, 0]
    # prior: s2 ~ IG(d/2, psi/2),  b | s2 ~ N(b0, s2 * Omega)  (b = [phi, const]); integrate b by a 2-d Gauss-Hermite grid
    from scipy.integrate import quad

    gh_x, gh_w = np.polynomial.hermite_e.hermegauss(80)
    Om = np.diag(pr.omega_diag)
    Lc = np.linalg.cholesky(Om)

    def integrand(s2):
        tot = 0.0
        for a, wa in zip(gh_x, gh_w):
            for b, wb in zip(gh_x, gh_w):
                beta = pr.b0[:, 0] + np.sqrt(s2) * Lc @ np.array([a, b])
                res = yy - X @ beta
                tot += wa * wb * np.exp(-0.5 * res @ res / s2) / (2 * np.pi * s2) ** (len(yy) / 2)
        tot /= 2 * np.pi
        prior = stats.invgamma.pdf(s2, a=pr.d / 2, scale=pr.psi[0, 0] / 2)
        return tot * prior

    val, err = quad(integrand, 1e-4, 60, limit=200, points=[0.2, 1, 3])
    assert np.isclose(np.log(val), post.log_ml, atol=2e-3), (np.log(val), post.log_ml)


def test_tight_prior_shrinks_to_random_walk_and_loose_prior_to_ols(demo):
    y = demo[:150]
    n = 3
    tight = Bv.fit_bvar(y, 2, lam=1e-4)
    c, k = tight.mean_coefs()
    assert np.allclose(c[0], np.eye(n), atol=1e-4) and np.allclose(c[1], 0, atol=1e-4)
    loose = Bv.fit_bvar(y, 2, lam=1e4, const_var=1e8)
    cl, kl = loose.mean_coefs()
    ols = V.fit_var(y, 2)
    assert np.allclose(cl, ols.coefs, atol=2e-3) and np.allclose(kl, ols.intercept, atol=2e-2)


def test_posterior_draws_match_analytic_moments(demo):
    y = demo[:100]
    post = Bv.fit_bvar(y, 2, lam=0.3)
    rng = np.random.default_rng(4)
    m = 20000
    coefs, cons, sig = post.draw(m, rng)
    # E[Sigma] = S/(d-n-1); mean of B draws = B_post (MC se from draw spread)
    es = post.posterior_mean_sigma()
    se = sig.std(0) / np.sqrt(m)
    assert np.all(np.abs(sig.mean(0) - es) < 5 * se + 1e-12)
    Bm = np.concatenate([coefs.reshape(m, -1), cons], axis=1).mean(0)
    flat = np.concatenate([post.mean_coefs()[0].reshape(-1), post.mean_coefs()[1]])
    sd = np.concatenate([coefs.reshape(m, -1), cons], axis=1).std(0) / np.sqrt(m)
    assert np.all(np.abs(Bm - flat) < 5 * sd)


def test_predictive_simulation_matches_student_t_moments(demo):
    y = demo[:120]
    post = Bv.fit_bvar(y, 1, lam=0.5)
    rng = np.random.default_rng(8)
    m = 60000
    paths = Bv.simulate_paths(post, y, 1, m, rng)[:, 0, :]
    x = np.concatenate([y[-1:][::-1].reshape(-1), [1.0]])
    nu = post.d_post - post.n + 1
    mean = x @ post.B
    cov = (1 + x @ post.Omega_post @ x) * post.S / nu * nu / (nu - 2)
    se = np.sqrt(np.diag(cov) / m)
    assert np.all(np.abs(paths.mean(0) - mean) < 5 * se)
    assert np.allclose(np.cov(paths.T), cov, rtol=0.08)


def test_bvar_beats_ols_on_simulated_large_system():
    """Many variables, short sample: OLS overfits; Minnesota shrinkage should lower out-of-sample loss (seeded, 8 systems)."""
    n, p, T = 10, 2, 70
    wins, ratios = 0, []
    for seed in range(8):
        rng = np.random.default_rng(100 + seed)
        A1 = 0.55 * np.eye(n) + 0.03 * rng.standard_normal((n, n))
        A1 *= 0.9 / max(0.9, np.max(np.abs(np.linalg.eigvals(A1))))
        y = V.simulate_var(A1[None], np.zeros(n), T + 40, rng, sigma=np.eye(n))
        tr, te = y[:T], y[T:]
        best = Bv.choose_lambda_ml(tr, p)["best"]
        post = Bv.fit_bvar(tr, p, best)
        c, k = post.mean_coefs()
        e_o, e_b = [], []
        for t in range(len(te)):
            hist = y[: T + t]
            xo = V.forecast_mean(V.fit_var(hist, p), 1, hist)[0]
            xb = Bv.fit_bvar(hist, p, best)
            x = np.concatenate([hist[-p:][::-1].reshape(-1), [1.0]])
            e_o.append(np.sum((te[t] - xo) ** 2))
            e_b.append(np.sum((te[t] - x @ xb.B) ** 2))
        ratios.append(np.mean(e_b) / np.mean(e_o))
        wins += ratios[-1] < 1
    assert wins >= 7 and np.mean(ratios) < 0.95, (wins, ratios)


# ----------------------------------------------------------------------------------------- SVAR identification
def _big_sample(system, T, seed):
    rng = np.random.default_rng(seed)
    y, e = V.simulate_var(system["coefs"], system["intercept"], T, rng, impact=system["impact"], return_shocks=True)
    return y, e


def test_cholesky_recovers_truth_with_right_ordering_and_is_biased_with_wrong_one():
    sysm = S.recursive_system()
    H = 12
    true = V.irf(sysm["coefs"], H, sysm["impact"])
    y, _ = _big_sample(sysm, 60000, 31)
    r = V.fit_var(y, 1)
    est = V.irf(r.coefs, H, S.cholesky_identify(r.sigma))
    err_right = np.abs(est - true).max()
    assert err_right < 0.03
    # reversed ordering [rate, inflation, activity]: Cholesky shock 'rate' is NOT the true monetary shock
    perm = [2, 1, 0]
    yp = y[:, perm]
    rp = V.fit_var(yp, 1)
    estp = V.irf(rp.coefs, H, S.cholesky_identify(rp.sigma))
    # response of the policy rate (now variable 0) to its own Cholesky shock vs the true monetary shock's rate response
    true_rate_resp = true[:, 2, 2]
    wrong_rate_resp = estp[:, 0, 0]
    assert np.abs(wrong_rate_resp - true_rate_resp).max() > 0.15  # large, systematic bias
    # and the inflation response to that 'shock' differs in sign/size from the true monetary-shock response
    assert np.abs(estp[:, 1, 0] - true[:, 1, 2]).max() > 0.1
    assert np.abs(estp[:, 1, 0] - true[:, 1, 2]).max() > 3 * err_right


def test_blanchard_quah_recovers_long_run_shocks():
    sysm = S.bq_system()
    y, e = _big_sample(sysm, 80000, 32)
    r = V.fit_var(y, 1)
    B = S.blanchard_quah(r.coefs, r.sigma)
    LR = S.long_run_response(r.coefs, B)
    assert abs(LR[0, 1]) < 1e-10  # restriction holds exactly in the estimate
    assert np.allclose(LR, sysm["long_run"], atol=0.05)
    # structural impulse responses agree with truth (up to the shock sign normalisation = positive LR diagonal)
    H = 10
    true = V.irf(sysm["coefs"], H, sysm["impact"])
    est = V.irf(r.coefs, H, B)
    assert np.abs(est - true).max() < 0.05
    # estimated structural shocks correlate ~1 with the true ones
    shocks = np.linalg.solve(B, (y[1:] - y[:-1] @ r.coefs[0].T - r.intercept).T).T
    for j in range(2):
        assert abs(np.corrcoef(shocks[:, j], e[1:, j])[0, 1]) > 0.99


def test_bq_wrong_when_variable_is_misordered():
    sysm = S.bq_system()
    y, _ = _big_sample(sysm, 80000, 33)
    yp = y[:, ::-1]
    r = V.fit_var(yp, 1)
    B = S.blanchard_quah(r.coefs, r.sigma)
    true = V.irf(sysm["coefs"], 10, sysm["impact"])
    est = V.irf(r.coefs, 10, B)[:, ::-1, :][:, :, ::-1]  # back to the original variable / shock labels
    assert np.abs(np.abs(est) - np.abs(true)).max() > 0.1


def test_haar_orthogonal_and_acceptance_rate_exact_values():
    rng = np.random.default_rng(41)
    Q = S.haar_orthogonal(3, 5000, rng)
    assert np.allclose(np.einsum("bij,bik->bjk", Q, Q), np.eye(3), atol=1e-12)
    # Haar: E[Q_11^2] = 1/n with MC error
    x = Q[:, 0, 0] ** 2
    assert abs(x.mean() - 1 / 3) < 5 * x.std() / np.sqrt(len(x))
    # exact acceptance probabilities with Sigma = I (so the candidate responses ARE the rotation columns):
    # one shock, n=2, 'both entries have the same sign' (column flip allowed): P = 1/2.
    coefs = np.zeros((1, 2, 2))
    res = S.sign_restricted_irfs(
        coefs, np.eye(2), [S.SignRestriction(0, 0, 1, (0,)), S.SignRestriction(0, 1, 1, (0,))], 0, 4000, rng, batch=4000
    )
    se = np.sqrt(0.5 * 0.5 / res["tries"])
    assert abs(res["accept_rate"] - 0.5) < 5 * se
    # n = 3, all three entries of one column share a sign: P = 2/8 = 1/4
    res3 = S.sign_restricted_irfs(
        np.zeros((1, 3, 3)), np.eye(3), [S.SignRestriction(0, v, 1, (0,)) for v in range(3)], 0, 4000, rng, batch=4000
    )
    se3 = np.sqrt(0.25 * 0.75 / res3["tries"])
    assert abs(res3["accept_rate"] - 0.25) < 5 * se3
    # no restriction other than the (flip-able) sign of one variable: accept always
    r1 = S.sign_restricted_irfs(coefs, np.eye(2), [S.SignRestriction(0, 0, 1, (0,))], 0, 500, rng, batch=500)
    assert r1["accept_rate"] == 1.0


def test_accepted_draws_satisfy_restrictions_and_reproduce_sigma():
    sysm = S.sign_system()
    y, _ = _big_sample(sysm, 20000, 51)
    r = V.fit_var(y, 1)
    rest = S.sign_restrictions_demand_supply_monetary()
    out = S.sign_restricted_irfs(r.coefs, r.sigma, rest, 4, 300, np.random.default_rng(52))
    th = out["irfs"]
    assert th.shape[0] == 300 and 0 < out["accept_rate"] < 1
    for q in rest:
        assert np.all(q.sign * th[:, list(q.horizons), q.var, q.shock] >= 0)
    # impact matrix of every accepted draw satisfies B B' = Sigma
    for b in th[:20]:
        assert np.allclose(b[0] @ b[0].T, r.sigma, atol=1e-10)


def test_true_irf_lies_in_sign_restricted_set():
    sysm = S.sign_system()
    rest = S.sign_restrictions_demand_supply_monetary()
    H = 10
    true = V.irf(sysm["coefs"], H, sysm["impact"])
    # (a) population parameters: the true structural matrix is an admissible rotation (so truth is in the identified set)
    Sig = sysm["impact"] @ sysm["impact"].T
    P = np.linalg.cholesky(Sig)
    Qtrue = np.linalg.solve(P, sysm["impact"])
    assert np.allclose(Qtrue @ Qtrue.T, np.eye(3), atol=1e-12)
    for q in rest:
        assert np.all(q.sign * true[list(q.horizons), q.var, q.shock] >= 0)
    # (b) sampled set at estimated parameters (T large) contains the truth pointwise up to sampling of the set
    y, _ = _big_sample(sysm, 40000, 53)
    r = V.fit_var(y, 1)
    out = S.sign_restricted_irfs(r.coefs, r.sigma, rest, H, 3000, np.random.default_rng(54))
    th = out["irfs"]
    lo, hi = th.min(0), th.max(0)
    slack = 0.05
    assert np.all((true >= lo - slack) & (true <= hi + slack))
    # the set is wide: the identified set does not collapse to a point (identification is partial)
    width = (hi - lo)[:, :, :]
    assert width.max() > 0.5


def test_fry_pagan_target_is_an_accepted_draw():
    sysm = S.sign_system()
    y, _ = _big_sample(sysm, 5000, 55)
    r = V.fit_var(y, 1)
    out = S.sign_restricted_irfs(
        r.coefs, r.sigma, S.sign_restrictions_demand_supply_monetary(), 6, 200, np.random.default_rng(1)
    )
    j = S.fry_pagan_median_target(out["irfs"], shock=2)
    assert 0 <= j < 200


# ----------------------------------------------------------------------------------------- local projections
def test_newey_west_matches_statsmodels_hac():
    sm = pytest.importorskip("statsmodels.api")
    rng = np.random.default_rng(61)
    n = 400
    x = rng.standard_normal(n)
    e = np.convolve(rng.standard_normal(n + 4), np.ones(5) / 2.0, mode="valid")
    y = 0.3 * x + e
    X = np.column_stack([x, np.ones(n)])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    mine = LP.newey_west_se(X, y - X @ b, 6)
    ref = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 6, "use_correction": False}).bse
    assert np.allclose(mine, ref, rtol=1e-8)


def test_local_projection_matches_var_irf_in_large_sample():
    sysm = S.recursive_system()
    H = 10
    true = V.irf(sysm["coefs"], H, sysm["impact"])
    y, _ = _big_sample(sysm, 60000, 62)
    for shock in range(3):
        lp = LP.local_projection(y, shock, 1, H, level=0.95)
        # compare responses of variables at or after the impulse variable in the ordering (recursive scheme) ...
        for i in range(shock, 3):
            z = (lp["irf"][:, i] - true[:, i, shock]) / lp["se"][:, i].clip(min=1e-12)
            assert np.all(np.abs(z[1:]) < 4.5), (shock, i, z)  # within sampling error
        # ... and the impact response of earlier variables is zero by construction
        assert np.all(lp["irf"][0, :shock] == 0)
    # also the exact scale: impact response of the impulse variable equals the true Cholesky impact
    lp = LP.local_projection(y, 1, 1, 2)
    assert abs(lp["irf"][0, 1] - sysm["impact"][1, 1]) < 0.02


def test_local_projection_with_observed_shock_series():
    sysm = S.recursive_system()
    H = 8
    true = V.irf(sysm["coefs"], H, sysm["impact"])
    y, e = _big_sample(sysm, 60000, 63)
    lp = LP.local_projection(y, None, 1, H, shock=e[:, 2], level=0.95)
    z = (lp["irf"] - true[:, :, 2]) / lp["se"].clip(min=1e-12)
    assert np.abs(z).max() < 4.5


def test_smooth_lp_limits_and_smoothness():
    sysm = S.recursive_system()
    H = 12
    y, _ = _big_sample(sysm, 4000, 64)
    free = LP.smooth_local_projection(y, 2, 1, H, lam=0.0, n_basis=H + 1)
    # unpenalised with a saturated basis == common-sample LP regression at each horizon
    ref = LP.local_projection(y[: len(y)], 2, 1, H)
    assert np.allclose(
        free["irf"][1:], ref["irf"][1:], atol=0.03
    )  # common vs per-horizon sample (1/N differences only)
    rough = LP.smooth_local_projection(y, 2, 1, H, lam=0.0, n_basis=H + 1)["irf"]
    smooth = LP.smooth_local_projection(y, 2, 1, H, lam=1e6, n_basis=8)["irf"]
    d2 = lambda a: np.sum(np.diff(a, n=2, axis=0) ** 2)  # noqa: E731
    assert d2(smooth) < d2(rough)
    bands = LP.smooth_local_projection(y, 2, 1, H, lam=1.0, n_boot=50, rng=np.random.default_rng(1))
    assert np.all(bands["lo"] <= bands["hi"])


# ----------------------------------------------------------------------------------------- scenarios
def test_event_probability_against_gaussian_closed_form():
    rng = np.random.default_rng(71)
    x = rng.standard_normal((200000, 4, 1)) * 2.0 + 1.0
    e = SC.event_probability(x, 0, ">", 3.0, when="end")
    exact = stats.norm.sf(3.0, loc=1.0, scale=2.0)
    assert abs(e["prob"] - exact) < 5 * e["mc_se"]
    anyp = SC.event_probability(x, 0, ">", 3.0, when="any")
    assert abs(anyp["prob"] - (1 - (1 - exact) ** 4)) < 5 * anyp["mc_se"]


def test_wz_conditioning_exact_gaussian_conditional(demo):
    """Waggoner-Zha draw equals the analytic Gaussian conditional law at fixed parameters (all shocks free)."""
    rng = np.random.default_rng(72)
    n, H = 3, 4
    coefs, B = A_DEMO[:1], np.linalg.cholesky(S_DEMO)
    Phi = V.ma_coefficients(coefs, H - 1)
    M = np.zeros((H * n, H * n))
    for h in range(H):
        for k in range(h + 1):
            M[h * n : (h + 1) * n, k * n : (k + 1) * n] = Phi[h - k] @ B
    mu = np.linspace(0, 1, H * n)
    sel = np.array([2 * n + 1])  # pin variable 1 at date 3
    r = np.array([2.5])
    cols = np.arange(H * n)
    draws = np.array(
        [mu + M @ SC.wz_shock_draw(mu, M, sel, r, cols, np.array([], dtype=int), rng) for _ in range(20000)]
    )
    assert np.allclose(draws[:, sel[0]], 2.5)  # constraint holds exactly
    Vy = M @ M.T
    cmean = mu + Vy[:, sel[0]] / Vy[sel[0], sel[0]] * (r[0] - mu[sel[0]])
    ccov = Vy - np.outer(Vy[:, sel[0]], Vy[sel[0], :]) / Vy[sel[0], sel[0]]
    se = np.sqrt(np.diag(ccov) / len(draws))
    assert np.all(np.abs(draws.mean(0) - cmean) < 5 * se + 1e-9)
    assert np.allclose(np.cov(draws.T), ccov, atol=0.05)


def test_conditional_forecast_pins_the_path_and_free_shock_attribution(demo):
    y = demo[:150]
    post = Bv.fit_bvar(y, 2, lam=0.3)
    rng = np.random.default_rng(73)
    H = 6
    path = np.full(H, 1.7)
    names = ["a", "b", "c"]
    sc = SC.conditional_forecast(post, y, names, H, {2: path}, 300, rng, free_shocks=[2])
    assert np.allclose(sc.paths[:, :, 2], 1.7, atol=1e-8)
    sc_all = SC.conditional_forecast(post, y, names, H, {2: path}, 300, rng)
    assert np.allclose(sc_all.paths[:, :, 2], 1.7, atol=1e-8)
    # a pinned variable path far from its forecast pulls correlated variables; unconditional run differs
    un = SC.generate(post, y, names, H, 3000, rng)
    assert sc.paths.shape == (300, H, 3) and un.paths.shape == (3000, H, 3)
    assert un.meta["kind"] == "unconditional" and "lam" in un.meta
    q = un.quantiles()
    assert q.shape == (5, H, 3) and np.all(np.diff(q, axis=0) >= 0)
    with pytest.raises(ValueError):
        SC.conditional_forecast(post, y, names, H, {2: np.full(H, np.nan)}, 3, rng)


def test_unconditional_scenarios_match_univariate_ar_predictive_mean():
    rng = np.random.default_rng(74)
    y = V.simulate_var(np.array([[[0.8]]]), np.array([0.5]), 300, rng, sigma=np.eye(1))
    post = Bv.fit_bvar(y, 1, lam=5.0)
    sc = SC.generate(post, y, ["x"], 5, 40000, rng)
    c, k = post.mean_coefs()
    m = y[-1, 0]
    exp = []
    for _ in range(5):
        m = k[0] + c[0][0, 0] * m
        exp.append(m)
    # parameter uncertainty is nearly symmetric here: MC mean equals the plug-in mean up to a few standard errors + small curvature
    se = sc.paths[:, :, 0].std(0) / np.sqrt(40000)
    assert np.all(np.abs(sc.paths[:, :, 0].mean(0) - np.array(exp)) < 5 * se + 0.02)
