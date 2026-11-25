import numpy as np
import pytest
from scipy import stats

from axiom.core.rng import spawn
from axiom.stochastic import hawkes as hk
from axiom.stochastic import stylized_facts as sf

MU, AL, BE = 0.5, 0.6, 1.0  # n = 0.6


# ----------------------------------------------------------------------------- likelihood algebra
def test_recursion_matches_plain_python_recursion_incl_large_beta():
    rng = spawn(1, 1)[0]
    t = hk.simulate_cluster(MU, AL, BE, 300.0, rng)
    for beta in (1.0, 50.0, 3000.0):  # large beta forces many chunks (overflow guard)
        np.testing.assert_allclose(hk.recursion_A(t, beta), hk.recursion_A_reference(t, beta), rtol=1e-10, atol=1e-14)


def test_loglik_equals_brute_force_double_sum():
    rng = spawn(2, 1)[0]
    T = 40.0
    t = hk.simulate_thinning(MU, AL, BE, T, rng)
    lam = np.array([MU + AL * np.sum(np.exp(-BE * (ti - t[t < ti]))) for ti in t])
    comp = MU * T + (AL / BE) * np.sum(1 - np.exp(-BE * (T - t)))
    assert hk.loglik((MU, AL, BE), t, T) == pytest.approx(np.sum(np.log(lam)) - comp, rel=1e-12)


def test_loglik_reduces_to_poisson_when_alpha_zero():
    t = np.sort(np.random.default_rng(3).random(37) * 10.0)
    assert hk.loglik((2.0, 0.0, 1.0), t, 10.0) == pytest.approx(37 * np.log(2.0) - 2.0 * 10.0, rel=1e-13)


def test_compensator_increments_match_numerical_integral_of_intensity():
    rng = spawn(4, 1)[0]
    T = 15.0
    t = hk.simulate_thinning(MU, AL, BE, T, rng)[:12]
    tau = hk.compensator_increments(t, T, MU, AL, BE)
    edges = np.concatenate(([0.0], t))
    for i in range(len(t)):
        g = np.linspace(edges[i], edges[i + 1], 20001)
        # left-continuous intensity is continuous on the open interval; integrate with trapezoid on the interior
        lam = hk.intensity_at(g, t, MU, AL, BE)
        lam[0] = hk.intensity_at(np.array([edges[i] + 1e-12]), t, MU, AL, BE)[0]
        assert tau[i] == pytest.approx(np.trapezoid(lam, g), rel=1e-6)


# ----------------------------------------------------------------------------- simulators
def test_expected_count_formula_matches_both_simulators_within_standard_errors():
    T, R = 20.0, 3000
    exact = hk.expected_count(MU, AL, BE, T)
    rngs = spawn(5, 2)
    for sim, rng in zip((hk.simulate_thinning, hk.simulate_cluster), rngs):
        c = np.array([len(sim(MU, AL, BE, T, rng)) for _ in range(R)], float)
        se = c.std(ddof=1) / np.sqrt(R)
        assert abs(c.mean() - exact) < 4 * se, (sim.__name__, c.mean(), exact, se)


def test_stationary_mean_intensity_with_burn_in():
    T, R = 200.0, 300
    n = AL / BE
    target = MU / (1 - n)
    for sim, rng in zip((hk.simulate_thinning, hk.simulate_cluster), spawn(6, 2)):
        r = np.array([len(sim(MU, AL, BE, T, rng, burn_in=60.0)) / T for _ in range(R)])
        se = r.std(ddof=1) / np.sqrt(R)
        assert abs(r.mean() - target) < 4 * se, (sim.__name__, r.mean(), target)
    assert hk.stationary_intensity(MU, AL, BE) == pytest.approx(target)


def test_thinning_and_cluster_agree_in_distribution():
    """Two-sample KS on counts per window (R i.i.d. windows each) and on first inter-arrival times."""
    T, R = 15.0, 1500
    r1, r2 = spawn(7, 2)
    c1 = np.array([len(hk.simulate_thinning(MU, AL, BE, T, r1)) for _ in range(R)])
    c2 = np.array([len(hk.simulate_cluster(MU, AL, BE, T, r2)) for _ in range(R)])
    # discrete data: scipy's asymptotic KS p-value is conservative, so a small p still means disagreement
    assert stats.ks_2samp(c1, c2).pvalue > 0.01
    # variance of counts (overdispersion from clustering) also agrees: Levene-type check via bootstrap-free F on logs
    assert c1.var(ddof=1) / c2.var(ddof=1) == pytest.approx(1.0, abs=0.2)
    f1 = np.array([hk.simulate_thinning(MU, AL, BE, 40.0, r1)[:1].tolist() or [40.0] for _ in range(600)]).ravel()
    f2 = np.array([hk.simulate_cluster(MU, AL, BE, 40.0, r2)[:1].tolist() or [40.0] for _ in range(600)]).ravel()
    assert stats.ks_2samp(f1, f2).pvalue > 0.01


def test_cluster_requires_subcritical_and_inputs_validated():
    rng = spawn(8, 1)[0]
    with pytest.raises(ValueError):
        hk.simulate_cluster(1.0, 1.0, 1.0, 10.0, rng)
    with pytest.raises(ValueError):
        hk.stationary_intensity(1.0, 2.0, 1.0)
    with pytest.raises(ValueError):
        hk.compensator_increments(np.array([2.0, 1.0]), 5.0, 1, 1, 2)  # unsorted
    with pytest.raises(ValueError):
        hk.fit_mle(np.array([0.1, 0.2]), 1.0)
    assert hk.loglik((-1.0, 1.0, 1.0), np.array([0.5]), 1.0) == -np.inf


# ----------------------------------------------------------------------------- estimation
def test_mle_recovers_parameters_and_consistency_in_T():
    rng = spawn(9, 1)[0]
    truth = np.array([MU, AL, BE])
    rmse = {}
    for T in (200.0, 1600.0):
        err = []
        for _ in range(12):
            f = hk.fit_mle(hk.simulate_cluster(MU, AL, BE, T, rng), T, with_se=False)
            err.append((np.array([f.mu, f.alpha, f.beta]) - truth) / truth)
        rmse[T] = np.sqrt(np.mean(np.square(err)))
    # asymptotically error ~ T^{-1/2}: 8x more data => factor ~2.8; require a clear (>1.8) improvement
    assert rmse[1600.0] < rmse[200.0] / 1.8, rmse
    assert rmse[1600.0] < 0.15


def test_mle_is_maximum_and_hessian_se_close_to_empirical_sd():
    rng = spawn(10, 1)[0]
    T, R = 1000.0, 40
    ests, ses = [], []
    for _ in range(R):
        t = hk.simulate_cluster(MU, AL, BE, T, rng)
        f = hk.fit_mle(t, T)
        # likelihood at the optimum is >= likelihood at the truth
        assert f.loglik >= hk.loglik((MU, AL, BE), t, T) - 1e-6
        ests.append(f.n)
        ses.append(f.se["n"])
    ratio = np.mean(ses) / np.std(ests, ddof=1)
    # the SE of the SD over R=40 reps is ~11%; allow 3 of those
    assert ratio == pytest.approx(1.0, abs=0.35), ratio


# ----------------------------------------------------------------------------- goodness of fit
def test_time_change_residuals_are_exp1_under_true_model():
    rng = spawn(11, 1)[0]
    t = hk.simulate_thinning(MU, AL, BE, 3000.0, rng)
    g = hk.gof_time_change(t, 3000.0, MU, AL, BE)
    assert g["ks_pvalue"] > 0.01
    assert abs(g["tau_mean"] - 1.0) < 4 / np.sqrt(g["n"])
    assert abs(g["lag1_autocorr_z"]) < 4.0


def test_gof_rejects_inhomogeneous_poisson_and_power_law_kernel():
    rng = spawn(12, 1)[0]
    T = 2000.0
    # (a) strongly periodic Poisson process. FINDING: a slowly modulated Poisson rate can be mimicked by a fitted
    # self-exciting process and the KS test on the marginal law of tau does not reject (p = 0.46 for period 25 at this
    # seed family); the serial dependence of tau (Ljung-Box) does.
    t = hk.simulate_inhomogeneous_poisson(lambda s: 1.0 + 0.95 * np.sin(2 * np.pi * s / 25.0), 1.95, T, rng)
    f = hk.fit_mle(t, T, with_se=False)
    assert hk.gof_time_change(t, T, f.mu, f.alpha, f.beta)["ljung_box_p"] < 1e-3
    # (b) Hawkes with a heavy-tailed (Lomax, tail index 1.2, scale 0.02) delay distribution, branching ratio 0.7.
    # Rejection power depends on tail weight and sample size (at index 1.5 / scale 0.5 / T = 2000 KS does NOT reject,
    # p ~ 0.1-0.3, see benchmark); here the misfit is large enough to be detected at T = 3000.
    T2 = 3000.0
    t2 = hk.simulate_cluster(0.3, 0.7, 1.0, T2, rng, delay_sampler=lambda r, k: r.pareto(1.2, k) * 0.02)
    f2 = hk.fit_mle(t2, T2, with_se=False)
    assert hk.gof_time_change(t2, T2, f2.mu, f2.alpha, f2.beta)["ks_pvalue"] < 1e-3


# ----------------------------------------------------------------------------- stylized facts
def test_acf_matches_ar1_theory():
    rng = spawn(20, 1)[0]
    phi, n = 0.6, 200_000
    e = rng.standard_normal(n)
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    a = sf.acf(x, 4)
    np.testing.assert_allclose(a, phi ** np.arange(1, 5), atol=4 / np.sqrt(n))


def test_hill_recovers_pareto_index_and_kurtosis_of_student_t():
    rng = spawn(21, 1)[0]
    alpha, n = 3.0, 200_000
    x = (rng.pareto(alpha, n) + 1.0) * rng.choice([-1.0, 1.0], n)  # symmetric, P(|X| > x) = x^-alpha exactly
    k = 2000
    est = sf.hill_tail_index(x, k=k)  # sample-mean centring is negligible for the extreme order statistics
    assert est == pytest.approx(alpha, abs=5 * alpha / np.sqrt(k) + 0.1)
    t = rng.standard_t(8, 400_000)  # excess kurtosis 6/(nu-4) = 1.5
    assert sf.excess_kurtosis(t) == pytest.approx(
        1.5, abs=0.25
    )  # sample kurtosis converges slowly; generous but finite


def test_gaussian_random_walk_fails_clustering_tails_leverage_aggregation():
    rng = spawn(22, 1)[0]
    R = sf.gbm_returns(60, 2000, 1 / 252, 0.05, 0.2, rng)
    sc = [sf.scorecard(r) for r in R]
    for fact in ("heavy_tails", "vol_clustering", "leverage", "agg_gaussianity"):
        # each test has size <= ~5% under the Gaussian null; observed rejection rate must stay well below 25%
        assert np.mean([s[fact]["passed"] for s in sc]) < 0.25, fact
    assert np.mean([s["no_autocorr"]["passed"] for s in sc]) > 0.85  # true null: pass rate ~95%


def test_scorecard_has_power_on_series_with_known_features():
    rng = spawn(23, 1)[0]
    n = 20_000
    # EGARCH-style: log s2_{t+1} = 0.9 log s2_t - 0.25 z_t + 0.25 w_t  => clustering, heavy tails, leverage (z<0 raises vol)
    z = rng.standard_normal(n)
    w = rng.standard_normal(n)
    ls = np.zeros(n)
    for i in range(1, n):
        ls[i] = 0.95 * ls[i - 1] - 0.25 * z[i - 1] + 0.25 * w[i]
    r = np.exp(0.5 * ls) * z
    s = sf.scorecard(r)
    assert s["vol_clustering"]["passed"] and s["leverage"]["passed"] and s["heavy_tails"]["passed"]
    assert s["no_autocorr"]["passed"]  # martingale difference
    # linear autocorrelation is detected: AR(1) with phi = 0.15
    x = np.zeros(n)
    e = rng.standard_normal(n)
    for i in range(1, n):
        x[i] = 0.15 * x[i - 1] + e[i]
    assert not sf.scorecard(x)["no_autocorr"]["passed"]
    # iid Student-t(5): heavy tails and aggregational Gaussianity, but no clustering/leverage
    tt = rng.standard_t(5, 100_000)
    st = sf.scorecard(tt)
    assert st["heavy_tails"]["passed"] and st["agg_gaussianity"]["passed"]
    assert not st["vol_clustering"]["passed"]


def test_heston_with_negative_rho_shows_clustering_and_leverage_more_than_gbm():
    rng = spawn(24, 1)[0]
    R = sf.heston_returns(40, 1500, 1 / 252, sf.HestonSpec(rho=-0.7), rng)
    sc = [sf.scorecard(r) for r in R]
    assert np.mean([s["vol_clustering"]["passed"] for s in sc]) > 0.6
    assert np.mean([s["leverage"]["mean_corr_r_r2"] for s in sc]) < 0  # sign from rho < 0 (mean over paths)


def test_scorecard_input_validation():
    with pytest.raises(ValueError):
        sf.scorecard(np.zeros(10))
    with pytest.raises(ValueError):
        sf.scorecard(np.full(100, np.nan))
    with pytest.raises(ValueError):
        sf.acf(np.arange(10.0), 10)
