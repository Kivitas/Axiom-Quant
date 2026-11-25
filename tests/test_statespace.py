"""Tests for the statespace module: Kalman filter/smoother, GARCH family, Markov switching, unit-root tests.

Everything is validated on simulated data with known truth (no network). statsmodels / arch appear only as independent
cross-checks of the own implementations. Tolerances are tied to measured quantities (large-variance diffuse
initialisation error O(1/kappa) = 1e-6; Monte-Carlo standard errors for statistical tests) and not tuned to pass.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from axiom.econometrics import garch as G
from axiom.econometrics import kalman as K
from axiom.econometrics import regime_switching as R
from axiom.econometrics import unitroot as U

warnings.filterwarnings("ignore")
pytestmark = pytest.mark.filterwarnings("ignore")


def _sim_ll(th, n, seed):
    m = K.LocalLevel().build(th)
    m = K.StateSpace(m.Z, m.H, m.T, m.Q, m.a1, np.eye(1), m.R, m.c, m.d)  # proper prior for simulation
    return K.simulate(m, n, np.random.default_rng(seed))[0]


# ----------------------------------------------------------------------------------------------- Kalman
def test_local_level_matches_statsmodels_with_missing():
    import statsmodels.api as sm

    th = np.array([1.0, 0.5])
    y = _sim_ll(th, 150, 1)
    y[[5, 6, 40, 149]] = np.nan
    mod = K.LocalLevel().build(th)
    fr = K.kalman_filter(mod, y)
    uc = sm.tsa.UnobservedComponents(y.ravel(), "llevel").smooth(th)
    assert abs(fr.loglik - uc.llf) < 1e-5  # measured ~1e-9; allowance for 1/kappa
    sm_ = K.kalman_smoother(mod, y)
    assert np.abs(sm_.a[:, 0] - uc.smoothed_state[0]).max() < 1e-5
    assert np.abs(sm_.V[:, 0, 0] - uc.smoothed_state_cov[0, 0]).max() < 1e-4
    assert abs(K.LocalLevel().loglik(th, y) - fr.loglik) < 1e-9  # fast scalar path equals the generic filter
    assert abs(K.loglik_fast(mod, y) - fr.loglik) < 1e-8
    fc = K.forecast(mod, fr, 4)
    f2 = uc.get_forecast(4)
    assert np.allclose(fc["mean"][:, 0], f2.predicted_mean, atol=1e-5)
    assert np.allclose(fc["var"][:, 0], f2.var_pred_mean, rtol=1e-5)


def test_local_linear_trend_matches_statsmodels_diffuse():
    import statsmodels.api as sm

    th = np.array([0.5, 0.2, 0.02])
    m = K.LocalLinearTrend().build(th)
    m0 = K.StateSpace(m.Z, m.H, m.T, m.Q, m.a1, np.eye(2), m.R)
    y = K.simulate(m0, 120, np.random.default_rng(3))[0]
    uc = sm.tsa.UnobservedComponents(y.ravel(), "lltrend").smooth(th)
    assert abs(K.loglik(m, y) - uc.llf) < 1e-4
    s = K.kalman_smoother(m, y)
    assert np.abs(s.a[:, 0] - uc.smoothed_state[0]).max() < 1e-4
    assert np.abs(s.a[:, 1] - uc.smoothed_state[1]).max() < 1e-4


def test_arma_likelihood_matches_sarimax_and_ar1noise():
    import statsmodels.api as sm
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    arma = K.ARMA(1, 1)
    th = np.array([0.6, 0.3, 1.2, 0.5])
    y = K.simulate(arma.build(th), 200, np.random.default_rng(4))[0]
    assert (
        abs(arma.loglik(th, y) - SARIMAX(y.ravel() - 0.5, order=(1, 0, 1), trend="n").loglike([0.6, 0.3, 1.2])) < 1e-7
    )
    ar = K.AR1Noise()
    tha = np.array([0.8, 0.6, 0.4, 0.0])
    ya = K.simulate(ar.build(tha), 150, np.random.default_rng(5))[0]
    uc = sm.tsa.UnobservedComponents(ya.ravel(), level=False, irregular=True, autoregressive=1).smooth([0.4, 0.6, 0.8])
    assert abs(ar.loglik(tha, ya) - uc.llf) < 1e-7
    assert np.abs(K.kalman_smoother(ar.build(tha), ya).a[:, 0] - uc.smoothed_state[0]).max() < 1e-7


def test_dk_and_rts_smoothers_agree_without_diffuse_prior():
    m = K.AR1Noise().build([0.7, 1.0, 0.5, 0.0])
    y = K.simulate(m, 80, np.random.default_rng(6))[0]
    y[[10, 11, 12]] = np.nan
    a, b = K.kalman_smoother(m, y), K.rts_smoother(m, y)
    assert np.abs(a.a - b.a).max() < 1e-8 and np.abs(a.V - b.V).max() < 1e-8


def test_local_level_steady_state_closed_form():
    q, h = 0.4, 1.3  # steady-state predicted variance P solves P^2 - qP - qh = 0
    m = K.StateSpace([[1.0]], [[h]], [[1.0]], [[q]], [0.0], [[10.0]])
    y = K.simulate(m, 400, np.random.default_rng(7))[0]
    fr = K.kalman_filter(m, y)
    P = (q + math.sqrt(q * q + 4 * q * h)) / 2
    assert abs(fr.P_pred[-1, 0, 0] - P) < 1e-12
    assert abs(fr.K[-1, 0, 0] - P / (P + h)) < 1e-12


def test_missing_data_skips_update_and_all_nan_returns_prior():
    m = K.StateSpace([[1.0]], [[1.0]], [[0.9]], [[0.5]], [1.0], [[2.0]])
    fr = K.kalman_filter(m, np.full(5, np.nan))
    assert fr.loglik == 0.0
    assert np.allclose(fr.a_pred[:, 0], 1.0 * 0.9 ** np.arange(6))
    assert np.allclose(fr.a_filt, fr.a_pred[:-1])
    # partial missingness in a bivariate system
    mm = K.StateSpace(np.eye(2), 0.5 * np.eye(2), 0.8 * np.eye(2), 0.3 * np.eye(2), np.zeros(2), np.eye(2))
    y = K.simulate(mm, 60, np.random.default_rng(8))[0]
    y2 = y.copy()
    y2[10:20, 1] = np.nan
    full = K.kalman_filter(mm, y)
    part = K.kalman_filter(mm, y2)
    assert part.P_filt[15, 1, 1] > full.P_filt[15, 1, 1]  # less information, more uncertainty
    assert part.loglik != full.loglik and np.isfinite(part.loglik)


def test_time_varying_system_matches_constant_when_constant():
    n = 50
    m = K.AR1Noise().build([0.7, 1.0, 0.5, 0.0])
    y = K.simulate(m, n, np.random.default_rng(9))[0]
    mt = K.StateSpace(
        np.tile(m.Z, (n, 1, 1)),
        np.tile(m.H, (n, 1, 1)),
        np.tile(m.T, (n, 1, 1)),
        np.tile(m.Q, (n, 1, 1)),
        m.a1,
        m.P1,
        c=np.tile(m.c, (n, 1)),
    )
    assert abs(K.loglik(mt, y) - K.loglik(m, y)) < 1e-10
    with pytest.raises(ValueError):
        K.kalman_filter(mt, np.zeros(n + 5))


def test_simulation_smoother_has_smoothed_moments():
    m = K.AR1Noise().build([0.8, 0.6, 0.4, 0.0])
    y = K.simulate(m, 40, np.random.default_rng(10))[0]
    s = K.kalman_smoother(m, y)
    nsim = 1500
    d = K.simulation_smoother(m, y, nsim, np.random.default_rng(11))
    z = (d.mean(0)[:, 0] - s.a[:, 0]) / np.sqrt(s.V[:, 0, 0] / nsim)
    assert np.sqrt(np.mean(z**2)) < 1.3  # rms of ~N(0,1) z-scores
    assert abs(np.mean(d.var(0, ddof=1)[:, 0] / s.V[:, 0, 0]) - 1) < 0.06


def test_mle_recovers_parameters_and_innovations_are_white():
    th = np.array([1.0, 0.3])
    y = _sim_ll(th, 4000, 12)
    f = K.fit_mle(K.LocalLevel(), y)
    assert np.all(np.abs(f.theta - th) < 4 * f.se)
    z = K.kalman_filter(K.LocalLevel().build(f.theta), y).std_resid[1:, 0]
    assert K.ljung_box(z, 10)[1] > 0.005
    # misspecified (smoothing a level with the wrong model) is detected
    yar = K.simulate(K.AR1Noise().build([0.8, 0.5, 0.2, 0.0]), 1000, np.random.default_rng(13))[0]
    z2 = K.kalman_filter(K.LocalLevel().build([0.3, 0.5]), yar).std_resid[1:, 0]
    assert K.ljung_box(z2, 10)[1] < 1e-3


def test_ljung_box_matches_statsmodels_and_pacf_roundtrip():
    from statsmodels.stats.diagnostic import acorr_ljungbox

    x = np.random.default_rng(14).standard_normal(300)
    q, p = K.ljung_box(x, 8)
    r = acorr_ljungbox(x, lags=[8])
    assert abs(q - r["lb_stat"].iloc[0]) < 1e-9 and abs(p - r["lb_pvalue"].iloc[0]) < 1e-9
    phi = np.array([0.5, 0.2, -0.1])
    assert np.allclose(K.pacf_to_ar(K.ar_to_pacf(phi)), phi)
    assert np.all(np.abs(np.roots(np.r_[1, -K.pacf_to_ar(np.array([2.0, -1.0, 3.0]))])) < 1)


def test_kalman_input_validation():
    with pytest.raises(ValueError):
        K.StateSpace([[1.0]], [[-1.0]], [[1.0]], [[1.0]], [0.0], [[1.0]])  # negative variance
    m = K.LocalLevel().build([1.0, 1.0])
    with pytest.raises(ValueError):
        K.kalman_filter(m, np.zeros((10, 2)))
    with pytest.raises(ValueError):
        K.kalman_filter(m, np.array([1.0, np.inf, 2.0]))


# ----------------------------------------------------------------------------------------------- GARCH
@pytest.mark.parametrize(
    "kind,dist,th",
    [
        ("garch", "normal", dict(mu=0.05, omega=0.05, alpha=0.08, beta=0.9)),
        ("gjr", "t", dict(mu=0.05, omega=0.03, alpha=0.03, gamma=0.1, beta=0.9, nu=7.0)),
        ("egarch", "normal", dict(mu=0.05, omega=0.02, alpha=0.12, gamma=-0.08, beta=0.97)),
    ],
)
def test_garch_matches_arch_package(kind, dist, th):
    from arch import arch_model

    y, _ = G.simulate_garch(kind, th, 2500, np.random.default_rng(20), dist)
    mine = G.fit_garch(y, kind, dist)
    am = arch_model(
        y,
        mean="Constant",
        vol="EGARCH" if kind == "egarch" else "GARCH",
        p=1,
        o=0 if kind == "garch" else 1,
        q=1,
        dist=dist,
    )
    ar = am.fit(disp="off", cov_type="robust")
    # arch's backcast uses residuals at its own starting values, so loglik differs by ~1e-2 at most
    assert abs(mine.loglik - ar.loglikelihood) < 0.05
    assert np.all(np.abs(mine.theta - ar.params.values) < 0.1 * ar.std_err.values)
    assert np.allclose(mine.se_robust, ar.std_err.values, rtol=0.05)


def test_gjr_recursion_exact_against_loop():
    rng = np.random.default_rng(21)
    y = rng.standard_normal(200)
    p = dict(mu=0.0, omega=0.1, alpha=0.05, gamma=0.1, beta=0.8)
    s2 = G.conditional_variance("gjr", p, y)
    bc = G.backcast(y)
    ref = np.zeros(200)
    prev_e2, prev_neg, prev_s = bc, 0.5 * bc, bc
    for t in range(200):
        ref[t] = p["omega"] + p["alpha"] * prev_e2 + p["gamma"] * prev_neg + p["beta"] * prev_s
        prev_e2, prev_neg, prev_s = y[t] ** 2, y[t] ** 2 * (y[t] < 0), ref[t]
    assert np.allclose(s2, ref, rtol=1e-12)


def test_unconditional_variance_persistence_and_forecast_formulas():
    th = dict(mu=0.0, omega=0.04, alpha=0.03, gamma=0.1, beta=0.9)
    assert abs(G.persistence("gjr", th) - 0.98) < 1e-12
    assert abs(G.unconditional_variance("gjr", th) - 0.04 / 0.02) < 1e-12
    assert G.unconditional_variance("garch", dict(omega=0.1, alpha=0.1, beta=0.95)) == math.inf  # non-stationary
    thg = dict(mu=0.0, omega=0.02, alpha=0.12, gamma=-0.08, beta=0.9)
    # EGARCH: closed-form Gaussian mgf vs numerical integration; E[sigma2] vs a long simulation
    assert abs(G.egarch_mgf(0.7, 0.12, -0.08, "normal") - G.integrate_check_egarch_mgf(0.7, 0.12, -0.08)) < 1e-9
    _, s2 = G.simulate_garch("egarch", thg, 300000, np.random.default_rng(22), "normal")
    bm = s2[:300000].reshape(100, -1).mean(1)
    se = bm.std(ddof=1) / 10
    assert abs(s2.mean() - G.unconditional_variance("egarch", thg, "normal")) < 4 * se
    # EGARCH-t: variance does not exist
    assert G.unconditional_variance("egarch", dict(thg, nu=7.0), "t") == math.inf
    # multi-step forecasts: closed form vs Monte Carlo
    for kind, d, tht in (("gjr", "normal", th), ("egarch", "normal", thg)):
        cf = G.forecast_variance(kind, tht, d, 1.5, 12)
        mc = G.forecast_variance_sim(kind, tht, d, 1.5, 12, 200000, np.random.default_rng(23))
        assert np.max(np.abs(mc / cf - 1)) < 0.02  # MC se of a variance mean at 2e5 draws is ~0.5%
    # forecasts revert to the unconditional variance
    long = G.forecast_variance("gjr", th, "normal", 5.0, 2000)
    assert abs(long[-1] - 2.0) < 1e-6


def test_news_impact_curve_shapes():
    nic = G.news_impact_curve("garch", dict(omega=0.1, alpha=0.1, beta=0.8), np.array([-2.0, 2.0]), 1.0)
    assert abs(nic[0] - nic[1]) < 1e-12
    gj = G.news_impact_curve("gjr", dict(omega=0.1, alpha=0.02, gamma=0.2, beta=0.8), np.array([-2.0, 2.0]), 1.0)
    assert gj[0] > gj[1]
    eg = G.news_impact_curve("egarch", dict(omega=0.0, alpha=0.1, gamma=-0.1, beta=0.9), np.array([-2.0, 2.0]), 1.0)
    assert eg[0] > eg[1]


def test_garch_on_iid_gaussian_finds_no_arch_and_constraints_hold():
    alphas = []
    for s in range(12):
        y = 0.05 + np.random.default_rng(100 + s).standard_normal(1500)
        f = G.fit_garch(y, "garch", "normal", compute_se=False)
        alphas.append(f.params["alpha"])
        assert f.persistence < 1 and f.params["omega"] > 0 and f.params["beta"] >= 0
    # alpha-hat is >= 0 by construction; under iid noise it should be small (sampling sd ~ 1/sqrt(T) scale)
    assert np.median(alphas) < 0.05 and max(alphas) < 0.2


def test_garch_parameter_recovery_gjr_t():
    th = dict(mu=0.05, omega=0.03, alpha=0.03, gamma=0.1, beta=0.9, nu=7.0)
    y, _ = G.simulate_garch("gjr", th, 8000, np.random.default_rng(24), "t")
    f = G.fit_garch(y, "gjr", "t")
    names = f.names
    z = [(f.params[k] - th[k]) / f.se_robust[i] for i, k in enumerate(names)]
    assert np.max(np.abs(z)) < 4.0  # one seed: 4 sigma guard, coverage is measured in the benchmark
    assert abs(f.params["gamma"] - 0.1) < 4 * f.se_robust[names.index("gamma")]
    assert f.params["gamma"] / f.se_robust[names.index("gamma")] > 3  # leverage detected


def test_diebold_mariano_calibration_and_power_and_validation():
    rng = np.random.default_rng(25)
    stats_ = [G.diebold_mariano(rng.standard_normal(500), rng.standard_normal(500))[1] for _ in range(300)]
    assert abs(np.mean(stats_)) < 0.25 and 0.85 < np.std(stats_) < 1.15  # N(0,1) under the null
    d, st, p = G.diebold_mariano(rng.standard_normal(500) + 0.5, rng.standard_normal(500))
    assert d > 0 and p < 1e-3
    with pytest.raises(ValueError):
        G.fit_garch(np.zeros(50), "garch")
    with pytest.raises(ValueError):
        G.fit_garch(np.random.standard_normal(500), "nope")
    with pytest.raises(ValueError):
        G.fit_garch(np.r_[np.random.standard_normal(500), np.nan], "garch")


# ----------------------------------------------------------------------------------------------- Markov switching
P2 = np.array([[0.95, 0.05], [0.10, 0.90]])


def test_hamilton_filter_matches_statsmodels_and_smoother_normalised():
    import statsmodels.api as sm

    mu, s2 = np.array([-1.0, 1.0]), np.array([2.0, 0.5])
    y, s = R.simulate_ms(300, mu, s2, P2, np.random.default_rng(30))
    fh = R.hamilton_filter(y, mu, s2, P2)
    mod = sm.tsa.MarkovRegression(y, k_regimes=2, trend="c", switching_variance=True)
    p = [P2[0, 0], P2[1, 0], -1.0, 1.0, 2.0, 0.5]
    assert abs(fh["loglik"] - mod.loglike(p)) < 1e-8
    sm_ = R.kim_smoother(fh["filt"], fh["pred"], P2)
    rr = mod.smooth(p)
    assert np.abs(rr.smoothed_marginal_probabilities[:, 0] - sm_[:, 0]).max() < 1e-8
    assert np.allclose(sm_.sum(1), 1.0) and np.allclose(fh["filt"].sum(1), 1.0)
    # Viterbi: joint-MAP path has joint probability at least that of the simulated path
    vp = R.viterbi(y, mu, s2, P2)

    def logjoint(path):
        ld = R._log_dens(y, mu, s2)
        pi = R.ergodic_distribution(P2)
        return (
            math.log(pi[path[0]])
            + ld[0, path[0]]
            + sum(math.log(P2[path[t - 1], path[t]]) + ld[t, path[t]] for t in range(1, len(y)))
        )

    assert logjoint(vp) >= logjoint(s) - 1e-9


def test_three_regime_loglik_against_statsmodels():
    import statsmodels.api as sm

    P3 = np.array([[0.9, 0.06, 0.04], [0.05, 0.9, 0.05], [0.03, 0.07, 0.9]])
    mu, s2 = np.array([-2.0, 0.0, 2.5]), np.array([1.0, 0.6, 1.2])
    y, _ = R.simulate_ms(250, mu, s2, P3, np.random.default_rng(31))
    mod = sm.tsa.MarkovRegression(y, k_regimes=3, trend="c", switching_variance=True)
    pv = []
    for nm in mod.param_names:
        if nm.startswith("p["):
            pv.append(P3[int(nm[2]), int(nm[5])])
        elif nm.startswith("const"):
            pv.append(mu[int(nm[6])])
        else:
            pv.append(s2[int(nm[7])])
    assert abs(R.hamilton_filter(y, mu, s2, P3)["loglik"] - mod.loglike(pv)) < 1e-8


def test_nan_observations_skip_update_and_label_invariance():
    mu, s2 = np.array([-1.0, 1.0]), np.array([1.0, 1.0])
    y, _ = R.simulate_ms(100, mu, s2, P2, np.random.default_rng(32))
    y2 = y.copy()
    y2[40:45] = np.nan
    fh = R.hamilton_filter(y2, mu, s2, P2)
    assert np.all(fh["loglik_t"][40:45] == 0) and np.isfinite(fh["loglik"])
    assert np.allclose(fh["filt"][41], fh["pred"][41])
    perm = [1, 0]
    assert (
        abs(
            R.hamilton_filter(y, mu, s2, P2)["loglik"]
            - R.hamilton_filter(y, mu[perm], s2[perm], P2[np.ix_(perm, perm)])["loglik"]
        )
        < 1e-10
    )


def test_em_is_monotone_and_mle_not_worse_than_em():
    mu, s2 = np.array([-1.0, 1.0]), np.array([1.5, 0.6])
    y, _ = R.simulate_ms(400, mu, s2, P2, np.random.default_rng(33))
    floor = 1e-3 * np.var(y)
    m0, v0, P0 = R._init_params(y, 2, "both", np.random.default_rng(0), 0)
    lls = [R._em_run(y, m0, v0, P0, "both", floor, k, 0.0)[4] for k in (1, 2, 4, 8, 16)]
    assert np.all(np.diff(lls) >= -1e-9)
    em = R.fit_em(y, 2, "both")
    ml = R.fit_mle(y, 2, "both", start=em, se=False)
    assert ml.loglik >= em.loglik - 1e-8


def test_regime_recovery_ordering_durations_and_accuracy():
    mu, s2 = np.array([-1.5, 1.5]), np.array([1.0, 1.0])
    y, s = R.simulate_ms(800, mu, s2, P2, np.random.default_rng(34))
    f = R.fit_markov_switching(y, 2, "mean")
    assert np.all(np.diff(f.mu) > 0)  # label switching fixed by ordering
    assert np.all(np.abs(f.mu - mu) < 4 * np.array(f.se["mu"]))
    assert (
        abs(f.durations[0] - 1 / 0.05) / (1 / 0.05) < 0.5
    )  # expected durations 1/(1-p_kk); noisy with ~40 regime visits
    acc = np.mean(f.smooth.argmax(1) == s)
    fo = R.hamilton_filter(y, mu, s2, P2)
    acc_or = np.mean(R.kim_smoother(fo["filt"], fo["pred"], P2).argmax(1) == s)
    assert acc > acc_or - 0.03 and acc > 0.9
    assert np.allclose(R.expected_durations(P2), [20.0, 10.0]) and np.allclose(
        R.ergodic_distribution(P2), [2 / 3, 1 / 3]
    )


def test_weak_separation_degrades_accuracy_and_variance_switching_works():
    rng = np.random.default_rng(35)
    accs = {}
    for d in (0.5, 3.0):
        a = []
        for _ in range(5):
            y, s = R.simulate_ms(400, [-d / 2, d / 2], [1, 1], P2, rng)
            f = R.fit_em(y, 2, "mean", n_starts=3, seed=1)
            a.append(R.best_permutation_accuracy(s, f.smooth.argmax(1), 2)[0])
        accs[d] = np.mean(a)
    assert accs[3.0] > 0.9 and accs[0.5] < accs[3.0] - 0.1
    y, s = R.simulate_ms(600, [0.0, 0.0], [1.0, 6.0], P2, rng)
    f = R.fit_em(y, 2, "var", n_starts=3, seed=1)
    assert np.all(np.diff(f.sigma2) > 0) and np.mean(f.smooth.argmax(1) == s) > 0.8


def test_roc_auc_matches_sklearn_and_input_validation():
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(36)
    lab = rng.random(200) < 0.3
    sc = rng.standard_normal(200) + lab
    assert abs(R.roc_auc(sc, lab) - roc_auc_score(lab, sc)) < 1e-12
    with pytest.raises(ValueError):
        R.hamilton_filter(np.zeros(5), [0, 1], [1, 1], np.array([[0.5, 0.6], [0.5, 0.5]]))
    with pytest.raises(ValueError):
        R.hamilton_filter(np.zeros(5), [0, 1], [1, -1], P2)
    with pytest.raises(ValueError):
        R.fit_em(np.zeros(10), 2, "mean")


# ----------------------------------------------------------------------------------------------- unit roots
def _ar1(n, phi, rng):
    e = rng.standard_normal(n + 100)
    y = np.zeros(n + 100)
    for t in range(1, n + 100):
        y[t] = phi * y[t - 1] + e[t]
    return y[100:]


@pytest.mark.parametrize("reg", ["c", "ct"])
def test_adf_kpss_pp_match_statsmodels_and_arch(reg):
    from arch.unitroot import PhillipsPerron
    from statsmodels.tsa.stattools import adfuller
    from statsmodels.tsa.stattools import kpss as skpss

    rng = np.random.default_rng(40)
    for y in (np.cumsum(rng.standard_normal(250)), _ar1(250, 0.8, rng)):
        a, s = U.adf(y, reg), adfuller(y, regression=reg, autolag="AIC")
        assert abs(a.stat - s[0]) < 1e-9 and a.usedlag == s[2]
        assert abs(a.crit["5%"] - s[4]["5%"]) < 0.06  # Monte-Carlo (20000 draws) vs MacKinnon surface
        assert abs(a.pvalue - s[1]) < 0.02
        L = int(math.ceil(12 * (250 / 100) ** 0.25))
        assert abs(U.kpss(y, reg, lags=L).stat - skpss(y, regression=reg, nlags=L)[0]) < 1e-9
        assert abs(U.pp(y, reg, lags=L).stat - PhillipsPerron(y, lags=L, trend=reg).stat) < 1e-8


def test_adf_lag_selection_picks_up_augmentation_and_bic_not_larger():
    rng = np.random.default_rng(41)
    e = rng.standard_normal(600)
    x = np.zeros(600)
    for t in range(2, 600):  # stationary AR(2): diffs need lags
        x[t] = 0.5 * x[t - 1] + 0.3 * x[t - 2] + e[t]
    a_aic, a_bic = U.adf(x, "c", autolag="aic"), U.adf(x, "c", autolag="bic")
    assert a_aic.usedlag >= 1 and a_bic.usedlag <= a_aic.usedlag + 3
    assert a_aic.reject_5pct


def test_size_and_power_by_simulation():
    rng = np.random.default_rng(42)
    R_ = 200
    T = 200
    rej_rw = sum(U.adf(np.cumsum(rng.standard_normal(T)), "c").reject_5pct for _ in range(R_))
    rej_ar = sum(U.adf(_ar1(T, 0.9, rng), "c").reject_5pct for _ in range(R_))
    kp_rw = sum(U.kpss(np.cumsum(rng.standard_normal(T)), "c").reject_5pct for _ in range(R_))
    kp_ar = sum(U.kpss(_ar1(T, 0.5, rng), "c").reject_5pct for _ in range(R_))
    se = math.sqrt(0.05 * 0.95 / R_)
    assert (
        abs(rej_rw / R_ - 0.05) < 3.5 * se
    )  # ADF size under a random walk (AIC lag selection => mild distortion allowed)
    assert rej_ar / R_ > 0.5  # power against AR(0.9)
    # KPSS power against a random walk at T=200 with the long default bandwidth (16 lags) was measured at ~0.70: a long
    # Bartlett window absorbs part of the low-frequency variance. Require clear power above the 5% size only.
    assert kp_rw / R_ > 0.5
    assert (
        kp_ar / R_ < 0.05 + 4 * se + 0.05
    )  # KPSS size under a stationary AR(0.5): long-run variance estimation inflates it a little


def test_unitroot_input_validation():
    with pytest.raises(ValueError):
        U.adf(np.array([1.0, np.nan, 2.0] * 20), "c")
    with pytest.raises(ValueError):
        U.adf(np.arange(50.0), "bad")
    with pytest.raises(ValueError):
        U.kpss(np.arange(50.0), "n")
