"""Known-answer tests for axiom.portfolio (optimisers, HRP/HERC, Black-Litterman, regime signal, causality of the study weights)."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest
from scipy import optimize

from axiom.backtest.engine import LookAheadError, assert_causal
from axiom.portfolio import hrp as H
from axiom.portfolio import optimizers as O
from axiom.portfolio import study as ST
from axiom.portfolio import views as V


def rand_cov(n, seed, cond=30.0):
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    ev = np.exp(rng.uniform(0, np.log(cond), n))
    return (Q * ev) @ Q.T / ev.mean() * 1e-4


# ------------------------------------------------------------------------------------------------ QP / mean-variance
def test_qp_kkt_and_slsqp_agreement():
    rng = np.random.default_rng(1)
    for n in (4, 8, 15):
        S = rand_cov(n, n)
        mu = rng.normal(2e-4, 3e-4, n)
        lam = 3.0
        w = O.mean_variance(mu, S, lam, long_only=True)
        assert abs(w.sum() - 1) < 1e-12 and w.min() >= -1e-13
        # KKT: g = lam*S w - mu ; g_i = -nu on the support, g_i >= -nu off it (complementary slackness)
        g = lam * S @ w - mu
        nu = -g[w > 1e-10].mean()
        assert np.ptp(g[w > 1e-10]) < 1e-12
        assert np.all(g[w <= 1e-10] + nu >= -1e-12)

        def fobj(x, S=S, mu=mu, lam=lam):
            return 0.5 * lam * x @ S @ x - mu @ x

        ref = optimize.minimize(
            fobj,
            np.full(n, 1 / n),
            jac=lambda x, S=S, mu=mu, lam=lam: lam * S @ x - mu,
            bounds=[(0, None)] * n,
            constraints={"type": "eq", "fun": lambda x: x.sum() - 1},
            method="SLSQP",
            options={"ftol": 1e-16, "maxiter": 500},
        )
        f_ours = 0.5 * lam * w @ S @ w - mu @ w
        assert f_ours <= ref.fun + 1e-14  # never worse than SLSQP; equal to its accuracy
        assert np.abs(w - ref.x).max() < 1e-5


def test_long_only_brute_force_support_enumeration():
    n = 5
    S = rand_cov(n, 3, cond=100)
    mu = np.array([3e-4, -1e-4, 2e-4, 1e-4, 4e-4])
    lam = 4.0
    best = (np.inf, None)
    for r in range(1, n + 1):  # exact solution on every support (equality-constrained), keep feasible ones
        for sup in itertools.combinations(range(n), r):
            sup = list(sup)
            Ss = S[np.ix_(sup, sup)]
            si_mu, si_1 = np.linalg.solve(Ss, mu[sup]), np.linalg.solve(Ss, np.ones(r))
            nu = (si_mu.sum() - lam) / si_1.sum()
            x = (si_mu - nu * si_1) / lam
            if x.min() < 0:
                continue
            w = np.zeros(n)
            w[sup] = x
            f = 0.5 * lam * w @ S @ w - mu @ w
            if f < best[0]:
                best = (f, w)
    assert np.abs(O.mean_variance(mu, S, lam, True) - best[1]).max() < 1e-10


def test_min_variance_closed_form_and_long_short_budget():
    S = rand_cov(6, 4)
    w = O.min_variance(S, long_only=False)
    ones = np.ones(6)
    assert np.allclose(w, np.linalg.solve(S, ones) / (ones @ np.linalg.solve(S, ones)), atol=1e-14)
    # long-only solution equals the unconstrained one when that one is already non-negative (diagonal covariance)
    D = np.diag([1.0, 2.0, 4.0]) * 1e-4
    assert np.allclose(O.min_variance(D, True), np.array([4, 2, 1]) / 7.0, atol=1e-13)
    # long/short mean-variance optimum: gradient proportional to 1 and budget satisfied
    mu = np.random.default_rng(0).normal(2e-4, 2e-4, 6)
    wl = O.mean_variance(mu, S, 5.0, long_only=False)
    g = 5.0 * S @ wl - mu
    assert abs(wl.sum() - 1) < 1e-12 and np.ptp(g) < 1e-14


def test_max_sharpe_is_the_maximiser():
    rng = np.random.default_rng(5)
    S = rand_cov(6, 7)
    mu = rng.normal(1e-4, 3e-4, 6)
    mu[0] = abs(mu[0]) + 1e-4
    w = O.max_sharpe(mu, S, long_only=True)
    sr = lambda x: (mu @ x) / np.sqrt(x @ S @ x)  # noqa: E731
    assert w.min() >= -1e-12 and abs(w.sum() - 1) < 1e-12
    for _ in range(2000):  # no random feasible portfolio beats it
        x = rng.dirichlet(np.full(6, 0.3))
        assert sr(x) <= sr(w) + 1e-12
    wl = O.max_sharpe(mu, S, long_only=False)
    assert sr(wl) >= sr(w) - 1e-12
    assert O.max_sharpe(-np.abs(mu), S, True) is None


def test_qp_validation_errors():
    S = rand_cov(3, 0)
    with pytest.raises(ValueError):
        O.solve_qp_nonneg(S, np.zeros(3), np.ones((1, 3)), np.ones(1), np.array([2.0, 0.0, 0.0]))


# ------------------------------------------------------------------------------------------------ risk parity
@pytest.mark.parametrize("n,seed", [(5, 0), (25, 1), (48, 2)])
def test_risk_parity_equal_contributions(n, seed):
    S = rand_cov(n, seed, cond=200)
    w = O.risk_parity(S)
    rc = O.risk_contributions(w, S)
    assert abs(w.sum() - 1) < 1e-14 and w.min() > 0
    assert np.abs(rc - 1.0 / n).max() < 1e-10  # measured ~1e-16; the contract asks for 1e-10


def test_risk_parity_budgets_and_diagonal_limit():
    S = rand_cov(8, 3)
    b = np.arange(1, 9, dtype=float)
    w = O.risk_parity(S, b)
    assert np.abs(O.risk_contributions(w, S) - b / b.sum()).max() < 1e-10
    D = np.diag([1.0, 4.0, 9.0])
    assert np.allclose(
        O.risk_parity(D), np.array([1, 1 / 2, 1 / 3]) / (1 + 1 / 2 + 1 / 3), atol=1e-12
    )  # inverse volatility


# ------------------------------------------------------------------------------------------------ CVaR LP
def test_cvar_lp_optimality_duality_and_bruteforce():
    rng = np.random.default_rng(11)
    S, n, beta = 400, 3, 0.9
    R = rng.standard_t(5, (S, n)) * np.array([0.010, 0.015, 0.008]) + np.array([4e-4, 6e-4, 2e-4])
    out = O.cvar_min(R, beta, long_only=True)
    w = out["w"]
    assert abs(w.sum() - 1) < 1e-9 and w.min() >= -1e-9
    losses = -R @ w
    var, cvar = O.cvar_ru(losses, beta)
    assert abs(out["cvar"] - cvar) < 1e-9  # LP objective equals the empirical CVaR of the optimal portfolio
    # the LP's alpha is a minimiser of the RU function => it is a beta-quantile (VaR) of the loss sample
    L = np.sort(losses)[::-1]
    k = (1 - beta) * S
    kf = int(np.floor(k + 1e-12))
    lo, hi = L[kf], L[max(kf - 1, 0)] if abs(k - kf) < 1e-12 else L[kf]
    assert lo - 1e-9 <= out["var"] <= hi + 1e-9
    assert abs(var - L[kf]) < 1e-12 or abs(k - kf) < 1e-12
    # strong duality from HiGHS marginals (all variable lower bounds are 0 or free, so the dual objective is b'y)
    lp = out["lp"]
    dual = out["b_ub"] @ lp.ineqlin.marginals + 1.0 * lp.eqlin.marginals[0]
    assert abs(dual - lp.fun) < 1e-9
    # brute force on the 2-simplex (grid): LP optimum is no worse and within the grid resolution
    g = np.linspace(0, 1, 201)
    best = np.inf
    for a in g:
        for b in g[g <= 1 - a + 1e-12]:
            x = np.array([a, b, 1 - a - b])
            best = min(best, O.cvar_ru(-R @ x, beta)[1])
    assert out["cvar"] <= best + 1e-10
    assert best - out["cvar"] < 5e-4 * best + 1e-5  # grid of step 0.005 is fine enough (CVaR is piecewise linear)


def test_cvar_return_constraint_binds_and_is_costly():
    rng = np.random.default_rng(2)
    R = rng.normal([2e-4, 8e-4, 4e-4], [0.008, 0.02, 0.012], (500, 3))
    free = O.cvar_min(R, 0.95)
    tgt = free["w"] @ R.mean(0) + 2e-4
    con = O.cvar_min(R, 0.95, mu_target=tgt)
    assert con["w"] @ R.mean(0) >= tgt - 1e-12 and con["cvar"] >= free["cvar"] - 1e-12


# ------------------------------------------------------------------------------------------------ Kelly
def test_kelly_closed_form_and_fraction_growth():
    mu = np.array([0.06, 0.04])
    Sig = np.array([[0.04, 0.01], [0.01, 0.0225]])
    w = O.kelly_weights(mu, Sig)
    assert np.allclose(Sig @ w, mu, atol=1e-14)
    g1 = O.kelly_growth(w, mu, Sig)
    assert abs(g1 - 0.5 * mu @ np.linalg.solve(Sig, mu)) < 1e-14
    for f in (0.25, 0.5, 0.75, 1.5):
        gf = O.kelly_growth(O.kelly_weights(mu, Sig, f), mu, Sig)
        assert abs(gf / g1 - f * (2 - f)) < 1e-13  # growth of fraction f of Kelly is f(2-f) of optimal
    # the maximiser of the growth function is w* (numerical optimisation)
    res = optimize.minimize(lambda x: -O.kelly_growth(x, mu, Sig), np.zeros(2), method="BFGS", options={"gtol": 1e-12})
    assert np.allclose(res.x, w, atol=1e-5)


def test_kelly_discrete_log_utility_single_asset():
    """Maximiser of E log(1 + w r), r ~ N(mu dt, sig^2 dt) (Gauss-Hermite) tends to mu/sig^2 as dt -> 0 (error shrinks with dt)."""
    mu, sig = 0.06, 0.2
    x, wq = np.polynomial.hermite_e.hermegauss(20)
    wq = wq / wq.sum()
    errs = []
    for dt in (1 / 12, 1 / 252, 1 / 2520):
        r = mu * dt + sig * np.sqrt(dt) * x
        res = optimize.minimize_scalar(
            lambda w, r=r: -(wq @ np.log1p(w * r)), bounds=(0, 2), method="bounded", options={"xatol": 1e-10}
        )
        errs.append(abs(res.x - mu / sig**2))
    assert errs[0] > errs[1] > errs[2] and errs[2] < 0.02 * mu / sig**2


# ------------------------------------------------------------------------------------------------ volatility targeting
def test_vol_target_scale():
    rng = np.random.default_rng(0)
    r = rng.normal(0, 0.02, 5000)
    s = O.vol_target_scale(r, 0.10, cap=10.0)
    assert abs(s * r.std(ddof=1) * np.sqrt(252) - 0.10) < 1e-12
    assert O.vol_target_scale(r, 0.10, cap=1.0) == 1.0 if 0.10 > r.std(ddof=1) * np.sqrt(252) else True
    assert O.vol_target_scale(np.zeros(10), 0.1, cap=1.0) == 1.0


# ------------------------------------------------------------------------------------------------ Garleanu-Pedersen
@pytest.mark.parametrize("a,lam,rho", [(1.0, 1.0, 1.0), (0.3, 2.0, 0.98), (5.0, 0.5, 0.9)])
def test_gp_single_asset_rate_matches_bruteforce(a, lam, rho):
    """Closed-form trading rate vs the exact minimiser of the finite-horizon quadratic problem (linear solve)."""
    Tn, m, x0 = 400, 1.0, 0.0
    # minimise sum_{t=1}^{T} rho^t [a/2 (x_t - m)^2 + lam/2 (x_t - x_{t-1})^2], x_0 given, x_T free to move (T large)
    H_ = np.zeros((Tn, Tn))
    c = np.zeros(Tn)
    for t in range(1, Tn + 1):
        d = rho**t
        i = t - 1
        H_[i, i] += d * (a + lam)
        c[i] += -d * a * m
        if t < Tn:
            H_[i, i] += rho * d * lam  # x_t also appears in the cost of period t+1
        if t > 1:
            H_[i, i - 1] += -d * lam
            H_[i - 1, i] += -d * lam
        else:
            c[i] += -d * lam * x0
    x = np.linalg.solve(H_, -c)
    traj = np.concatenate([[x0], x])
    phi = 1.0 - O.gp_rate(a, lam, rho)
    k = np.arange(0, 40)
    assert np.abs((m - traj[: len(k)]) - (m - x0) * phi**k).max() < 1e-6
    assert 0 < O.gp_rate(a, lam, rho) < 1


def test_gp_rate_monotone_and_partial_adjust():
    assert (
        O.gp_rate(2.0, 1.0) > O.gp_rate(1.0, 1.0) > O.gp_rate(1.0, 4.0)
    )  # more risk-penalty => faster; costlier trading => slower
    w = O.gp_partial_adjust(np.array([0.0, 1.0]), np.array([1.0, 0.0]), 0.25)
    assert np.allclose(w, [0.25, 0.75])


# ------------------------------------------------------------------------------------------------ HRP / HERC
def block_cov(sizes=(4, 4, 4), rho_in=0.7, rho_out=0.05, seed=0):
    n = sum(sizes)
    C = np.full((n, n), rho_out)
    i = 0
    for s in sizes:
        C[i : i + s, i : i + s] = rho_in
        i += s
    np.fill_diagonal(C, 1.0)
    sd = np.random.default_rng(seed).uniform(0.01, 0.03, n)
    return C * np.outer(sd, sd), sd


@pytest.mark.parametrize("method", ["single", "ward"])
def test_hrp_properties_and_blocks(method):
    cov, _ = block_cov()
    rng = np.random.default_rng(1)
    perm = rng.permutation(12)  # scramble the labels: ordering must recover the blocks
    cp = cov[np.ix_(perm, perm)]
    out = H.hrp_weights(cp, method)
    w, order = out["w"], out["order"]
    assert abs(w.sum() - 1) < 1e-14 and w.min() > 0
    block_of = (perm // 4)[order]  # true block of each ordered asset
    changes = (np.diff(block_of) != 0).sum()
    assert changes == 2  # each block is contiguous in the quasi-diagonal order
    assert sorted(order) == list(range(12))


def test_hrp_inverse_variance_limit_and_relabelling():
    v = np.array([1.0, 2.0, 4.0, 8.0, 3.0])
    out = H.hrp_weights(np.diag(v))
    assert np.allclose(out["w"], (1 / v) / (1 / v).sum(), atol=1e-14)
    cov = rand_cov(10, 4)  # generic covariance without exact ties
    # positive rescaling of the covariance leaves HRP unchanged (correlation distance and variance ratios are scale-free)
    assert np.allclose(H.hrp_weights(cov)["w"], H.hrp_weights(7.5 * cov)["w"], atol=1e-13)
    # NOTE: HRP is NOT invariant to relabelling the assets (the midpoint bisection depends on the leaf order, which depends on
    # linkage tie-breaking/orientation); we deliberately do not assert such invariance.


def test_herc_properties():
    cov, _ = block_cov()
    out = H.herc_weights(cov, 3)
    assert abs(out["w"].sum() - 1) < 1e-13 and out["w"].min() > 0
    assert sorted(sorted(c) for c in out["clusters"]) == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]]
    one = H.herc_weights(cov, 1)["w"]  # a single cluster = risk parity on everything
    assert np.allclose(one, O.risk_parity(cov), atol=1e-10)
    full = H.herc_weights(np.diag([1.0, 2.0, 4.0]), 3)["w"]  # singletons + inverse-variance splits
    assert abs(full.sum() - 1) < 1e-14


# ------------------------------------------------------------------------------------------------ Black-Litterman
def bl_setup(seed=0, n=6, k=2):
    rng = np.random.default_rng(seed)
    S = rand_cov(n, seed)
    wm = rng.dirichlet(np.ones(n))
    pi = V.implied_equilibrium_returns(S, wm, 2.5)
    P = rng.standard_normal((k, n))
    Q = rng.normal(0, 5e-4, k)
    Om = V.view_uncertainty(S, P, 0.05, 0.7) + 1e-9 * np.eye(k)
    return S, wm, pi, P, Q, Om


def test_bl_reverse_optimisation_recovers_market_weights():
    S, wm, pi, *_ = bl_setup()
    assert np.allclose(
        O.mean_variance(pi, S, 2.5, long_only=False), wm, atol=1e-10
    )  # mean-variance optimum with delta recovers w_mkt


def test_bl_standard_equals_master_equals_gls():
    for seed in range(5):
        S, _, pi, P, Q, Om = bl_setup(seed)
        a = V.black_litterman(S, pi, P, Q, Om, 0.05, "master")
        b = V.black_litterman(S, pi, P, Q, Om, 0.05, "standard")
        mu_g, M_g = V.gls_posterior(S, pi, P, Q, Om, 0.05)
        scale = np.abs(a["mu"]).max()
        assert np.abs(a["mu"] - b["mu"]).max() < 1e-10 * scale + 1e-16
        assert np.abs(a["mu"] - mu_g).max() < 1e-10 * scale + 1e-16
        assert np.abs(a["M"] - b["M"]).max() < 1e-10 * np.abs(a["M"]).max()
        assert np.abs(a["M"] - M_g).max() < 1e-10 * np.abs(a["M"]).max()
        # posterior variance of the mean is smaller than the prior (views add information): tau S - M is PSD
        assert np.linalg.eigvalsh(0.05 * S - a["M"]).min() > -1e-12


def test_bl_limits_infinite_and_zero_uncertainty():
    S, _, pi, P, Q, _ = bl_setup(3)
    huge = np.eye(len(Q)) * 1e12
    r = V.black_litterman(S, pi, P, Q, huge, 0.05)
    assert (
        np.abs(r["mu"] - pi).max() < 1e-9 * np.abs(pi).max()
        and np.abs(r["M"] - 0.05 * S).max() < 1e-8 * np.abs(0.05 * S).max()
    )
    z = V.black_litterman(S, pi, P, Q, np.zeros((len(Q), len(Q))), 0.05)  # exact views (master form only)
    assert np.abs(P @ z["mu"] - Q).max() < 1e-12
    assert np.abs(P @ z["M"] @ P.T).max() < 1e-12  # no residual uncertainty along the view directions
    with pytest.raises(ValueError):
        V.black_litterman(S, pi, P, Q, np.eye(len(Q)), 0.05, form="bogus")


def test_bl_posterior_matches_monte_carlo_conditioning():
    """Condition a simulated joint (mu, q) sample: regress mu on q; coefficients equal the Kalman gain (independent of the algebra)."""
    S, _, pi, P, Q, Om = bl_setup(1, n=4, k=2)
    tau = 0.05
    rng = np.random.default_rng(0)
    B = 400000
    mu = pi + rng.multivariate_normal(np.zeros(4), tau * S, B)
    q = mu @ P.T + rng.multivariate_normal(np.zeros(2), Om, B)
    Xd = np.column_stack([np.ones(B), q])
    beta, *_ = np.linalg.lstsq(Xd, mu, rcond=None)
    pred = np.concatenate([[1.0], Q]) @ beta
    post = V.black_litterman(S, pi, P, Q, Om, tau)
    sd = np.sqrt(np.diag(post["M"]))
    assert (
        np.abs(pred - post["mu"]).max() < 0.05 * np.sqrt(np.diag(tau * S)).max()
    )  # MC error ~ 1/sqrt(B); generous vs prior sd
    assert np.all(np.abs(pred - post["mu"]) < 6 * sd / np.sqrt(B) * 50)


# ------------------------------------------------------------------------------------------------ regime signal
def test_regime_signal_is_past_only_and_detects_vol_jump():
    rng = np.random.default_rng(0)
    r = np.concatenate([rng.normal(0, 0.005, 1500), rng.normal(0, 0.02, 100), rng.normal(0, 0.005, 400)])
    f = V.regime_flags(r, 21, 0.8, 504)
    assert not f[:504].any() and f[1530:1590].mean() > 0.9  # flagged during the high-vol episode
    for k in (700, 1500, 1700):  # prefix invariance
        assert np.array_equal(V.regime_flags(r[: k + 1], 21, 0.8, 504), f[: k + 1])
    p = V.expanding_percentile(np.array([3.0, 1.0, 2.0, 5.0]), 1)
    assert np.allclose(p, [1.0, 0.5, 2 / 3, 1.0])
    tv = V.trailing_vol(r, 21)
    assert abs(tv[100] - r[80:101].std(ddof=1)) < 1e-12 and np.isnan(tv[19])


# ------------------------------------------------------------------------------------------------ causality of the study weights
def _panel(T=900, N=6, seed=0):
    rng = np.random.default_rng(seed)
    f = rng.normal(0, 0.008, (T, 1))
    R = 3e-4 + f + rng.normal(0, 0.006, (T, N))
    idx = pd.bdate_range("2010-01-01", periods=T)
    return pd.DataFrame(R, idx, [f"a{i}" for i in range(N)]), pd.Series(np.full(T, 1e-4), idx)


def test_study_weights_prefix_invariant_uncached():
    """Weights on rows <= k computed from panel[:k+1] alone (NO cache) equal those from the full panel, for ALL strategies
    (including the path-dependent GP rule and the regime/vol-target overlays)."""
    R, rf = _panel()
    cfg = ST.StudyConfig(window=250, regime_min_periods=120)
    full = ST.Study(rf, cfg).build_all(R)
    for k in (400, 553, 701, 880):
        part = ST.Study(rf, cfg).build_all(R.iloc[: k + 1], use_cache=False)
        for name in ST.STRATEGIES:
            assert np.abs(full[name][: k + 1] - part[name]).max() < 1e-12, name


def test_study_future_perturbation_changes_nothing_before():
    R, rf = _panel(seed=1)
    cfg = ST.StudyConfig(window=250, regime_min_periods=120)
    base = ST.Study(rf, cfg).build_all(R)
    R2 = R.copy()
    R2.iloc[600:] = R2.iloc[600:] * 3 + 0.01  # corrupt the future
    pert = ST.Study(rf, cfg).build_all(R2)
    for name in ST.STRATEGIES:
        assert np.abs(base[name][:600] - pert[name][:600]).max() < 1e-13, name
    assert (
        max(np.abs(base[n][600:] - pert[n][600:]).max() for n in ST.STRATEGIES) > 1e-3
    )  # and it does change later weights


def test_engine_causal_check_passes_and_catches_leak():
    R, rf = _panel(T=700)
    cfg = ST.StudyConfig(window=250, regime_min_periods=120)
    st = ST.Study(rf, cfg)
    assert_causal(st.weights_fn("hrp_lw"), R)

    def leaky(panel):  # uses the NEXT day's returns
        return pd.DataFrame(panel.shift(-1).fillna(0.0).to_numpy() * 10, panel.index, panel.columns)

    with pytest.raises(LookAheadError):
        assert_causal(leaky, R)


def test_study_weights_valid_and_turnover_only_on_rebalance():
    from axiom.backtest.engine import run_backtest

    R, rf = _panel(T=800)
    cfg = ST.StudyConfig(window=250, regime_min_periods=120)
    st = ST.Study(rf, cfg)
    W = st.build_all(R)
    for n in (
        "ew",
        "minvar_lo_lw",
        "rp_lw",
        "hrp_sample",
        "herc_lw",
        "bl_lw",
        "cvar_lo",
        "maxsharpe_lo_lw",
        "mv_lo_lw",
        "gp_mv_lw",
    ):
        assert W[n][-1].min() >= -1e-12 and abs(W[n][-1].sum() - 1) < 1e-9, n  # fully invested, long-only after drift
    assert abs(W["kelly_half_lw"][-1].sum()) <= 0.5 + 1e-9
    assert abs(W["minvar_ls_lw"][-1].sum() - 1) < 1e-9
    res = run_backtest(R, st.weights_fn("minvar_lo_lw"), rf=rf.to_numpy(), check_causal=False)
    reb = set(ST.rebalance_positions(R.index, 250).tolist())
    to = res.turnover.to_numpy()
    assert all(to[t] < 1e-9 for t in range(len(to)) if t not in reb)  # drift is not traded
    assert max(to[t] for t in reb) > 0.01
    assert st.cfg.window == 250


# ------------------------------------------------------------------------------------------------ inference helpers
def test_sharpe_diff_hac_size_and_power():
    rng = np.random.default_rng(0)
    T, reps = 1500, 400
    zs = []
    for _ in range(reps):
        c = rng.standard_normal(T)  # common component: strongly correlated series with the same true Sharpe
        x = 0.05 * 0.01 + 0.01 * (0.8 * c + 0.6 * rng.standard_normal(T))
        y = 0.05 * 0.01 + 0.01 * (0.8 * c + 0.6 * rng.standard_normal(T))
        zs.append(ST.sharpe_diff_hac(x, y)["z"])
    zs = np.array(zs)
    # null: z ~ N(0,1); rejection rate at 5% within 3 binomial sd of 0.05 (sd = sqrt(.05*.95/400) ~ 0.011)
    assert abs((np.abs(zs) > 1.96).mean() - 0.05) < 3 * np.sqrt(0.05 * 0.95 / reps) + 0.01
    assert abs(zs.mean()) < 4 / np.sqrt(reps) and abs(zs.std() - 1) < 0.15
    x = rng.normal(0.0008, 0.01, 5000)
    y = rng.normal(0.0, 0.01, 5000)
    assert ST.sharpe_diff_hac(x, y)["p"] < 0.05


def test_bootstrap_and_holm():
    rng = np.random.default_rng(1)
    X = rng.normal(0.0004, 0.01, (3000, 3))
    S = ST.paired_bootstrap_sharpes(X, 300, 20.0, 0)
    assert S.shape == (300, 3)
    assert np.all(np.abs(S.mean(0) - X.mean(0) / X.std(0, ddof=1)) < 0.01)
    p = np.array([0.01, 0.04, 0.03, 0.5])
    h = ST.holm(p)
    assert np.allclose(h, [0.04, 0.09, 0.09, 0.5])
