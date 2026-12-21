"""Deep tests for causal inference, panel diagnostics, growth/open-economy macro, and market design."""
from __future__ import annotations

import numpy as np
import pytest

from axiom.econometrics import causal
from axiom.econometrics import diagnostics_panel as dp
from axiom.games import market_design as md
from axiom.macro import growth_and_open as go


def test_diff_in_diff_recovers_att():
    rng = np.random.default_rng(1)
    n_u, n_t = 60, 2
    unit = np.repeat(np.arange(n_u), n_t)
    post = np.tile([0.0, 1.0], n_u)
    treated = (unit >= n_u // 2).astype(float)
    fe = rng.normal(0.0, 1.0, n_u)[unit]
    y = 2.0 + fe + 1.5 * post + 3.0 * (treated * post) + rng.normal(0.0, 0.3, n_u * n_t)
    out = causal.diff_in_diff(y, treated, post, clusters=unit)
    assert out["att"] == pytest.approx(3.0, abs=0.25)
    assert out["p_value"] < 1e-8
    assert out["ci"][0] < 3.0 < out["ci"][1]


def test_callaway_santanna_and_sun_abraham_staggered():
    rng = np.random.default_rng(2)
    n_u, T = 90, 6
    units = np.repeat(np.arange(n_u), T)
    times = np.tile(np.arange(1, T + 1), n_u)
    # 30 never treated, 30 cohort g=3, 30 cohort g=5
    u_cohort = np.array([0] * 30 + [3] * 30 + [5] * 30, dtype=float)
    cohort = u_cohort[units]
    fe = rng.normal(0, 1.0, n_u)[units]
    tau = np.where((cohort > 0) & (times >= cohort), 2.5, 0.0)
    y = fe + 0.5 * times + tau + rng.normal(0, 0.25, n_u * T)

    cs = causal.callaway_santanna(y, units, times, cohort, control_group="never_treated")
    assert cs["att_simple"] == pytest.approx(2.5, abs=0.25)
    assert cs["event_study"][-1] == pytest.approx(0.0, abs=0.25)

    sa = causal.sun_abraham(y, units, times, cohort, ref_rel=-1)
    assert sa["event_study"][0] == pytest.approx(2.5, abs=0.25)
    assert sa["event_study"][1] == pytest.approx(2.5, abs=0.25)


def test_sharp_rdd_and_mccrary():
    rng = np.random.default_rng(3)
    n = 1500
    x = rng.uniform(-1.0, 1.0, n)
    y = 1.0 + 2.0 * x + 0.5 * x**2 + 3.5 * (x >= 0.0) + rng.normal(0.0, 0.3, n)
    bw = causal.ik_bandwidth(y, x, cutoff=0.0)
    assert bw > 0
    out = causal.sharp_rdd(y, x, cutoff=0.0, bandwidth=bw)
    assert out["tau"] == pytest.approx(3.5, abs=0.2)
    assert out["p_value"] < 1e-10

    mc = causal.mccrary_density_test(x, cutoff=0.0, n_bins=20)
    assert mc["p_value"] > 0.05


def test_synthetic_control_recovers_weights_and_gap():
    rng = np.random.default_rng(4)
    T, J, T0 = 40, 5, 25
    Yd = rng.normal(10.0, 2.0, (T, J)) + np.linspace(0, 3, T)[:, None]
    w_true = np.array([0.4, 0.0, 0.6, 0.0, 0.0])
    yt = Yd @ w_true
    yt[T0:] += 4.0
    sc = causal.synthetic_control(yt, Yd, pre_periods=T0, placebo_test=True)
    assert np.allclose(sc["weights"], w_true, atol=1e-3)
    assert sc["pre_rmspe"] < 1e-3
    assert sc["att_post"] == pytest.approx(4.0, abs=1e-3)
    assert sc["placebo_p_value"] <= 0.25


def test_panel_fe_re_hausman_and_clustered_driscoll_kraay():
    rng = np.random.default_rng(5)
    G, T = 40, 12
    n = G * T
    entity = np.repeat(np.arange(G), T)
    time = np.tile(np.arange(T), G)
    alpha = rng.normal(0, 2.0, G)
    # Correlate x with entity fixed effect so RE is inconsistent and Hausman rejects
    x = 0.8 * alpha[entity] + rng.normal(0, 1.0, n)
    y = alpha[entity] + 1.5 * x + rng.normal(0, 0.5, n)

    res = dp.panel_fe_re(y, x, entity)
    assert res["fe_params"][0] == pytest.approx(1.5, abs=0.1)
    assert res["hausman_p_value"] < 1e-4

    X = np.column_stack([np.ones(n), x])
    c1 = dp.clustered_se(X, y, entity)
    c2 = dp.clustered_se(X, y, entity, time)
    dk = dp.driscoll_kraay_se(X, y, time)
    assert np.all(np.isfinite(c1["se"])) and np.all(c1["se"] > 0)
    assert np.all(np.isfinite(c2["se"])) and np.all(c2["se"] >= 0)
    assert np.all(np.isfinite(dk["se"])) and np.all(dk["se"] > 0)


def test_structural_breaks_quantile_reg_clark_west_mcs():
    rng = np.random.default_rng(6)
    n = 80
    x = np.ones((n, 1))
    y = np.concatenate([rng.normal(0.0, 0.2, 40), rng.normal(3.0, 0.2, 40)])
    aw = dp.andrews_sup_wald(y, x, trim=0.15)
    assert abs(aw["break_index"] - 40) <= 1
    assert aw["sup_wald"] > 100.0

    bp = dp.bai_perron_breaks(y, x, max_breaks=2, min_seg=12)
    assert bp["n_breaks"] == 1
    assert abs(bp["breaks"][0] - 40) <= 1

    # Quantile regression recovers conditional median
    xq = rng.uniform(-2, 2, 200)
    yq = 1.0 + 2.0 * xq + rng.laplace(0, 0.3, 200)
    qr = dp.quantile_regression(np.column_stack([np.ones(200), xq]), yq, tau=0.5)
    assert np.allclose(qr["params"], [1.0, 2.0], atol=0.15)

    # Clark-West detects clearly better nested model
    yv = rng.normal(0, 1, 300)
    f_small = np.zeros(300)
    f_large = 0.8 * yv + rng.normal(0, 0.2, 300)
    cw = dp.clark_west_test(yv, f_small, f_large)
    assert cw["p_value"] < 1e-6

    # MCS excludes clearly dominated model
    losses = np.column_stack(
        [
            rng.uniform(0.1, 0.3, 120),
            rng.uniform(0.1, 0.3, 120),
            rng.uniform(2.0, 2.5, 120),
        ]
    )
    mcs = dp.model_confidence_set(losses, alpha=0.05, n_boot=300, seed=0)
    assert 2 not in mcs["included"]
    assert 0 in mcs["included"] and 1 in mcs["included"]


def test_macro_growth_open_economy_and_filters():
    ss = go.rck_steady_state()
    assert ss["k_star"] < ss["k_gold"]
    assert np.any(ss["eigenvalues"].real < 0) and np.any(ss["eigenvalues"].real > 0)
    sp = go.rck_saddle_path(0.6 * ss["k_star"], T=60.0)
    assert sp["k"][-1] > sp["k"][0]
    assert sp["k"][-1] == pytest.approx(ss["k_star"], rel=0.1)

    islm = go.is_lm_equilibrium(A0=100.0, b=10.0, M_over_P=50.0, k=0.5, h=5.0, mpc=0.8)
    assert islm["fiscal_multiplier"] > 0 and islm["monetary_multiplier"] > 0

    mf_fl = go.mundell_fleming(A0=100, b=10, M_over_P=50, k=0.5, h=5, nx_e=2, r_world=3, regime="floating")
    mf_fx = go.mundell_fleming(A0=100, b=10, M_over_P=50, k=0.5, h=5, nx_e=2, r_world=3, regime="fixed")
    assert mf_fl["r"] == 3.0 and mf_fx["e"] == 0.0

    db = go.dornbusch_overshoot(0.05)
    assert db["overshoot_ratio"] > 1.0
    assert db["de_impact"] > db["de_long"]
    assert db["e_path"][-1] == pytest.approx(db["de_long"], abs=1e-2)

    rng = np.random.default_rng(7)
    t = np.arange(100, dtype=float)
    y = 0.2 * t + np.sin(2 * np.pi * t / 20.0) + rng.normal(0, 0.1, 100)
    tr_hp, cy_hp = go.hp_filter(y, lamb=1600.0)
    assert np.allclose(tr_hp + cy_hp, y, atol=1e-10)
    tr_h, cy_h = go.hamilton_filter(y, h=8, p=4)
    assert np.all(np.isnan(tr_h[:11]))
    assert np.allclose(tr_h[11:] + cy_h[11:], y[11:], atol=1e-10)


def test_market_design_vcg_gale_shapley_arrow_debreu():
    # Single-item VCG reduces to second-price Vickrey auction
    V = np.array([[10.0], [7.0], [4.0]])
    vcg = md.vcg_auction(V)
    assert vcg["allocation"][0, 0] == pytest.approx(1.0)
    assert vcg["payments"][0] == pytest.approx(7.0)
    assert np.allclose(vcg["payments"][1:], 0.0)
    assert vcg["total_welfare"] == pytest.approx(10.0)

    # Gale-Shapley produces a stable matching
    p_prefs = [[0, 1, 2], [1, 0, 2], [0, 1, 2]]
    r_prefs = [[1, 0, 2], [0, 1, 2], [0, 1, 2]]
    gs = md.gale_shapley(p_prefs, r_prefs)
    assert gs["is_stable"] is True
    assert set(gs["proposer_match"]) == {0, 1, 2}

    # Arrow-Debreu Cobb-Douglas clears all markets exactly
    alphas = np.array([[0.3, 0.7], [0.6, 0.4]])
    endow = np.array([[10.0, 2.0], [4.0, 12.0]])
    eq = md.arrow_debreu_cobb_douglas(alphas, endow)
    assert np.sum(eq["prices"]) == pytest.approx(1.0, abs=1e-12)
    assert eq["market_clearing_error"] < 1e-10


def test_fuzzy_rdd_recovers_late():
    rng = np.random.default_rng(13)
    n = 2000
    x = rng.uniform(-1.0, 1.0, n)
    z = (x >= 0.0).astype(float)
    # 70% compliance jump at cutoff -> first stage ~ 0.7
    p_treat = np.clip(0.15 + 0.70 * z + 0.05 * x, 0.0, 1.0)
    d = rng.binomial(1, p_treat).astype(float)
    y = 1.0 + 1.5 * x + 4.0 * d + rng.normal(0.0, 0.3, n)
    out = causal.fuzzy_rdd(y, d, x, cutoff=0.0, bandwidth=0.5)
    assert out["first_stage"] == pytest.approx(0.70, abs=0.12)
    assert out["tau"] == pytest.approx(4.0, abs=0.5)
    assert out["first_stage_f"] > 20.0
    assert out["ci"][0] < 4.0 < out["ci"][1]


def test_existing_econ_fixes_regression():
    from axiom.econometrics import local_projections as lp
    from axiom.econometrics import unitroot
    from axiom.econometrics import vol_multivariate as vm

    rng = np.random.default_rng(19)
    # local_projections smooth-LP returns irf[0] == 0 for i < shock_var
    Y = rng.normal(0.0, 1.0, (120, 3))
    slp = lp.smooth_local_projection(Y, shock_var=2, p=2, horizon=4)
    assert np.allclose(slp["irf"][0, :2], 0.0, atol=1e-12)

    # unitroot.pp rejects invalid regression keyword
    with pytest.raises(ValueError, match="regression"):
        unitroot.pp(rng.normal(0, 1, 100), regression="bad")

    # dcc_garch_fit honors T < 100 guard cleanly instead of silent crash
    R_short = rng.normal(0, 0.01, (60, 2))
    with pytest.raises(ValueError, match="100"):
        vm.dcc_garch_fit(R_short)
