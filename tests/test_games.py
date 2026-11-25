"""Tests for axiom.games (classical games, EWL quantum game, quantum-probability order effects).  All synthetic, seeded, SE-based tolerances."""

from __future__ import annotations

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from axiom.games import games as G
from axiom.games import games_cognition as C
from axiom.games import games_quantum as Q

pytestmark = pytest.mark.usefixtures("one_thread")


@pytest.fixture(scope="module")
def one_thread():
    with threadpool_limits(limits=1):
        yield


BOS = (np.array([[2, 0], [0, 1.0]]), np.array([[1, 0], [0, 2.0]]))


def _has(eqs, x, y, atol=1e-7):
    return any(np.allclose(a, x, atol=atol) and np.allclose(b, y, atol=atol) for a, b in eqs)


# --------------------------------------------------------------------------------------------------------- bimatrix
def test_nash_named_games_known_answers():
    mp_a = np.array([[1, -1], [-1, 1.0]])
    se = G.support_enumeration(mp_a, -mp_a)
    assert len(se) == 1 and _has(se, [.5, .5], [.5, .5])
    pd = np.array([[3, 0], [5, 1.0]])
    se = G.support_enumeration(pd, pd.T)
    assert len(se) == 1 and _has(se, [0, 1], [0, 1])
    se = G.support_enumeration(*BOS)
    assert len(se) == 3 and _has(se, [2 / 3, 1 / 3], [1 / 3, 2 / 3]) and _has(se, [1, 0], [1, 0]) and _has(se, [0, 1], [0, 1])
    rps = np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0.0]])
    se = G.support_enumeration(rps, -rps)
    assert len(se) == 1 and _has(se, [1 / 3] * 3, [1 / 3] * 3)
    chicken_a, chicken_b = np.array([[0, -1], [1, -10.0]]), np.array([[0, 1], [-1, -10.0]])
    assert _has(G.support_enumeration(chicken_a, chicken_b), [0.9, 0.1], [0.9, 0.1])


def test_lemke_howson_agrees_with_support_enumeration_on_random_games():
    rng = np.random.default_rng(1)
    for _ in range(40):
        m, n = rng.integers(2, 5, 2)
        A, B = rng.standard_normal((m, n)), rng.standard_normal((m, n))
        se = G.support_enumeration(A, B)
        assert len(se) % 2 == 1  # nondegenerate games have an odd number of equilibria (Wilson 1971; checked here, not assumed)
        for k in range(m + n):
            x, y = G.lemke_howson(A, B, k)
            assert G.best_response_gap(A, B, x, y) < 1e-8
            assert _has(se, x, y, atol=1e-6)


def test_best_response_gap_detects_non_equilibrium():
    A, B = BOS
    assert G.best_response_gap(A, B, np.array([1.0, 0]), np.array([1.0, 0])) < 1e-12
    assert G.best_response_gap(A, B, np.array([1.0, 0]), np.array([0.0, 1])) > 0.5


def test_bimatrix_input_validation():
    with pytest.raises(ValueError):
        G.support_enumeration(np.zeros((2, 2)), np.zeros((2, 3)))
    with pytest.raises(ValueError):
        G.lemke_howson(np.array([[np.nan, 0], [0, 1.0]]), np.eye(2))
    with pytest.raises(ValueError):
        G.lemke_howson(*BOS, label=4)


# --------------------------------------------------------------------------------------------------------- replicator
def test_replicator_hawk_dove_converges_to_ess_and_stays_on_simplex():
    V, Cc = 2.0, 3.0
    A = np.array([[(V - Cc) / 2, V], [0.0, V / 2]])
    for x0 in (0.05, 0.5, 0.95):
        _, X = G.replicator_trajectory(A, np.array([x0, 1 - x0]), 80.0, 50)
        assert abs(X[-1, 0] - V / Cc) < 1e-6
        assert np.allclose(X.sum(axis=1), 1.0, atol=1e-9) and (X >= -1e-12).all()


def test_replicator_rps_conserves_product_and_pd_goes_to_defection():
    rps = np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0.0]])
    _, X = G.replicator_trajectory(rps, np.array([0.5, 0.3, 0.2]), 100.0, 400)
    prod = X.prod(axis=1)
    assert np.abs(prod - prod[0]).max() < 1e-8
    _, Xp = G.replicator_trajectory(np.array([[3, 0], [5, 1.0]]), np.array([0.9, 0.1]), 60.0, 20)
    assert Xp[-1, 0] < 1e-6
    with pytest.raises(ValueError):
        G.replicator_trajectory(rps, np.array([0.5, 0.5, 0.5]), 1.0)


# --------------------------------------------------------------------------------------------------------- Kyle
def test_kyle_closed_form_and_fixed_point():
    cf = G.kyle_closed_form(4.0, 1.5)
    beta, lam = G.kyle_fixed_point(4.0, 1.5)
    assert beta == pytest.approx(cf["beta"], rel=1e-10) and lam == pytest.approx(cf["lam"], rel=1e-10)
    assert cf["lam"] == pytest.approx(np.sqrt(4.0) / (2 * 1.5))
    assert cf["lam"] * cf["beta"] == pytest.approx(0.5)  # half of the private information is revealed
    with pytest.raises(ValueError):
        G.kyle_closed_form(-1.0, 1.0)


def test_kyle_simulation_matches_closed_forms():
    cf = G.kyle_closed_form(4.0, 1.5)
    s = G.kyle_simulate(400_000, 4.0, 1.5, seed=3)
    assert abs(s["lam_hat"] - cf["lam"]) < 4 * s["lam_se"]
    assert abs(s["post_var_hat"] - cf["post_var"]) < 4 * s["post_var_se"]
    assert abs(s["informed_profit_hat"] - cf["informed_profit"]) < 4 * s["informed_profit_se"]
    assert abs(s["mm_profit_hat"]) < 4 * s["mm_profit_se"]                      # market maker breaks even
    assert abs(s["informed_profit_hat"] - s["noise_loss_hat"]) < 4 * (s["informed_profit_se"] + s["noise_loss_se"])  # informed gain = noise loss
    # informed best response over a +-70% beta grid: the closed-form beta is within 6 grid steps (the profit curve is flat at its maximum)
    assert abs(s["beta_best_response"] - cf["beta"]) < 6 * s["beta_grid_step"]
    prof = np.array(s["profit_grid"])
    assert prof.max() - prof[np.argmin(np.abs(np.array(s["beta_grid"]) - cf["beta"]))] < 3e-3


# --------------------------------------------------------------------------------------------------------- Glosten-Milgrom
def test_gm_quotes_bayes_and_spread():
    bid, ask = G.gm_quotes(0.5, 0.2, 90.0, 110.0)
    assert ask - bid == pytest.approx(20.0 * 0.2)               # spread = (vh - vl) mu at theta = 1/2
    assert (ask + bid) / 2 == pytest.approx(100.0)
    b0, a0 = G.gm_quotes(0.5, 0.0, 90.0, 110.0)
    assert b0 == pytest.approx(100.0) and a0 == pytest.approx(100.0)  # no informed traders: no spread
    assert G.gm_quotes(0.3, 0.4, 90, 110)[1] > G.gm_quotes(0.3, 0.1, 90, 110)[1]
    with pytest.raises(ValueError):
        G.gm_quotes(1.5, 0.2, 90, 110)


def test_gm_simulation_zero_profit_martingale_and_learning():
    s = G.gm_simulate(30_000, 40, 0.5, 0.2, 90.0, 110.0, seed=5)
    assert abs(s["mm_profit_on_buys"]) < 4 * s["mm_profit_on_buys_se"]
    assert abs(s["mm_profit_on_sells"]) < 4 * s["mm_profit_on_sells_se"]
    assert abs(s["price_increment_mean"]) < 4 * s["price_increment_se"]          # quote midpoint-in-belief is a martingale
    assert s["belief_path_high"][0] == pytest.approx(0.5) and s["belief_path_high"][-1] > 0.8   # measured 0.855 after 40 trades at mu = 0.2
    assert s["belief_path_low"][-1] < 0.2
    long = G.gm_simulate(5_000, 300, 0.5, 0.2, 90.0, 110.0, seed=6)
    assert long["belief_mean_high"] > 0.99 and long["belief_mean_low"] < 0.01          # learns the true value eventually


# --------------------------------------------------------------------------------------------------------- auctions
@pytest.mark.parametrize("kind", ["second", "first", "all_pay"])
def test_auction_revenue_equivalence(kind):
    for n in (2, 4):
        r = G.auction_simulate(kind, n, 400_000, seed=n)
        assert abs(r["mean"] - (n - 1) / (n + 1)) < 4 * r["se"]


def test_first_price_risk_aversion_raises_revenue_and_best_responses():
    n = 4
    sp = G.auction_simulate("second", n, 400_000, 1)
    fp = G.auction_simulate("first", n, 400_000, 1, rho=0.5)
    assert fp["closed_form"] > sp["closed_form"] and fp["mean"] - sp["mean"] > 5 * np.hypot(fp["se"], sp["se"]) * 0.5
    assert abs(fp["mean"] - fp["closed_form"]) < 4 * fp["se"]
    br = G.first_price_best_response(n, 0.8, 1.0, 400_000, 3)
    assert abs(br["argmax_bid"] - br["equilibrium_bid"]) < 4 * br["grid_step"] + 0.02
    br = G.first_price_best_response(n, 0.8, 0.5, 400_000, 3)
    assert abs(br["argmax_bid"] - br["equilibrium_bid"]) < 4 * br["grid_step"] + 0.02
    sbr = G.second_price_best_response(n, 0.8, 400_000, 3)
    assert sbr["argmax_range"][0] - 0.02 <= 0.8 <= sbr["argmax_range"][1] + 0.02
    assert sbr["util_at_truth"] >= sbr["util_max"] - 1e-3
    with pytest.raises(ValueError):
        G.auction_revenue_closed_form("first", 1)
    with pytest.raises(ValueError):
        G.auction_simulate("dutch", 3, 10, 0)


# --------------------------------------------------------------------------------------------------------- ABM
def test_zi_lob_invariants_determinism_and_information_incorporation():
    cfg = G.ZIConfig(n_events=15_000, seed=3)
    r1, r2 = G.simulate_zi_lob(cfg), G.simulate_zi_lob(cfg)
    assert np.array_equal(r1["mid"], r2["mid"])
    assert (r1["spread"] >= 1).all()                       # never crossed
    assert set(np.unique(r1["flow"])) <= {-1.0, 0.0, 1.0}
    err_noise, err_inf = [], []
    for s in range(4):
        a = G.simulate_zi_lob(G.ZIConfig(n_events=30_000, seed=s))
        b = G.simulate_zi_lob(G.ZIConfig(n_events=30_000, seed=s, informed_frac=0.1))
        err_noise.append(np.sqrt(np.mean((a["mid"] - a["fundamental"]) ** 2)))
        err_inf.append(np.sqrt(np.mean((b["mid"] - b["fundamental"]) ** 2)))
    assert np.mean(err_inf) < np.mean(err_noise)           # informed flow moves the price toward the fundamental (measured, not assumed)
    sf = G.stylized_facts(r1["mid"], r1["flow"])
    assert len(sf["acf_ret"]) == 20 and np.isfinite(sf["excess_kurtosis"])


# --------------------------------------------------------------------------------------------------------- EWL quantum game
def test_ewl_three_independent_state_computations_agree_and_are_normalised():
    rng = np.random.default_rng(0)
    for _ in range(200):
        g = rng.uniform(0, np.pi / 2)
        sa, sb = (rng.uniform(0, np.pi), rng.uniform(-3, 3)), (rng.uniform(0, np.pi), rng.uniform(-3, 3))
        d = Q.final_state_direct(g, sa, sb)
        assert np.abs(d - Q.final_state_closed(g, sa, sb)).max() < 1e-12
        assert np.abs(d - Q.amplitudes_analytic(g, sa, sb)).max() < 1e-12
        assert np.linalg.norm(d) == pytest.approx(1.0, abs=1e-12)
    J = Q.entangler_matrix(0.7)
    assert np.allclose(J.conj().T @ J, np.eye(4), atol=1e-12)


def test_ewl_classical_limit_gamma_zero():
    rng = np.random.default_rng(2)
    for _ in range(100):
        sa, sb = (rng.uniform(0, np.pi), rng.uniform(-3, 3)), (rng.uniform(0, np.pi), rng.uniform(-3, 3))
        pa, pb = np.cos(sa[0] / 2) ** 2, np.cos(sb[0] / 2) ** 2
        want = np.array([pa * pb, pa * (1 - pb), (1 - pa) * pb, (1 - pa) * (1 - pb)])
        assert np.abs(Q.outcome_probs(0.0, sa, sb) - want).max() < 1e-12
    assert Q.payoffs(0.0, Q.C_, Q.C_) == pytest.approx((3.0, 3.0))
    assert Q.payoffs(0.0, Q.D_, Q.D_) == pytest.approx((1.0, 1.0))
    assert Q.payoffs(0.0, Q.D_, Q.C_) == pytest.approx((5.0, 0.0), abs=1e-12)
    assert Q.payoffs(0.0, Q.C_, Q.D_) == pytest.approx((0.0, 5.0), abs=1e-12)
    # only (D, D) is a Nash equilibrium of the classical corner game: C is not a best reply to C, D is a best reply to D
    assert Q.best_deviation_gain(0.0, Q.C_, 41, 21)[0] > 3 + 1.0
    assert Q.best_deviation_gain(0.0, Q.D_, 41, 21)[0] <= 1.0 + 1e-12


def test_ewl_max_entanglement_qq_is_cc_and_nash_below_threshold_it_is_not():
    g = np.pi / 2
    assert Q.payoffs(g, Q.Q_, Q.Q_) == pytest.approx((3.0, 3.0), abs=1e-12)
    assert Q.payoffs(g, Q.D_, Q.Q_) == pytest.approx((0.0, 5.0), abs=1e-12)
    assert Q.payoffs(g, Q.D_, Q.D_) == pytest.approx((1.0, 1.0), abs=1e-12)
    best, _ = Q.best_deviation_gain(g, Q.Q_, 81, 41)
    assert best <= 3.0 + 1e-9                                           # Q x Q is Nash on the (theta, phi) grid
    best_b, _ = Q.best_deviation_gain(g, Q.Q_, 81, 41, player="B")
    assert best_b <= 3.0 + 1e-9
    assert Q.best_deviation_gain(0.3, Q.Q_, 81, 41)[0] > 3.0 + 0.1   # below the threshold D beats Q
    gc = np.arcsin(np.sqrt(0.4))                                         # sin^2 g = (t - r)/(t - s) = 2/5
    assert Q.best_deviation_gain(gc - 0.02, Q.Q_, 81, 41)[0] > 3.0 + 1e-6
    assert Q.best_deviation_gain(gc + 0.02, Q.Q_, 81, 41)[0] <= 3.0 + 1e-9


def test_ewl_full_su2_removes_the_qq_equilibrium():
    from scipy.optimize import minimize
    uq = Q.U(*Q.Q_)
    rng = np.random.default_rng(0)
    best = max(-minimize(lambda v: -Q.payoff_unitary(np.pi / 2, Q.su2_from_params(*v), uq), rng.uniform(-3, 3, 3)).fun for _ in range(6))
    assert best > 3.5   # measured 5.0: with unrestricted SU(2) the Q x Q "resolution" is not an equilibrium


def test_ewl_induced_classical_game_has_unique_qq_equilibrium():
    S = [Q.C_, Q.D_, Q.Q_]
    A = np.array([[Q.payoffs(np.pi / 2, a, b)[0] for b in S] for a in S])
    B = np.array([[Q.payoffs(np.pi / 2, a, b)[1] for b in S] for a in S])
    se = G.support_enumeration(A, B)
    assert len(se) == 1 and _has(se, [0, 0, 1], [0, 0, 1], 1e-9)
    x, y = G.lemke_howson(A, B, 0)
    assert np.allclose(x, [0, 0, 1]) and np.allclose(y, [0, 0, 1])


# --------------------------------------------------------------------------------------------------------- cognition
def test_qq_equation_holds_for_projective_and_fails_for_povm():
    for dim, ra, rb in ((2, 1, 1), (4, 1, 2), (5, 2, 3), (6, 3, 3)):
        assert C.qq_gap_random(dim, ra, rb, 100, 0) < 1e-12
    assert C.qq_gap_povm_random(3, 300, 0) > 1e-3


def test_model_probabilities_normalised_and_quantum_satisfies_qq_and_has_order_effects():
    rng = np.random.default_rng(0)
    a, f = C.random_quantum_params(10, rng)
    P = C.quantum_probs(a, f)
    assert np.allclose(P.sum(-1), 1.0)
    d = C.disagree_by_order(P)
    assert np.abs(d[:, 0] - d[:, 1]).max() < 1e-12
    assert np.abs(P[:, 0, 0] - P[:, 1, 0]).max() > 1e-2       # but the joint probability of (yes, yes) depends on the order
    j, k = C.random_anchor_params(10, rng, 0.0)
    Pc = C.anchor_probs(j, k)
    assert np.allclose(Pc.sum(-1), 1.0)
    assert np.abs(Pc[:, 0] - C.swap_order_outcomes(Pc[:, 1])).max() < 1e-12    # kappa = 0: no order effect
    j, k = C.random_anchor_params(10, rng, 1.2)
    Pc = C.anchor_probs(j, k)
    assert np.allclose(Pc.sum(-1), 1.0)
    dc = C.disagree_by_order(Pc)
    assert np.abs(dc[:, 0] - dc[:, 1]).max() > 1e-3             # anchoring generally violates QQ


def test_qq_test_is_calibrated_under_the_quantum_generator():
    rng = np.random.default_rng(1)
    rej = 0
    n = 300
    for _ in range(n):
        a, f = C.random_quantum_params(6, rng)
        rej += abs(C.qq_test(C.draw_counts(C.quantum_probs(a, f), 400, rng))["z"]) > 1.96
    p = rej / n
    assert abs(p - 0.05) < 4 * np.sqrt(0.05 * 0.95 / n)


def test_fits_recover_truth_and_likelihood_ordering():
    rng = np.random.default_rng(2)
    a, f = C.random_quantum_params(5, rng)
    P = C.quantum_probs(a, f)
    counts = C.draw_counts(P, 20_000, rng)
    Pq, llq, kq = C.fit_quantum(counts)
    assert np.abs(Pq - P).max() < 0.03 and kq == 10
    _, lls, ks = C.fit_saturated(counts)
    _, lln, _ = C.fit_noorder(counts)
    _, lla, ka = C.fit_anchor(counts)
    assert lls >= llq - 1e-6 and lls >= lla - 1e-6 and lls >= lln - 1e-6 and ks == 30 and ka == 20
    assert lla >= lln - 1e-3                                    # anchor nests noorder (kappa = 0)
    j, k = C.random_anchor_params(5, rng, 1.2)
    Pa = C.anchor_probs(j, k)
    counts = C.draw_counts(Pa, 20_000, rng)
    Pf, _, _ = C.fit_anchor(counts)
    assert np.abs(Pf - Pa).max() < 0.03


def test_model_selection_identifies_each_generator_at_large_n():
    rng = np.random.default_rng(3)
    a, f = C.random_quantum_params(6, rng)
    assert C.select_models(C.draw_counts(C.quantum_probs(a, f), 3000, rng))["best"] == "quantum"
    j, k = C.random_anchor_params(6, rng, 0.0)
    assert C.select_models(C.draw_counts(C.anchor_probs(j, k), 3000, rng))["best"] == "noorder"
    j, k = C.random_anchor_params(6, rng, 1.5)
    counts = C.draw_counts(C.anchor_probs(j, k), 3000, rng)
    assert C.select_models(counts)["best"] == "anchor"
    cv = C.cv_loglik(counts, seed=0)
    assert max(cv, key=cv.get) == "anchor"


def test_qq_test_has_no_power_against_a_qq_silent_classical_model_but_model_selection_does():
    """Classical anchoring pairs tuned so that P(disagree) is order-invariant although the order effect is real (TV >= 0.03):
    the QQ test cannot reject (at its nominal 5% level) while BIC still prefers the anchoring model over the quantum one."""
    rng = np.random.default_rng(8)
    rej, anchor_wins = 0, 0
    reps = 12
    for _ in range(reps):
        j, k = C.silent_classical_pairs(6, 1.0, rng)
        P = C.anchor_probs(j, k)
        assert np.abs(C.disagree_by_order(P)[:, 0] - C.disagree_by_order(P)[:, 1]).max() < 1e-9
        assert np.min(0.5 * np.abs(P[:, 0, :] - C.swap_order_outcomes(P[:, 1, :])).sum(-1)) >= 0.03
        counts = C.draw_counts(P, 3000, rng)
        rej += abs(C.qq_test(counts)["z"]) > 1.96
        sel = C.select_models(counts)
        anchor_wins += sel["fits"]["anchor"]["bic"] < sel["fits"]["quantum"]["bic"]
    assert rej / reps < 0.3 and anchor_wins == reps


def test_general_quantum_probs_normalised_qq_and_reduce_to_2d_model():
    rng = np.random.default_rng(5)
    psi = rng.standard_normal(4)
    psi /= np.linalg.norm(psi)
    P = C.quantum_probs_general(psi, C.random_projector(4, 2, rng), C.random_projector(4, 2, rng))
    assert np.allclose(P.sum(-1), 1.0)
    assert abs(C.disagree_by_order(P[None])[0, 0] - C.disagree_by_order(P[None])[0, 1]) < 1e-12
    a, f = 0.7, 0.5
    ca, sa, cf, sf = np.cos(f), np.sin(f), np.cos(a), np.sin(a)
    P2 = C.quantum_probs_general(np.array([cf, sf]), np.diag([1.0, 0.0]), np.outer([ca, sa], [ca, sa]))
    assert np.allclose(P2, C.quantum_probs(np.array([a]), np.array([f]))[0], atol=1e-12)
