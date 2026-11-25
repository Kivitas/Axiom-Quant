"""Phase 7 / games: classical games with exact verification, an EWL quantum game, and quantum-probability order effects (all synthetic).

Records (synthetic=True; nothing here is market data, every economic reading is a MODEL ANALOGY):
  p7games_nash       - bimatrix Nash (support enumeration vs Lemke-Howson, named games + random games), replicator dynamics.
  p7games_micro      - Kyle (1985), Glosten-Milgrom (1985), first/second/all-pay auctions (revenue equivalence and its failure under risk aversion).
  p7games_abm        - zero-intelligence order-book market with/without informed traders; MEASURED stylized facts.
  p7games_ewl        - Eisert-Wilkens-Lewenstein quantum prisoner's dilemma: classical limit, Q(x)Q, direct-unitary cross-checks, equilibrium threshold.
  p7games_cognition  - QQ equation, order-effect generators (quantum / classical anchoring), model selection (BIC, AIC, cross-validation).
No survey or experimental data is used or available: the cognition part is a statement about identifiability on simulated respondents only.
Usage: PYTHONPATH=. python benchmarks/phase7_games.py [--quick]
"""

from __future__ import annotations

import argparse
import time

import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from axiom.core.provenance import Provenance
from axiom.core.registry import record_run
from axiom.games import games as G
from axiom.games import games_cognition as C
from axiom.games import games_quantum as Q

SRC = "AXIOM simulators (numpy/scipy)"


def _t(msg, t0):
    print(f"  [{time.time() - t0:6.1f}s] {msg}", flush=True)


def _prov(seed, note):
    return Provenance(synthetic=True, source=SRC, seed=seed, note=note)


# ======================================================================================================== bimatrix + replicator
NAMED = {
    "prisoners_dilemma": (np.array([[3, 0], [5, 1.0]]), np.array([[3, 5], [0, 1.0]])),
    "matching_pennies": (np.array([[1, -1], [-1, 1.0]]), np.array([[-1, 1], [1, -1.0]])),
    "battle_of_sexes": (np.array([[2, 0], [0, 1.0]]), np.array([[1, 0], [0, 2.0]])),
    "chicken": (np.array([[0, -1], [1, -10.0]]), np.array([[0, 1], [-1, -10.0]])),
    "rock_paper_scissors": (np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0.0]]), np.array([[0, 1, -1], [-1, 0, 1], [1, -1, 0.0]])),
    "coordination_3": (np.diag([1.0, 2.0, 3.0]), np.diag([1.0, 2.0, 3.0])),
}
# exact equilibria derived by hand (indifference conditions): list of (x, y)
KNOWN = {
    "prisoners_dilemma": [([0, 1], [0, 1])],
    "matching_pennies": [([.5, .5], [.5, .5])],
    "battle_of_sexes": [([1, 0], [1, 0]), ([0, 1], [0, 1]), ([2 / 3, 1 / 3], [1 / 3, 2 / 3])],
    "chicken": [([1, 0], [0, 1]), ([0, 1], [1, 0]), ([0.9, 0.1], [0.9, 0.1])],
    "rock_paper_scissors": [([1 / 3] * 3, [1 / 3] * 3)],
    "coordination_3": [([1, 0, 0], [1, 0, 0]), ([0, 1, 0], [0, 1, 0]), ([0, 0, 1], [0, 0, 1]), ([2 / 3, 1 / 3, 0], [2 / 3, 1 / 3, 0]),
                       ([6 / 11, 3 / 11, 2 / 11], [6 / 11, 3 / 11, 2 / 11]), ([.75, 0, .25], [.75, 0, .25]), ([0, .6, .4], [0, .6, .4])],
}


def _match(eq_list, ref):
    """Fraction of reference equilibria found (and number of spurious ones) in eq_list."""
    found = sum(any(np.allclose(x, np.array(rx), atol=1e-7) and np.allclose(y, np.array(ry), atol=1e-7) for x, y in eq_list) for rx, ry in ref)
    spurious = sum(not any(np.allclose(x, np.array(rx), atol=1e-7) and np.allclose(y, np.array(ry), atol=1e-7) for rx, ry in ref) for x, y in eq_list)
    return found, spurious


def run_nash(quick: bool) -> dict:
    rows = []
    for name, (A, B) in NAMED.items():
        se = G.support_enumeration(A, B)
        lh = [G.lemke_howson(A, B, k) for k in range(sum(A.shape))]
        ref = KNOWN[name]
        f_se, sp_se = _match(se, ref)
        f_lh, sp_lh = _match(lh, ref)
        rows.append({
            "game": name, "shape": list(A.shape), "n_known": len(ref), "se_found": f_se, "se_spurious": sp_se,
            "se_n": len(se), "lh_distinct_found": f_lh, "lh_spurious": sp_lh,
            "se_equilibria": [[x.tolist(), y.tolist()] for x, y in se],
            "max_gap": max(G.best_response_gap(A, B, x, y) for x, y in se + lh),
        })
    # random nondegenerate games: LH from every label must give an equilibrium contained in the support-enumeration set
    rng = np.random.default_rng(7)
    n_games = 60 if quick else 400
    tot = bad = 0
    n_eq = []
    for _ in range(n_games):
        m, n = rng.integers(2, 6, 2)
        A, B = rng.standard_normal((m, n)), rng.standard_normal((m, n))
        se = G.support_enumeration(A, B)
        n_eq.append(len(se))
        for k in range(m + n):
            x, y = G.lemke_howson(A, B, k)
            tot += 1
            ok = G.best_response_gap(A, B, x, y) < 1e-8 and any(np.allclose(x, a, atol=1e-6) and np.allclose(y, b, atol=1e-6) for a, b in se)
            bad += not ok
    n_eq = np.array(n_eq)
    odd = float(np.mean(n_eq % 2 == 1))
    # replicator dynamics
    V, Cc = 2.0, 3.0
    HD = np.array([[(V - Cc) / 2, V], [0.0, V / 2]])
    hd = []
    for x0 in (0.05, 0.3, 0.6, 0.95):
        t, X = G.replicator_trajectory(HD, np.array([x0, 1 - x0]), 60.0, 300)
        hd.append({"x0": x0, "t": t.tolist(), "x_hawk": X[:, 0].tolist(), "final": float(X[-1, 0])})
    rps_A = NAMED["rock_paper_scissors"][0]
    t, X = G.replicator_trajectory(rps_A, np.array([0.5, 0.3, 0.2]), 200.0, 800)
    prod = X.prod(axis=1)
    t2, Xs = G.replicator_trajectory(np.array([[1.0, 0.0], [0.0, 2.0]]), np.array([0.4, 0.6]), 80.0, 100)
    A_pd = NAMED["prisoners_dilemma"][0]
    t3, Xp = G.replicator_trajectory(A_pd, np.array([0.9, 0.1]), 40.0, 100)
    return {
        "named": rows,
        "random": {"n_games": int(n_games), "lh_runs": int(tot), "lh_not_in_se_or_not_nash": int(bad), "mean_n_equilibria": float(n_eq.mean()),
                   "frac_odd_count": odd},
        "replicator": {"hawk_dove": {"V": V, "C": Cc, "ess": V / Cc, "runs": hd},
                       "rps": {"t": t.tolist(), "x": X.tolist(), "product_start": float(prod[0]), "product_max_dev": float(np.abs(prod - prod[0]).max())},
                       "coordination_final_x0": float(Xs[-1, 0]), "pd_final_cooperate": float(Xp[-1, 0])},
    }


# ======================================================================================================== Kyle, GM, auctions
def run_micro(quick: bool) -> dict:
    n = 200_000 if quick else 2_000_000
    s0sq, su = 4.0, 1.5
    cf = G.kyle_closed_form(s0sq, su)
    sim = G.kyle_simulate(n, s0sq, su, seed=11)
    fp = G.kyle_fixed_point(s0sq, su)
    rng = np.random.default_rng(5)
    kyle_grid = []
    for _ in range(5 if quick else 12):  # closed form vs measured across random parameters
        a, b = rng.uniform(0.5, 9.0), rng.uniform(0.3, 3.0)
        c = G.kyle_closed_form(a, b)
        s = G.kyle_simulate(n // 4, a, b, seed=int(rng.integers(1e6)))
        kyle_grid.append({"s0sq": a, "su": b, "lam": c["lam"], "lam_hat": s["lam_hat"], "lam_se": s["lam_se"], "beta": c["beta"],
                          "beta_br": s["beta_best_response"], "beta_step": s["beta_grid_step"]})
    # scatter sample for the figure
    r2 = np.random.default_rng(3)
    vv = np.sqrt(s0sq) * r2.standard_normal(1500)
    yy = cf["beta"] * vv + su * r2.standard_normal(1500)
    kyle = {"s0sq": s0sq, "su": su, "closed_form": cf, "fixed_point_beta_lam": list(fp), "sim": {k: v for k, v in sim.items()}, "n": n, "grid": kyle_grid,
            "scatter": {"v": vv.tolist(), "y": yy.tolist()}}
    # Glosten-Milgrom
    gm_cases = []
    for theta, mu in ((0.5, 0.2), (0.5, 0.5), (0.3, 0.3), (0.7, 0.1)):
        bid, ask = G.gm_quotes(theta, mu, 90.0, 110.0)
        s = G.gm_simulate(20_000 if quick else 200_000, 1, theta, mu, 90.0, 110.0, seed=int(100 * theta + 10 * mu * 10))
        gm_cases.append({"theta": theta, "mu": mu, "bid": bid, "ask": ask, "spread": ask - bid, "spread_closed_theta_half": (110 - 90) * mu if theta == 0.5 else None,
                         "mm_profit_on_buys": s["mm_profit_on_buys"], "mm_profit_on_buys_se": s["mm_profit_on_buys_se"],
                         "mm_profit_on_sells": s["mm_profit_on_sells"], "mm_profit_on_sells_se": s["mm_profit_on_sells_se"]})
    seq = G.gm_simulate(5_000 if quick else 40_000, 60, 0.5, 0.2, 90.0, 110.0, seed=2)
    gm = {"cases": gm_cases, "sequence": {k: seq[k] for k in ("mm_profit_on_buys", "mm_profit_on_buys_se", "mm_profit_on_sells", "mm_profit_on_sells_se",
                                                                "price_increment_mean", "price_increment_se", "belief_path_high", "belief_path_low")},
          "theta0": 0.5, "mu": 0.2, "v_low": 90.0, "v_high": 110.0, "n_steps": 60}
    # auctions
    na = 300_000 if quick else 3_000_000
    auc = []
    for nb in (2, 3, 5, 8):
        row = {"n_bidders": nb}
        for kind in ("second", "first", "all_pay"):
            row[kind] = G.auction_simulate(kind, nb, na, seed=40 + nb)
        row["first_rho_0.5"] = G.auction_simulate("first", nb, na, seed=40 + nb, rho=0.5)
        auc.append(row)
    br = {"first_price": G.first_price_best_response(4, 0.8, 1.0, 400_000 if quick else 2_000_000, 3),
          "first_price_rho_0.5": G.first_price_best_response(4, 0.8, 0.5, 400_000 if quick else 2_000_000, 4),
          "second_price": G.second_price_best_response(4, 0.8, 400_000 if quick else 2_000_000, 5)}
    return {"kyle": kyle, "gm": gm, "auctions": {"rows": auc, "n_auctions": na, "best_response": br}}


# ======================================================================================================== ABM
def run_abm(quick: bool) -> dict:
    n_ev = 40_000 if quick else 120_000
    seeds = list(range(4 if quick else 16))
    out = {"n_events": n_ev, "seeds": seeds, "configs": []}
    for label, inf in (("noise_only", 0.0), ("informed_0.03", 0.03), ("informed_0.10", 0.10)):
        stats, sample = [], None
        for s in seeds:
            r = G.simulate_zi_lob(G.ZIConfig(n_events=n_ev, informed_frac=inf, seed=s))
            sf = G.stylized_facts(r["mid"], r["flow"])
            blk = 200
            nb = len(r["mid"]) // blk
            mm, ff = r["mid"][: nb * blk].reshape(nb, blk).mean(1), r["fundamental"][: nb * blk].reshape(nb, blk).mean(1)
            sf.update(mean_spread=float(r["spread"].mean()), mid_std=float(r["mid"].std()), fund_std=float(r["fundamental"].std()),
                      rmse_mid_vs_fund=float(np.sqrt(np.mean((r["mid"] - r["fundamental"]) ** 2))),
                      corr_mid_fund_blocks=float(np.corrcoef(mm, ff)[0, 1]),
                      corr_dmid_dfund_blocks=float(np.corrcoef(np.diff(mm), np.diff(ff))[0, 1]),
                      frac_informed_orders=float(r["informed"].mean()))
            stats.append(sf)
            if s == 0:
                step = max(1, n_ev // 1500)
                sample = {"mid": r["mid"][::step].tolist(), "fund": r["fundamental"][::step].tolist(), "step": step}
        keys = ["excess_kurtosis", "ret_flow_corr", "mean_spread", "mid_std", "fund_std", "rmse_mid_vs_fund", "corr_mid_fund_blocks",
                "corr_dmid_dfund_blocks", "frac_informed_orders", "ret_lead_flow_corr"]
        agg = {k: [float(np.mean([s[k] for s in stats])), float(np.std([s[k] for s in stats], ddof=1) / np.sqrt(len(stats)))] for k in keys}
        agg["acf_ret"] = np.mean([s["acf_ret"] for s in stats], axis=0).tolist()
        agg["acf_abs_ret"] = np.mean([s["acf_abs_ret"] for s in stats], axis=0).tolist()
        agg["acf_abs_ret_se"] = (np.std([s["acf_abs_ret"] for s in stats], axis=0, ddof=1) / np.sqrt(len(stats))).tolist()
        agg["acf_ret_se"] = (np.std([s["acf_ret"] for s in stats], axis=0, ddof=1) / np.sqrt(len(stats))).tolist()
        agg["acf_sign"] = np.mean([s["acf_sign"] for s in stats], axis=0).tolist()
        agg["conf95_acf_single_run"] = stats[0]["conf95_acf"]
        out["configs"].append({"label": label, "informed_frac": inf, "stats": agg, "sample_path": sample})
    return out


# ======================================================================================================== EWL
def run_ewl(quick: bool) -> dict:
    rng = np.random.default_rng(1)
    n = 400 if quick else 3000
    d_direct_closed = d_direct_analytic = 0.0
    classical_limit_err = 0.0
    for _ in range(n):
        g = rng.uniform(0, np.pi / 2)
        sa = (rng.uniform(0, np.pi), rng.uniform(-3, 3))
        sb = (rng.uniform(0, np.pi), rng.uniform(-3, 3))
        d_direct_closed = max(d_direct_closed, float(np.abs(Q.final_state_direct(g, sa, sb) - Q.final_state_closed(g, sa, sb)).max()))
        d_direct_analytic = max(d_direct_analytic, float(np.abs(Q.final_state_direct(g, sa, sb) - Q.amplitudes_analytic(g, sa, sb)).max()))
        # classical limit gamma = 0: outcome distribution is the product of Bernoulli(cos^2(theta/2)) (phi irrelevant)
        pa, pb = np.cos(sa[0] / 2) ** 2, np.cos(sb[0] / 2) ** 2
        want = np.array([pa * pb, pa * (1 - pb), (1 - pa) * pb, (1 - pa) * (1 - pb)])
        classical_limit_err = max(classical_limit_err, float(np.abs(Q.outcome_probs(0.0, sa, sb) - want).max()))
    names = {"C": Q.C_, "D": Q.D_, "Q": Q.Q_}
    table = {}
    for g_label, g in (("0", 0.0), ("pi/2", np.pi / 2)):
        table[g_label] = {a + b: list(Q.payoffs(g, names[a], names[b])) for a in names for b in names}
    ne_status = {}
    for g_label, g in (("0", 0.0), ("pi/2", np.pi / 2)):
        for lab, s in names.items():
            best, arg = Q.best_deviation_gain(g, s, 121, 121)
            mine = Q.payoffs(g, s, s)[0]
            ne_status[f"{lab}{lab}@gamma={g_label}"] = {"payoff": mine, "best_deviation_payoff": best, "best_deviation": list(arg),
                                                        "is_symmetric_nash_on_grid": bool(best <= mine + 1e-9)}
    # QQ payoff and best deviation against Q as function of gamma, and bisected threshold
    gam = np.linspace(0, np.pi / 2, 61)
    qq_payoff = [Q.payoffs(g, Q.Q_, Q.Q_)[0] for g in gam]
    dev = [Q.best_deviation_gain(g, Q.Q_, 121, 61)[0] for g in gam]
    lo, hi = 0.0, np.pi / 2
    for _ in range(40):
        mid = (lo + hi) / 2
        if Q.best_deviation_gain(mid, Q.Q_, 181, 91)[0] > 3 + 1e-9:
            lo = mid
        else:
            hi = mid
    # heat-map: Alice payoff against Bob = Q at gamma = pi/2 and gamma = 0.3 (below threshold)
    th = np.linspace(0, np.pi, 61)
    ph = np.linspace(0, np.pi / 2, 61)
    heat = {}
    for g_label, g in (("pi/2", np.pi / 2), ("0.4", 0.4)):
        heat[g_label] = [[Q.payoffs(g, (a, b), Q.Q_)[0] for b in ph] for a in th]
    # full SU(2) strategy space against Q at gamma = pi/2
    UQ = Q.U(*Q.Q_)
    best_su2 = 0.0
    r2 = np.random.default_rng(0)
    for _ in range(8 if quick else 30):
        x0 = r2.uniform(-3, 3, 3)
        res = minimize(lambda v: -Q.payoff_unitary(np.pi / 2, Q.su2_from_params(*v), UQ), x0)
        best_su2 = max(best_su2, float(-res.fun))
    # induced classical 3x3 game on {C, D, Q}
    S = [Q.C_, Q.D_, Q.Q_]
    A = np.array([[Q.payoffs(np.pi / 2, a, b)[0] for b in S] for a in S])
    B = np.array([[Q.payoffs(np.pi / 2, a, b)[1] for b in S] for a in S])
    se = G.support_enumeration(A, B)
    lh = [G.lemke_howson(A, B, k) for k in range(6)]
    return {
        "max_abs_diff_direct_vs_tensor": d_direct_closed, "max_abs_diff_direct_vs_sympy_closed_form": d_direct_analytic, "n_random_checks": n,
        "classical_limit_max_err": classical_limit_err, "payoff_table": table, "ne_status": ne_status,
        "gamma": gam.tolist(), "qq_payoff_vs_gamma": qq_payoff, "best_deviation_vs_q": dev,
        "gamma_threshold_numeric": lo, "gamma_threshold_formula_arcsin_sqrt_2_over_5": float(np.arcsin(np.sqrt(0.4))),
        "heatmap": {"theta": th.tolist(), "phi": ph.tolist(), "payoff": heat},
        "su2_best_payoff_vs_Q": best_su2,
        "induced_3x3": {"A": A.tolist(), "B": B.tolist(), "se": [[x.tolist(), y.tolist()] for x, y in se],
                        "lh": [[x.tolist(), y.tolist()] for x, y in lh]},
    }


# ======================================================================================================== cognition
def _matched(sampler, K: int, rng, lo: float = 0.04, hi: float = 0.10, batch: int = 400) -> np.ndarray:
    """Rejection-sample pairs whose order-effect TV lies in [lo, hi] so quantum and classical generators have comparable effect sizes."""
    keep: list[np.ndarray] = []
    while len(keep) < K:
        P = sampler(batch, rng)
        tv = C.order_effect_tv(P)
        keep.extend(P[(tv >= lo) & (tv <= hi)])
    return np.array(keep[:K])


def _sample_q2(n, rng):
    a, f = C.random_quantum_params(n, rng, f_range=(0.0, np.pi / 2))
    return C.quantum_probs(a, f)


def _sample_q4(n, rng, dim=4, rank=2):
    out = []
    for _ in range(n):
        psi = rng.standard_normal(dim)
        psi /= np.linalg.norm(psi)
        out.append(C.quantum_probs_general(psi, C.random_projector(dim, rank, rng), C.random_projector(dim, rank, rng)))
    return np.array(out)


def _make_P(gen: str, K: int, rng) -> np.ndarray:
    if gen == "quantum":            # 2-D real quantum model, order effects matched to the classical generators (TV in [0.04, 0.10])
        return _matched(_sample_q2, K, rng)
    if gen == "quantum_large":      # same family, unmatched parameter range: order effects much larger than the classical generators'
        a, f = C.random_quantum_params(K, rng)
        return C.quantum_probs(a, f)
    if gen == "quantum_4d":         # QQ-compliant but NOT the fitted 2-D family (random rank-2 projectors in R^4), matched effect size
        return _matched(_sample_q4, K, rng, batch=60)
    if gen == "classical_noorder":
        j, k = C.random_anchor_params(K, rng, 0.0)
        return C.anchor_probs(j, k)
    if gen == "classical_weak":
        j, k = C.random_anchor_params(K, rng, 0.3)
        return C.anchor_probs(j, k)
    if gen == "classical_strong":
        j, k = C.random_anchor_params(K, rng, 1.2)
        return C.anchor_probs(j, k)
    if gen == "classical_QQsilent":
        j, k = C.silent_classical_pairs(K, 1.0, rng)
        return C.anchor_probs(j, k)
    raise ValueError(gen)


def run_cognition(quick: bool) -> dict:
    qq_rank = []
    for dim, ra, rb in ((2, 1, 1), (3, 1, 1), (4, 1, 2), (4, 2, 2), (5, 2, 3), (6, 1, 5), (6, 3, 3)):
        qq_rank.append({"dim": dim, "rank_a": ra, "rank_b": rb, "max_gap": C.qq_gap_random(dim, ra, rb, 200 if quick else 2000, 0)})
    povm = [{"dim": d, "max_gap": C.qq_gap_povm_random(d, 200 if quick else 2000, 0)} for d in (2, 3, 4)]
    K = 6
    gens = ["quantum", "quantum_4d", "quantum_large", "classical_noorder", "classical_weak", "classical_strong", "classical_QQsilent"]
    Ns = [200, 1000, 4000] if quick else [100, 400, 1500, 6000]
    reps = 4 if quick else 12
    models = ("noorder", "quantum", "anchor")
    results = []
    rng = np.random.default_rng(2024)
    t0 = time.time()
    for gen in gens:
        for N in Ns:
            bic_choice = {m: 0 for m in models}
            aic_choice = {m: 0 for m in models}
            cv_choice = {m: 0 for m in models}
            qq_rej = 0
            chi_rej = 0
            n_cv = 0
            q_vals, order_tv, dbic = [], [], []
            for r in range(reps):
                P = _make_P(gen, K, rng)
                order_tv.append(float(np.mean(C.order_effect_tv(P))))
                counts = C.draw_counts(P, N, rng)
                sel = C.select_models(counts, "bic")
                bic_choice[sel["best"]] += 1
                aic_choice[min(models, key=lambda m: sel["fits"][m]["aic"])] += 1
                dbic.append(sel["fits"]["quantum"]["bic"] - sel["fits"]["anchor"]["bic"])
                tq = C.qq_test(counts)
                qq_rej += abs(tq["z"]) > 1.96
                from scipy.stats import chi2
                chi_rej += tq["chi2_pairs"] > chi2.ppf(0.95, tq["df"])
                q_vals.append(tq["q"])
                if r < max(2, reps // 3):
                    cv = C.cv_loglik(counts, seed=r)
                    cv_choice[max(models, key=lambda m: cv[m])] += 1
                    n_cv += 1
            results.append({"generator": gen, "N_per_cell": N, "reps": reps, "bic_choice": bic_choice, "aic_choice": aic_choice,
                            "cv_choice": cv_choice, "cv_reps": n_cv, "qq_pooled_z_reject_frac": qq_rej / reps, "qq_chi2_reject_frac": chi_rej / reps,
                            "mean_q": float(np.mean(q_vals)), "mean_order_effect_tv": float(np.mean(order_tv)),
                            "mean_bic_quantum_minus_anchor": float(np.mean(dbic))})
            print(f"    {gen:20s} N={N:5d} bic={bic_choice} qq_rej={qq_rej / reps:.2f}  ({time.time() - t0:.0f}s)", flush=True)
    # illustration data: disagreement probabilities per order for one quantum and one classical-strong generator set (truth, K pairs)
    r2 = np.random.default_rng(5)
    illus = {}
    for gen in ("quantum", "quantum_4d", "classical_strong", "classical_QQsilent"):
        P = _make_P(gen, 8, r2)
        d = C.disagree_by_order(P)
        illus[gen] = {"disagree_AB": d[:, 0].tolist(), "disagree_BA": d[:, 1].tolist()}
    return {"qq_rank_checks": qq_rank, "qq_povm_checks": povm, "selection": results, "K_pairs": K, "models": list(models), "illustration": illus}


# ======================================================================================================== entry
def run(quick: bool) -> list[dict]:
    t0 = time.time()
    recs = []
    with threadpool_limits(limits=1):
        m = run_nash(quick)
        recs.append(record_run("p7games_nash", {"quick": quick}, m, _prov(7, "bimatrix Nash: support enumeration vs Lemke-Howson; replicator dynamics")))
        _t("nash", t0)
        m = run_micro(quick)
        recs.append(record_run("p7games_micro", {"quick": quick}, m, _prov(11, "Kyle, Glosten-Milgrom, auctions: closed forms vs Monte Carlo (model analogies)")))
        _t("micro", t0)
        m = run_abm(quick)
        recs.append(record_run("p7games_abm", {"quick": quick, "n_events": m["n_events"], "seeds": m["seeds"]}, m,
                               _prov(0, "zero-intelligence order book; stylized facts MEASURED on simulated output only")))
        _t("abm", t0)
        m = run_ewl(quick)
        recs.append(record_run("p7games_ewl", {"quick": quick}, m, _prov(1, "EWL quantum prisoner's dilemma, classically simulated 4x4 unitaries")))
        _t("ewl", t0)
        m = run_cognition(quick)
        recs.append(record_run("p7games_cognition", {"quick": quick, "K_pairs": m["K_pairs"]}, m,
                               _prov(2024, "simulated respondents from known quantum and classical generators; NO survey data used or available")))
        _t("cognition", t0)
    return recs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    print([r["name"] for r in run(a.quick)])
