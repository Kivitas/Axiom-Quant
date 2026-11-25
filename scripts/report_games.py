"""Report section for the games module.  Every number is read from recorded JSON runs (p7games_*); all data are simulated."""

from __future__ import annotations

import pathlib

import numpy as np

from axiom.core.registry import load_run
from axiom.viz import plots_games as pg


def _pm(v, nd=4):
    return f"{v[0]:.{nd}f} ± {v[1]:.{nd}f}"


def build(fig_dir: pathlib.Path) -> list[str]:
    fig_dir = pathlib.Path(fig_dir)
    nash, mic, abm, ewl, cog = (load_run(n) for n in ("p7games_nash", "p7games_micro", "p7games_abm", "p7games_ewl", "p7games_cognition"))
    pg.replicator(nash, fig_dir / "games_nash_replicator.png")
    pg.kyle(mic, fig_dir / "games_kyle.png")
    pg.glosten_milgrom(mic, fig_dir / "games_glosten_milgrom.png")
    pg.auctions(mic, fig_dir / "games_auctions.png")
    pg.abm(abm, fig_dir / "games_abm.png")
    pg.ewl(ewl, fig_dir / "games_ewl.png")
    pg.cognition(cog, fig_dir / "games_cognition.png")

    L: list[str] = []
    w = L.append
    w("## Games: classical equilibria, market-microstructure games, an EWL quantum game, and quantum-probability order effects\n")
    w("> `axiom/games/games.py`, `games_quantum.py`, `games_cognition.py`. EVERYTHING is simulated (synthetic=True). The economic models are model analogies, "
      "not estimates from real markets. The quantum code is a classical numpy simulation (4x4 matrices); no quantum advantage is claimed or measured. "
      "No survey or experimental data are available, so section 3 says only what is identifiable on simulated respondents.\n")
    w("| record | run id | code version |\n|---|---|---|")
    for r in (nash, mic, abm, ewl, cog):
        w(f"| {r['name']} | `{r['run_id']}` | `{r['code_version'][:12]}` |")

    # ------------------------------------------------------------------ 1a Nash + replicator
    n = nash["metrics"]
    w("\n### 1a. Bimatrix Nash equilibria and replicator dynamics\n")
    w("Support enumeration (all equal-size supports, linear indifference systems) and Lemke-Howson (von Stengel tableau, one run per dropped label) are two independent "
      "algorithms. The reference equilibria below were derived by hand from the indifference conditions; two of my first hand derivations (Chicken, 3-strategy "
      "coordination) were WRONG and were caught by the solver and corrected before recording.\n")
    w("![Nash and replicator](figures/games_nash_replicator.png)\n")
    w("| game | known NE | SE found | SE spurious | LH distinct found (all labels) | LH spurious | max best-response gap |\n|---|---|---|---|---|---|---|")
    for r in n["named"]:
        w(f"| {r['game']} | {r['n_known']} | {r['se_found']} | {r['se_spurious']} | {r['lh_distinct_found']} | {r['lh_spurious']} | {r['max_gap']:.1e} |")
    rd = n["random"]
    lh_txt = ", ".join(f"{r['game']} {r['lh_distinct_found']} of {r['n_known']}" for r in n["named"] if r["lh_distinct_found"] < r["n_known"])
    w(f"\nRandom games ({rd['n_games']} games, 2-5 actions each): {rd['lh_runs']} Lemke-Howson runs, {rd['lh_not_in_se_or_not_nash']} were not a Nash equilibrium or not in the "
      f"enumerated set; mean number of equilibria {rd['mean_n_equilibria']:.2f}; fraction of games with an odd number of equilibria {rd['frac_odd_count']:.3f} (the generic-game parity result, "
      "measured here, not assumed). Lemke-Howson reaches only some equilibria (distinct equilibria found over all labels: " + lh_txt + "): it finds ONE equilibrium per run, enumeration finds all (at exponential cost in the number of actions).\n")
    rp = n["replicator"]
    finals = ", ".join(f"{r['final']:.6f}" for r in rp["hawk_dove"]["runs"])
    w(f"Replicator dynamics (DOP853, rtol 1e-11): Hawk-Dove (V=2, C=3) converges to x_H = {finals} from four starting points "
      f"(ESS V/C = {rp['hawk_dove']['ess']:.6f}); in rock-paper-scissors the product x1x2x3 is conserved to {rp['rps']['product_max_dev']:.1e} over t in [0, 200] (closed orbits, no convergence to the "
      f"Nash point); Prisoner's Dilemma cooperator share {rp['pd_final_cooperate']:.1e} at t = 40.\n")

    # ------------------------------------------------------------------ 1b Kyle
    m = mic["metrics"]
    k = m["kyle"]
    s = k["sim"]
    cf = k["closed_form"]
    w("\n### 1b. Kyle (1985) single-period equilibrium\n")
    w(f"v ~ N(p0, S0 = {k['s0sq']}), noise u ~ N(0, su = {k['su']}), informed x = beta (v - p0), price p = p0 + lam (x + u). Closed forms: beta = su/sqrt(S0), lam = sqrt(S0)/(2 su), "
      f"E[informed profit] = su sqrt(S0)/2, Var(v | y) = S0/2. The fixed-point iteration beta <- 1/(2 lam), lam <- beta S0/(beta^2 S0 + su^2) converges to "
      f"({k['fixed_point_beta_lam'][0]:.6f}, {k['fixed_point_beta_lam'][1]:.6f}).\n")
    w("![Kyle](figures/games_kyle.png)\n")
    w(f"| quantity | closed form | simulated ({k['n']:,} auctions) | s.e. |\n|---|---|---|---|")
    w(f"| lam (OLS of v-p0 on order flow) | {cf['lam']:.5f} | {s['lam_hat']:.5f} | {s['lam_se']:.5f} |")
    w(f"| posterior variance | {cf['post_var']:.4f} | {s['post_var_hat']:.4f} | {s['post_var_se']:.4f} |")
    w(f"| informed expected profit | {cf['informed_profit']:.4f} | {s['informed_profit_hat']:.4f} | {s['informed_profit_se']:.4f} |")
    w(f"| noise-trader expected loss | {cf['informed_profit']:.4f} | {s['noise_loss_hat']:.4f} | {s['noise_loss_se']:.4f} |")
    w(f"| market-maker expected profit | 0 | {s['mm_profit_hat']:.4f} | {s['mm_profit_se']:.4f} |")
    w(f"| informed best-response beta (grid step {s['beta_grid_step']:.4f}) | {cf['beta']:.4f} | {s['beta_best_response']:.4f} | - |")
    dev = [(r["lam_hat"] - r["lam"]) / r["lam_se"] for r in k["grid"]]
    w(f"\nAcross {len(k['grid'])} random (S0, su) settings the standardised error (lam_hat - lam)/s.e. has mean {np.mean(dev):.2f} and max |.| {np.max(np.abs(dev)):.2f}.\n")

    # ------------------------------------------------------------------ 1c GM
    g = m["gm"]
    w("\n### 1c. Glosten-Milgrom (1985) sequential trade\n")
    w(f"Two values ({g['v_low']}, {g['v_high']}); a fraction mu of arrivals is informed (buys iff high), the rest trade randomly. Ask = E[V | buy], bid = E[V | sell] from Bayes' rule; "
      "at theta = 1/2 the spread equals (V_high - V_low) mu, which the table confirms.\n")
    w("![Glosten-Milgrom](figures/games_glosten_milgrom.png)\n")
    w("| prior theta | mu | bid | ask | spread | MM profit on buys (s.e.) | MM profit on sells (s.e.) |\n|---|---|---|---|---|---|---|")
    for c in g["cases"]:
        w(f"| {c['theta']} | {c['mu']} | {c['bid']:.3f} | {c['ask']:.3f} | {c['spread']:.3f} | {c['mm_profit_on_buys']:.3f} ({c['mm_profit_on_buys_se']:.3f}) | "
          f"{c['mm_profit_on_sells']:.3f} ({c['mm_profit_on_sells_se']:.3f}) |")
    zs = [abs(c[k] / c[k + "_se"]) for c in g["cases"] for k in ("mm_profit_on_buys", "mm_profit_on_sells")]
    w(f"\nLargest |profit / s.e.| among these {len(zs)} zero-profit tests: {max(zs):.2f}. Under the null (zero profit) the chance of one of 8 tests reaching 3 s.e. is about 2%; this is flagged rather than explained away (the unit test on a different seed passes at 4 s.e.).\n")
    sq = g["sequence"]
    w(f"\nSequence of {g['n_steps']} trades with Bayesian quote updating: mean one-step change in the expected value {sq['price_increment_mean']:.4f} ± {sq['price_increment_se']:.4f} (a martingale); "
      f"mean posterior P(high) after {g['n_steps']} trades {sq['belief_path_high'][-1]:.3f} when the truth is high and {sq['belief_path_low'][-1]:.3f} when low (learning is slow at mu = {g['mu']}).\n")

    # ------------------------------------------------------------------ 1d auctions
    a = m["auctions"]
    w("\n### 1d. Auctions: revenue equivalence by simulation, and where it fails\n")
    w(f"n iid U[0,1] values, {a['n_auctions']:,} auctions per cell. Second price: bid = value. First price (CRRA u = x^rho): bid = (n-1)/(n-1+rho) v. All-pay (risk neutral): bid = (n-1)/n v^n. "
      "Risk-neutral revenue is (n-1)/(n+1) in all three; with rho < 1 the first-price revenue is (n-1)/(n-1+rho) n/(n+1) > second-price revenue.\n")
    w("![Auctions](figures/games_auctions.png)\n")
    w("| n | (n-1)/(n+1) | second | first | all-pay | first, rho = 0.5 (closed form) |\n|---|---|---|---|---|---|")
    for r in a["rows"]:
        w(f"| {r['n_bidders']} | {r['second']['closed_form']:.4f} | {r['second']['mean']:.4f} ± {r['second']['se']:.4f} | {r['first']['mean']:.4f} ± {r['first']['se']:.4f} | "
          f"{r['all_pay']['mean']:.4f} ± {r['all_pay']['se']:.4f} | {r['first_rho_0.5']['mean']:.4f} ± {r['first_rho_0.5']['se']:.4f} ({r['first_rho_0.5']['closed_form']:.4f}) |")
    br = a["best_response"]
    w(f"\nBest-response by simulation (value 0.8, n = 4): first price argmax bid {br['first_price']['argmax_bid']:.3f} (equilibrium {br['first_price']['equilibrium_bid']:.3f}); "
      f"rho = 0.5: {br['first_price_rho_0.5']['argmax_bid']:.3f} (equilibrium {br['first_price_rho_0.5']['equilibrium_bid']:.4f}); second price argmax {br['second_price']['argmax_bid']:.3f} (truthful = 0.8).\n")

    # ------------------------------------------------------------------ 1e ABM
    w("\n### 1e. Zero-intelligence order book with informed traders: measured stylized facts\n")
    c0, c1, c2 = abm["metrics"]["configs"]
    w(f"A unit-size limit-order-book simulation ({abm['metrics']['n_events']:,} events per run, {len(abm['metrics']['seeds'])} seeds per configuration): noise limit orders placed at the opposite best minus an "
      "exponential offset, noise market orders, uniform cancellations, and informed market orders that trade toward a +-1-tick random-walk fundamental. All statistics below are MEASURED on this "
      "simulator's output (block returns over 50 events); no literature value is quoted and none is claimed to match any real market. Mean ± s.e. across seeds.\n")
    w("![ABM](figures/games_abm.png)\n")
    w("| statistic | noise only | informed 3% | informed 10% |\n|---|---|---|---|")
    for key, lab, nd in (("excess_kurtosis", "excess kurtosis of block returns", 3), ("mean_spread", "mean spread (ticks)", 3), ("rmse_mid_vs_fund", "RMSE of mid vs fundamental (ticks)", 2),
                         ("corr_mid_fund_blocks", "corr(mid, fundamental), 200-event blocks", 3), ("corr_dmid_dfund_blocks", "corr of block changes", 3),
                         ("ret_flow_corr", "corr(return, same-block signed flow)", 3), ("ret_lead_flow_corr", "corr(flow, next-block return)", 3)):
        w(f"| {lab} | {_pm(c0['stats'][key], nd)} | {_pm(c1['stats'][key], nd)} | {_pm(c2['stats'][key], nd)} |")
    w(f"| ACF(1) of returns | {c0['stats']['acf_ret'][0]:.3f} | {c1['stats']['acf_ret'][0]:.3f} | {c2['stats']['acf_ret'][0]:.3f} |")
    w(f"| ACF(1), ACF(5) of abs. returns | {c0['stats']['acf_abs_ret'][0]:.3f}, {c0['stats']['acf_abs_ret'][4]:.3f} | {c1['stats']['acf_abs_ret'][0]:.3f}, {c1['stats']['acf_abs_ret'][4]:.3f} | "
      f"{c2['stats']['acf_abs_ret'][0]:.3f}, {c2['stats']['acf_abs_ret'][4]:.3f} |")
    w(f"| ACF(1) of order signs | {c0['stats']['acf_sign'][0]:.3f} | {c1['stats']['acf_sign'][0]:.3f} | {c2['stats']['acf_sign'][0]:.3f} |")
    w("\nReading (measured, simulator only): the informed share is what makes the mid-quote track the fundamental (RMSE falls by an order of magnitude); fat-ish tails (positive excess kurtosis) and "
      "short-lived volatility clustering (positive ACF of |returns| decaying within a few blocks) appear even with zero-intelligence noise traders; returns are strongly negatively "
      "autocorrelated at lag 1 (mean reversion of the mid), and noise order signs are uncorrelated by construction, so persistent order-flow autocorrelation is NOT reproduced. "
      "Stylized facts of real markets are not claimed to be reproduced.\n")

    # ------------------------------------------------------------------ 2 EWL
    e = ewl["metrics"]
    w("\n### 2. Eisert-Wilkens-Lewenstein quantum prisoner's dilemma\n")
    w("Two qubits (|0> = C, |1> = D), J(gamma) = exp(-i gamma/2 sigma_y x sigma_y), U(theta, phi) = [[e^{i phi} cos(theta/2), sin(theta/2)], [-sin(theta/2), e^{-i phi} cos(theta/2)]], "
      "psi_f = J^† (U_A x U_B) J |00>, payoffs (3, 0, 5, 1). C = U(0,0), D = U(pi,0), Q = U(0, pi/2).\n")
    w("![EWL](figures/games_ewl.png)\n")
    w("| check | result |\n|---|---|")
    w(f"| direct 4x4 (kron + expm) vs independent tensor-contraction code, {e['n_random_checks']} random settings | max abs amplitude difference {e['max_abs_diff_direct_vs_tensor']:.1e} |")
    w(f"| direct simulation vs closed-form amplitudes (derived symbolically with sympy) | {e['max_abs_diff_direct_vs_sympy_closed_form']:.1e} |")
    w(f"| gamma = 0: outcome distribution = product of Bernoulli(cos^2(theta/2)) (classical mixed play), phi irrelevant | max error {e['classical_limit_max_err']:.1e} |")
    t0, t1 = e["payoff_table"]["0"], e["payoff_table"]["pi/2"]
    w(f"| gamma = 0 payoffs C-C, C-D, D-D, Q-Q (Alice, Bob) | {t0['CC']}, {[round(x, 6) for x in t0['CD']]}, {t0['DD']}, {t0['QQ']} (Q = C up to a phase when unentangled) |")
    w(f"| gamma = pi/2 payoffs Q-Q, D-Q, D-D, C-Q | {t1['QQ']}, {[round(x, 6) for x in t1['DQ']]}, {t1['DD']}, {t1['CQ']} |")
    for key in ("CC@gamma=0", "DD@gamma=0", "QQ@gamma=0", "DD@gamma=pi/2", "QQ@gamma=pi/2"):
        v = e["ne_status"][key]
        w(f"| symmetric Nash on the (theta, phi) grid? {key} | {v['is_symmetric_nash_on_grid']} (payoff {v['payoff']:.3f}, best deviation {v['best_deviation_payoff']:.3f}) |")
    w(f"| smallest gamma for which Q x Q is Nash (bisection on the grid best response) | {e['gamma_threshold_numeric']:.6f}; arcsin sqrt((t-r)/(t-s)) = arcsin sqrt(2/5) = {e['gamma_threshold_formula_arcsin_sqrt_2_over_5']:.6f} |")
    w(f"| best reply to Q at gamma = pi/2 over ALL of SU(2) (multi-start BFGS) | {e['su2_best_payoff_vs_Q']:.4f} (> 3: Q x Q is not an equilibrium of the unrestricted game) |")
    ig = e["induced_3x3"]
    w(f"| induced classical 3x3 game on {{C, D, Q}} at gamma = pi/2: Nash equilibria (support enumeration) | {ig['se']} (unique; Lemke-Howson from all 6 labels agrees) |")
    w("\n**What is and is not quantum.** The payoff table of the 3x3 game on {C, D, Q} is an ordinary classical bimatrix game, and the continuous (theta, phi) game is an ordinary normal-form "
      "game whose payoff function happens to be computed from a 4x4 unitary. J is fixed and public; at gamma = 0 the game reduces to the classical PD (verified to rounding error) and "
      "at gamma = pi/2 the 'resolution' (Q, Q) -> (3, 3) comes from ENLARGING the strategy set with Q, an action that beats D (it pays 5 against D) but does not exist in the classical corner game. "
      "With the unrestricted SU(2) strategy set the equilibrium disappears (best reply payoff above), and the threshold value depends on the chosen payoff numbers; the construction "
      "does not show that quantum mechanics solves the dilemma, only that changing the strategy space changes the equilibria. Entanglement (a non-local correlation resource) is genuinely "
      "present in the state, but the equilibrium result uses it only through the payoff function above, which a classical designer could tabulate; no Bell-type advantage is tested here.\n")

    # ------------------------------------------------------------------ 3 cognition
    c = cog["metrics"]
    w("\n### 3. Quantum probability: order effects, the QQ equation, model selection on simulated respondents\n")
    w("**No real survey data are available or used.** Respondents are simulated from two known generators and the question is identifiability: can a QQ test or a model-selection "
      "criterion tell a quantum-probability model from a classical (Bayesian-flavoured) order-dependent anchoring model? "
      f"Design: K = {c['K_pairs']} question pairs, between-subjects orders (A first or B first), N respondents per (pair, order) cell, yes/no answers.\n")
    w("- **Quantum** (2-D): real 2-D Hilbert space, state (cos a, sin a), yes_A = e1, yes_B = (cos f, sin f), sequential projective measurement; 2 parameters per pair.\n"
      "- **quantum_4d**: random rank-2 projectors on a random state in R^4 (also QQ-compliant, but NOT inside the fitted 2-D family): a misspecification check.\n"
      "- **Classical anchoring**: latent joint p(a,b) (3 parameters per pair) shared by both orders; the second answer's odds are multiplied by exp(+kappa) after a 'yes' first answer, exp(-kappa) after 'no' "
      "(4 parameters per pair). kappa = 0 is 'no order effect'; 'QQ-silent' pairs have kappa = 1 and the joint tuned by root finding so that P(disagree) is exactly order-invariant even though the "
      "order effect is real.\n"
      "- Quantum generators are rejection-sampled to order-effect sizes (total variation between the two orders' joint distributions) of 0.04-0.10, comparable to the classical ones, except 'quantum_large' (unmatched).\n")
    w("QQ equation: P_AB(A=y,B=n) + P_AB(A=n,B=y) = P_BA(B=y,A=n) + P_BA(B=n,A=y) (disagreement probability is order-invariant).\n")
    w("| dim | rank(yes_A) | rank(yes_B) | max |P_AB(disagree) - P_BA(disagree)| over random states |\n|---|---|---|---|")
    for r in c["qq_rank_checks"]:
        w(f"| {r['dim']} | {r['rank_a']} | {r['rank_b']} | {r['max_gap']:.1e} |")
    w("\nThe QQ equation holds to rounding error for every pair of projective two-outcome measurements, including unequal ranks (I expected a failure there and measured none; the algebraic proof is "
      "in the module docstring). It FAILS for unsharp (POVM / Lueders) measurements: max gap "
      + ", ".join(f"{r['max_gap']:.3f} (dim {r['dim']})" for r in c["qq_povm_checks"]) + ".\n")
    w("![Model selection](figures/games_cognition.png)\n")
    w("Top row: share of simulated datasets where BIC picks each of {no-order classical, quantum 2-D, classical anchoring}. Bottom row: rejection rate of the QQ test (pooled z and per-pair chi-square; the dotted line is the nominal 5%).\n")
    w("| generator | N per cell | mean order-effect TV | BIC picks (noorder / quantum / anchor) | AIC picks | CV picks (n) | QQ z rejects | QQ chi2 rejects |\n|---|---|---|---|---|---|---|---|")
    for r in c["selection"]:
        b, ai, cv = r["bic_choice"], r["aic_choice"], r["cv_choice"]
        w(f"| {r['generator']} | {r['N_per_cell']} | {r['mean_order_effect_tv']:.3f} | {b['noorder']} / {b['quantum']} / {b['anchor']} | {ai['noorder']} / {ai['quantum']} / {ai['anchor']} | "
          f"{cv['noorder']} / {cv['quantum']} / {cv['anchor']} ({r['cv_reps']}) | {r['qq_pooled_z_reject_frac']:.2f} | {r['qq_chi2_reject_frac']:.2f} |")
    w(f"\n(`reps` = {c['selection'][0]['reps']} datasets per row, so a share has a binomial s.e. up to about 0.14; QQ rejection rates under a true null should be near 0.05.)\n")
    w("**Where it cannot discriminate (limits).** (i) The QQ test only sees the disagreement probability; QQ-silent classical models with real order effects pass it at about the nominal rate at every N, "
      "so QQ-satisfaction is NOT evidence for a quantum model (see the QQ-silent rows). Model selection can still separate them because the 2-D quantum family also imposes reciprocity and other "
      "constraints, but only once N is large enough (BIC prefers the parsimonious no-order model at small N). (ii) Weak anchoring (small kappa) is indistinguishable from no order effect until N is large. "
      "(iii) A quantum generator outside the fitted 2-D family (quantum_4d) is judged by the table above: see which model BIC picks there; if it picks the classical anchoring model, that is "
      "misspecification of the quantum family, not evidence for classical cognition. (iv) The comparison is within three hand-built families with similar flexibility choices; other classical models "
      "(e.g. with latent-class heterogeneity) or other quantum dimensions could change the picture. (v) None of this is evidence about how real respondents behave.\n")
    return L
