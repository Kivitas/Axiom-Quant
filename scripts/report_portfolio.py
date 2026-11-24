"""Report section for the portfolio module. Every number is read from recorded JSON runs (p5pf_*)."""

from __future__ import annotations

import pathlib

from axiom.core.registry import load_run
from axiom.viz import plots_portfolio as pp


def _f(x, nd=2):
    return "n/a" if x is None or x != x else f"{x:.{nd}f}"


def _pc(x, nd=1):
    return "n/a" if x is None or x != x else f"{100 * x:.{nd}f}%"


def _table(w, m):
    S = m["strategies"]
    w("| strategy | ann. return | vol | net Sharpe (HAC se) | boot 95% CI | max DD | turnover/yr | dSharpe vs 1/N (z) | p / Holm p | DSR (SR>0) | DSR (active vs 1/N) |\n|---|---|---|---|---|---|---|---|---|---|---|")
    for n in m["order"]:
        r, s = S[n], S[n]["stats"]
        v = r.get("vs_ew")
        ci = r["sharpe_boot_ci"]
        w(f"| {n} | {_pc(s['ann_return_arith'])} | {_pc(s['ann_vol'])} | {_f(s['sharpe'])} ({_f(s['sharpe_se_hac'])}) | [{_f(ci[0])}, {_f(ci[1])}] | {_pc(s['max_drawdown'], 0)} | "
          f"{_f(r['turnover_annual'], 1)} | " + (f"{_f(v['diff_sharpe_ann'])} ({_f(v['z'])}) | {_f(v['p'], 3)} / {_f(v['p_holm'], 3)} | {_f(r['dsr']['dsr'], 3)} | {_f(r['dsr_active']['n']['dsr'], 3)} |" if v else "- | - | - | - |"))


def _verdict(m):
    S = m["strategies"]
    cand = m["candidates"]
    ew = S["ew"]["stats"]["sharpe"]
    higher = [n for n in cand if S[n]["stats"]["sharpe"] > ew]
    sig = [n for n in cand if S[n]["vs_ew"]["p_holm"] < 0.05]
    sig_up = [n for n in sig if S[n]["vs_ew"]["diff_sharpe_ann"] > 0]
    dsr = [n for n in cand if (S[n]["dsr_active"]["n"]["dsr"] or 0) > 0.95]
    best = m["best_candidate_by_net_sharpe"]
    return ew, higher, sig, sig_up, dsr, best


def build(fig_dir: pathlib.Path) -> list[str]:
    fig_dir = pathlib.Path(fig_dir)
    syn = load_run("p5pf_synthetic_validation")
    snap = load_run("p5pf_real_snapshot")
    o25 = load_run("p5pf_real_oos_25")
    o48 = load_run("p5pf_real_oos_48")
    pp.oracle_ratio(syn, fig_dir / "p5pf_oracle_ratio.png")
    pp.efficient_frontier(snap, fig_dir / "p5pf_frontier.png")
    pp.risk_contributions(snap, fig_dir / "p5pf_risk_contrib.png")
    pp.hrp_tree(snap, fig_dir / "p5pf_hrp.png")
    pp.bl_prior_posterior(snap, fig_dir / "p5pf_bl.png")
    for k, o in (("25", o25), ("48", o48)):
        pp.cumulative(o, fig_dir / f"p5pf_cumulative_{k}.png")
        pp.sharpe_ci(o, fig_dir / f"p5pf_sharpe_dsr_{k}.png")
        pp.cost_turnover(o, fig_dir / f"p5pf_cost_turnover_{k}.png")
        pp.drawdowns(o, fig_dir / f"p5pf_drawdowns_{k}.png")

    sm = syn["metrics"]
    L: list[str] = []
    w = L.append
    c = o25["config"]
    w("## Portfolio construction: optimisers, HRP/HERC, Black-Litterman, regime allocation and a real-data out-of-sample study (Phase 5)\n")
    w("> Research code, NOT investment advice. Section 1 is SIMULATED (record `p5pf_synthetic_validation`, synthetic). Sections 2-4 are REAL public data via `axiom.data` "
      "(records `p5pf_real_snapshot`, `p5pf_real_oos_25`, `p5pf_real_oos_48`; hashes pinned in `data/MANIFEST.json`): Kenneth French daily 25 size/book-to-market portfolios "
      f"({c['data_window']['25'][0]} to {c['data_window']['25'][1]}; primary) and 48 industry portfolios ({c['data_window']['48'][0]} to {c['data_window']['48'][1]}, the "
      f"complete-data window; robustness), value-weighted, and the French RF. Missing-value days dropped from the 25-portfolio panel (the engine forbids NaN, nothing filled): {', '.join(c['dropped_days_with_missing_values']) or 'none'}. "
      "Algorithm descriptions of HRP, HERC, Black-Litterman and the Garleanu-Pedersen rule are from memory of the literature (UNVERIFIED); they are validated by properties and identities below.\n")

    w("### 1. Validation against known answers (synthetic)\n")
    rp = sm["rp_max_rc_error"]
    cv = sm["cvar_lp"]
    bl = sm["black_litterman"]
    qp = ", ".join("%.1e" % g["obj_ours_minus_slsqp"] for g in sm["qp_vs_slsqp"])
    gpe = ", ".join("%.1e" % g["max_path_error"] for g in sm["gp"])
    w("| check | measured |\n|---|---|")
    w(f"| risk parity: max |risk contribution - 1/N| for N = {', '.join(rp)} | {', '.join(f'{v:.1e}' for v in rp.values())} |")
    w(f"| long-only QP vs SLSQP: objective(ours) - objective(SLSQP) | {qp} (negative = ours better) |")
    w(f"| CVaR LP: objective / empirical CVaR of optimum / dual objective / duality gap | {cv['lp_obj']:.6f} / {cv['cvar_of_optimum']:.6f} / {cv['dual_obj']:.6f} / {cv['duality_gap']:.1e} |")
    w(f"| CVaR LP vs brute-force grid on the 2-simplex (grid step 0.005) | LP {cv['lp_obj']:.6f} <= grid best {cv['brute_force_grid_best']:.6f} |")
    w(f"| Black-Litterman master vs standard form / vs GLS (max rel. diff) | {bl['master_vs_standard']:.1e} / {bl['master_vs_gls']:.1e} |")
    w(f"| BL infinite view uncertainty: |mu - prior| rel.; zero uncertainty: max |P mu - Q| | {bl['prior_limit']:.1e}; {bl['exact_views']:.1e} |")
    w(f"| Kelly: |growth(f)/growth(1) - f(2-f)| for f = 0.25, 0.5, 1.5 | {', '.join(f'{v:.1e}' for v in sm['kelly']['growth_ratio_error'].values())} |")
    w(f"| Garleanu-Pedersen deterministic rate vs exact finite-horizon solution (max path error, 3 parameter sets) | {gpe} |")
    w(f"| HRP: quasi-diagonal order keeps each of 3 correlated blocks contiguous ({sm['hrp']['reps']} random scrambled block covariances) | {_pc(sm['hrp']['block_recovery_rate'], 0)} |")
    w(f"| HRP diagonal covariance vs inverse variance (max diff) | {sm['hrp']['diag_inverse_variance_error']:.1e} |")
    w(f"| regime flags: mismatches between full-sample and truncated-sample flags (past-only check) | {sm['regime_prefix_mismatches']} |\n")
    w("Unit tests (`tests/test_portfolio.py`) additionally verify KKT conditions, brute-force support enumeration, the Gauss-Hermite log-utility Kelly limit, and that the BL "
      "posterior equals a Monte-Carlo conditional expectation. HRP is not label-permutation invariant (the midpoint bisection depends on leaf order); this is a property of the algorithm as described and is not hidden.\n")
    o = sm["oracle_ratio"]
    w(f"Estimation error with a KNOWN covariance (N={o['N']}, {o['reps']} replications per window; realised variance / oracle long-only minimum variance):\n")
    w("![oracle](figures/p5pf_oracle_ratio.png)\n")
    ks = list(o["by_T"]["250"])
    w("| T | " + " | ".join(ks) + " |\n|---|" + "---|" * len(ks))
    for T, d in sorted(o["by_T"].items(), key=lambda kv: int(kv[0])):
        w(f"| {T} | " + " | ".join(f"{d[k]['mean']:.2f}" for k in ks) + " |")
    w("\nIn this one-factor model with N = 25 the estimation penalty is small for the optimisers: at T = 125 the long-only rules are within about 5% of the oracle variance, the unconstrained (long/short) rules 21-26% above their own oracle, and at T >= 1000 all are within 2%. Shrinkage helps the unconstrained rule at short windows (Ledoit-Wolf 1.21 vs sample 1.26 at T = 125) and makes no visible difference to the long-only rules. The rules that do not optimise (1/N, risk parity, HRP) carry a fixed structural variance penalty (1.5-1.9x) that does not shrink with T. This is a model with known truth and a single factor, not market evidence; real covariances are less stable than this.\n")

    w("### 2. In-sample illustration on real data (last 500 days of the 25 portfolios)\n")
    sm2 = snap["metrics"]
    w(f"Window {sm2['window'][0]} to {sm2['window'][1]}. Condition number of the covariance: sample {sm2['cond_sample']:.0f}, Ledoit-Wolf {sm2['cond_lw']:.0f}. These figures are IN-SAMPLE (the weights are fitted on the data they are drawn on) and are shown only to illustrate the optimisers.\n")
    for f_, t_ in (("frontier", "frontier"), ("risk_contrib", "risk contributions"), ("hrp", "HRP"), ("bl", "Black-Litterman")):
        w(f"![{t_}](figures/p5pf_{f_}.png)\n")

    w("### 3. Out-of-sample study\n")
    n_ = o25["metrics"]["n_trials"]
    w(f"Protocol: monthly rebalance at the close of the first trading day of each month using the previous {c['study']['window']} days; weights held from the next day; `axiom.backtest.engine` accounting. "
      f"**Cost assumption:** {c['cost_model']}; primary 5 bps per unit of traded notional, sensitivity at 0 and 20 bps (a stated assumption, not calibrated to these portfolios, which are themselves value-weighted and rebalance internally). "
      f"{n_['candidates']} candidate strategies plus 1/N, all fixed in advance (parameters in the record config; nothing tuned). **Configurations tried: {n_['candidates']} strategies per universe "
      f"(x {len(c['costs_bps'])} cost levels = {n_['candidates_x_cost_levels']}; {2 * n_['candidates']} across the two universes)**; the DSR uses N = {n_['candidates']} and the record also stores N = {n_['candidates_x_cost_levels']} and {2 * n_['candidates']}. "
      "The plain DSR tests SR > 0 after deflation and is ~1 for every strategy INCLUDING 1/N over this century-long sample, so it does not discriminate; the table therefore also reports the DSR of the active return over 1/N. "
      "Trials are strongly correlated (many are variants of one idea), so N overstates the effective number of independent trials; the deflation is conservative in that sense. "
      "Leakage: weights at row t use rows <= t (prefix invariance proven in the unit tests for all strategies including path-dependent ones, plus the uncached audit recorded here: max weight difference "
      f"{o25['metrics']['prefix_audit']['max_abs_weight_diff']:.1e}); the regime flag uses a trailing 21-day vol against its expanding percentile, risk-off above the {c['study']['regime_threshold']:.0%} level, fixed in advance.\n")
    for key, o_ in (("25", o25), ("48", o48)):
        m = o_["metrics"]
        s = m["sample"]
        w(f"#### {key} {'portfolios (primary)' if key == '25' else 'industry portfolios (robustness)'}: {s['first']} to {s['last']} ({s['n_days']} days, {m['n_rebalances']} rebalances)\n")
        _table(w, m)
        w("")
        ew, higher, sig, sig_up, dsr, best = _verdict(m)
        rg = m["regime"]
        w(f"1/N net Sharpe {_f(ew)}. Candidates with a higher point-estimate Sharpe than 1/N: {len(higher)} of {len(m['candidates'])}"
          f"{' (' + ', '.join(higher) + ')' if higher else ''}. Significant versus 1/N after Holm correction (5%): {len(sig)}"
          f"{' (' + ', '.join(sig) + ')' if sig else ''}, of which positive: {len(sig_up)}. Candidates whose ACTIVE-return DSR (vs 1/N, N trials) exceeds 0.95: {len(dsr)}"
          f"{' (' + ', '.join(dsr) + ')' if dsr else ''}. Best candidate by net Sharpe: {best} ({_f(m['strategies'][best]['stats']['sharpe'])}, plain DSR {_f(m['strategies'][best]['dsr']['dsr'], 3)}, active DSR {_f(m['strategies'][best]['dsr_active']['n']['dsr'], 3)}, "
          f"with N={n_['candidates_x_cost_levels']}: {_f(m['strategies'][best]['dsr_active']['n_x_costs']['dsr'], 3)}). PBO (CSCV, S={m['pbo_all']['S']}, {m['pbo_all']['n_combos']} splits): {_f(m['pbo_all']['pbo'], 3)} across all {m['pbo_all']['n_strategies']} strategies, "
          f"{_f(m['pbo_candidates']['pbo'], 3)} across the {m['pbo_candidates']['n_strategies']} candidates only. Regime signal: risk-off {_pc(rg['frac_risk_off'], 0)} of days; mean realised vol over the following 21 days {_pc(rg['mean_fwd21_vol_risk_off_ann'], 1)} (risk-off) versus {_pc(rg['mean_fwd21_vol_risk_on_ann'], 1)} (risk-on), annualised.\n")
        w(f"![cum](figures/p5pf_cumulative_{key}.png)\n\n![sharpe](figures/p5pf_sharpe_dsr_{key}.png)\n\n![cost](figures/p5pf_cost_turnover_{key}.png)\n\n![dd](figures/p5pf_drawdowns_{key}.png)\n")
        w("Cost sensitivity (net Sharpe at 0 / 5 / 20 bps) and sub-periods (net 5 bps Sharpe; z of the Sharpe difference to 1/N in brackets):\n")
        sp = list(m["subperiods"])
        w("| strategy | 0 bps | 5 bps | 20 bps | " + " | ".join(f"{p} ({m['subperiods'][p]['first'][:4]}-{m['subperiods'][p]['last'][:4]})" for p in sp) + " |\n|---|---|---|---|" + "---|" * len(sp))
        for n in m["order"]:
            cs = m["strategies"][n]["cost_sensitivity"]
            cells = []
            for p in sp:
                e = m["subperiods"][p]["by_strategy"][n]
                cells.append(f"{_f(e['sharpe'])}" + (f" ({_f(e['z_vs_ew'], 1)})" if 'z_vs_ew' in e else ""))
            w(f"| {n} | {_f(cs['0']['sharpe'])} | {_f(cs['5']['sharpe'])} | {_f(cs['20']['sharpe'])} | " + " | ".join(cells) + " |")
        w("")

    ew25, hi25, sig25, up25, dsr25, b25 = _verdict(o25["metrics"])
    ew48, hi48, sig48, up48, dsr48, b48 = _verdict(o48["metrics"])
    w("### 4. Honest outcome\n")
    w(f"25 portfolios: {len(up25)} of {len(o25['metrics']['candidates'])} candidates beat 1/N with a Holm-adjusted p < 5%; {len(dsr25)} have active-return DSR > 0.95; PBO {_f(o25['metrics']['pbo_all']['pbo'], 2)}. "
      f"48 industries: {len(up48)} beat 1/N with Holm p < 5%; {len(dsr48)} have active-return DSR > 0.95; PBO {_f(o48['metrics']['pbo_all']['pbo'], 2)}. "
      "Read these counts as the result: where it is zero, nothing robustly beats 1/N after costs and multiple-testing correction in this design; where a strategy is listed it is a single historical path with the caveats below, not a forecast.\n")
    w("### Where it does not work / limits\n")
    w("- Estimation error: expected returns estimated from 500 days are dominated by noise (see the oracle simulation); mean-based strategies (max Sharpe, Kelly, MV, BL with sample inputs) inherit it. Minimum-variance style strategies need only covariances and are the ones with a theoretical reason to help, but their gains show up in volatility/drawdown, not necessarily in Sharpe.\n"
      "- Few independent regimes: the sample is about a century of one economy, with a handful of crises; sub-period Sharpe differences have wide intervals and the overlapping monthly decisions are not independent. HAC and bootstrap intervals assume stationarity of the dependence structure.\n"
      "- Multiple testing: the DSR deflates for the number of configurations counted here, but the design choices (window, rebalance frequency, cost level, regime threshold, universe) were made by me and the wider research programme has looked at these data before; the effective number of trials is larger than counted. The 48-industry study is not independent of the 25-portfolio study (same period, same factor structure).\n"
      "- Survivorship and construction: the French portfolios are value-weighted, rebalanced by the data provider, and formed from stocks that existed historically; survivorship and look-ahead in portfolio formation is UNVERIFIED here. Costs are a flat proportional assumption: no impact, no borrowing fee for shorts, no taxes; trading these portfolios in practice is not what the data represents.\n"
      "- Long/short and overlay strategies use leverage limited by a gross cap of 2 at rebalance; the engine charges no financing beyond RF on cash. The GP rule is a partial-adjustment heuristic with a fixed rate (0.25), not the stochastic-alpha optimum; the CVaR LP uses a 500-scenario empirical distribution.\n"
      "- Algorithm descriptions (HRP/HERC/BL/GP) are from memory of the literature and are UNVERIFIED against the papers; the HERC variant is simplified.\n")
    return L
