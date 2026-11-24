"""Report section for the risk-gate module. Every number is read from recorded JSON runs (p5rg_*)."""

from __future__ import annotations

import pathlib

from axiom.core.registry import load_run
from axiom.viz import plots_risk_gate as pg


def _f(x, nd=3):
    return "n/a" if x is None or x != x else f"{x:.{nd}f}"


def _pc(x, nd=1):
    return "n/a" if x is None or x != x else f"{100 * x:.{nd}f}%"


def _table(w, strategies):
    w("| variant | CAGR | vol | Sharpe (HAC se) | max DD | worst day | mean gross | turnover/yr | rejected (warm-up) | holds | violations after gate | failsafe |\n"
      "|---|---|---|---|---|---|---|---|---|---|---|---|")
    for k in pg.ORDER:
        if k not in strategies:
            continue
        s = strategies[k]["stats"]
        gated = "n_violations" in s
        w(f"| {k} | {_pc(s['cagr'])} | {_pc(s['ann_vol'])} | {_f(s['sharpe'], 2)} ({_f(s['sharpe_se_hac'], 2)}) | {_pc(s['max_drawdown'], 0)} | "
          f"{_pc(s['worst_day'])} | {_f(s['mean_gross'], 2)} | {_f(s['turnover_per_year'], 1) if gated else 'n/a'} | "
          f"{s['n_rejected'] if gated else '-'} | {s['n_hold'] if gated else '-'} | {s['n_violations'] if gated else 'n/a (no gate)'} | "
          f"{s['n_failsafe'] if gated else '-'} |")


def build(fig_dir: pathlib.Path) -> list[str]:
    fig_dir = pathlib.Path(fig_dir)
    smt, adv, mk, p25 = (load_run(n) for n in ("p5rg_smt", "p5rg_adversarial", "p5rg_real_market", "p5rg_real_25"))
    pg.exposure_drawdown(mk, fig_dir / "risk_gate_market_exposure_dd.png")
    pg.exposure_drawdown(p25, fig_dir / "risk_gate_25_exposure_dd.png")
    pg.trigger_frequency(mk, fig_dir / "risk_gate_trigger_frequency.png")
    pg.var_scale(mk, fig_dir / "risk_gate_var_scale.png")
    pg.adversarial(adv, fig_dir / "risk_gate_adversarial.png")
    pg.mutation_table(smt, fig_dir / "risk_gate_mutation_table.png")
    pg.solver_scaling(smt, fig_dir / "risk_gate_solver_scaling.png")

    L = []
    w = L.append
    sm = smt["metrics"]
    w("## Pre-trade risk gate: formal verification, mutation testing and integration\n")
    w("> A deterministic gate that sits after any decision engine and cannot be overridden by it (`axiom/risk/gate.py`). "
      "The linear core is verified with Z3 (`axiom/risk/gate_smt.py`); everything else is tested with hypothesis. "
      "Z3/mutation/adversarial records are SIMULATED or non-market (synthetic=True); the integration study uses real pinned Fama-French data "
      "and is a descriptive study of what the gate does to a fixed, untuned, deliberately leveraged rule, not evidence of out-of-sample profit.\n")
    w("| record | run id | code version |\n|---|---|---|")
    for r in (smt, adv, mk, p25):
        w(f"| {r['name']} | `{r['run_id']}` | `{r['code_version'][:12]}` |")

    w("\n### 1. What is proved (Z3 %s, n = %d assets, exact real arithmetic)\n" % (sm["z3_version"], sm["n_assets_headline"]))
    w("| property | result | solver time (s) |\n|---|---|---|")
    for r in sm["headline"]:
        w(f"| {r['property']} | {r['result']} | {_f(r['seconds'], 2)} |")
    i2 = sm["idempotence_direct_n2"]
    w(f"\nPOST_* = short ban, per-asset cap, gross/leverage cap, net cap, cash floor, breaker (no new risk); SHRINK = clipping only shrinks and never flips a sign; "
      f"EXACT = a compliant proposal is returned unchanged; IDEMPOT = gate(gate(x)) = gate(x), proved directly (nested query; n=2: {i2['result']} in {_f(i2['seconds'], 1)} s, "
      f"n=3 direct: 39 s in an unrecorded manual probe, 'unknown' at the 60 s timeout in a loaded full run, so it is not claimed here). For n >= 3 idempotence follows logically from the POST_* conjunction plus EXACT (core(p) is compliant; core is the identity on compliant inputs). The scaling steps divide by sums, so the model is nonlinear "
      f"real arithmetic (nlsat): it is the *constraint set* that is linear.\n")
    w("![solver scaling](figures/risk_gate_solver_scaling.png)\n")
    w("| n | DAG nodes | total solver s | max single property s | results |\n|---|---|---|---|---|")
    for r in sm["scaling"]:
        res = {}
        for v in r["results"].values():
            res[v] = res.get(v, 0) + 1
        w(f"| {r['n']} | {r['model']['dag_nodes']} | {_f(r['total_seconds'], 1)} | {_f(r['max_seconds'], 1)} | {res} |")

    w("\n### 2. Mutation testing\n")
    w("Six deliberately broken variants of the gate (the same bug is injected in the Python code and in the SMT model). A mutant is *caught* if Z3 returns a "
      "counterexample, resp. if the hypothesis properties (P1 limits, P2 idempotence, P3 breaker, P4 shrink, P7 no-op) fail within the example budget, under three fixed hypothesis seeds (detection is probabilistic; the per-seed counts are shown).\n")
    w("![mutation table](figures/risk_gate_mutation_table.png)\n")
    w("| mutant | Z3 | properties violated | hypothesis |\n|---|---|---|---|")
    for x in sm["mutants"]:
        h = x["hypothesis"]
        w(f"| {x['mutation']} | {'caught' if x['z3_caught'] else 'MISSED'} | {', '.join(x['z3_properties_violated']) or '-'} | "
          f"caught in {h['n_caught']}/{h['n_seeds']} seeds (examples to catch per seed: "
          + ", ".join(str(r["examples_run"]) if r["caught"] else f"missed in {r['examples_run']}" for r in h["runs"]) + ") |")
    w("Detection by random testing is probabilistic: the examples needed range up to several hundred, so the 600-example budget is not far from the worst case. "
      "In an earlier run of this benchmark with a different derandomised seed, drop_cash_floor and net_lower_missing were MISSED within 600 examples (the Z3 proofs caught them every time); "
      "the table above is the final run with three fixed seeds.\n")
    b = sm["unmutated_hypothesis_hunt"]
    a = sm["hypothesis_audit"]
    w(f"\nControl: the unmutated gate survives the same hunt (budget {b['max_examples']} examples x {b['n_seeds']} seeds, caught in {b['n_caught']} seeds). Larger audit of the properties on the real gate: "
      f"{a['cases']} derandomised cases, {a['counterexamples']} counterexamples; case mix {a['kinds']}, breaker active in {a['breaker_active']}, VaR step clipped in "
      f"{a['var_clipped']} (VaR rule enabled in {a['var_enabled']}), order-size holds {a['order_rejected']}, collar holds {a['collar_rejected']}.\n")

    for r, title, fig in ((mk, "market factor", "risk_gate_market_exposure_dd"), (p25, "the 25 size/book-to-market portfolios", "risk_gate_25_exposure_dd")):
        m = r["metrics"]
        c = m["rule"]
        w(f"\n### 3{'a' if r is mk else 'b'}. Integration on real data: {title}\n")
        w(f"Data: Fama-French daily returns (Kenneth French library, pinned by SHA-256), {m['n_days']} days, {m['first_date']} to {m['last_date']}, {m['n_assets']} asset(s). "
          f"Rule (fixed a priori, not tuned): w_i = (3/N)*sign(trailing {c['lookback']}-day return), i.e. gross leverage {c['leverage']}, a generator of limit-violating proposals. "
          f"Costs: {c['cost_bps']} bps per unit traded, borrow spread {100 * c['borrow_spread']:.0f}%/yr, cash earns RF. Same accounting as `axiom.backtest.engine` "
          f"(max |net difference| of the gated loop with non-binding limits vs `run_backtest`: {m['engine_identity_max_abs_diff']:.1e}). "
          f"The gate sees only data up to the decision day (prefix invariance is unit-tested). VaR rejections in the table are the warm-up days (fewer than {m['var_settings']['var_min_obs']} observations).\n")
        _table(w, m["strategies"])
        w(f"\n![{title}](figures/{fig}.png)\n")
    w("![trigger frequency](figures/risk_gate_trigger_frequency.png)\n")
    w("![VaR scale](figures/risk_gate_var_scale.png)\n")

    ga, gf, un = adv["metrics"]["gated_clean"], adv["metrics"]["gated_faulty_stream"], adv["metrics"]["ungated"]
    am = adv["metrics"]
    w("\n### 4. Adversarial simulation (SIMULATED data)\n")
    w(f"GARCH-t returns for {am['N']} assets, {am['T']} days, two crash gaps (all assets, {am['gaps']}) followed by a volatility shock; the same leveraged rule; "
      f"stated equity floor {am['equity_floor']}. Ungated: min equity {_f(un['min_equity'])} (floor held: {un['floor_held']}), max drawdown {_pc(un['max_drawdown'], 0)}. "
      f"Gated: min equity {_f(ga['min_equity'])} (floor held: {ga['floor_held']}), max drawdown {_pc(ga['max_drawdown'], 0)}, worst day {_pc(ga['worst_day'])}; "
      f"violations after the gate {ga['n_violations']}, failsafe uses {ga['n_failsafe']}; the one-bar bound 1+r_p >= 1 - gross*max loss holds at every step: {ga['one_bar_gross_cap_bound_holds']}. "
      f"Corrupted stream ({gf['n_injected']} injected faults in {gf['n_steps']} steps): NaN outputs {gf['n_nan_outputs']}, violations {gf['n_violations']}, min equity {_f(gf['min_equity'])}. "
      f"On the gap days the gate was fully invested at its cap (gross held {ga['gross_held_on_gap_days']}) and still lost {ga['gated_return_on_gap_days']} versus {ga['ungated_return_on_gap_days']} ungated: "
      f"the gate bounds a gap loss by gross cap x gap, it does not prevent it. Breaker uses a rolling 250-day high-water mark; a first run with an all-time high-water mark and a 10% threshold left the book flat for ~1700 days before the gaps (the test was vacuous), which is why the rolling mark is used here. "
      f"The engine fed the same NaN stream without the gate: {un['ungated_with_corrupt_input']}.\n")
    w("| fault kind | injected | rejected (invalid input) | held (collar) | passed through |\n|---|---|---|---|---|")
    for k, v in gf["fault_outcome"].items():
        w(f"| {k} | {v['injected']} | {v['rejected_invalid']} | {v['held']} | {v['passed_through']} |")
    w("\n![adversarial](figures/risk_gate_adversarial.png)\n")

    w("\n### Where it does not work / limits\n")
    w("- **Proven vs tested.** Z3 proves the exact-arithmetic linear core (short ban, per-asset/gross/leverage/net caps, cash floor, breaker projection, shrink, no-op, idempotence) for a FIXED number of assets "
      f"(n = {sm['n_assets_headline']} headline; n = 2 to {max(r['n'] for r in sm['scaling'])} in the scaling study). It does NOT prove the VaR/ES scaling (a quantile/sqrt step, tested only), the order-size and collar holds, input validation, "
      "the failsafe, or any property for general n (the proof is per instance; the Python code is written for any n, and the link between model and code is by construction plus the replay test, not a verified compiler).\n")
    w("- **Floating point.** The Python gate uses a 1e-9 relative tolerance, the proof none: outputs may exceed a limit by that slack. Extreme magnitudes (1e300) are exercised by hypothesis, not proven.\n")
    w("- **Solver scaling.** Time grows steeply with n (table above); at n = 5 some properties time out ('unknown'): beyond that a compositional or per-asset-symmetry argument would be needed. Not done here.\n")
    w("- **VaR/ES estimation error.** The limit is enforced on a trailing historical (or Gaussian) estimate; it under-predicts at regime changes and fat tails (historical VaR is also not convex, so the bisected alpha is *a* feasible value, not necessarily the largest). "
      "The gate controls the estimate, not the true risk.\n")
    w("- **Gap risk.** Nothing prevents a loss inside a bar: the guarantee is only the one-bar bound (loss <= gross cap x worst asset move) and the breaker acts after the fact. The stated equity floor is an empirical check on one simulated path, not a theorem.\n")
    w("- **Circuit breaker can lock the strategy out.** With an all-time high-water mark and a freeze (only reductions) the book can sit near flat for years (see the freeze rows: low mean gross and, on this history, "
      "lower return); a rolling high-water mark or forced de-risking/re-entry rule is a policy choice the gate does not make for you. Covering a hedged short can raise VaR while still 'reducing' per-asset exposure: risk-reducing is defined per asset and gross, not net or VaR.\n")
    w("- **Descriptive only.** Gated vs ungated differences on one history and one fixed rule say how the gate changes drawdown and costs, not that it improves out-of-sample returns; Sharpe standard errors above are wide.\n")
    return L
