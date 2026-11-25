"""Per-paper Python hooks: ``{{hook:NAME}}`` calls ``HOOKS[NAME](builder)`` and splices the returned plain text.

Hooks compute sentences *from bound records only* (via ``b.get`` / ``b.fmt``), so the prose they emit cannot drift from
the data.  They return plain text (the builder escapes it for LaTeX); they must not type results by hand.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

HOOKS: dict[str, Callable[[Any], str]] = {}
VALUES: dict[str, Callable[[Any], Any]] = {}  # raw values usable in conditions as ``val:NAME``
CHANCE = 0.5  # AUC of an uninformative score
DSR_BAR = 0.95  # a deflated Sharpe above this counts as surviving the selection adjustment
ALPHA = 0.05  # Holm-corrected significance level


def hook(fn: Callable[[Any], str]) -> Callable[[Any], str]:
    HOOKS[fn.__name__] = fn
    return fn


def value(fn: Callable[[Any], Any]) -> Callable[[Any], Any]:
    VALUES[fn.__name__] = fn
    return fn


def _plural(n: int, one: str, many: str) -> str:
    return one if n == 1 else many


def _ew_rows(b: Any) -> tuple[dict, dict]:
    entries = b.get('rec:rmtr_real_crisis_25.metrics.auc["from_1950|expanding_rank"].auc')
    rows = {k: v for k, v in entries.items() if "lo" in v and "hi" in v}
    vol = {k: v for k, v in rows.items() if k.startswith("rv")}
    cand = {k: v for k, v in rows.items() if k not in vol}
    return vol, cand


@value
def p1_n_ew_above_chance(b: Any) -> int:
    return sum(1 for v in _ew_rows(b)[1].values() if v["lo"] > CHANCE)


@hook
def p1_ew_tally(b: Any) -> str:
    """Tally of real-data early-warning AUC intervals (drawdown label, 1950 onward, expanding ranks)."""
    vol, cand = _ew_rows(b)
    n_above = p1_n_ew_above_chance(b)
    best_vol = max(v["auc"] for v in vol.values())
    best_c = max(cand, key=lambda k: cand[k]["auc"])
    return (
        f"Of {len(cand)} eigenvalue/diversification statistics, {n_above} had a bootstrap interval lying wholly "
        f"above chance ({CHANCE}); the best of them ({best_c}) reached AUC {cand[best_c]['auc']:.3f} against "
        f"{best_vol:.3f} for the best trailing-volatility baseline."
    )


@hook
def p2_proof_tally(b: Any) -> str:
    """Tally of Z3 results for the matching specification and of mutants caught."""
    res = b.get("rec:p6lob_proofs.metrics.headline.results")
    proved = sorted(k for k, v in res.items() if v == "proved")
    other = sorted(k for k, v in res.items() if v != "proved")
    muts = b.get("rec:p6lob_mutants.metrics.mutants")
    z3 = sum(1 for m in muts if m["z3_caught"])
    rep = sum(1 for m in muts if m["replay_confirmed"])
    hyp = sum(1 for m in muts if m["hypothesis"]["n_caught"] == m["hypothesis"]["n_seeds"])
    s = (
        f"{len(proved)} of {len(res)} invariants were proved at the headline bound"
        + (f" (not proved: {', '.join(other)})" if other else "")
        + f"; Z3 produced a counterexample for {z3} of {len(muts)} mutants, {rep} counterexamples replayed concretely, "
        f"and a derandomised random-testing run caught the mutant in every one of its seeds for {hyp} of {len(muts)} mutants."
    )
    return s


def _qubo_instances(b: Any) -> list[dict]:
    return [i for r in b.get("rec:p7qfin_qubo_baselines.metrics.rows") for i in r["instances"]]


@value
def p3_instances(b: Any) -> int:
    return len(_qubo_instances(b))


@value
def p3_milp_ok(b: Any) -> int:
    return sum(1 for i in _qubo_instances(b) if i["milp_ok"])


@value
def p3_greedy_ok(b: Any) -> int:
    return sum(1 for i in _qubo_instances(b) if i["greedy_ok"])


@hook
def p3_baseline_tally(b: Any) -> str:
    """Tally over all cardinality-constrained portfolio QUBO instances: which classical solvers hit the optimum."""
    inst = _qubo_instances(b)
    swap = sum(1 for i in inst if i["greedy_swap_ok"])
    sa = sum(1 for i in inst if i["sa_swap_success"] >= 1.0)
    return (
        f"Over {len(inst)} instances: plain greedy reached the optimum on {p3_greedy_ok(b)}, greedy with swap polishing "
        f"on {swap}, an exact MILP on {p3_milp_ok(b)}, and swap-move simulated annealing succeeded in every restart on {sa}."
    )


def _qaoa_last(b: Any) -> list[tuple[dict, dict]]:
    return [(r, max(r["qaoa"], key=lambda q: q["p"])) for r in b.get("rec:p7qfin_qaoa.metrics.rows")]


@value
def p3_qaoa_rows(b: Any) -> int:
    return len(_qaoa_last(b))


@value
def p3_qaoa_beats_uniform_feasible(b: Any) -> int:
    """Instances where deepest-QAOA probability of the optimum exceeds uniform sampling over feasible portfolios."""
    return sum(1 for r, q in _qaoa_last(b) if q["p_opt"] > r["uniform_p_opt_feasible"])


@value
def p3_qaoa_beats_uniform_all(b: Any) -> int:
    """Instances where it exceeds uniform sampling over all bitstrings (the like-for-like unconstrained baseline)."""
    return sum(1 for r, q in _qaoa_last(b) if q["p_opt"] > r["uniform_p_opt_all"])


@hook
def p3_qaoa_vs_uniform(b: Any) -> str:
    rows = p3_qaoa_rows(b)
    return (
        f"At the deepest depth tried, the probability of the optimum under QAOA exceeded uniform sampling over all "
        f"bitstrings in {p3_qaoa_beats_uniform_all(b)} of {rows} instances and exceeded uniform sampling over feasible "
        f"portfolios in {p3_qaoa_beats_uniform_feasible(b)} of {rows}."
    )


def _pipeline(b: Any) -> tuple[dict, list[str], list[str]]:
    st = b.get("rec:decision_pipeline_backtest.metrics.strategies")
    cand = {k: v for k, v in st.items() if k not in ("bh", "tvt") and v.get("vs_bh") and v.get("vs_tvt")}
    ex_bh = sorted(k for k, v in cand.items() if v["vs_bh"]["ci_excludes_zero"] and v["vs_bh"]["sharpe_diff"] > 0)
    ex_tvt = sorted(k for k, v in cand.items() if v["vs_tvt"]["ci_excludes_zero"] and v["vs_tvt"]["sharpe_diff"] > 0)
    return cand, ex_bh, ex_tvt


@value
def p1_n_engine_wins(b: Any) -> int:
    """Variants whose paired Sharpe difference is positive with an interval excluding zero against either baseline."""
    _, ex_bh, ex_tvt = _pipeline(b)
    return len(set(ex_bh) | set(ex_tvt))


@hook
def p1_pipeline_tally(b: Any) -> str:
    cand, ex_bh, ex_tvt = _pipeline(b)
    return (
        f"Of {len(cand)} engine and policy variants, {len(ex_bh)} had a paired Sharpe-difference interval above zero "
        f"against buy-and-hold and {len(ex_tvt)} against trailing-volatility targeting."
    )


def _ew(b: Any) -> tuple[dict, list[str], list[str], list[str]]:
    st = b.get("rec:p5pf_real_oos_25.metrics.strategies")
    cand = {k: v for k, v in st.items() if v.get("vs_ew")}
    pos = sorted(k for k, v in cand.items() if v["vs_ew"]["boot_ci"][0] > 0)
    holm = sorted(k for k in pos if cand[k]["vs_ew"]["p_holm"] < ALPHA)
    surv = sorted(k for k in pos if cand[k].get("dsr_active", {}).get("n", {}).get("dsr", 0.0) > DSR_BAR)
    return cand, pos, holm, surv


@value
def p1_n_ew_paired_wins(b: Any) -> int:
    return len(_ew(b)[1])


@value
def p1_n_ew_survivors(b: Any) -> int:
    return len(_ew(b)[3])


@hook
def p1_portfolio_tally(b: Any) -> str:
    cand, pos, holm, surv = _ew(b)
    return (
        f"Of {len(cand)} optimisers compared with equal weighting, {len(pos)} had a paired bootstrap interval for the "
        f"Sharpe difference above zero, {len(holm)} of them also after Holm correction, and {len(surv)} kept an "
        f"active-return deflated Sharpe above {DSR_BAR} once the number of candidates tried was charged."
    )
