"""Phase 5 capstone: the decision pipeline (evidence -> engine -> calibration -> conformal -> abstention gate -> policy -> position)
evaluated as a REAL-DATA PAPER-TRADING backtest, with value-of-abstention (RQ4), simulation augmentation (RQ3) and an audit trail.

Records (all real-data records use ``axiom.data.store.provenance_for``; simulator output only in the synthetic record):
  decision_pipeline_backtest        REAL  engine selection, gates, strategies, costs, Sharpe CIs, paired tests, episodes, DSR/PBO
  decision_pipeline_abstention      REAL  RQ4: value of abstention (utility on answered vs all days, random-gate reference, risk-coverage)
  decision_pipeline_augmentation    REAL  RQ3: evaluation on the REAL test split of engines trained on real vs real + simulated rows
  decision_pipeline_sim_rows        SYNTHETIC  the simulated training rows only (counts, label rates) - never mixed with real data
  decision_pipeline_audit           REAL  ActionCard / Merkle ledger audit of the logged decisions, tamper tests, overhead (microseconds)

Fixed in advance (see ``axiom.decide.pipeline`` docstring): engine selection by validation log-loss, gate and threshold on validation,
risk aversion A = 4, costs 5 bps primary (0 and 20 sensitivity), test period 2017+ (train <= 2009, val 2010-2016). Seeds only vary the
neural heads and the simulated episodes; the data splits are fixed and the test period has a handful of independent episodes.
Usage: PYTHONPATH=. python benchmarks/phase5_decision_pipeline.py [--quick]
"""

from __future__ import annotations

import argparse
import math
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from axiom.backtest import engine as BT  # noqa: E402
from axiom.backtest import validation as V  # noqa: E402
from axiom.core.provenance import Provenance  # noqa: E402
from axiom.core.registry import record_run  # noqa: E402
from axiom.data.store import provenance_for  # noqa: E402
from axiom.decide import audit as AU  # noqa: E402
from axiom.decide import metrics as M  # noqa: E402
from axiom.decide import pipeline as PL  # noqa: E402
from axiom.decide import policy as PO  # noqa: E402
from axiom.decide import tasks as T  # noqa: E402
from axiom.decide.arlo_head import softmax_np  # noqa: E402
from axiom.decide.encoders import load_examples  # noqa: E402

torch.set_num_threads(2)
R1, R3, R4 = "r1_vol_high_next_20d", "r3_tail_risk_level", "r4_stance"
SQ = math.sqrt(252.0)
STRATS = ("bh", "tvt", "tvt_abs", "eng_r1", "eng_r1_abs", "eng_r4", "eng_r4_abs", "combined", "combined_abs",
          "eng_r1_abs_fb50", "eng_r4_abs_fb50", "combined_abs_fb50")


def _t(msg, t0):
    print(f"  [{time.time() - t0:6.1f}s] {msg}", flush=True)


def clean(o):
    """JSON-safe: NaN/inf -> None, numpy -> python."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (np.floating, float)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def sub(ex: dict, n: int) -> dict:
    return {k: (v[:n] if isinstance(v, (list, np.ndarray)) else v) for k, v in ex.items()}


# ------------------------------------------------------------------------------------------------ 1. engines, gates, policies
def build_task(task, ex, enc, ret, rf, seed, epochs, t0):
    binary = T.TASKS[task].primitive == "noul"
    k = 2 if binary else len(T.TASKS[task].options)
    tr, va = ex["train"], ex["val"]
    cands = {"logreg": (PL.fit_logreg(tr["X"], tr["y"], k), True)}
    raw, status = PL.fit_arlo(task, enc, tr["X"], tr["y"], va["X"], va["y"], seed, epochs)
    cands["arlo_b3"] = (raw, bool(status["validated"]))
    ce, sel = PL.select_engine(cands, va["X"], va["y"])
    _t(f"{task}: engine chosen = {sel['chosen']}", t0)
    # candidates' test metrics are REPORTED for transparency; they are not used by the selection rule
    for n, (r, _) in cands.items():
        c = PL.CalEngine.fit(r, va["X"], va["y"])
        Pt = c.probs(ex["test"]["X"])
        sel["candidates"][n]["test_logloss_report_only"] = M.log_loss(Pt, ex["test"]["y"])
        sel["candidates"][n]["test_auroc_report_only"] = M.auroc(Pt[:, 1], ex["test"]["y"]) if binary else M.auroc_ovr_macro(
            Pt, ex["test"]["y"])
    Pv = ce.probs(va["X"])
    gates = PL.fit_gates(Pv, va["y"], va["X"], ce.sets(Pv))
    idx = ret.index
    excess = (ret - rf).to_numpy()
    pos = idx.get_indexer(pd.DatetimeIndex(tr["dates"]))
    payoff = PL.payoff_matrix(pos, tr["y"], excess, PL.HORIZON[task], k)
    pipe = PL.TaskPipeline(task, ce, gates["chosen"], gates["gates"][gates["chosen"]]["threshold"], payoff)
    sel["gates"] = gates
    sel["payoff_raw"] = payoff
    sel["val_conformal_q"] = ce.q
    return pipe, sel


# ------------------------------------------------------------------------------------------------ 2. strategies
def strategy_targets(p1, p4, X, states, rv21, sigma_star):
    a1 = p1.prepare(X)["answer"]
    out = {"bh": np.ones(len(X)), "tvt": PL.tvt_targets(rv21, sigma_star), "tvt_abs": PL.tvt_targets(rv21, sigma_star, a1)}
    dec = {}
    for use_gate, sfx, fb in ((False, "", "hold"), (True, "_abs", "hold"), (True, "_abs_fb50", 0.5)):
        d1 = p1.run(X, states, use_gate, fb)
        d4 = p4.run(X, states, use_gate, fb)
        _, _, dc = PL.run_combined(p1, p4, X, states, use_gate, fb)
        for nm, ds in (("eng_r1", d1), ("eng_r4", d4), ("combined", dc)):
            dec[nm + sfx] = ds
            out[nm + sfx] = np.array([d.target for d in ds])
    return out, dec


def stats_for(res, B, seed, full=True):
    net, rfa = res.net.to_numpy(), res.rf.to_numpy()
    st = BT.performance_stats(net, rfa)
    d = {"ann_return_arith": st["ann_return_arith"], "cagr": st["cagr"], "ann_vol": st["ann_vol"], "sharpe": st["sharpe"],
         "sharpe_se_hac": st["sharpe_se_hac"], "max_drawdown": st["max_drawdown"], "n_days": st["n"],
         "turnover_per_year": float(res.turnover.sum() / (len(net) / 252.0)), "mean_exposure": float(res.held["mkt"].mean()),
         "total_cost_bps_of_nav": float(res.cost.sum() * 1e4)}
    if full:
        ci = V.bootstrap_sharpe_ci(net - rfa, B=B, seed=seed)
        d["sharpe_boot_ci"] = [ci["lo"] * SQ, ci["hi"] * SQ]
        d["sharpe_boot_se"] = ci["se"] * SQ
        d["boot_mean_block"] = ci["mean_block"]
    return d


def paired(net_a, net_b, rf, B, seed):
    x, y = net_a - rf, net_b - rf
    ci = V.bootstrap_sharpe_diff_ci(x, y, B=B, seed=seed)
    dd = x - y
    lrv = BT.newey_west_lrv(dd)
    t = float(dd.mean() / math.sqrt(lrv / len(dd))) if lrv > 1e-30 else None
    return {"sharpe_diff": ci["diff"] * SQ, "ci": [ci["lo"] * SQ, ci["hi"] * SQ], "ci_excludes_zero": bool(ci["lo"] > 0 or ci["hi"] < 0),
            "mean_excess_diff_ann": float(dd.mean() * 252), "mean_diff_t_hac": t}


def episode_table(eps, nets: dict, dates):
    out = []
    for e in eps:
        a, b = pd.Timestamp(e["peak"]), pd.Timestamp(e["trough"])
        end = pd.Timestamp(e["recovery"]) if e["recovery"] else dates[-1]
        m1 = (dates > a) & (dates <= b)
        m2 = (dates > a) & (dates <= end)
        row = {"episode": e, "peak_to_trough_return": {}, "max_drawdown_peak_to_recovery": {}}
        for k, n in nets.items():
            row["peak_to_trough_return"][k] = float(np.prod(1 + n[m1]) - 1)
            row["max_drawdown_peak_to_recovery"][k] = BT.max_drawdown(n[m2])
        out.append(row)
    return out


# ------------------------------------------------------------------------------------------------ 3. RQ4
def rq4_task(task, pipe, ex_va, ex_te, ret, rf, B, seed, R=500):
    h = PL.HORIZON[task]
    idx = ret.index
    excess = (ret - rf).to_numpy()
    pos = idx.get_indexer(pd.DatetimeIndex(ex_te["dates"]))
    m = np.full(len(pos), np.nan)
    v = np.full(len(pos), np.nan)
    for j, p in enumerate(pos):
        x = excess[p + 1 : p + 1 + h]
        if len(x) == h:
            m[j], v[j] = x.mean(), x.var(ddof=1)
    ok = np.isfinite(m)
    X = ex_te["X"][ok]
    y = ex_te["y"][ok]
    m, v = m[ok], v[ok]
    states = PL.state_dicts(X)
    pre = pipe.prepare(X)
    Pm, S = pre["P"], pre["S"]
    w_eng = np.array([d.target for d in pipe.run(X, states, use_gate=False)])
    A = PL.RISK_AVERSION

    def U(w):
        return w * m - 0.5 * A * w * w * v

    U_eng = U(w_eng)
    ll = -np.log(np.clip(Pm[np.arange(len(y)), y], 1e-12, 1.0))
    # thresholds were fitted on val: scores of val for each gate
    Pv = pipe.engine.probs(ex_va["X"])
    Sv = pipe.engine.sets(Pv)
    rng = np.random.default_rng(seed)
    n = len(y)
    out = {"task": task, "n": int(n), "horizon": h, "risk_aversion": A, "overall": {"utility_engine_mean": float(U_eng.mean()),
           "logloss_mean": float(ll.mean())}, "gates": {}}
    block = 10
    for g in PL.GATE_NAMES:
        s = PL.gate_score(g, Pm, X, S)
        thr = float(np.nanquantile(PL.gate_score(g, Pv, ex_va["X"], Sv), 1 - PL.GATE_COVERAGE))
        a = np.isfinite(s) & (s >= thr)
        k = int(a.sum())
        pos_gate = PL.gated_positions(w_eng, a, 0.5)
        U_gate = U(pos_gate)
        fill = np.where(np.isfinite(s), s, np.nanmin(s))

        def stat(i, a=a, U_gate=U_gate, fill=fill):
            ai = a[i]
            d = {"sel_effect": float(U_eng[i][ai].mean() - U_eng[i].mean()) if ai.any() else None,
                 "net_effect": float(U_gate[i].mean() - U_eng[i].mean()),
                 "aurc_gap_logloss": M.aurc(fill[i], ll[i]) - float(ll[i].mean()),
                 "aurc_gap_utility_loss": M.aurc(fill[i], -U_eng[i]) - float((-U_eng[i]).mean())}
            return d

        ci = M.block_bootstrap(stat, n, block, B, seed)
        # random gate of equal size
        rnd = rng.random((R, n))
        kk = max(k, 1)
        thr_r = np.partition(rnd, kk - 1, axis=1)[:, kk - 1 : kk]
        masks = rnd <= thr_r
        sel_r = (masks * U_eng).sum(1) / masks.sum(1) - U_eng.mean()
        net_r = np.array([U(PL.gated_positions(w_eng, mk, 0.5)).mean() - U_eng.mean() for mk in masks])
        ll_r = (masks * ll).sum(1) / masks.sum(1) - ll.mean()
        sel_obs, net_obs = ci["sel_effect"]["value"], ci["net_effect"]["value"]
        cov, risk = M.risk_coverage_curve(fill, ll)
        cu, ru = M.risk_coverage_curve(fill, -U_eng)
        sel_idx = np.unique(np.linspace(0, len(cov) - 1, min(40, len(cov))).astype(int))
        out["gates"][g] = {
            "threshold_from_val": thr, "answer_rate_test": float(a.mean()), "n_answered": k,
            "utility_answered_engine": float(U_eng[a].mean()) if k else None,
            "utility_abstained_engine_foregone": float(U_eng[~a].mean()) if k < n else None,
            "utility_abstained_fallback_actual": float(U_gate[~a].mean()) if k < n else None,
            "utility_all_engine": float(U_eng.mean()), "utility_gated_net": float(U_gate.mean()),
            "selection_effect": ci["sel_effect"], "net_effect_after_idle_cost": ci["net_effect"],
            "random_gate_selection_effect_mean": float(sel_r.mean()), "random_gate_net_effect_mean": float(net_r.mean()),
            "p_selection_vs_random": float((1 + (sel_r >= sel_obs).sum()) / (R + 1)),
            "p_net_vs_random": float((1 + (net_r >= net_obs).sum()) / (R + 1)),
            "aurc_gap_logloss": ci["aurc_gap_logloss"], "aurc_gap_utility_loss": ci["aurc_gap_utility_loss"],
            "random_aurc_gap_logloss_equal_size_mean": float(ll_r.mean()),
            "risk_coverage_logloss": {"coverage": cov[sel_idx].round(4), "risk": risk[sel_idx].round(5),
                                      "random_risk": float(ll.mean())},
            "risk_coverage_utility_loss": {"coverage": cu[sel_idx].round(4), "risk": ru[sel_idx].round(6),
                                           "random_risk": float((-U_eng).mean())},
            "is_task_gate": bool(g == pipe.gate)}
    return out


# ------------------------------------------------------------------------------------------------ 4. RQ3
def cal_metrics(Pm, S, y):
    n = len(y)
    if n == 0:
        return {"n": 0}
    conf, correct = M.multiclass_conf_correct(Pm, y)
    return {"n": int(n), "log_loss": M.log_loss(Pm, y), "brier": M.brier_binary(Pm[:, 1], y.astype(float)), "ece": M.ece(conf, correct),
            "mean_p_yes": float(Pm[:, 1].mean()), "obs_rate": float(y.mean()), "coverage": float(S[np.arange(n), y].mean()),
            "mean_set_size": float(S.sum(1).mean()), "frac_empty": float(np.mean(S.sum(1) == 0))}


def rq3(ex, ex3_test, ret, rf, quick, seeds, steps, epochs, t0):
    tr, va, te = ex["train"], ex["val"], ex["test"]
    # subsets of the REAL test split: ex-post extreme tail-risk bucket (r3 level 4) and the deepest derived drawdown episode
    lv = dict(zip(ex3_test["dates"], ex3_test["y"], strict=True))
    tail = np.array([lv.get(d, -1) == 4 for d in te["dates"]])
    bh_test = ret.loc[pd.Timestamp(te["dates"][0]) :]
    eps = PL.drawdown_episodes(bh_test, 0.10)
    if not eps:
        raise RuntimeError("no drawdown episode >= 10% in the test window")
    deep = min(eps, key=lambda e: e["depth"])
    dts = pd.DatetimeIndex(te["dates"])
    epi = (dts >= pd.Timestamp(deep["peak"])) & (dts <= pd.Timestamp(deep["trough"]))
    epi2 = (dts >= pd.Timestamp(deep["peak"])) & (dts <= pd.Timestamp(deep["recovery"] or dts[-1]))
    groups = {"all": np.ones(len(dts), bool), "extreme_tail_bucket(r3=4)": tail, f"deepest_episode_peak_to_trough({deep['peak']}..{deep['trough']})": epi,
              f"deepest_episode_peak_to_recovery(..{deep['recovery']})": epi2}
    res = {"groups": {k: int(v.sum()) for k, v in groups.items()}, "episode": deep, "runs": [], "n_synthetic_rows_per_seed": []}
    sim_info = []
    for sd in seeds:
        sim = PL.simulated_rows(sd, n=1300 if quick else 2600)
        sim_info.append({"seed": sd, "n_rows": int(len(sim["y"])), "label_rate": float(sim["y"].mean()),
                         "n_normal": int((sim["regime"] == 0).sum()), "n_heavy_tail_2x_vol": int((sim["regime"] == 1).sum())})
        res["n_synthetic_rows_per_seed"].append(int(len(sim["y"])))
        Xa, ya = np.vstack([tr["X"], sim["X"]]), np.concatenate([tr["y"], sim["y"]])
        for cond, (Xc, yc) in (("real_only", (tr["X"], tr["y"])), ("real_plus_sim", (Xa, ya))):
            raws = {"logreg": PL.fit_logreg(Xc, yc, 2)}
            enc = PL.pretrain_encoder(Xc, sd, steps)
            raws["arlo_b3"], _ = PL.fit_arlo(R1, enc, Xc, yc, va["X"], va["y"], sd, epochs)
            for eng, raw in raws.items():
                ce = PL.CalEngine.fit(raw, va["X"], va["y"])  # calibration ALWAYS on the real val split
                Pt = ce.probs(te["X"])
                St = ce.sets(Pt)
                Praw = softmax_np(raw.logits(te["X"]))
                rec = {"seed": sd, "condition": cond, "engine": eng, "n_train_rows": int(len(yc)), "temperature": ce.T,
                       "raw_uncalibrated": {"log_loss": M.log_loss(Praw, te["y"]),
                                            "ece": M.ece(*M.multiclass_conf_correct(Praw, te["y"]))}, "groups": {}}
                for gname, mk in groups.items():
                    rec["groups"][gname] = cal_metrics(Pt[mk], St[mk], te["y"][mk])
                res["runs"].append(rec)
        _t(f"RQ3 seed {sd} done", t0)
    return res, sim_info


# ------------------------------------------------------------------------------------------------ main
def run(quick: bool) -> list[dict]:
    t0 = time.time()
    seed = 0
    B_boot = 200 if quick else 1500
    steps = 40 if quick else 1200
    steps3 = 30 if quick else 600
    epochs = 3 if quick else 30
    rq3_seeds = (0, 1) if quick else (0, 1, 2, 3, 4)
    sizes = {"train": 400, "val": 200, "test": 240}
    ex = {t: {s: load_examples(t, s) for s in ("train", "val", "test")} for t in (R1, R4)}
    if quick:
        ex = {t: {s: sub(e, sizes[s]) for s, e in d.items()} for t, d in ex.items()}
    ex3_test = {"dates": [ln["date"] for ln in T.read_jsonl(T.OUT_DIR / R3 / "test.jsonl")],
                "y": np.array([T.class_index(T.TASKS[R3], ln["questions"][0]) for ln in T.read_jsonl(T.OUT_DIR / R3 / "test.jsonl")])}
    ret, rf, idx = PL.market_data()
    cfg_thin = {"quick": quick, "encoder_pretrain_steps_main": steps, "encoder_pretrain_steps_rq3": steps3, "head_epochs_max": epochs,
                "bootstrap_B": B_boot, "rq3_seeds": list(rq3_seeds),
                "thinning_note": "full run uses the documented sizes; quick uses row subsets and tiny budgets" if quick else
                "no row thinning; encoder pretraining 1200 steps (main) / 600 steps (RQ3, 2 conditions x 3 seeds) to fit ~8 min on 2 threads"}
    # --- engines
    enc = PL.pretrain_encoder(ex[R1]["train"]["X"], seed, steps)
    _t("B3 encoder pretrained", t0)
    p1, sel1 = build_task(R1, ex[R1], enc, ret, rf, seed, epochs, t0)
    p4, sel4 = build_task(R4, ex[R4], enc, ret, rf, seed, epochs, t0)
    # --- test rows common to both tasks
    d1, d4 = ex[R1]["test"]["dates"], ex[R4]["test"]["dates"]
    common = sorted(set(d1) & set(d4))
    i1 = [d1.index(d) for d in common]
    i4 = [d4.index(d) for d in common]
    X = ex[R1]["test"]["X"][i1]
    assert np.allclose(X, ex[R4]["test"]["X"][i4], equal_nan=True), "same date must carry the same evidence row"
    states = PL.state_dicts(X)
    rv21 = X[:, PL.FIX["rv21"]]
    sigma_star = float(ret.loc[:"2009-12-31"].std() * SQ * 100)
    targets, decs = strategy_targets(p1, p4, X, states, rv21, sigma_star)
    # vectorised hold-path equals the policy path (check recorded, not assumed)
    w1 = np.array([d.target for d in decs["eng_r1"]])
    hold_check = bool(np.allclose(PL.gated_positions(w1, p1.prepare(X)["answer"], 0.5), targets["eng_r1_abs"]))
    _t("strategies built", t0)
    # --- backtests
    pos_last = idx.get_loc(pd.Timestamp(common[-1]))
    start, end = common[0], str(idx[min(pos_last + 2, len(idx) - 1)].date())
    res = {c: {} for c in (5.0, 0.0, 20.0)}
    for name in STRATS:
        w = PL.daily_weights(idx, common, targets[name])
        for c in res:
            res[c][name] = PL.run_strategy(ret, rf, w, c, start, end)
    net = {k: v.net.to_numpy() for k, v in res[5.0].items()}
    rfa = res[5.0]["bh"].rf.to_numpy()
    dates = res[5.0]["bh"].net.index
    strat = {k: stats_for(v, B_boot, seed) for k, v in res[5.0].items()}
    for c in (0.0, 20.0):
        for k, v in res[c].items():
            strat[k][f"cost_{int(c)}bps"] = stats_for(v, B_boot, seed, full=False)
    for k in STRATS:
        strat[k]["vs_bh"] = None if k == "bh" else paired(net[k], net["bh"], rfa, B_boot, seed)
        strat[k]["vs_tvt"] = None if k == "tvt" else paired(net[k], net["tvt"], rfa, B_boot, seed)
        strat[k]["outcome_counts"] = {o: int(sum(d.outcome == o for d in decs[k])) for o in PO.OUTCOMES} if k in decs else None
    _t("backtests + paired tests done", t0)
    # --- DSR / PBO over all test-evaluated configurations
    Mx = np.column_stack([net[k] - rfa for k in STRATS])
    srs = Mx.mean(0) / Mx.std(0, ddof=1)
    var_sr = float(srs.var(ddof=1))
    dsr = {}
    for j, k in enumerate(STRATS):
        mo = V.sharpe_moments(Mx[:, j])
        dsr[k] = {**V.deflated_sharpe(mo["sr"], mo["n"], len(STRATS), var_sr, mo["skew"], mo["kurt"]),
                  "psr_vs_zero": V.psr(mo["sr"], mo["n"], mo["skew"], mo["kurt"], 0.0)}
    pbo = V.pbo_cscv(Mx, S=16 if not quick else 8, seed=seed)
    # --- episodes derived from data
    eps = PL.drawdown_episodes(ret.loc[start:end], 0.10)
    episodes = episode_table(eps, net, dates)
    trace = {"dates": [str(d.date()) for d in dates], "net_5bps": {k: net[k].round(7) for k in STRATS},
             "decision_dates": common, "targets": {k: targets[k] for k in STRATS},
             "outcome": {k: [d.outcome for d in decs[k]] for k in decs}}
    prov = provenance_for(list(T.REAL_DATASETS), note=(
        f"paper-trading backtest on real US market (Fama-French Mkt-RF+RF daily) {start}..{end}; train<=2009, val 2010-2016, test 2017+; "
        "RISK: test period has a handful of independent episodes; engines/gates/payoffs fitted on train/val only; labels overlap."))
    cfg = {**cfg_thin, "start": start, "end": end, "n_decisions": len(common), "decision_step_days": 3, "costs_bps": [5.0, 0.0, 20.0],
           "primary_cost_bps": 5.0, "risk_aversion": PL.RISK_AVERSION, "gate_coverage_val": PL.GATE_COVERAGE, "alpha": PL.ALPHA,
           "exposures": PL.EXPOSURES, "tvt_sigma_star_ann_pct": sigma_star, "strategies": list(STRATS),
           "true_number_of_test_configurations": len(STRATS),
           "selection_trials_on_val": {"engine_candidates_per_task": 2, "tasks": 2, "gates_per_task": len(PL.GATE_NAMES),
                                       "fallback_variants": 2, "cost_levels_are_sensitivity_not_configs": 3},
           "hold_path_vectorised_equals_policy": hold_check, "rhen_from_scratch_engine": "excluded (did not learn the 15-number state)"}
    met = {"engine_selection": {"r1": sel1, "r4": sel4}, "strategies": strat, "dsr_over_all_configs": dsr,
           "dsr_var_sr_per_period_trials": var_sr, "pbo": {k: v for k, v in pbo.items() if k not in ("logits", "sr_is_best", "sr_oos_of_best")},
           "episodes": episodes, "trace": trace, "n_trials": len(STRATS),
           "decision_latency_us_r1": PL.time_decision(p1, X, states, 100 if quick else 400)}
    rec_bt = record_run("decision_pipeline_backtest", cfg, clean(met), prov)
    _t("record backtest", t0)
    # --- RQ4
    rq = {"r1": rq4_task(R1, p1, ex[R1]["val"], ex[R1]["test"], ret, rf, 60 if quick else 300, seed),
          "r4": rq4_task(R4, p4, ex[R4]["val"], ex[R4]["test"], ret, rf, 60 if quick else 300, seed)}
    rec_ab = record_run("decision_pipeline_abstention", {**cfg_thin, "risk_aversion": PL.RISK_AVERSION, "block_rows": 10,
                                                         "random_gate_draws": 500, "gate_coverage_val": PL.GATE_COVERAGE,
                                                         "gates": list(PL.GATE_NAMES), "bootstrap": "moving block over test rows"},
                        clean(rq), provenance_for(list(T.REAL_DATASETS), note=(
                            "RQ4 on real test rows 2017+; utility = realised mean-variance (A=4) of the policy exposure over the next "
                            "20/21 days; overlapping windows, block bootstrap; few independent episodes")))
    _t("record abstention", t0)
    # --- RQ3
    r3, sim_info = rq3(ex[R1], ex3_test, ret, rf, quick, rq3_seeds, steps3, epochs, t0)
    n_syn = int(np.mean(r3["n_synthetic_rows_per_seed"]))
    rec_aug = record_run("decision_pipeline_augmentation", {**cfg_thin, "task": R1, "alpha": PL.ALPHA, "evaluation": "REAL test split",
                                                           "calibration": "temperature + conformal on REAL val for both conditions",
                                                           "n_synthetic_rows_in_training_per_seed": r3["n_synthetic_rows_per_seed"],
                                                           "synthetic_in_training": True},
                         clean(r3), provenance_for(list(T.REAL_DATASETS), note=(
                             f"EVALUATION data is real; the 'real_plus_sim' engines were TRAINED on real train rows plus about {n_syn} "
                             "SYNTHETIC simulated regime rows per seed (flagged synthetic, see record decision_pipeline_sim_rows); "
                             "no synthetic row is used for calibration or evaluation")))
    rec_sim = record_run("decision_pipeline_sim_rows", {"simulator": "axiom.decide.tasks.simulate_regime_market (normal + ood: 2x vol, "
                                                                     "Student-t(3))", "seeds": list(rq3_seeds), "step": 5, "start": 800,
                                                        "label": "r1 (next-20d vol above its past 80th pct)", "synthetic": True},
                         clean({"per_seed": sim_info}), Provenance(synthetic=True, source="AXIOM simulate_regime_market + evidence builder",
                                                                    seed=rq3_seeds[0], note="simulated rows only; never evaluated as market data"))
    # --- audit of the combined_abs decisions
    au = AU.DecisionAudit()
    dc = decs["combined_abs"]
    d1c, d4c, _ = PL.run_combined(p1, p4, X, states, True, "hold")
    pre1, pre4 = p1.prepare(X), p4.prepare(X)
    payloads = []
    for i, d in enumerate(dc):
        pl = d.to_payload()
        pl.update({"date": common[i], "r1": d1c[i].to_payload(), "r4": d4c[i].to_payload(), "p_r1_yes": float(pre1["P"][i, 1]),
                   "p_r4": [float(v) for v in pre4["P"][i]], "gate_r1": p1.gate, "gate_r4": p4.gate,
                   "engine_r1": sel1["chosen"], "engine_r4": sel4["chosen"], "policy": "UtilityPolicy hold-fallback v1"})
        payloads.append(pl)
        au.log(pl, f"{common[i]} {d.outcome}", d.confidence, states[i])
    root, nlog = au.root(), len(au.ledger.leaves)
    rng = np.random.default_rng(seed)
    verify = AU.verify_trail(au.engine, au.ledger, root, nlog)
    proofs = AU.verify_inclusion_sample(au, rng.choice(nlog, size=min(100, nlog), replace=False))
    tamper = AU.tamper_tests(au, rng)
    over = AU.measure_overhead(payloads, sizes=(20, 40) if quick else (100, 400, 1600), n_proof=20 if quick else 100)
    t_us = np.array(au.timings_us)
    audit_met = {"n_logged": nlog, "merkle_root_final": root, "verify_untouched": verify, "inclusion_proofs_sample": proofs,
                 "tamper_tests": tamper, "overhead_logged_run_us": {"median": float(np.median(t_us)), "mean": float(t_us.mean()),
                                                                     "p95": float(np.quantile(t_us, 0.95)), "n": nlog},
                 "overhead_by_ledger_size": over, "pipeline_decision_us": met["decision_latency_us_r1"],
                 "outcome_counts_logged": {o: int(sum(d.outcome == o for d in dc)) for o in PO.OUTCOMES},
                 "card_action_type_map": AU.DecisionAudit.ACTION_TYPE}
    rec_au = record_run("decision_pipeline_audit", {"persona": au.persona, "signing": au.key_note, "risk_tier": "low",
                                                    "rhen_import": "axiom.decide.rhen_import.load_rhen('agent_tools')",
                                                    "ledger_note": "RHEN rebuilds the whole Merkle tree on every append: staging cost "
                                                                   "grows with ledger size (measured in overhead_by_ledger_size)",
                                                    "quick": quick},
                        clean(audit_met), provenance_for(list(T.REAL_DATASETS), note=(
                            "audit of the paper-trading decisions made from REAL data; overhead is wall-clock on shared CPU")))
    _t("all records written", t0)
    return [rec_bt, rec_ab, rec_aug, rec_sim, rec_au]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    out = run(a.quick)
    print("records:", [r["name"] for r in out])
