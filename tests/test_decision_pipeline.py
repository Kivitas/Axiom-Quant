"""Tests for the decision pipeline: policy, gates, prefix invariance, backtest accounting and the RHEN-backed audit trail.

All tests use simulated / constructed data with known answers; none needs the network.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

from axiom.decide import audit as A  # noqa: E402
from axiom.decide import pipeline as PL  # noqa: E402
from axiom.decide import policy as P  # noqa: E402
from axiom.decide.evidence import FEATURE_NAMES  # noqa: E402

FI = {n: i for i, n in enumerate(FEATURE_NAMES)}


# ------------------------------------------------------------------------------------------------ policy
def _pol(**kw):
    payoff = np.array([[0.0, 3.0], [1.0, 1.0], [3.0, 0.0]])  # options full / half / cash, states No / Yes
    return P.UtilityPolicy(PL.EXPOSURES, P.shift_nonnegative(payoff), **kw)


GOOD = {"rv21": 10.0, "rv21_z": 0.0}


def test_policy_known_answer_ranking():
    # score(o) = sum_s P(s) payoff[o, s]: cash=3*0.9 = 2.7 for P(No)=0.9 ... note payoff row order is full, half, cash
    pol = _pol()
    d = pol.decide([0.9, 0.1], GOOD, 0.5)
    assert d.outcome == P.EXECUTE and d.option == "cash" and d.target == 0.0  # payoff rows as defined above
    d = pol.decide([0.1, 0.9], GOOD, 0.5)
    assert d.option == "full" and d.target == 1.0
    assert abs(d.scores["half"] - 1.0) < 1e-12  # (1*0.1 + 1*0.9) with the min (0) subtracted


def test_shift_nonnegative_preserves_ranking():
    rng = np.random.default_rng(0)
    U = rng.normal(size=(3, 3))
    p = rng.dirichlet(np.ones(3), size=50)
    assert (np.argmax(p @ U.T, 1) == np.argmax(p @ P.shift_nonnegative(U).T, 1)).all()
    with pytest.raises(ValueError):
        P.UtilityPolicy(PL.EXPOSURES, U)  # negative payoffs refused


def test_policy_tie_goes_to_lowest_exposure():
    pol = P.UtilityPolicy(PL.EXPOSURES, np.ones((3, 2)))
    assert pol.decide([0.5, 0.5], GOOD, 1.0).target == 0.0


def test_policy_blocked_and_abstain_paths():
    pol = _pol()
    b = pol.decide([0.5, 0.5], {"rv21": 10.0}, 0.7)  # required evidence missing
    assert b.outcome == P.BLOCKED and b.target == 0.7 and "rv21_z" in b.reasons[0]
    assert pol.decide([float("nan"), 0.5], GOOD, 0.7).outcome == P.BLOCKED
    assert pol.decide([0.4, 0.4], GOOD, 0.7).outcome == P.BLOCKED  # not a distribution
    a = pol.decide([0.1, 0.9], GOOD, 0.7, answer=False, gate_reason="g")
    assert a.outcome == P.ABSTAIN and a.target == 0.7 and a.reasons == ["gate: g"]  # hold
    a2 = _pol(fallback=0.5).decide([0.1, 0.9], GOOD, 1.0, answer=False)
    assert a2.target == 0.5
    lo = _pol(min_confidence=0.95).decide([0.1, 0.9], GOOD, 0.3)
    assert lo.outcome == P.ABSTAIN and lo.target == 0.3 and "min_confidence" in lo.reasons[0]
    assert _pol().decide([0.1, 0.9], GOOD, None, answer=False).target == 0.5  # initial position


def test_policy_constraints_leverage_and_short():
    opts = {"lev": 2.0, "short": -1.0, "ok": 0.5}
    pol = P.UtilityPolicy(opts, np.array([[9.0, 9.0], [9.0, 9.0], [1.0, 1.0]]), P.Constraints(max_leverage=1.0))
    d = pol.decide([0.5, 0.5], GOOD, 0.0)
    assert d.option == "ok"  # the higher-scoring but inadmissible options are never chosen
    none = P.UtilityPolicy({"lev": 2.0}, np.ones((1, 2)), P.Constraints(max_leverage=1.0))
    assert none.decide([0.5, 0.5], GOOD, 0.0).outcome == P.BLOCKED
    assert none._clip(5.0) == 1.0 and none._clip(-3.0) == 0.0


def test_mv_utility_known_value():
    x = np.array([0.01, -0.01, 0.02, 0.0])
    u = P.mv_utility(x, 0.5, 4.0)
    assert abs(u - (0.5 * x.mean() - 2.0 * 0.25 * x.var(ddof=1))) < 1e-15


def test_combine_is_min_and_strict_about_execute():
    e = P.Decision(P.EXECUTE, "full", 1.0, 0.9)
    a = P.Decision(P.ABSTAIN, None, 0.5, 0.6)
    b = P.Decision(P.BLOCKED, None, 0.2, float("nan"))
    assert P.combine([e, e], None).outcome == P.EXECUTE and P.combine([e, e], None).target == 1.0
    c = P.combine([e, a], None)
    assert c.outcome == P.ABSTAIN and c.target == 0.5
    assert P.combine([e, b], None).outcome == P.BLOCKED and P.combine([a, b], None).target == 0.2


# ------------------------------------------------------------------------------------------------ helpers
def test_gated_positions_equals_policy_hold_path():
    rng = np.random.default_rng(1)
    pol = _pol()
    n = 200
    probs = rng.dirichlet(np.ones(2), size=n)
    ans = rng.random(n) < 0.6
    prev, path = None, []
    for i in range(n):
        d = pol.decide(probs[i], GOOD, prev, bool(ans[i]))
        path.append(d.target)
        prev = d.target
    # engine-only exposures ignoring the gate:
    w_eng = np.array([_pol().decide(probs[i], GOOD, None, True).target for i in range(n)])
    assert np.allclose(PL.gated_positions(w_eng, ans, 0.5), path)


def test_fit_temperature_recovers_known_scale():
    rng = np.random.default_rng(2)
    n = 20000
    z = rng.normal(size=(n, 3)) * 1.5
    p = PL.softmax_np(z)
    y = np.array([rng.choice(3, p=r) for r in p])
    T = PL.fit_temperature(z * 2.0, y)  # logits inflated 2x: the NLL-optimal temperature is 2
    assert abs(T - 2.0) < 0.1


def test_drawdown_episodes_known_answer():
    r = np.r_[np.full(50, 0.002), np.full(10, -0.02), np.full(40, 0.01), np.full(5, -0.001)]
    ret = pd.Series(r, index=pd.bdate_range("2020-01-01", periods=len(r)))
    eps = PL.drawdown_episodes(ret, 0.10)
    assert len(eps) == 1
    assert eps[0]["peak"] == str(ret.index[49].date()) and eps[0]["trough"] == str(ret.index[59].date())
    assert abs(eps[0]["depth"] - ((0.98**10) - 1.0)) < 1e-12 and eps[0]["recovery"] is not None


def test_backtest_costs_known_answer_buy_and_hold():
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2018-01-01", periods=120)
    ret = pd.Series(rng.normal(3e-4, 0.01, 120), index=idx)
    rf = pd.Series(np.full(120, 1e-4), index=idx)
    w = pd.Series(1.0, index=idx)
    r0 = PL.run_strategy(ret, rf, w, 0.0, "2018-01-01", str(idx[-1].date()))
    r5 = PL.run_strategy(ret, rf, w, 5.0, "2018-01-01", str(idx[-1].date()))
    assert np.allclose(r0.net.iloc[1:], ret.iloc[1:])  # day 0 is cash: nothing held before the first decision
    assert abs((r0.net - r5.net).sum() - 5e-4) < 1e-12  # one 100% trade at 5 bps, nothing else
    assert r5.turnover.iloc[1:].abs().max() < 1e-12


def test_daily_weights_forward_fill_and_unknown_date():
    idx = pd.bdate_range("2020-01-01", periods=10)
    w = PL.daily_weights(idx, [str(idx[2].date()), str(idx[5].date())], np.array([0.5, 1.0]))
    assert (w.iloc[:2] == 0).all() and (w.iloc[2:5] == 0.5).all() and (w.iloc[5:] == 1.0).all()
    with pytest.raises(ValueError):
        PL.daily_weights(idx, ["1999-01-01"], np.array([1.0]))


# ------------------------------------------------------------------------------------------------ pipeline
def _toy(n, seed):
    """Evidence matrix whose label depends on rv21_z (known structure), 15 columns in FEATURE_NAMES order."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, len(FEATURE_NAMES)))
    X[:, FI["rv21"]] = np.exp(2.5 + 0.5 * X[:, FI["rv21_z"]])
    X[:, FI["garch_vol_20"]] = X[:, FI["rv21"]] * np.exp(rng.normal(0, 0.2, n))
    p = 1.0 / (1.0 + np.exp(-1.5 * X[:, FI["rv21_z"]]))
    y = (rng.random(n) < p).astype(int)
    return X, y


def _pipeline(seed=0):
    Xtr, ytr = _toy(1500, seed)
    Xva, yva = _toy(800, seed + 1)
    ce = PL.CalEngine.fit(PL.fit_logreg(Xtr, ytr, 2), Xva, yva)
    Pv = ce.probs(Xva)
    g = PL.fit_gates(Pv, yva, Xva, ce.sets(Pv))
    payoff = np.array([[0.002, -0.001], [0.001, 0.0], [0.0, 0.0005]])
    return PL.TaskPipeline("toy", ce, g["chosen"], g["gates"][g["chosen"]]["threshold"], payoff), g


def test_gate_threshold_is_val_quantile_and_choice_minimises_risk():
    _, g = _pipeline()
    for name in PL.GATE_NAMES:
        r = g["gates"][name]
        assert abs(r["val_answer_rate"] - PL.GATE_COVERAGE) < 0.02 or name == "conformal_size"  # ties in set size
    assert g["chosen"] == min(PL.GATE_NAMES, key=lambda n: g["gates"][n]["val_risk_answered"])


def test_conformal_coverage_on_exchangeable_toy():
    Xtr, ytr = _toy(1500, 0)
    Xva, yva = _toy(1500, 1)
    Xte, yte = _toy(4000, 2)
    ce = PL.CalEngine.fit(PL.fit_logreg(Xtr, ytr, 2), Xva, yva)
    S = ce.sets(ce.probs(Xte))
    cov = S[np.arange(len(yte)), yte].mean()
    se = math.sqrt(PL.ALPHA * (1 - PL.ALPHA) / len(yva)) + math.sqrt(PL.ALPHA * (1 - PL.ALPHA) / len(yte))
    assert cov >= 1 - PL.ALPHA - 3 * se


def test_pipeline_prefix_invariance():
    """Decisions at t do not change if data after t is altered (and DO change later rows: the test is not vacuous)."""
    pr, _ = _pipeline()
    X, _ = _toy(300, 9)
    st = PL.state_dicts(X)
    base = pr.run(X, st, True)
    k = 150
    X2 = X.copy()
    X2[k + 1 :] = _toy(300 - k - 1, 77)[0] * 3.0 + 5.0  # alter everything after row k
    alt = pr.run(X2, PL.state_dicts(X2), True)
    for a, b in zip(base[: k + 1], alt[: k + 1], strict=True):
        assert (a.outcome, a.option, a.target, a.scores, a.reasons) == (
            b.outcome,
            b.option,
            b.target,
            b.scores,
            b.reasons,
        )
    assert any(a.target != b.target or a.outcome != b.outcome for a, b in zip(base[k + 1 :], alt[k + 1 :], strict=True))
    # truncation also leaves the prefix unchanged
    trunc = pr.run(X[: k + 1], st[: k + 1], True)
    assert [d.target for d in trunc] == [d.target for d in base[: k + 1]]


def test_run_combined_min_and_missing_evidence_blocks():
    pr, _ = _pipeline()
    X, _ = _toy(60, 5)
    st = PL.state_dicts(X)
    d1, d4, dc = PL.run_combined(pr, pr, X, st, True)
    assert all(abs(c.target - min(a.target, b.target)) < 1e-12 for a, b, c in zip(d1, d4, dc, strict=True))
    st[10] = {k: v for k, v in st[10].items() if k != "rv21_z"}
    blocked = pr.run(X, st, True)[10]
    assert blocked.outcome == P.BLOCKED


def test_arlo_candidate_runs_end_to_end_tiny():
    Xtr, ytr = _toy(260, 0)
    Xva, yva = _toy(160, 1)
    enc = PL.pretrain_encoder(Xtr, 0, steps=15)
    raw, status = PL.fit_arlo("r1_vol_high_next_20d", enc, Xtr, ytr, Xva, yva, 0, epochs=2)
    ce = PL.CalEngine.fit(raw, Xva, yva)
    Pm = ce.probs(Xva[:5])
    assert Pm.shape == (5, 2) and np.allclose(Pm.sum(1), 1.0) and "validated" in status
    # forward is deterministic and row-independent: a row alone equals the same row inside a batch
    assert np.allclose(ce.probs(Xva[3:4])[0], ce.probs(Xva)[3], atol=1e-5)


# ------------------------------------------------------------------------------------------------ audit
def _trail(n=40):
    a = A.DecisionAudit()
    for k in range(n):
        out = ("EXECUTE", "ABSTAIN", "BLOCKED")[k % 3]
        a.log(
            {"outcome": out, "target": 0.5 * (k % 3), "date": f"2020-01-{k % 28 + 1:02d}"},
            f"d{k}",
            0.6,
            {"rv21": float(k)},
        )
    return a


def test_audit_trail_verifies_and_inclusion_proofs():
    a = _trail()
    root, n = a.root(), len(a.ledger.leaves)
    assert n == 40 and A.verify_trail(a.engine, a.ledger, root, n)["ok"]
    assert A.verify_inclusion_sample(a, [0, 1, 17, 39])["all_verified"]
    assert all(c.signature and c.status == "staged" for c in a.cards)
    assert (
        a.cards[0].action_type == "execute"
        and a.cards[1].action_type == "escalate"
        and a.cards[2].action_type == "notify"
    )


def test_audit_tamper_tests_all_detected():
    a = _trail()
    r = A.tamper_tests(a, np.random.default_rng(0))
    assert r["untouched_ok"]
    for k in ("modify_payload", "drop_entry", "reorder", "modify_status", "truncate", "old_proof_vs_reordered_root"):
        assert r[k]["detected"], k
    assert r["all_detected"]
    # the originals were not modified by the tamper tests
    assert A.verify_trail(a.engine, a.ledger, a.root(), 40)["ok"]


def test_audit_key_is_never_exposed_and_foreign_engine_cannot_verify():
    a, b = _trail(5), _trail(5)
    key = a.engine.secret_key
    assert "ephemeral" in a.key_note and key.hex() not in a.key_note
    assert not all(
        b.engine.verify_action_digest(c) for c in a.cards
    )  # a different run's key does not verify these cards
    assert a.engine.secret_key != b.engine.secret_key


def test_audit_overhead_measurement_shape():
    r = A.measure_overhead([{"outcome": "EXECUTE", "target": 1.0}], sizes=(20, 40), n_proof=5)
    assert set(r) == {"20", "40"} and r["40"]["all_ok"] and r["20"]["stage_us_median"] > 0


def test_audit_rejects_non_json_payload():
    a = A.DecisionAudit()
    with pytest.raises(TypeError):
        a.log({"outcome": "EXECUTE", "x": float("nan")}, "bad", 0.5)
