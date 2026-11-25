"""Tests for axiom.decide (evidence, tasks, metrics, baselines). No network: algorithms are validated on simulated data
with known truth. Statistical tolerances are binomial standard errors."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from axiom.decide import baselines as BL
from axiom.decide import evidence as E
from axiom.decide import metrics as M
from axiom.decide import tasks as T


# ================================================================================================ metrics
def test_macro_f1_does_not_drop_gold_classes():
    # reviewed-code bug: gold [0,2], pred [0,1] gave 1.0. Classes {0,1,2}: F1 = 1, 0, 0 -> 1/3.
    r = M.macro_prf([0, 2], [0, 1])
    assert r["f"] == pytest.approx(1 / 3)
    assert r["recall"] == pytest.approx(1 / 3) and r["precision"] == pytest.approx(1 / 3)
    d = M.per_class_prf([0, 2], [0, 1])
    assert d["precision"][2] == 0.0 and d["recall"][1] == 0.0  # undefined -> 0, not dropped
    # explicit label set including an absent class still counts it
    assert M.macro_prf([0, 2], [0, 1], labels=[0, 1, 2, 3])["f"] == pytest.approx(1 / 4)


def test_fbeta_zero_not_nan_and_known_value():
    assert M.fbeta(0.0, 0.0) == 0.0 and M.fbeta(0.0, 0.0, beta=2.0) == 0.0
    assert M.fbeta(0.5, 1.0) == pytest.approx(2 * 0.5 / 1.5)
    assert M.fbeta(0.5, 1.0, beta=2.0) == pytest.approx(5 * 0.5 / (4 * 0.5 + 1.0))
    # a class never predicted correctly: p = r = 0 -> F = 0 and finite macro
    assert np.isfinite(M.macro_prf([1, 1, 0], [0, 0, 0])["f"])


def test_binary_confidence_is_for_the_decision_made():
    p = np.array([0.9, 0.3, 0.5, 0.2])
    assert np.allclose(M.binary_confidence(p, 0.5), [0.9, 0.7, 0.5, 0.8])
    # threshold 0.25: p = 0.3 is 'yes' with confidence 0.3 (not 0.7); p = 0.2 is 'no' with confidence 0.8
    assert np.allclose(M.binary_confidence(p, 0.25), [0.9, 0.3, 0.5, 0.8])
    assert M.binary_decision(p, 0.25).tolist() == [1, 1, 1, 0]


def test_balanced_accuracy_undefined_without_both_classes():
    assert M.balanced_accuracy([1, 1, 1], [1, 0, 1]) is None
    assert M.balanced_accuracy([0, 0], [0, 1]) is None
    assert M.balanced_accuracy([1, 0, 1, 0], [1, 0, 0, 0]) == pytest.approx((0.5 + 1.0) / 2)


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        M.per_class_prf([0, 3], [0, 1], k=3)  # gold label out of range
    with pytest.raises(ValueError):
        M.balanced_accuracy([0, 2], [0, 1])  # non-binary
    with pytest.raises(ValueError):
        M.auroc([0.1, 0.2], [0, 2])
    with pytest.raises(ValueError):
        M.log_loss(np.empty((0, 3)), [])
    with pytest.raises(ValueError):
        M.true_class_rank(np.empty((3, 0)), [0, 0, 0])  # empty option set
    with pytest.raises(ValueError):
        M.log_loss(np.array([[0.5, 0.5]]), [2])
    with pytest.raises(ValueError):
        M.log_loss(np.array([[0.7, 0.7]]), [0])  # not a distribution
    with pytest.raises(ValueError):
        M.accuracy([], [])


def test_top1_and_rank_share_tie_order():
    S = np.array([[0.5, 0.5, 0.1], [0.2, 0.7, 0.7], [0.3, 0.3, 0.3]])
    y = np.array([1, 2, 2])
    assert M.predict_top1(S).tolist() == [0, 1, 0]  # ties -> lowest index
    assert M.true_class_rank(S, y).tolist() == [2, 2, 3]
    # consistency: top-1 correct  <=>  rank == 1, for every row and every candidate label
    for yy in range(3):
        yv = np.full(3, yy)
        assert ((M.predict_top1(S) == yv) == (M.true_class_rank(S, yv) == 1)).all()
    assert M.top1_accuracy(S, y) == 0.0 and M.topk_accuracy(S, y, 2) == pytest.approx(2 / 3)
    assert M.mean_reciprocal_rank(S, y) == pytest.approx((1 / 2 + 1 / 2 + 1 / 3) / 3)


def test_logloss_brier_known_values():
    P = np.array([[0.8, 0.2], [0.4, 0.6]])
    y = [0, 1]
    assert M.log_loss(P, y) == pytest.approx(-(math.log(0.8) + math.log(0.6)) / 2)
    assert M.brier(P, y) == pytest.approx((2 * 0.2**2 + 2 * 0.4**2) / 2)
    assert M.brier_binary(P[:, 1], y) == pytest.approx((0.2**2 + 0.4**2) / 2)
    assert np.isfinite(M.log_loss(np.array([[1.0, 0.0]]), [1]))  # clipped, finite


def test_ece_known_and_reliability_bins():
    conf = np.array([0.95, 0.95, 0.95, 0.95, 0.55, 0.55])
    ok = np.array([1, 1, 1, 0, 1, 0])
    # bin (0.9,1]: conf .95 acc .75 (n=4); bin (0.5,0.6]: conf .55 acc .5 (n=2)
    assert M.ece(conf, ok) == pytest.approx((4 * 0.2 + 2 * 0.05) / 6)
    tab = M.reliability_table(conf, ok)
    assert len(tab) == 10 and tab[9]["n"] == 4 and tab[5]["n"] == 2 and tab[0]["accuracy"] is None
    assert M.reliability_table([0.0, 1.0], [0, 1])[0]["n"] == 1  # 0 falls in the first bin, 1.0 in the last
    # perfectly calibrated simulated forecaster -> ECE small (about 1/sqrt(n) scale)
    rng = np.random.default_rng(0)
    c = rng.uniform(0.5, 1, 20000)
    assert M.ece(c, rng.random(20000) < c) < 0.02


def test_auroc_matches_pairwise_definition_with_ties():
    rng = np.random.default_rng(1)
    s = np.round(rng.normal(size=60), 1)  # many ties
    y = (rng.random(60) < 0.4).astype(int)
    pos, neg = s[y == 1], s[y == 0]
    brute = np.mean([(a > b) + 0.5 * (a == b) for a in pos for b in neg])
    assert M.auroc(s, y) == pytest.approx(brute)
    assert M.auroc([1, 2, 3], [0, 0, 0]) is None
    assert M.auroc([0.1, 0.9], [0, 1]) == 1.0 and M.auroc([0.9, 0.1], [0, 1]) == 0.0


def test_risk_coverage_and_aurc_known():
    conf = np.array([0.9, 0.8, 0.7, 0.6])
    loss = np.array([0, 0, 1, 1.0])
    cov, risk = M.risk_coverage_curve(conf, loss)
    assert cov.tolist() == [0.25, 0.5, 0.75, 1.0] and risk.tolist() == pytest.approx([0, 0, 1 / 3, 0.5])
    assert M.aurc(conf, loss) == pytest.approx(0.25 * (0 + 0 + 1 / 3 + 0.5))
    assert M.aurc(conf[::-1].copy(), loss[::-1].copy()) == pytest.approx(M.aurc(conf, loss))  # order invariant
    # ties are accepted together: constant confidence -> single point, AURC = mean loss
    assert M.aurc(np.ones(4), loss) == pytest.approx(0.5)
    assert M.risk_at_coverage(conf, loss, 0.5) == 0.0
    # a random gate has AURC close to the mean loss; an informative one is lower
    rng = np.random.default_rng(2)
    l = (rng.random(4000) < 0.3).astype(float)
    assert abs(M.aurc(rng.random(4000), l) - l.mean()) < 0.03
    # perfect gate with base rate q: AURC = q - (1 - q) ln(1 / (1 - q)) (area under (c - (1-q))/c on [1-q, 1])
    q = l.mean()
    assert M.aurc(-l + 0.01 * rng.random(4000), l) == pytest.approx(q - (1 - q) * math.log(1 / (1 - q)), abs=2e-3)


def _synthetic_probs(rng, n, k=3):
    logits = rng.normal(size=(n, k)) * 1.5
    P = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    y = np.array([rng.choice(k, p=p) for p in P])  # labels drawn from P: calibrated by construction
    return P, y


def test_split_conformal_coverage_and_sets():
    rng = np.random.default_rng(3)
    P, y = _synthetic_probs(rng, 6000)
    Pc, yc, Pt, yt = P[:3000], y[:3000], P[3000:], y[3000:]
    for alpha in (0.1, 0.2):
        out = M.split_conformal(Pc, yc, Pt, alpha)
        rep = M.coverage_report(out["sets"], yt)
        se = math.sqrt(alpha * (1 - alpha) / len(yt))
        assert rep["coverage"] >= 1 - alpha - 4 * se  # finite-sample guarantee is >= 1 - alpha
        assert rep["coverage"] <= 1 - alpha + 0.03 + 4 * se
    assert M.conformal_quantile([0.1, 0.2, 0.3], 0.9) == 0.1  # k = ceil(4 * 0.1) = 1
    assert math.isinf(M.conformal_quantile([0.1, 0.2, 0.3], 0.01))  # k = 4 > n -> full sets


def test_adaptive_conformal_recovers_coverage_under_shift():
    rng = np.random.default_rng(4)
    Pc, yc = _synthetic_probs(rng, 1500)
    # test stream: labels drawn from a *flattened* distribution -> the classifier is over-confident, fixed split fails
    P, _ = _synthetic_probs(rng, 6000)
    flat = 0.5 * P + 0.5 / 3
    y = np.array([rng.choice(3, p=p) for p in flat])
    alpha = 0.1
    fixed = M.coverage_report(M.split_conformal(Pc, yc, P, alpha)["sets"], y)["coverage"]
    ada = M.adaptive_conformal(P, y, M.nonconformity(Pc, yc), alpha, gamma=0.02, delay=5)
    assert fixed < 1 - alpha - 0.02  # the shift really breaks fixed split conformal
    assert abs(ada["coverage"] - (1 - alpha)) < 0.03  # ACI long-run coverage is controlled
    assert ada["alpha_trace"].shape == (6000,)


def test_block_bootstrap_ci_contains_truth_and_validates():
    rng = np.random.default_rng(5)
    x = rng.normal(2.0, 1.0, 400)
    r = M.block_bootstrap(lambda i: {"m": float(x[i].mean())}, 400, 10, B=300, seed=1)["m"]
    assert r["lo"] < 2.0 < r["hi"] and r["lo"] < r["value"] < r["hi"]
    assert (r["hi"] - r["lo"]) == pytest.approx(2 * 1.96 / math.sqrt(400), rel=0.4)


# ================================================================================================ evidence
def _market(n=1800, seed=0, with_panel=True):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2005-01-03", periods=n)
    vol = 0.007 * np.exp(0.5 * np.sin(np.arange(n) / 150))
    f = vol * rng.standard_normal(n)
    panel = pd.DataFrame(
        f[:, None] * np.linspace(0.6, 1.4, 8)[None, :] + 0.008 * rng.standard_normal((n, 8)), index=idx
    )
    vix = pd.Series(15 + 5 * np.abs(rng.standard_normal(n)), index=idx)
    spread = pd.Series(rng.normal(1, 0.3, n), index=idx)
    return E.MarketInputs(pd.Series(f, index=idx), panel if with_panel else None, vix, spread, spread * 3)


def test_evidence_prefix_invariance_all_features():
    inp = _market()
    pos = np.arange(700, 1800, 25)
    kw = {"refit_every": 200, "first_fit": 500, "fit_cap": 800}
    full, _ = E.build_evidence(inp, pos, **kw)
    t = 1250  # alter EVERYTHING after position t (returns, panel, vix, spreads)
    rng = np.random.default_rng(99)
    ret2 = inp.ret.copy()
    ret2.iloc[t + 1 :] = rng.normal(0, 0.05, len(ret2) - t - 1)
    panel2 = inp.panel.copy()
    panel2.iloc[t + 1 :] = rng.normal(0, 0.05, panel2.iloc[t + 1 :].shape)
    vix2, sp2, hy2 = inp.vix.copy(), inp.term_spread.copy(), inp.hy_spread.copy()
    vix2.iloc[t + 1 :] = 99.0
    sp2.iloc[t + 1 :] = -9.0
    hy2.iloc[t + 1 :] = 77.0
    alt, _ = E.build_evidence(E.MarketInputs(ret2, panel2, vix2, sp2, hy2), pos, **kw)
    keep = pos <= t
    assert keep.sum() > 15
    assert np.allclose(full.to_numpy()[keep], alt.to_numpy()[keep], equal_nan=True, rtol=0, atol=0)
    assert not np.allclose(full.to_numpy()[~keep], alt.to_numpy()[~keep], equal_nan=True)  # alteration is visible later
    assert full.loc[:, "garch_vol_20"].notna().sum() > 20 and full["mean_corr"].notna().all()


def test_fred_alignment_uses_one_day_lag_and_staleness():
    idx = pd.bdate_range("2020-01-06", periods=12)  # Mon..
    s = pd.Series(
        [1.0, 2.0, np.nan, 4.0], index=pd.to_datetime(["2020-01-06", "2020-01-07", "2020-01-08", "2020-01-09"])
    )
    a = E.align_lagged(s, idx)
    assert np.isnan(a.iloc[0])  # Monday's own value is not yet available on Monday
    assert a.iloc[1] == 1.0 and a.iloc[2] == 2.0  # Tuesday sees Monday, Wednesday sees Tuesday
    assert a.iloc[3] == 2.0  # Thursday: Wednesday obs is missing (NaN dropped) -> last real value, not invented
    assert a.iloc[4] == 4.0
    assert a.iloc[9] == 4.0  # Fri 01-17 is exactly 7 days after the obs became available (Fri 01-10): still allowed
    assert np.isnan(a.iloc[11])  # Tue 01-21: older than 7 calendar days -> NaN, never stretched
    assert not any("usrec" in n.lower() for n in E.FEATURE_NAMES + E.OPTIONAL_NAMES)


def test_garch_forecast_matches_direct_fit_and_realised_scale():
    from axiom.econometrics import garch as G

    th = {"mu": 0.0, "omega": 0.02, "alpha": 0.05, "gamma": 0.08, "beta": 0.88}
    y = G.simulate_garch("gjr", th, 3000, np.random.default_rng(7))[0]
    pos = np.array([1500, 1700, 2100])
    out, failed = E.garch_forecast_vol(y, pos, refit_every=500, first_fit=1500, fit_cap=1500)
    assert failed == 0 and np.all(np.isfinite(out))
    # independent route: fit on y[:1500] (the block-0 sample), forecast variance after observing y[1499]. The evidence at
    # position 1500 additionally conditions on y[1500], so compare the position whose last observation is the fit end:
    res = G.fit_garch(y[:1500], kind="gjr", dist="normal", n_best=1, compute_se=False)
    direct = math.sqrt(np.mean(res.forecast_variance(20)) * 252)
    out1499, _ = E.garch_forecast_vol(y, np.array([1499]), refit_every=500, first_fit=1499, fit_cap=1499)
    # fit window y[:1499] vs y[:1500] differ by one observation: forecasts agree closely
    assert out1499[0] == pytest.approx(direct, rel=0.02)
    # scale: the model-implied long-run vol is sqrt(252 * omega / (1 - persistence)); forecasts are within a factor 2
    lr = math.sqrt(252 * 0.02 / (1 - (0.05 + 0.04 + 0.88)))
    assert 0.5 < out.mean() / lr < 2.0


def test_evidence_dict_and_vector_roundtrip():
    inp = _market(1400, with_panel=False)
    ev, diag = E.build_evidence(inp, np.array([900, 1000]), 200, 500, 800)
    d = E.evidence_dict(ev.iloc[0])
    assert "mean_corr" not in d and "rv21" in d and all(isinstance(v, float) for v in d.values())
    assert d["rv21"] == round(float(ev.iloc[0]["rv21"]), 2)
    v = E.evidence_vector(d)
    assert len(v) == len(E.FEATURE_NAMES) and np.isnan(v[E.FEATURE_NAMES.index("mean_corr")])
    assert diag["garch_failed_fits"] == 0


# ================================================================================================ tasks
def test_real_labels_known_answers():
    n = 3000
    ret = np.full(n, 0.0004)
    ret[::2] += 0.001  # constant tiny vol
    ret[2001:2021] = np.tile([0.03, -0.03], 10)  # a vol burst after position 2000
    rf = np.zeros(n)
    lab = T.real_labels(ret, rf, np.array([1990, 1500]))
    assert lab["r1"][0] == 1.0  # burst inside the next 20 days exceeds the past 80th percentile
    assert lab["r1"][1] == 0.0
    assert lab["r3"][0] == 4.0 and lab["r3"][1] <= 1.0
    # drawdown: a 12% fall (peak at p) inside 60 days -> True; a 5% fall -> False
    r2 = np.zeros(300)
    r2[130] = -0.12
    r3 = np.zeros(300)
    r3[130] = -0.05
    assert T.real_labels(r2, np.zeros(300), np.array([100]))["r2"][0] == 1.0
    assert T.real_labels(r3, np.zeros(300), np.array([100]))["r2"][0] == 0.0
    # label uses only the future: a fall that happened before p does not count
    r4 = np.zeros(300)
    r4[50] = -0.12
    assert T.real_labels(r4, np.zeros(300), np.array([100]))["r2"][0] == 0.0
    # stance: strong rally with low variance -> 'risk_on' (0); crash -> 'risk_off' (2)
    up = np.full(300, 0.002)
    up[::2] += 0.0005
    dn = np.full(300, -0.003)
    dn[::2] -= 0.0005
    assert T.real_labels(up, np.zeros(300), np.array([100]))["r4"][0] == 0.0
    assert T.real_labels(dn, np.zeros(300), np.array([100]))["r4"][0] == 2.0
    # incomplete future windows -> NaN
    assert np.isnan(T.real_labels(ret, rf, np.array([n - 5]))["r1"][0])


def test_labels_are_prefix_free_in_the_reference_distribution():
    # the r1 threshold at p uses only vol windows ending <= p: changing data after p+20 cannot change the label at p
    rng = np.random.default_rng(0)
    ret = rng.normal(0, 0.01, 3000)
    a = T.real_labels(ret, np.zeros(3000), np.arange(1500, 1700, 7))
    ret2 = ret.copy()
    ret2[1720:] = rng.normal(0, 0.05, 3000 - 1720)
    b = T.real_labels(ret2, np.zeros(3000), np.arange(1500, 1700, 7))
    assert np.array_equal(a["r1"], b["r1"]) and np.array_equal(a["r3"], b["r3"])


def test_embargo_and_time_order():
    idx = pd.bdate_range("2005-01-03", "2020-12-31")
    pos = np.arange(0, len(idx), 3)
    m = T.split_positions(idx, pos, 60)
    b1 = idx.searchsorted(pd.Timestamp(T.SPLIT_DATES[0]))
    b2 = idx.searchsorted(pd.Timestamp(T.SPLIT_DATES[1]))
    assert pos[m["train"]].max() + 60 < b1 and pos[m["val"]].min() >= b1 and pos[m["val"]].max() + 60 < b2
    assert pos[m["test"]].min() >= b2
    assert not (m["train"] & m["val"]).any() and not (m["val"] & m["test"]).any()
    assert m["train"].sum() > 0 and (T.split_positions(idx, pos, 0)["train"].sum() > m["train"].sum())


def test_s1_files_schema_shuffle_and_ood(tmp_path):
    info = T.generate_s1(tmp_path, {"train": 250, "val": 60, "test": 60, "test_ood": 60}, seed=5)
    for s in ("train", "val", "test", "test_ood"):
        assert info["files"][f"s1_regime/{s}"]["n"] > 0
    lines = T.read_jsonl(tmp_path / "s1_regime" / "train.jsonl")
    spec = T.TASKS["s1_regime"]
    orders = {tuple(ln["questions"][0]["options"]) for ln in lines}
    assert len(orders) > 5  # options are shuffled per example
    for ln in lines:
        q = ln["questions"][0]
        assert sorted(q["options"]) == sorted(T.REGIMES) and q["primitive"] == "choice"
        assert isinstance(q["label"], int) and 0 <= q["label"] < 4
        assert all(isinstance(v, float) for v in ln["state"].values())  # text-free state: numbers only
        assert T.class_index(spec, q) == T.REGIMES.index(q["options"][q["label"]])
    # the label follows the shuffle: class_index recovers the same class distribution regardless of order
    cls = np.array([T.class_index(spec, ln["questions"][0]) for ln in lines])
    assert set(cls) <= {0, 1, 2, 3} and len(set(cls)) >= 3
    # known-truth: realised vol rises with the latent regime; OOD vols are about twice as high
    tr = np.array([ln["state"]["rv63"] for ln in lines])
    means = [tr[cls == c].mean() for c in sorted(set(cls))]
    assert means == sorted(means)
    ood = T.read_jsonl(tmp_path / "s1_regime" / "test_ood.jsonl")
    assert np.mean([ln["state"]["rv250"] for ln in ood]) > 1.4 * np.mean([ln["state"]["rv250"] for ln in lines])
    # deterministic: same seed -> same file hash
    info2 = T.generate_s1(tmp_path / "again", {"train": 250, "val": 60, "test": 60, "test_ood": 60}, seed=5)
    assert info2["files"]["s1_regime/test"]["sha256"] == info["files"]["s1_regime/test"]["sha256"]


def test_rhen_loader_accepts_files(tmp_path):
    pytest.importorskip("torch")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party" / "rhen"))
    try:
        from rhen.research.data import load_decision_jsonl
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"rhen not importable: {e}")
    finally:
        sys.path.pop(0)
    T.generate_s1(tmp_path, {"train": 40, "val": 10, "test": 10, "test_ood": 10}, seed=1)
    ex = load_decision_jsonl(str(tmp_path / "s1_regime" / "train.jsonl"))
    assert len(ex) == 40 and ex[0].questions[0].primitive == "choice" and ex[0].task == "s1_regime"


# ================================================================================================ baselines
@pytest.mark.slow
def test_baselines_on_synthetic_regimes(tmp_path):
    T.generate_s1(tmp_path, {"train": 600, "val": 200, "test": 200, "test_ood": 200}, seed=2)
    res = BL.run_task("s1_regime", ("test", "test_ood"), root=tmp_path, B=40, block=10, step=5)
    m = res["models"]
    acc = {k: m[k]["test"]["accuracy"]["value"] for k in m}
    assert acc["logreg"] > acc["majority"] + 0.15  # known informative signal beats the prior
    assert m["logreg"]["test"]["log_loss"]["value"] < m["majority"]["test"]["log_loss"]["value"]
    # distribution shift hurts absolute-level classifiers (the OOD vols are outside the training range)
    assert m["logreg"]["test_ood"]["accuracy"]["value"] < acc["logreg"] - 0.05
    ab = res["abstention"]["test"]
    assert ab["maxprob"]["aurc"]["value"] < ab["random"]["aurc"]["value"]
    cf = m["logreg"]["test"]["conformal"]
    assert cf["split"]["coverage"] > 0.8 and cf["adaptive"]["coverage"] > 0.8
    assert abs(sum(t["n"] for t in m["logreg"]["test"]["reliability"]) - 200) == 0


def test_fit_predict_shapes_and_missing_columns():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, len(E.FEATURE_NAMES)))
    X[:, 0] = np.exp(X[:, 0])  # rv21 > 0
    X[:, 4] = np.nan  # an all-missing column in train is dropped, not imputed with garbage
    X[:5, 2] = np.nan
    y = (X[:, 1] + 0.3 * rng.normal(size=120) > 0).astype(int)
    for name in BL.MODELS:
        (P,) = BL.fit_predict(name, X, y, [X[:30]], 2)
        assert P.shape == (30, 2) and np.allclose(P.sum(1), 1) and np.all(np.isfinite(P))


def test_macro_prf_labels_beyond_observed_classes():
    # regression: an explicit label set larger than max(observed)+1 used to raise IndexError
    r = M.macro_prf([0, 1], [0, 1], labels=[0, 1, 4])
    assert r["f"] == pytest.approx(2 / 3) and r["classes"] == [0, 1, 4]
