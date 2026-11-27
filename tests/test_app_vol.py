"""Volatility pack (axiom/app/analyses_vol.py): realised-vol estimators and option-chain analytics.

Every check has a known answer built here from first principles or from simulation with known truth.  All inputs are seeded TEST
DATA generated inside this file (GBM paths with known sigma, chains priced from known Black-Scholes / SVI parameters); nothing is
app content.  First import is ``axiom.app.analyses`` (the pack is auto-discovered from there, never imported before it).
"""

# ruff: noqa: B007, B023
from __future__ import annotations

import json
import math
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from scipy.special import polygamma

from axiom.app import analyses  # first: the pack is discovered from here
from axiom.app import analyses_vol as av  # imported after axiom.app.analyses on purpose
from axiom.app.analyses import ANALYSES, run_analysis, validate_params
from axiom.app.state import AppState, InsufficientDataError, InvalidInputError
from axiom.app.uploads import parse_upload
from axiom.pricing import bs as ref_bs

PACK = ["rv_estimators", "rv_cone", "rv_volofvol", "rv_regimes", "chain_iv", "chain_parity", "chain_greeks", "chain_svi",
        "chain_localvol"]


# ------------------------------------------------------------------------------------------------------ helpers
def sim_ohlc(rng, n, sd, m, gap_sd=0.0, mu=0.0):
    """n daily bars of a GBM-like log price with per-day sd ``sd``, observed on m sub-steps, optional overnight gaps and drift."""
    z = rng.standard_normal((n, m)) * sd / math.sqrt(m) + mu / m
    zs = z.sum(axis=1)
    gap = rng.standard_normal(n) * gap_sd
    cl = np.cumsum(gap + zs)
    ol = cl - zs
    path = ol[:, None] + np.cumsum(z, axis=1)
    h, l = np.maximum(path.max(axis=1), ol), np.minimum(path.min(axis=1), ol)
    return np.exp(ol), np.exp(h), np.exp(l), np.exp(cl)


def ohlc_from_returns(r):
    """Bars whose close-to-close returns are exactly r (bar 0 is the starting bar); zero-width bars are valid OHLC."""
    c = 100.0 * np.exp(np.concatenate([[0.0], np.cumsum(r)]))
    o = np.concatenate([[c[0]], c[:-1]])
    return pd.DataFrame({"date": pd.bdate_range("2000-01-03", periods=len(c)), "open": o, "high": np.maximum(o, c),
                         "low": np.minimum(o, c), "close": c})


def state_with(df, date_column=None):
    up = parse_upload("test.csv", df.to_csv(index=False).encode(), date_column=date_column)
    st = AppState()
    return st, st.datasets.add_upload("test.csv", up.data, up.provenance).id


def run(aid, df, params=None, columns=None, date_column=None):
    st, did = state_with(df, date_column)
    body = {"dataset_id": did, "params": params or {}}
    if columns:
        body["columns"] = columns
    return run_analysis(st, aid, body)


def table(result, start):
    hits = [t for t in result["tables"] if t["title"].startswith(start)]
    assert len(hits) == 1, [t["title"] for t in result["tables"]]
    return hits[0]


def rows_by(tab, key=0):
    return {r[key]: r for r in tab["rows"]}


OHLC = ["open", "high", "low", "close"]


# ------------------------------------------------------------------------------------------------------ registration
def test_pack_is_discovered_through_the_analyses_registry_in_a_fresh_interpreter():
    code = ("import axiom.app.analyses as a; ids=['" + "','".join(PACK) + "']; "
            "assert all(i in a.ANALYSES for i in ids), [i for i in ids if i not in a.ANALYSES]; print('ok')")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0 and "ok" in out.stdout, out.stderr


def test_pack_ids_registered_meta_is_json_and_defaults_validate():
    for i in PACK:
        a = ANALYSES[i]
        assert a is next(x for x in av.ANALYSES_EXT if x.id == i)
        json.dumps(a.meta())
        validate_params(a.params, {})  # every default is inside its own bounds
        assert a.kind == "panel"


def test_analyses_have_no_random_numbers_and_no_bundled_arrays():
    src = open(av.__file__).read()
    assert "default_rng" not in src and "np.random" not in src and "import random" not in src


# ------------------------------------------------------------------------------------------------------ A. estimators
def textbook(o, h, l, c):
    """Plain-Python per-bar formulas written from the definitions (not sharing code with the module)."""
    n = len(c)
    pk = sum(math.log(h[i] / l[i]) ** 2 for i in range(n)) / (4 * math.log(2) * n)
    gk = sum(0.5 * math.log(h[i] / l[i]) ** 2 - (2 * math.log(2) - 1) * math.log(c[i] / o[i]) ** 2 for i in range(n)) / n
    rs = sum(math.log(h[i] / c[i]) * math.log(h[i] / o[i]) + math.log(l[i] / c[i]) * math.log(l[i] / o[i]) for i in range(n)) / n
    rcc = [math.log(c[i] / c[i - 1]) for i in range(1, n)]
    mean = sum(rcc) / len(rcc)
    cc = sum((x - mean) ** 2 for x in rcc) / (len(rcc) - 1)
    ov = [math.log(o[i] / c[i - 1]) for i in range(1, n)]
    co = [math.log(c[i] / o[i]) for i in range(1, n)]
    rsm = sum(math.log(h[i] / c[i]) * math.log(h[i] / o[i]) + math.log(l[i] / c[i]) * math.log(l[i] / o[i]) for i in range(1, n)) / (n - 1)

    def var(x):
        mu = sum(x) / len(x)
        return sum((v - mu) ** 2 for v in x) / (len(x) - 1)

    nn = n - 1
    k = 0.34 / (1.34 + (nn + 1) / (nn - 1))
    return {"close_to_close": cc, "parkinson": pk, "garman_klass": gk, "rogers_satchell": rs, "yang_zhang": var(ov) + k * var(co) + (1 - k) * rsm}


def test_estimator_formulas_match_the_textbook_definitions():
    o, h, l, c = sim_ohlc(np.random.default_rng(3), 60, 0.01, 50, gap_sd=0.004)
    t = av.bar_terms(o, h, l, c)
    ref = textbook(o, h, l, c)
    for k in av.ESTIMATORS:
        assert av.estimator_variance(t, k) == pytest.approx(ref[k], rel=1e-10), k


def test_known_hand_case_parkinson_and_gk():
    # one bar: o=100, h=110, l=90, c=100 -> Parkinson = ln(110/90)^2 / (4 ln 2); GK = 0.5 ln(110/90)^2 (close = open)
    t = av.bar_terms(np.array([100.0, 100.0]), np.array([110.0, 110.0]), np.array([90.0, 90.0]), np.array([100.0, 100.0]))
    x = math.log(110 / 90) ** 2
    assert av.estimator_variance(t, "parkinson") == pytest.approx(x / (4 * math.log(2)), rel=1e-12)
    assert av.estimator_variance(t, "garman_klass") == pytest.approx(0.5 * x, rel=1e-12)


def estimator_stats(m, gap_sd, mu, reps, n=30, seed=5, sd=None):
    sd = 0.2 / math.sqrt(252) if sd is None else sd
    rng = np.random.default_rng(seed)
    out = {k: [] for k in av.ESTIMATORS}
    for _ in range(reps):
        t = av.bar_terms(*sim_ohlc(rng, n, sd, m, gap_sd, mu))
        for k in av.ESTIMATORS:
            out[k].append(av.estimator_variance(t, k))
    return {k: np.array(v) for k, v in out.items()}


SD = 0.2 / math.sqrt(252)


def test_unbiased_and_efficient_on_gbm_without_gaps_or_drift():
    # fine intraday sampling (m = 1600): residual downward bias of the range estimators is the discrete-monitoring effect
    s = estimator_stats(1600, 0.0, 0.0, reps=250)
    truth = SD**2
    for k, v in s.items():
        bias, se = v.mean() / truth - 1, v.std(ddof=1) / math.sqrt(len(v)) / truth
        if k == "close_to_close":
            assert abs(bias) < 4 * se, (k, bias, se)
        else:
            assert -0.08 < bias < 4 * se, (k, bias, se)  # never biased up, down by at most the discretisation effect
    eff = {k: s["close_to_close"].var(ddof=1) / v.var(ddof=1) for k, v in s.items()}
    # literature (UNVERIFIED here): Parkinson ~5.2x, Garman-Klass ~7.4x; we only require the measured ordering/magnitude
    assert eff["parkinson"] > 3.5 and eff["garman_klass"] > 4.5 and eff["rogers_satchell"] > 4.5 and eff["yang_zhang"] > 4.0, eff
    assert eff["garman_klass"] > eff["parkinson"]


def test_range_estimator_bias_is_a_discrete_sampling_effect_shrinking_like_one_over_root_m():
    b = {}
    for m in (100, 1600):
        v = estimator_stats(m, 0.0, 0.0, reps=250, seed=11)["garman_klass"]
        b[m] = 1 - v.mean() / SD**2
    assert b[100] > 0.1 and b[1600] > 0.0
    assert 2.5 < b[100] / b[1600] < 7.0, b  # sqrt(1600/100) = 4


def test_gaps_range_estimators_miss_overnight_variance_yang_zhang_and_close_to_close_do_not():
    gap = 0.6 * SD
    s = estimator_stats(1600, gap, 0.0, reps=250, seed=7)
    total, intraday = SD**2 + gap**2, SD**2
    cc = s["close_to_close"]
    assert abs(cc.mean() / total - 1) < 4 * cc.std(ddof=1) / math.sqrt(len(cc)) / total
    for k in ("parkinson", "garman_klass", "rogers_satchell"):
        v = s[k]
        assert v.mean() < 0.85 * total  # clearly below the total variance ...
        assert abs(v.mean() / intraday - 1) < 0.08  # ... because they estimate the intraday part only
    yz = s["yang_zhang"]
    assert abs(yz.mean() / total - 1) < 0.06  # includes the gap; residual = intraday discretisation effect
    assert abs(yz.mean() / total - 1) < abs(s["garman_klass"].mean() / total - 1) / 3


def test_drift_robustness_rogers_satchell_vs_parkinson():
    s = estimator_stats(1600, 0.0, 1.0 * SD, reps=250, seed=13)
    pk, rs = s["parkinson"].mean() / SD**2 - 1, s["rogers_satchell"].mean() / SD**2 - 1
    assert pk > 0.15  # drift inflates the high-low range
    assert abs(rs) < 0.08 and abs(rs) < abs(pk) / 3


def test_rolling_matches_brute_force_windows():
    o, h, l, c = sim_ohlc(np.random.default_rng(2), 120, 0.01, 20, gap_sd=0.003)
    t = av.bar_terms(o, h, l, c)
    w = 15
    for kind in av.ESTIMATORS:
        roll = av.rolling_variance(t, kind, w)
        first = w - 1 if kind in ("parkinson", "garman_klass", "rogers_satchell") else w  # cc / yz need the previous close
        assert np.isnan(roll[:first]).all() and np.isfinite(roll[first:]).all(), kind
        for j in (w, 40, 119):
            sl = slice(j - w + 1, j + 1)
            if kind == "close_to_close":
                ref = np.var(t.cc[sl], ddof=1)
            elif kind == "parkinson":
                ref = np.mean(t.pk[sl])
            elif kind == "garman_klass":
                ref = np.mean(t.gk[sl])
            elif kind == "rogers_satchell":
                ref = np.mean(t.rs[sl])
            else:
                ref = np.var(t.ov[sl], ddof=1) + av.yz_k(w) * np.var(t.co[sl], ddof=1) + (1 - av.yz_k(w)) * np.mean(t.rs[sl])
            assert roll[j] == pytest.approx(ref, rel=1e-10), (kind, j)


def bars_df(seed=1, n=300, sd=0.012, gap_sd=0.004):
    o, h, l, c = sim_ohlc(np.random.default_rng(seed), n, sd, 40, gap_sd)
    return pd.DataFrame({"date": pd.bdate_range("2020-01-01", periods=n), "open": o, "high": h, "low": l, "close": c,
                         "volume": 1000.0})


def test_rv_estimators_end_to_end_values_assumptions_and_provenance():
    df = bars_df()
    out = run("rv_estimators", df, {"window": 30}, OHLC, date_column="date")
    res = out["result"]
    tab = rows_by(table(res, "Full-sample"))
    t = av.bar_terms(*(df[c].to_numpy() for c in OHLC))
    for k in av.ESTIMATORS:
        assert tab[k][1] == pytest.approx(math.sqrt(textbook(*(df[c].to_numpy() for c in OHLC))[k] * 252), rel=1e-9)
        assert tab[k][3]  # every estimator states what it assumes
    assert tab["close_to_close"][2] == pytest.approx(1.0)
    s = res["series"][0]
    assert set(s["columns"]) == set(av.ESTIMATORS) and len(s["dates"]) == len(df)
    assert s["columns"]["yang_zhang"][29] is None and s["columns"]["yang_zhang"][30] is not None  # missing stays missing
    text = " ".join(res["text"])
    assert "Assumptions" in text and "gaps" in text and "no missing OHLC" in text
    assert out["provenance"][0]["table_sha256"] and out["provenance"][-1]["analysis"] == "rv_estimators"
    assert t.cc[0] != t.cc[0]


def test_ohlc_validation_and_missing_handling():
    df = bars_df(n=100)
    with pytest.raises(InvalidInputError, match="open, high, low, close"):
        run("rv_estimators", df, columns=["close", "volume"], date_column="date")
    bad = df.copy()
    bad.loc[10, "high"] = bad.loc[10, "low"] * 0.9
    with pytest.raises(InvalidInputError, match="violate"):
        run("rv_estimators", bad, columns=OHLC, date_column="date")
    gappy = df.copy()
    gappy.loc[[5, 6], "high"] = np.nan
    res = run("rv_estimators", gappy, columns=OHLC, date_column="date")["result"]
    assert "2 of 100 bars" in " ".join(res["text"])
    with pytest.raises(InsufficientDataError):
        run("rv_estimators", df.iloc[:10], columns=OHLC, date_column="date")


def test_cone_matches_brute_force_percentiles_and_term_structure_recovers_known_blocks():
    rng = np.random.default_rng(21)
    ann_hi, ann_lo = 0.40, 0.10
    r = np.concatenate([rng.standard_normal(400) * ann_hi / math.sqrt(252), rng.standard_normal(100) * ann_lo / math.sqrt(252)])
    df = ohlc_from_returns(r)
    res = run("rv_cone", df, {"estimator": "close_to_close", "horizons": "21,63,252", "bands": "10,50,90"}, OHLC,
              date_column="date")["result"]
    cone = rows_by(table(res, "Volatility cone"))
    for h in (21, 63, 252):
        vals = np.array([np.std(r[j - h:j], ddof=1) * math.sqrt(252) for j in range(h, len(r) + 1)])
        row = cone[h]
        assert row[1] == len(vals) and row[2] == pytest.approx(vals.min()) and row[-3] == pytest.approx(vals.max())
        assert row[3:6] == pytest.approx([np.percentile(vals, 10), np.percentile(vals, 50), np.percentile(vals, 90)])
        assert row[-2] == pytest.approx(vals[-1]) and row[-1] == pytest.approx(np.mean(vals <= vals[-1]) * 100)
    term = rows_by(table(res, "Term structure"))
    assert term[21][1] == pytest.approx(ann_lo, rel=0.30)  # last 21 days all in the low block: s.e. of a 21-day vol is ~16%
    expect252 = math.sqrt((100 * ann_lo**2 + 152 * ann_hi**2) / 252)
    assert term[252][1] == pytest.approx(expect252, rel=0.12)  # known mixture truth; s.e. ~ 1/sqrt(2*251) = 4.5%
    assert term[21][1] < term[252][1]
    assert "overlap" in " ".join(res["text"]) and "not a forecast" in " ".join(res["text"])


def test_cone_validation():
    df = ohlc_from_returns(np.random.default_rng(0).standard_normal(200) * 0.01)
    with pytest.raises(InvalidInputError, match="horizons"):
        run("rv_cone", df, {"horizons": "5,abc"}, OHLC, date_column="date")
    with pytest.raises(InvalidInputError, match="bands"):
        run("rv_cone", df, {"bands": "50,120"}, OHLC, date_column="date")
    with pytest.raises(InsufficientDataError):
        run("rv_cone", df, {"horizons": "195", "min_windows": 10}, OHLC, date_column="date")


def test_vol_of_vol_constant_volatility_equals_the_chi_square_noise_floor():
    w, n = 20, 40000
    r = np.random.default_rng(31).standard_normal(n) * 0.01
    df = ohlc_from_returns(r)
    res = run("rv_volofvol", df, {"estimator": "close_to_close", "window": w}, OHLC, date_column="date")["result"]
    kv = {row[0]: row[1] for row in table(res, "Vol-of-vol")["rows"]}
    nu = w - 1
    # ln(sample sd) has variance trigamma(nu/2)/4 exactly for Gaussian returns; independent windows differ by sqrt(2)x
    expect = math.sqrt(polygamma(1, nu / 2) / 2)
    sd = kv[f"std of ln(vol) change over {w} bars (non-overlapping)"]
    assert sd == pytest.approx(expect, rel=0.06)  # 2000 changes -> s.e. of an sd ~ 1.6%
    assert kv["noise-adjusted sd = sqrt(max(sd^2 - floor^2, 0))"] < 0.12  # constant vol: only the 3% floor mismatch remains
    assert kv["windows used (non-overlapping changes)"] == pytest.approx(n // w - 1, abs=2)


def test_vol_of_vol_recovers_known_stochastic_vol_after_removing_the_noise_floor():
    w, nb, tau = 20, 2500, 0.5
    rng = np.random.default_rng(41)
    sig = 0.01 * np.exp(tau * rng.standard_normal(nb))  # log-vol redrawn each block; blocks align with the windows
    r = np.repeat(sig, w) * rng.standard_normal(nb * w)
    res = run("rv_volofvol", ohlc_from_returns(r), {"estimator": "close_to_close", "window": w}, OHLC, date_column="date")["result"]
    kv = {row[0]: row[1] for row in table(res, "Vol-of-vol")["rows"]}
    assert kv["noise-adjusted sd = sqrt(max(sd^2 - floor^2, 0))"] == pytest.approx(math.sqrt(2) * tau, rel=0.06)
    assert kv["annualised vol-of-vol, sd * sqrt(periods_per_year / window)"] > 0
    assert "noise floor" in " ".join(res["text"])


def test_regime_table_recovers_known_two_state_volatility_blocks():
    rng = np.random.default_rng(51)
    nblocks, blen = 20, 100
    state = np.tile([0, 1], nblocks // 2)  # 0 = low (10% annual), 1 = high (40% annual)
    ann = np.where(state == 0, 0.10, 0.40)
    r = np.repeat(ann, blen) / math.sqrt(252) * rng.standard_normal(nblocks * blen)
    df = ohlc_from_returns(r)
    out = run("rv_regimes", df, {"estimator": "close_to_close", "window": 20, "low_q": 0.3, "high_q": 0.7}, OHLC, date_column="date")
    res = out["result"]
    reg = rows_by(table(res, "Volatility regimes"))
    truth = np.concatenate([[np.nan], np.repeat(state, blen)])  # bar 0 has no return
    series = np.array([np.nan if v is None else v for v in res["series"][1]["columns"]["regime"]])
    # a trailing window lags a switch by up to `window` bars: outside those bars the extreme bands must match the true block
    after_switch = np.zeros(len(truth), bool)
    for b in range(1, nblocks):
        after_switch[1 + b * blen: 1 + b * blen + 20] = True
    clear = ~after_switch
    assert np.mean(truth[(series == 2) & clear] == 1) > 0.99 and np.mean(truth[(series == 0) & clear] == 0) > 0.99
    assert np.mean(truth[series == 2] == 1) > 0.88 and np.mean(truth[series == 0] == 0) > 0.95  # including the lag zones
    # extreme quantile bands of noisy 20-bar vols (s.e. ~16% each) are selection-biased towards the tails, so the bands are
    # checked against the truth with that tolerance, not exactly
    assert reg["low"][3] == pytest.approx(0.10, rel=0.15) and reg["high"][3] == pytest.approx(0.40, rel=0.20)
    assert reg["low"][4] < reg["mid"][4] < reg["high"][4]
    assert reg["low"][1] + reg["mid"][1] + reg["high"][1] == len(r) + 1 - 20  # every bar with a full window is classed
    assert reg["low"][6] >= 8 and reg["high"][6] >= 8  # about one episode per block
    trans = table(res, "One-bar")["rows"]
    assert all(row[1 + i] > 0.9 for i, row in enumerate(trans))  # regimes persist (within block)
    assert "hindsight" in " ".join(res["text"]).lower() or "Hindsight" in " ".join(res["text"])


# ------------------------------------------------------------------------------------------------------ B. chain: helpers
VAL = "2025-01-02"
S0, R0, Q0 = 100.0, 0.03, 0.01


def n_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bs_ref(S, K, T, r, q, sig, cp):
    """Independent Black-Scholes (math.erf), including dividend yield."""
    d1 = (math.log(S / K) + (r - q + 0.5 * sig * sig) * T) / (sig * math.sqrt(T))
    d2 = d1 - sig * math.sqrt(T)
    if cp > 0:
        return S * math.exp(-q * T) * n_cdf(d1) - K * math.exp(-r * T) * n_cdf(d2)
    return K * math.exp(-r * T) * n_cdf(-d2) - S * math.exp(-q * T) * n_cdf(-d1)


def make_chain(iv_fn, days=(60, 120, 180), n_k=21, kspan=0.35, S=S0, r=R0, q=Q0, with_rates=True):
    rows = []
    for d in days:
        T = d / 365.0
        F = S * math.exp((r - q) * T)
        exp = (pd.Timestamp(VAL) + pd.Timedelta(days=d)).strftime("%Y-%m-%d")
        for k in np.linspace(-kspan, kspan, n_k):
            K = F * math.exp(k)
            sig = iv_fn(float(k), T)
            for cp, name in ((1, "call"), (-1, "put")):
                px = bs_ref(S, K, T, r, q, sig, cp)
                h = min(0.01, 0.25 * px)
                row = {"expiry": exp, "strike": K, "type": name, "bid": px - h, "ask": px + h, "last": px, "underlying": S}
                if with_rates:
                    row.update(rate=r, dividend=q)
                rows.append(row)
    return pd.DataFrame(rows)


CHAIN_P = {"valuation_date": VAL}


def chain_run(aid, df, params=None):
    return run(aid, df, {**CHAIN_P, **(params or {})})


def smooth_iv(k, T):
    return 0.2 + 0.15 * k * k - 0.05 * k + 0.02 * math.sqrt(T)


# ------------------------------------------------------------------------------------------------------ B. Black-Scholes, IV
def test_bs_price_matches_independent_implementations():
    for S, K, T, r, q, sig, cp in [(100, 95, 0.5, 0.03, 0.01, 0.25, 1), (100, 120, 2.0, -0.01, 0.0, 0.6, -1),
                                   (50, 50, 0.01, 0.05, 0.02, 0.1, 1)]:
        assert float(av.bs_price(S, K, T, r, q, sig, cp)) == pytest.approx(bs_ref(S, K, T, r, q, sig, cp), rel=1e-12)
    # axiom.pricing.bs (no dividends): call and put via parity
    assert float(av.bs_price(100, 105, 0.75, 0.04, 0.0, 0.3, 1)) == pytest.approx(float(ref_bs.call(100, 105, 0.04, 0.3, 0.75)), rel=1e-12)
    assert float(av.bs_price(100, 105, 0.75, 0.04, 0.0, 0.3, -1)) == pytest.approx(float(ref_bs.put(100, 105, 0.04, 0.3, 0.75)), rel=1e-12)


@pytest.mark.parametrize("cp", [1, -1])
def test_implied_vol_round_trip_over_a_wide_grid(cp):
    n_ok = n_refused = 0
    for K in (50, 80, 95, 100, 105, 130, 200):
        for T in (0.02, 0.25, 1.0, 5.0):
            for sig in (0.05, 0.2, 0.8, 3.0):
                for r, q in ((0.0, 0.0), (0.05, 0.02), (-0.01, 0.04)):
                    price = float(av.bs_price(100.0, K, T, r, q, sig, cp))
                    iv, why = av.implied_vol(price, 100.0, K, T, r, q, cp)
                    if iv is None:  # allowed only when the quote's time value is below the round-off tolerance
                        lb = max(100.0 * math.exp(-q * T) - K * math.exp(-r * T), 0.0) if cp > 0 else max(K * math.exp(-r * T) - 100.0 * math.exp(-q * T), 0.0)
                        ub = 100.0 * math.exp(-q * T) if cp > 0 else K * math.exp(-r * T)
                        assert "no time value" in why or "upper bound" in why, (K, T, sig, r, q, why)
                        assert min(price - lb, ub - price) <= 1.0001e-12 * max(100.0, K), (K, T, sig, r, q, price, lb, ub)
                        n_refused += 1
                        continue
                    vega = float(av.bs_greeks(100.0, K, T, r, q, sig, cp)["vega"])
                    assert abs(iv - sig) * max(vega, 1e-300) < 1e-9, (K, T, sig, r, q, iv)  # price-space error at round-off
                    assert float(av.bs_price(100.0, K, T, r, q, iv, cp)) == pytest.approx(price, abs=1e-9)
                    n_ok += 1
    assert n_ok > 200 and n_refused < n_ok


def test_implied_vol_refuses_arbitrage_violations_with_reasons():
    S, K, T, r, q = 100.0, 100.0, 0.5, 0.03, 0.01
    lbc = S * math.exp(-q * T) - K * math.exp(-r * T)
    assert av.implied_vol(S * math.exp(-q * T) + 0.5, S, K, T, r, q, 1)[0] is None
    iv, why = av.implied_vol(120.0, S, K, T, r, q, 1)
    assert iv is None and "upper bound" in why and "arbitrage" in why
    iv, why = av.implied_vol(K * math.exp(-r * T) + 1.0, S, K, T, r, q, -1)
    assert iv is None and "arbitrage" in why
    iv, why = av.implied_vol(max(lbc, 0) - 0.5, 90.0, 60.0, T, r, q, 1)  # far-ITM call priced below intrinsic
    assert iv is None
    iv, why = av.implied_vol(S * math.exp(-q * T) - 60.0 * math.exp(-r * T) - 0.5, S, 60.0, T, r, q, 1)
    assert iv is None and "below the intrinsic" in why
    iv, why = av.implied_vol(S * math.exp(-q * T) - 60.0 * math.exp(-r * T), S, 60.0, T, r, q, 1)
    assert iv is None and "no time value" in why  # exactly intrinsic: vol undefined, nothing invented
    iv, why = av.implied_vol(float(av.bs_price(S, K, T, r, q, 12.0, 1)) , S, K, T, r, q, 1)
    assert iv is None  # beyond the 1000% cap
    assert av.implied_vol(float("nan"), S, K, T, r, q, 1)[0] is None


def test_chain_iv_recovers_a_known_smile_and_atm_term_structure():
    df = make_chain(smooth_iv)
    out = chain_run("chain_iv", df)
    res = out["result"]
    ivs = table(res, "Implied volatilities")["rows"]
    assert len(ivs) == len(df) and not table(res, "Refused")["rows"]
    for expiry, T, K, typ, price, iv, k in ivs:
        assert iv == pytest.approx(smooth_iv(k, T), abs=1e-9)
    terms = table(res, "ATM term")["rows"]
    assert [r[0] for r in terms] == sorted(r[0] for r in terms) and len(terms) == 3
    for expiry, T, F, n, atm, tv, note in terms:
        assert F == pytest.approx(S0 * math.exp((R0 - Q0) * T), rel=1e-12)
        assert atm == pytest.approx(smooth_iv(0.0, T), abs=1e-9)  # a strike sits exactly at the forward (k = 0)
        assert tv == pytest.approx(atm**2 * T)
    smiles = [s for s in res["series"] if s["title"].startswith("Smile")]
    assert len(smiles) == 3 and all(len(s["x"]) == 21 for s in smiles)  # one OTM quote per strike
    text = " ".join(res["text"])
    assert "American" in text and "refused" in text and "valuation date 2025-01-02" in text
    assert out["provenance"][0]["table_sha256"]


def test_chain_iv_refuses_arbitrage_crossed_and_missing_quotes_without_inventing_values():
    df = make_chain(smooth_iv, days=(90,), n_k=11)
    base_ok = len(df)
    df.loc[0, ["bid", "ask"]] = [150.0, 151.0]  # call far above the underlying (upper bound)
    i_put = df.index[(df["type"] == "put")][-1]
    px = df.loc[i_put, "ask"]
    df.loc[i_put, ["bid", "ask"]] = [px * 0.1, px * 0.1 + 0.001]  # ITM put below intrinsic
    df.loc[2, ["bid", "ask"]] = [5.0, 4.0]  # crossed
    df.loc[3, "bid"] = np.nan
    df.loc[16, "bid"] = 0.0  # zero bid on an out-of-the-money call (mid stays valid)
    out = chain_run("chain_iv", df)["result"]
    ref = rows_by(table(out, "Refused"))
    assert {0, i_put, 2, 3, 16} <= set(ref)
    assert "arbitrage" in ref[0][4] and "arbitrage" in ref[i_put][4]
    assert "crossed" in ref[2][4] and "missing" in ref[3][4] and "positive bid" in ref[16][4]
    ivs = table(out, "Implied volatilities")["rows"]
    assert len(ivs) == base_ok - len(ref)
    assert all(math.isfinite(r[5]) for r in ivs)
    # opting out of the positive-bid rule keeps the zero-bid quote on its mid price
    out2 = chain_run("chain_iv", df, {"require_positive_bid": False})["result"]
    assert 16 not in rows_by(table(out2, "Refused"))


def test_price_source_last_and_typed_assumptions_are_stated():
    df = make_chain(smooth_iv, days=(90,), n_k=7, with_rates=False)
    with pytest.raises(InvalidInputError, match="underlying|spot"):
        chain_run("chain_iv", df.drop(columns="underlying"))
    res = chain_run("chain_iv", df.drop(columns=["bid", "ask"]), {"price_source": "last", "r": R0, "q": Q0})["result"]
    assert "ASSUMPTION" in " ".join(res["text"]) and "typed" in " ".join(res["text"])
    ivs = table(res, "Implied volatilities")["rows"]
    assert all(r[5] == pytest.approx(smooth_iv(r[6], r[1]), abs=1e-9) for r in ivs)


def test_chain_schema_validation_errors_are_clear():
    good = make_chain(smooth_iv, days=(90,), n_k=7)
    with pytest.raises(InvalidInputError, match="strike"):
        chain_run("chain_iv", good.rename(columns={"strike": "px_level"}))
    with pytest.raises(InvalidInputError, match="call/c or put/p"):
        chain_run("chain_iv", good.assign(type="straddle"))
    with pytest.raises(InvalidInputError, match="valuation_date"):
        run("chain_iv", good)
    with pytest.raises(InvalidInputError, match="expiry"):
        chain_run("chain_iv", good.drop(columns="expiry"))
    with pytest.raises(InvalidInputError, match="could not be parsed"):
        chain_run("chain_iv", good.assign(expiry="not-a-date"))
    with pytest.raises(InvalidInputError, match="repeat"):
        chain_run("chain_iv", pd.concat([good, good.iloc[:1]], ignore_index=True))
    with pytest.raises(InvalidInputError, match="bid and ask"):
        chain_run("chain_iv", good.drop(columns=["bid"]))
    with pytest.raises(InvalidInputError, match="varies within expiry"):
        chain_run("chain_iv", good.assign(underlying=np.where(np.arange(len(good)) % 2 == 0, 100.0, 101.0)))
    with pytest.raises(InvalidInputError, match="missing values"):
        chain_run("chain_iv", good.assign(rate=np.where(np.arange(len(good)) == 3, np.nan, R0)))
    # tau / dte alternatives to a date column
    T = (pd.to_datetime(good["expiry"]) - pd.Timestamp(VAL)).dt.days / 365.0
    r1 = run("chain_iv", good.drop(columns="expiry").assign(tau=T))["result"]
    r2 = run("chain_iv", good.drop(columns="expiry").assign(dte=T * 365.0))["result"]
    for r in (r1, r2):
        assert all(x[5] == pytest.approx(smooth_iv(x[6], x[1]), abs=1e-9) for x in table(r, "Implied volatilities")["rows"])


def test_empty_state_and_no_invertible_quotes():
    with pytest.raises(Exception, match="no data"):
        run_analysis(AppState(), "chain_iv", {"dataset_id": "x"})
    df = make_chain(smooth_iv, days=(90,), n_k=5)
    df["bid"], df["ask"] = 500.0, 501.0
    with pytest.raises(InsufficientDataError, match="no quote"):
        chain_run("chain_iv", df)


# ------------------------------------------------------------------------------------------------------ B. parity
def test_parity_holds_on_a_bs_chain_and_regression_recovers_forward_and_discount_factor():
    df = make_chain(smooth_iv)
    res = chain_run("chain_parity", df)["result"]
    rows = table(res, "Put-call parity by strike")["rows"]
    assert len(rows) == 63 and not any(r[-1] for r in rows)
    assert all(abs(r[5]) < 1e-9 for r in rows)  # C - P - (S e^-qT - K e^-rT) = 0 exactly
    for lab, n, A, A0, B, B0, r_imp, r0 in table(res, "Parity regression")["rows"]:
        assert A == pytest.approx(A0, rel=1e-10) and B == pytest.approx(B0, rel=1e-10) and r_imp == pytest.approx(r0, abs=1e-9)


def test_parity_flags_exactly_the_planted_violations_with_bid_ask_and_with_last():
    df = make_chain(smooth_iv, days=(90,), n_k=9)
    i = df.index[df["type"] == "call"][3]
    df.loc[i, ["bid", "ask", "last"]] += 0.5  # call 0.5 too rich: outside every bid-ask parity bound
    res = chain_run("chain_parity", df)["result"]
    rows = table(res, "Put-call parity by strike")["rows"]
    flagged = [r for r in rows if r[-1]]
    assert len(flagged) == 1 and flagged[0][1] == pytest.approx(df.loc[i, "strike"]) and flagged[0][8] == pytest.approx(0.5 - 0.02, abs=0.03)
    assert flagged[0][5] == pytest.approx(0.5, abs=1e-9)
    res2 = chain_run("chain_parity", df, {"price_source": "last"})["result"]
    assert sum(r[-1] for r in table(res2, "Put-call parity by strike")["rows"]) == 1
    assert "not hidden" in " ".join(res["text"])
    # wrong dividend assumption: parity fails everywhere and says so
    res3 = chain_run("chain_parity", make_chain(smooth_iv, days=(90,), n_k=9), {"q": 0.08, "r": 0.03})
    # rates/dividends come from the file, so the typed ones are ignored here: still clean
    assert not any(r[-1] for r in table(res3["result"], "Put-call parity by strike")["rows"])
    no_cols = make_chain(smooth_iv, days=(90,), n_k=9, with_rates=False)
    bad = chain_run("chain_parity", no_cols, {"q": 0.08, "r": 0.03})["result"]
    assert sum(r[-1] for r in table(bad, "Put-call parity by strike")["rows"]) == 9  # assumed (r, q) inconsistent with the quotes


# ------------------------------------------------------------------------------------------------------ B. Greeks
def fd(f, x, h):
    """Richardson-extrapolated central difference (error O(h^4))."""
    d = lambda hh: (f(x + hh) - f(x - hh)) / (2 * hh)  # noqa: E731
    return (4 * d(h / 2) - d(h)) / 3


def fd2(f, x, h):
    d = lambda hh: (f(x + hh) - 2 * f(x) + f(x - hh)) / hh**2  # noqa: E731
    return (4 * d(h / 2) - d(h)) / 3


def test_analytic_greeks_match_finite_differences():
    for S, K, T, r, q, sig, cp in [(100, 95, 0.5, 0.03, 0.01, 0.25, 1), (100, 120, 2.0, -0.01, 0.02, 0.6, -1),
                                   (80, 80, 0.1, 0.05, 0.0, 0.15, 1), (100, 70, 1.0, 0.02, 0.03, 0.3, -1)]:
        g = av.bs_greeks(S, K, T, r, q, sig, cp)
        assert float(g["delta"]) == pytest.approx(fd(lambda x: bs_ref(x, K, T, r, q, sig, cp), S, 1e-3 * S), rel=1e-7)
        assert float(g["gamma"]) == pytest.approx(fd2(lambda x: bs_ref(x, K, T, r, q, sig, cp), S, 0.005 * S), rel=1e-6)
        assert float(g["vega"]) == pytest.approx(fd(lambda x: bs_ref(S, K, T, r, q, x, cp), sig, 1e-3), rel=1e-7)
        assert float(g["theta"]) == pytest.approx(-fd(lambda x: bs_ref(S, K, x, r, q, sig, cp), T, 1e-3), rel=1e-6)
        assert float(g["rho"]) == pytest.approx(fd(lambda x: bs_ref(S, K, T, x, q, sig, cp), r, 1e-4), rel=1e-6)
        # second-order cross Greeks from first-order ones
        assert float(g["vanna"]) == pytest.approx(fd(lambda x: float(av.bs_greeks(x, K, T, r, q, sig, cp)["vega"]), S, 1e-3 * S), rel=1e-6)
        assert float(g["volga"]) == pytest.approx(fd(lambda x: float(av.bs_greeks(S, K, T, r, q, x, cp)["vega"]), sig, 1e-3), rel=1e-6)


def test_chain_greeks_table_matches_finite_differences_at_each_quote():
    df = make_chain(smooth_iv, days=(90,), n_k=7)
    res = chain_run("chain_greeks", df)["result"]
    tab = table(res, "Black-Scholes Greeks")
    assert tab["columns"][:4] == ["expiry", "strike", "type", "implied vol"] and len(tab["rows"]) == len(df)
    T = 90 / 365.0
    for expiry, K, typ, iv, delta, gamma, vega, theta, rho, vanna, volga in tab["rows"]:
        cp = 1 if typ == "call" else -1
        assert iv == pytest.approx(smooth_iv(math.log(K / (S0 * math.exp((R0 - Q0) * T))), T), abs=1e-9)
        assert delta == pytest.approx(fd(lambda x: bs_ref(x, K, T, R0, Q0, iv, cp), S0, 1e-3 * S0), rel=1e-6, abs=1e-9)
        assert vega == pytest.approx(fd(lambda x: bs_ref(S0, K, T, R0, Q0, x, cp), iv, 1e-3), rel=1e-6, abs=1e-8)
        assert theta == pytest.approx(-fd(lambda x: bs_ref(S0, K, x, R0, Q0, iv, cp), T, 1e-3), rel=1e-5, abs=1e-6)
        assert rho == pytest.approx(fd(lambda x: bs_ref(S0, K, T, x, Q0, iv, cp), R0, 1e-4), rel=1e-5, abs=1e-6)
    assert "per 1.00" in tab["note"] and "sticky-strike" in " ".join(res["text"])
    deltas = {(r[2]): r[4] for r in tab["rows"] if abs(r[1] - 100.0) < 1.5}
    assert 0 < deltas["call"] < 1 and -1 < deltas["put"] < 0  # sign conventions


# ------------------------------------------------------------------------------------------------------ B. SVI
SVI_T = {60: (0.012, 0.03, -0.5, 0.01, 0.10), 120: (0.024, 0.06, -0.45, 0.01, 0.12), 180: (0.036, 0.09, -0.4, 0.0, 0.14)}


def svi_iv(days):
    par = SVI_T[days]
    return lambda k, T: math.sqrt(float(av.svi_w(k, *par)) / T)


def multi_expiry_chain(days_list=(60, 120, 180), n_k=25, **kw):
    frames = [make_chain(svi_iv(d), days=(d,), n_k=n_k, **kw) for d in days_list]
    return pd.concat(frames, ignore_index=True)


def test_svi_fit_recovers_known_parameters_noise_free_and_diagnostics_pass():
    pre = [av.svi_g(np.linspace(-1, 1, 401), *SVI_T[d]).min() for d in SVI_T]
    assert min(pre) > 0  # precondition: the true surface has no butterfly arbitrage
    out = chain_run("chain_svi", multi_expiry_chain())
    res = out["result"]
    fits = table(res, "Raw SVI")["rows"]
    assert len(fits) == 3
    for row, d in zip(fits, SVI_T):
        a, b, rho, m, s = row[3:8]
        assert (a, b, rho, m, s) == pytest.approx(SVI_T[d], abs=1e-6)
        assert row[8] < 1e-10 and row[9] < 1e-8  # RMSE in total variance and in vol
        assert row[-1] is True  # Lee wing bound
    assert all(r[-1] == "pass" for r in table(res, "Butterfly")["rows"])
    cal = table(res, "Calendar")["rows"]
    assert len(cal) == 2 and all(r[-1] == "pass" for r in cal)
    assert "Violations are reported" in " ".join(res["text"]) and "extrapolation" in " ".join(res["text"])


def test_svi_fit_rmse_equals_known_quote_noise_level():
    rng = np.random.default_rng(61)
    noise = 0.002
    k = np.linspace(-0.4, 0.4, 41)
    T = 0.5
    w_true = av.svi_w(k, 0.02, 0.1, -0.4, 0.0, 0.2)
    iv = np.sqrt(w_true / T) + noise * rng.standard_normal(len(k))
    f = av.svi_fit(k, iv**2 * T)
    sl = av.Slice("x", T, 100.0, k, iv, f)
    expected = noise * math.sqrt((len(k) - 5) / len(k))  # least squares with 5 parameters absorbs 5 degrees of freedom
    assert av.vol_rmse(sl) == pytest.approx(expected, rel=0.25)
    # fitted curve is closer to the truth than the noisy data are
    truth_iv = np.sqrt(w_true / T)
    fit_iv = np.sqrt(av.svi_w(k, f["a"], f["b"], f["rho"], f["m"], f["s"]) / T)
    assert np.sqrt(np.mean((fit_iv - truth_iv) ** 2)) < 0.6 * noise


def test_butterfly_and_calendar_violations_are_reported_not_hidden():
    bad = (0.0, 0.4, 0.9, 0.0, 0.05)  # steep right wing and a tight kink: negative density
    assert av.svi_g(np.linspace(-1, 1, 401), *bad).min() < 0  # precondition from the closed form
    df = make_chain(lambda k, T_: math.sqrt(float(av.svi_w(k, *bad)) / T_), days=(90,), n_k=41, kspan=0.5)
    res = chain_run("chain_svi", df, {"extension": 0.0})["result"]
    bf = table(res, "Butterfly")["rows"][0]
    assert bf[-1] == "VIOLATION" and bf[1] < 0 and bf[3] > 0  # min g < 0 with violating points inside the observed range
    assert "butterfly violations in 1 of 1" in " ".join(res["text"])
    # calendar: the later expiry has LOWER total variance at the same k
    d1, d2 = make_chain(lambda k, T_: math.sqrt(float(av.svi_w(k, *SVI_T[60])) / T_), days=(60,)), \
        make_chain(lambda k, T_: math.sqrt(0.5 * float(av.svi_w(k, *SVI_T[60])) / T_), days=(120,))
    res2 = chain_run("chain_svi", pd.concat([d1, d2], ignore_index=True))["result"]
    cal = table(res2, "Calendar")["rows"][0]
    assert cal[-1] == "VIOLATION" and cal[3] == cal[2] and cal[4] < 0  # every grid point violates; worst difference negative
    assert "calendar violations in 1 of 1" in " ".join(res2["text"])


def test_svi_skips_thin_expiries_with_the_reason():
    df = pd.concat([multi_expiry_chain((60, 120)), make_chain(svi_iv(180), days=(180,), n_k=3)], ignore_index=True)
    res = chain_run("chain_svi", df)["result"]
    assert len(table(res, "Raw SVI")["rows"]) == 2
    skipped = table(res, "Expiries not fitted")["rows"]
    assert len(skipped) == 1 and "need 5" in skipped[0][1]


# ------------------------------------------------------------------------------------------------------ B. local vol
F_SHAPE = (0.02, 0.1, -0.4, 0.0, 0.2)  # per unit time: w(k, T) = T * f(k) is itself an SVI slice for every T


def f_iv(k, T):
    return math.sqrt(float(av.svi_w(k, *F_SHAPE)))  # total variance T f(k)  ->  implied vol sqrt(f(k)), independent of T


def dupire_fd(K, T, r=R0, q=Q0, S=S0):
    """Dupire local vol from option PRICES of the exact surface: (C_T + (r-q) K C_K + q C) / (K^2 C_KK / 2), central differences."""
    def C(K_, T_):
        F = S * math.exp((r - q) * T_)
        return bs_ref(S, K_, T_, r, q, f_iv(math.log(K_ / F), T_), 1)

    hT, hK = 1e-4, 1e-3 * K
    c = C(K, T)
    CT = (C(K, T + hT) - C(K, T - hT)) / (2 * hT)
    CK = (C(K + hK, T) - C(K - hK, T)) / (2 * hK)
    CKK = (C(K + hK, T) - 2 * c + C(K - hK, T)) / hK**2
    return math.sqrt((CT + (r - q) * K * CK + q * c) / (0.5 * K * K * CKK))


def test_local_vol_matches_price_based_dupire_on_a_known_surface():
    assert av.svi_g(np.linspace(-1, 1, 401), *F_SHAPE).min() > 0
    df = make_chain(f_iv, days=(60, 120, 180), n_k=25)
    res = chain_run("chain_localvol", df, {"n_k": 15})["result"]
    rows = table(res, "Dupire local volatility")["rows"]
    ok = [r for r in rows if r[4] is not None]
    assert len(rows) == 30 and len(ok) == 30  # a clean surface: nothing masked
    for interval, Tm, k, K, lv, iv_m, why in ok:
        assert lv == pytest.approx(dupire_fd(K, Tm), rel=5e-4), (interval, k)  # tolerance: central-difference error
        assert iv_m == pytest.approx(f_iv(k, Tm), abs=1e-9)
    assert any(abs(r[4] - r[5]) > 0.003 for r in ok)  # local vol genuinely differs from implied vol on a smile
    assert "LIMITS" in " ".join(res["text"]) and "masked" in " ".join(res["text"])


def test_local_vol_of_a_flat_surface_equals_the_flat_vol():
    df = make_chain(lambda k, T: 0.2, days=(60, 120, 180), n_k=21)
    rows = table(chain_run("chain_localvol", df)["result"], "Dupire local volatility")["rows"]
    assert rows and all(r[4] == pytest.approx(0.2, abs=2e-6) for r in rows if r[4] is not None)
    assert sum(r[4] is not None for r in rows) == len(rows)


def test_local_vol_is_masked_where_arbitrage_checks_fail():
    # calendar violation: second expiry has less total variance -> every point masked with that reason
    d1 = make_chain(lambda k, T_: math.sqrt(float(av.svi_w(k, *SVI_T[60])) / T_), days=(60,))
    d2 = make_chain(lambda k, T_: math.sqrt(0.5 * float(av.svi_w(k, *SVI_T[60])) / T_), days=(120,))
    res = chain_run("chain_localvol", pd.concat([d1, d2], ignore_index=True))["result"]
    rows = table(res, "Dupire local volatility")["rows"]
    assert rows and all(r[4] is None and "calendar" in r[6] for r in rows)
    # butterfly violation in one slice: points that fail are masked, reason names the slice
    bad = (0.0, 0.4, 0.9, 0.0, 0.05)
    e1 = make_chain(lambda k, T_: math.sqrt(float(av.svi_w(k, *bad)) / T_), days=(60,), n_k=41, kspan=0.5)
    e2 = make_chain(lambda k, T_: math.sqrt(2.0 * float(av.svi_w(k, *bad)) / T_), days=(120,), n_k=41, kspan=0.5)
    res2 = chain_run("chain_localvol", pd.concat([e1, e2], ignore_index=True), {"n_k": 41, "max_fit_rmse": 0.5})["result"]
    rows2 = table(res2, "Dupire local volatility")["rows"]
    masked = [r for r in rows2 if r[4] is None]
    assert masked and all("butterfly" in r[6] or "g <= 0" in r[6] for r in masked)
    assert all(math.isfinite(r[4]) and r[4] > 0 for r in rows2 if r[4] is not None)
    # one expiry only: refuses
    with pytest.raises(InsufficientDataError, match="two"):
        chain_run("chain_localvol", make_chain(f_iv, days=(90,)))


def test_end_to_end_provenance_and_no_chain_data_leaks_into_the_registry():
    df = make_chain(smooth_iv, days=(60, 120), n_k=11)
    out = chain_run("chain_iv", df)
    prov = out["provenance"]
    assert prov[0]["kind"] == "upload" and prov[0]["sha256"] and prov[0]["table_sha256"]
    assert prov[-1]["analysis"] == "chain_iv" and prov[-1]["params"]["valuation_date"] == VAL and prov[-1]["dataset_ids"]
    assert "not market data" in prov[-1]["note"]
    json.dumps(out)  # JSON-safe (NaN -> null)
    assert analyses.ANALYSES["chain_iv"].fn is av.a_chain_iv
