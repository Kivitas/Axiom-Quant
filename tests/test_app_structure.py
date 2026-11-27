"""Market-structure analyses (axiom/app/analyses_structure.py): every estimator is validated against a truth built here by
simulation or first principles.  All series below are seeded TEST DATA generated in this file, not app content.

NOTE: import ``axiom.app.analyses`` first - it auto-discovers the ``analyses_*`` packs; importing a pack first would register
nothing (circular import)."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from scipy import stats

from axiom.app import analyses  # noqa: I001  (must come before the pack import)
from axiom.app import analyses_structure as S
from axiom.app.analyses import Resolved, clean, validate_params
from axiom.app.server import create_app
from axiom.app.state import InvalidInputError

IDS = ["hurst", "variance_ratio", "change_points", "entropy", "tail_diagnostics", "seasonality", "drawdowns", "acf_arch",
       "corr_network", "microstructure"]


def call(aid, frame, **params):
    a = analyses.ANALYSES[aid]
    p = validate_params(a.params, params)
    res = Resolved(list(frame.columns), frame, [], [], isinstance(frame.index, pd.DatetimeIndex))
    return clean(a.fn(res, p))


def table(out, title_start):
    return next(t for t in out["tables"] if t["title"].startswith(title_start))


def kv(out, title_start):
    return {r[0]: r[1] for r in table(out, title_start)["rows"]}


def fgn(n, H, rng):
    """Fractional Gaussian noise by Davies-Harte circulant embedding (exact covariance 0.5(|k+1|^2H - 2|k|^2H + |k-1|^2H))."""
    k = np.arange(n + 1)
    g = 0.5 * (np.abs(k + 1) ** (2 * H) - 2 * k ** (2 * H) + np.abs(k - 1) ** (2 * H))
    c = np.concatenate([g, g[-2:0:-1]])
    lam = np.maximum(np.fft.fft(c).real, 0)
    m = len(c)
    z = rng.standard_normal(m) + 1j * rng.standard_normal(m)
    return np.fft.fft(np.sqrt(lam / m) * z).real[:n]


def garch(n, rng, a=0.2, b=0.75, w=0.05):
    h = w / (1 - a - b)
    r = np.empty(n)
    for t in range(n):
        r[t] = math.sqrt(h) * rng.standard_normal()
        h = w + a * r[t] ** 2 + b * h
    return r


def ar1(n, phi, rng):
    e = rng.standard_normal(n)
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return x


def df(x, idx=None):
    return pd.DataFrame({"x": x}, index=idx)


# ----------------------------------------------------------------------------------------------------------- registry
def test_pack_loads_through_the_registry_and_the_api():
    for i in IDS:
        assert i in analyses.ANALYSES, i
        m = analyses.ANALYSES[i].meta()
        assert m["description"] and m["inputs"][0]["min_rows"] > 0
        assert all({"name", "type", "default", "min", "max"} <= set(p) for p in m["params"])
    listed = {a["id"] for a in TestClient(create_app()).get("/api/analyses").json()}
    assert set(IDS) <= listed
    # empty state: nothing runs without data
    r = TestClient(create_app()).post("/api/analyses/hurst/run", json={})
    assert r.status_code == 409 and r.json()["error"]["type"] == "NoDataError"


def test_every_description_states_a_limit():
    for i in IDS:
        d = analyses.ANALYSES[i].description
        assert "Limits" in d or "limits" in d or "fails" in d, i


# ----------------------------------------------------------------------------------------------------------- Hurst
def test_anis_lloyd_expected_rs_matches_simulation_of_iid_gaussians():
    rng = np.random.default_rng(0)
    for n in (16, 64):
        x = rng.standard_normal((20000, n))
        z = np.cumsum(x - x.mean(1, keepdims=True), axis=1)
        rs = (np.maximum(z.max(1), 0) - np.minimum(z.min(1), 0)) / x.std(1)
        se = rs.std() / math.sqrt(len(rs))
        assert abs(rs.mean() - S.anis_lloyd(n)) < 4 * se  # S with divisor n (ddof 0), as in our estimator


@pytest.mark.parametrize("H", [0.3, 0.5, 0.7])
def test_dfa_recovers_known_hurst_of_fgn(H):
    rng = np.random.default_rng(100 + int(10 * H))
    est = np.array([S.hurst_estimates(fgn(2048, H, rng), S._geom_sizes(8, 1024), S._geom_sizes(10, 512))["dfa"] for _ in range(20)])
    se = est.std(ddof=1) / math.sqrt(len(est))
    assert abs(est.mean() - H) < 3.5 * se + 0.01  # measured bias of DFA-1 at n=2048 is below 0.01


def test_rs_bias_documented_and_anis_lloyd_correction_helps_only_near_half():
    rng = np.random.default_rng(5)
    rs, al = [], []
    for _ in range(20):
        e = S.hurst_estimates(rng.standard_normal(2048), S._geom_sizes(8, 1024), S._geom_sizes(10, 512))
        rs.append(e["rs"])
        al.append(e["rs_al"])
    se = np.std(rs, ddof=1) / math.sqrt(20)
    assert np.mean(rs) - 0.5 > 3 * se  # raw R/S is biased upward for iid data (the documented finite-sample bias)
    assert abs(np.mean(al) - 0.5) < 3.5 * se + 0.01  # the correction removes it at H = 0.5 ...
    pers = [S.hurst_estimates(fgn(2048, 0.7, rng), S._geom_sizes(8, 1024), S._geom_sizes(10, 512))["rs_al"] for _ in range(20)]
    assert np.mean(pers) < 0.7 - 3 * np.std(pers, ddof=1) / math.sqrt(20)  # ... but under-estimates persistence (stated limit)


def test_short_memory_ar1_fools_all_hurst_estimators_documented_failure():
    rng = np.random.default_rng(6)
    est = np.array([list(S.hurst_estimates(ar1(2048, 0.5, rng), S._geom_sizes(8, 1024), S._geom_sizes(10, 512)).values())
                    for _ in range(10)])
    assert (est.mean(0) > 0.55).all()  # true long memory is none (H = 0.5) yet every estimator reports persistence


def test_hurst_analysis_random_walk_prices_and_persistent_noise():
    rng = np.random.default_rng(7)
    price = df(100 * np.exp(np.cumsum(0.01 * rng.standard_normal(3000))))
    o = call("hurst", price, input_kind="price", n_shuffles=30)
    rows = {r[0]: r for r in table(o, "Hurst")["rows"]}
    assert abs(rows["DFA-1"][1] - 0.5) < 0.1 and rows["DFA-1"][5] > 0.01  # consistent with its own shuffle null
    o = call("hurst", df(fgn(3000, 0.75, rng)), input_kind="return", n_shuffles=30)
    rows = {r[0]: r for r in table(o, "Hurst")["rows"]}
    assert rows["DFA-1"][1] > 0.65 and rows["DFA-1"][5] < 0.05 and rows["DFA-1"][1] > rows["DFA-1"][4]
    assert any("fails" in t for t in o["text"])


# ----------------------------------------------------------------------------------------------------------- variance ratio
def test_variance_ratio_matches_direct_formula():
    rng = np.random.default_rng(8)
    r = rng.standard_normal(200)
    q = 4
    T = len(r)
    mu = r.mean()
    p = np.concatenate([[0], np.cumsum(r)])
    sa = sum((r[k] - mu) ** 2 for k in range(T)) / (T - 1)
    m = q * (T - q + 1) * (1 - q / T)
    sc = sum((p[k] - p[k - q] - q * mu) ** 2 for k in range(q, T + 1)) / m
    v = S.variance_ratio(r, q)
    assert v["vr"] == pytest.approx(sc / sa, rel=1e-12)
    assert v["z"] == pytest.approx((sc / sa - 1) / math.sqrt(2 * (2 * q - 1) * (q - 1) / (3 * q * T)), rel=1e-12)


def test_variance_ratio_size_and_robustness_to_garch():
    rng = np.random.default_rng(11)
    n_rep = 300
    cnt = {"iid": [0, 0], "garch": [0, 0]}
    for _ in range(n_rep):
        for name, x in (("iid", rng.standard_normal(1000)), ("garch", garch(1000, rng))):
            v = S.variance_ratio(x, 2)
            cnt[name][0] += abs(v["z"]) > 1.96
            cnt[name][1] += abs(v["z_robust"]) > 1.96
    se = math.sqrt(0.05 * 0.95 / n_rep)
    assert abs(cnt["iid"][0] / n_rep - 0.05) < 3.5 * se and abs(cnt["iid"][1] / n_rep - 0.05) < 3.5 * se
    assert abs(cnt["garch"][1] / n_rep - 0.05) < 4 * se  # robust z* keeps its size under conditional heteroskedasticity
    assert cnt["garch"][0] / n_rep > 0.12  # the iid z over-rejects (stated limit); measured about 0.2


def test_variance_ratio_detects_planted_autocorrelation_first_principles():
    rng = np.random.default_rng(12)
    x = ar1(6000, 0.3, rng)
    v = S.variance_ratio(x, 2)
    assert abs(v["vr"] - 1.3) < 4 * math.sqrt(2 * 3 / (3 * 2 * 6000)) + 0.03  # VR(2) = 1 + rho_1 = 1.3, asymptotic s.e.
    assert abs(v["z_robust"]) > 5
    out = call("variance_ratio", df(x), input_kind="return", horizons="2,5,10")
    assert table(out, "Chow-Denning")["rows"][2][1] < 1e-6
    assert table(out, "Lo-MacKinlay")["rows"][0][1] > 1.2
    with pytest.raises(InvalidInputError):
        call("variance_ratio", df(x), input_kind="return", horizons="2,abc")


# ----------------------------------------------------------------------------------------------------------- change points
def test_cusum_and_bocpd_recover_planted_mean_shift():
    errs_c, errs_b = [], []
    for seed in range(8):
        rng = np.random.default_rng(seed)
        x = rng.standard_normal(1000)
        x[500:] += 1.0
        out = call("change_points", df(x), input_kind="return", n_perm=99, seed=seed)
        cp = out["change_points"]
        assert len(cp["cusum"]) >= 1 and len(cp["bocpd"]) >= 1
        errs_c.append(min(abs(c - 500) for c in cp["cusum"]))
        errs_b.append(min(abs(c - 500) for c in cp["bocpd"]))
    # location error of a 1-sigma shift is of order (sigma/shift)^2 * a few tens of observations
    assert max(errs_c) <= 40 and max(errs_b) <= 40 and np.median(errs_c) <= 20 and np.median(errs_b) <= 20


def test_two_breaks_and_variance_break():
    rng = np.random.default_rng(3)
    x = rng.standard_normal(1500)
    x[500:1000] += 1.5
    out = call("change_points", df(x), input_kind="return", n_perm=99)
    for truth in (500, 1000):
        assert min(abs(c - truth) for c in out["change_points"]["cusum"]) <= 30
        assert min(abs(c - truth) for c in out["change_points"]["bocpd"]) <= 30
    v = rng.standard_normal(1200)
    v[600:] *= 3.0
    out = call("change_points", df(v), input_kind="return", target="variance", n_perm=99)
    assert min(abs(c - 600) for c in out["change_points"]["bocpd"]) <= 40
    assert min(abs(c - 600) for c in out["change_points"]["cusum"]) <= 60


def test_change_point_false_positives_iid_ok_but_garch_fools_bocpd():
    rng = np.random.default_rng(21)
    fp_c = fp_b = fp_bg = 0
    reps = 20
    for _ in range(reps):
        x = rng.standard_normal(1000)
        fp_c += len(S.cusum_segments(x, rng)[0]) > 0
        fp_b += len(S.bocpd_segments(S.bocpd(x / x.std(), 1 / 250)[0])) > 0
        g = garch(1000, rng)
        fp_bg += len(S.bocpd_segments(S.bocpd(g / g.std(), 1 / 250)[0])) > 0
    assert fp_c / reps <= 0.2 and fp_b / reps <= 0.1  # nominal 5% for the CUSUM permutation test (binomial slack)
    assert fp_bg / reps >= 0.5  # documented failure: volatility clustering looks like regime change to a Gaussian-segment model


# ----------------------------------------------------------------------------------------------------------- entropy
def test_sample_entropy_matches_bruteforce_and_gaussian_closed_form():
    rng = np.random.default_rng(4)
    x = rng.standard_normal(120)
    r = 0.2 * x.std(ddof=1)
    m = 2
    N = len(x) - m
    A = B = 0
    for i, j in itertools.combinations(range(N), 2):
        if max(abs(x[i + k] - x[j + k]) for k in range(m)) <= r:
            B += 1
            if abs(x[i + m] - x[j + m]) <= r:
                A += 1
    assert S.sample_entropy(x, 2, r) == pytest.approx(-math.log(A / B), rel=1e-12)
    # iid Gaussian: P(next within r | previous m within r) = P(|X-Y| <= r) = erf(r / (2 sigma))  (first principles)
    est = np.array([S.sample_entropy(rng.standard_normal(1500)) for _ in range(12)])
    truth = -math.log(math.erf(0.2 / 2))
    assert abs(est.mean() - truth) < 3.5 * est.std(ddof=1) / math.sqrt(len(est)) + 0.03  # small downward finite-sample bias


def test_permutation_entropy_hand_cases_and_noise_vs_regular():
    x = np.array([1.0, 3.0, 2.0, 4.0, 0.0, 5.0, 1.5])
    pats = [tuple(np.argsort(x[i:i + 3], kind="stable")) for i in range(len(x) - 2)]
    cnt = np.array(list(pd.Series(pats).value_counts()), float)
    h = -(cnt / cnt.sum() * np.log(cnt / cnt.sum())).sum() / math.log(6)
    assert S.permutation_entropy(x, 3, 1)[0] == pytest.approx(h, rel=1e-12)
    assert S.permutation_entropy(np.arange(50.0), 4, 1)[0] == pytest.approx(0.0, abs=1e-12)  # monotone: one pattern
    rng = np.random.default_rng(9)
    assert S.permutation_entropy(rng.standard_normal(5000), 4, 1)[0] > 0.995
    t = np.arange(3000)
    reg = np.sin(0.05 * t) + 0.05 * rng.standard_normal(3000)
    out = call("entropy", df(reg), input_kind="return", n_surrogates=50)
    kv_ = kv(out, "Entropy")
    assert kv_["P(surrogate PE <= observed) (one-sided: less random than shuffled)"] < 0.05
    assert kv_["sample entropy SampEn(m, r)"] < 0.5
    noise = call("entropy", df(rng.standard_normal(2000)), input_kind="return", n_surrogates=50)
    assert kv(noise, "Entropy")["P(surrogate PE <= observed) (one-sided: less random than shuffled)"] > 0.01


# ----------------------------------------------------------------------------------------------------------- tails
def test_hill_recovers_exact_pareto_and_stability_plot_separates_light_tails():
    rng = np.random.default_rng(13)
    alpha = 2.5
    pareto = rng.pareto(alpha, 40000) + 1.0  # P(X > x) = x^-alpha exactly
    k = 800
    est = S.hill(pareto, np.array([k]))[0]
    assert abs(est - alpha) < 3 * alpha / math.sqrt(k)  # asymptotic s.e. alpha / sqrt(k)
    # symmetric mixture: half the mass a narrow normal body, half exactly Pareto(alpha) tails (random sign).  The body keeps the
    # median at 0 (a gap in the distribution would shift the median and the deviations the analysis takes around it)
    m = 20000
    tail = (rng.pareto(alpha, m) + 1.0) * rng.choice([-1.0, 1.0], m)
    sym = np.where(rng.random(m) < 0.5, rng.normal(0, 0.3, m), tail)
    out = call("tail_diagnostics", df(sym), input_kind="return", tail_fraction=0.04)
    rows = table(out, "Hill")["rows"]
    assert all(abs(r[3] - alpha) < 3.5 * r[4] for r in rows)
    gauss = call("tail_diagnostics", df(rng.standard_normal(20000)), input_kind="return", tail_fraction=0.04)
    cv_g = np.mean([r[5] for r in table(gauss, "Hill")["rows"]])
    assert cv_g > 3 * np.mean([r[5] for r in rows])  # no plateau for a light tail: documented failure of Hill
    assert min(r[3] for r in table(gauss, "Hill")["rows"]) > 4.5  # and the "index" it reports is just k-dependent


def test_student_t_fit_and_qq_series():
    rng = np.random.default_rng(14)
    x = rng.standard_t(4, 30000)
    out = call("tail_diagnostics", df(x), input_kind="return")
    s = kv(out, "Distribution summary")
    assert abs(s["Student-t fit: degrees of freedom"] - 4) < 0.5
    assert s["AIC Student-t"] < s["AIC normal"] - 1000
    qq = out["series"][0]
    assert len(qq["x"]) == len(qq["columns"]["sample"]) == len(qq["columns"]["Student-t fit"]) <= 300
    # the sample tail lies beyond the normal line and on the fitted t line
    i = int(np.argmax(qq["x"]))
    assert qq["columns"]["sample"][i] > 1.5 * qq["columns"]["normal"][i]
    assert abs(qq["columns"]["sample"][i] - qq["columns"]["Student-t fit"][i]) < 0.5 * qq["columns"]["sample"][i]
    g = call("tail_diagnostics", df(rng.standard_normal(30000)), input_kind="return")
    assert kv(g, "Distribution summary")["Student-t fit: degrees of freedom"] > 30


# ----------------------------------------------------------------------------------------------------------- seasonality
def test_permutation_p_matches_exact_enumeration():
    y = np.array([0.3, -0.1, 0.8, 0.5, -0.4, 0.1, 0.9, -0.2])
    lab = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    obs = abs(y[:4].mean() - y.mean())
    exact = np.mean([abs(y[list(c)].mean() - y.mean()) >= obs - 1e-12 for c in itertools.combinations(range(8), 4)])
    t = S.perm_group_test(y, lab, 20000, np.random.default_rng(0))
    assert abs(t["p"][0] - exact) < 4 * math.sqrt(exact * (1 - exact) / 20000)


def test_planted_monday_effect_found_and_nulls_are_not():
    rng = np.random.default_rng(15)
    n = 2500
    idx = pd.bdate_range("2010-01-04", periods=n)
    r = 0.01 * rng.standard_normal(n)
    r[idx.day_of_week == 0] += 0.004  # 0.4 sd Monday effect
    out = call("seasonality", pd.DataFrame({"r": r}, index=idx), input_kind="return", n_perm=499)
    rows = {(x[0], x[1]): x for x in table(out, "Seasonality")["rows"]}
    mon = rows[("day of week", "Mon")]
    assert mon[5] < 0.01 and mon[7] < 0.05  # raw and Holm-adjusted over all 17 buckets
    assert all(rows[("day of week", d)][7] > 0.05 for d in ("Tue", "Wed", "Thu", "Fri"))
    assert kv(out, "Omnibus")["day of week"] < 0.01
    assert any("multiplicity" in t.lower() or "adjusted" in t for t in out["text"])
    assert sum(1 for x in rows.values() if x[5] < 0.05) <= 4  # a few raw hits are expected by chance, not a pattern
    # null: omnibus p-values are (conservatively) uniform
    ps = []
    for k in range(60):
        rr = 0.01 * np.random.default_rng(1000 + k).standard_normal(1000)
        o = call("seasonality", pd.DataFrame({"r": rr}, index=idx[:1000]), input_kind="return", n_perm=99)
        ps.append(kv(o, "Omnibus")["day of week"])
    assert np.mean(np.array(ps) < 0.05) <= 0.15


def test_hour_of_day_effect_for_intraday_timestamps_and_date_requirement():
    rng = np.random.default_rng(16)
    idx = pd.date_range("2024-01-02 09:00", periods=1500, freq="h")
    r = rng.standard_normal(1500)
    r[idx.hour == 15] += 0.8
    low = call("seasonality", pd.DataFrame({"r": r}, index=idx), input_kind="return", n_perm=99)
    assert any("smallest possible Holm-adjusted p-value" in t for t in low["text"])  # resolution warning (m / (n_perm + 1) > 0.05)
    out = call("seasonality", pd.DataFrame({"r": r}, index=idx), input_kind="return", n_perm=1999)
    rows = {(x[0], x[1]): x for x in table(out, "Seasonality")["rows"]}
    assert rows[("hour", "15h")][7] < 0.05
    assert sum(1 for x in rows.values() if x[7] < 0.05) == 1
    with pytest.raises(InvalidInputError):
        call("seasonality", df(r), input_kind="return")


# ----------------------------------------------------------------------------------------------------------- drawdowns
PATH = [100, 110, 99, 105, 110, 121, 90, 95, 121, 130, 100]


def test_drawdown_hand_path_episodes_and_ulcer():
    w = np.array(PATH, float)
    dd = [0.0] * len(w)
    peak = w[0]
    for i, v in enumerate(w):  # independent loop implementation
        peak = max(peak, v)
        dd[i] = v / peak - 1
    assert S.drawdown_path(w)[0] == pytest.approx(dd)
    assert S.ulcer_index(w) == pytest.approx(math.sqrt(sum((100 * d) ** 2 for d in dd) / len(dd)))
    eps = S.drawdown_episodes(w)
    assert [(e["peak"], e["trough"], e["recovery"]) for e in eps] == [(1, 2, 4), (5, 6, 8), (9, 10, None)]
    assert eps[1]["depth"] == pytest.approx(90 / 121 - 1) and eps[1]["to_trough"] == 1 and eps[1]["to_recover"] == 2
    out = call("drawdowns", df(w), input_kind="price", top_n=2)
    summ = kv(out, "Drawdown summary")
    assert summ["maximum drawdown"] == pytest.approx(90 / 121 - 1) and summ["episodes"] == 3
    assert summ["currently under water"] is True
    assert summ["Ulcer index (percent)"] == pytest.approx(S.ulcer_index(w))
    worst = table(out, "Worst")["rows"]
    assert worst[0][3] == pytest.approx(90 / 121 - 1) and len(worst) == 2
    # returns input compounds to the same wealth path
    rets = w[1:] / w[:-1] - 1
    out_r = call("drawdowns", df(rets), input_kind="return")
    assert kv(out_r, "Drawdown summary")["maximum drawdown"] == pytest.approx(90 / 121 - 1)
    with pytest.raises(InvalidInputError):
        call("drawdowns", df(np.r_[w, -1.0]), input_kind="price")


# ----------------------------------------------------------------------------------------------------------- acf / arch
def test_acf_recovers_ar1_and_matches_statsmodels():
    rng = np.random.default_rng(17)
    x = ar1(8000, 0.6, rng)
    a = S.acf(x, 4)
    se = 1 / math.sqrt(len(x))
    for k in range(4):
        assert abs(a[k] - 0.6 ** (k + 1)) < 4 * se * (1 + k)  # Bartlett s.e. grows with the lag
    sm = pytest.importorskip("statsmodels.stats.diagnostic")
    q, p = S.ljung_box(x, 10)
    ref = sm.acorr_ljungbox(x, lags=[10]).iloc[0]
    assert q == pytest.approx(ref["lb_stat"], rel=1e-8) and p == pytest.approx(ref["lb_pvalue"], rel=1e-6, abs=1e-300)
    g = garch(2000, rng)
    lm = S.arch_lm(g, 5)
    ref_lm = sm.het_arch(g - g.mean(), nlags=5)  # statsmodels does not demean; we do
    assert lm["lm"] == pytest.approx(ref_lm[0], rel=1e-8) and lm["f"] == pytest.approx(ref_lm[2], rel=1e-8)


def test_arch_lm_size_power_and_robust_portmanteau():
    rng = np.random.default_rng(18)
    reps = 200
    size = power = lb_g = rob_g = 0
    for _ in range(reps):
        size += S.arch_lm(rng.standard_normal(1000), 5)["p"] < 0.05
        g = garch(1000, rng)
        power += S.arch_lm(g, 5)["p"] < 1e-3
        lb_g += S.ljung_box(g, 10)[1] < 0.05
        rob_g += S.robust_portmanteau(g, 10)[1] < 0.05
    se = math.sqrt(0.05 * 0.95 / reps)
    assert abs(size / reps - 0.05) < 3.5 * se
    assert power / reps > 0.95
    assert lb_g / reps > 0.25  # documented: plain Ljung-Box over-rejects for uncorrelated-but-clustered returns
    assert abs(rob_g / reps - 0.05) < 3.5 * se  # the robust version keeps its size
    out = call("acf_arch", df(garch(1500, rng)), input_kind="return", lags=10)
    t = kv(out, "Portmanteau")
    assert t["ARCH-LM p-value (chi-square)"] < 1e-4 and len(table(out, "Autocorrelation")["rows"]) == 10


# ----------------------------------------------------------------------------------------------------------- correlation network
def _kruskal_weight(D):
    n = len(D)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    tot = 0.0
    for w, i, j in sorted((D[a_, b_], a_, b_) for a_ in range(n) for b_ in range(a_ + 1, n)):
        a, b = find(i), find(j)
        if a != b:
            parent[a] = b
            tot += w
    return tot


def test_mst_matches_independent_kruskal_and_planted_blocks():
    rng = np.random.default_rng(19)
    T = 4000
    f1, f2 = rng.standard_normal((T, 1)), rng.standard_normal((T, 1))
    R = 0.6 * rng.standard_normal((T, 6)) + np.hstack([f1] * 3 + [f2] * 3)
    cols = list("ABCDEF")
    C = np.corrcoef(R, rowvar=False)
    D = np.sqrt(2 * (1 - C))
    edges = S.mst_edges(C)
    assert len(edges) == 5
    assert sum(math.sqrt(2 * (1 - c)) for _, _, c in edges) == pytest.approx(_kruskal_weight(D), rel=1e-9)
    assert sum((i < 3) != (j < 3) for i, j, _ in edges) == 1  # exactly one edge joins the two blocks
    out = call("corr_network", pd.DataFrame(R, columns=cols), input_kind="return")
    order = [r[1] for r in table(out, "Hierarchical")["rows"]]
    pos = {c: k for k, c in enumerate(order)}
    assert max(pos[c] for c in "ABC") - min(pos[c] for c in "ABC") == 2 and max(pos[c] for c in "DEF") - min(pos[c] for c in "DEF") == 2
    assert len(table(out, "Minimum spanning tree")["rows"]) == 5
    assert kv(out, "Eigen")["eigenvalues above Marchenko-Pastur edge"] == 2


def test_absorption_ratio_matches_equicorrelation_eigenvalue():
    rng = np.random.default_rng(20)
    N, rho, T = 5, 0.5, 40000
    C = np.full((N, N), rho) + (1 - rho) * np.eye(N)
    R = rng.standard_normal((T, N)) @ np.linalg.cholesky(C).T
    out = call("corr_network", pd.DataFrame(R, columns=list("ABCDE")), input_kind="return", absorption_k=1)
    ev = kv(out, "Eigen")
    truth = (1 + (N - 1) * rho) / N  # top eigenvalue of an equicorrelation matrix, as a share of the trace
    assert abs(ev["share of variance in largest eigenvalue"] - truth) < 0.01
    assert ev["absorption ratio (top 1 eigenvectors)"] == pytest.approx(ev["share of variance in largest eigenvalue"])
    with pytest.raises(InvalidInputError):
        call("corr_network", pd.DataFrame(R[:, :2], columns=list("AB")), input_kind="return")


# ----------------------------------------------------------------------------------------------------------- microstructure
def test_roll_spread_recovers_known_spread():
    rng = np.random.default_rng(22)
    n, s_true = 200000, 0.2
    mid = np.cumsum(0.05 * rng.standard_normal(n))
    p = mid + 0.5 * s_true * rng.choice([-1.0, 1.0], n)
    r = S.roll_spread(p)
    # Cov(dp_t, dp_t-1) = -s^2/4; propagate the covariance s.e. to s = 2 sqrt(-cov)
    se_s = r["se_cov"] / math.sqrt(-r["serial_cov"])
    assert abs(r["spread"] - s_true) < 3.5 * se_s
    assert abs(r["serial_cov"] + s_true**2 / 4) < 3.5 * r["se_cov"]
    mom = np.cumsum(ar1(5000, 0.3, rng))  # positively autocorrelated changes: Roll undefined
    assert S.roll_spread(mom)["spread"] is None


def test_amihud_exact_constructed_and_hand_formula():
    rng = np.random.default_rng(23)
    n, c = 500, 3e-7
    dv = np.exp(rng.normal(12, 0.5, n))
    r = c * dv * rng.choice([-1.0, 1.0], n)
    p = 50 * np.cumprod(1 + r)
    v = dv / p
    a = S.amihud(p, v)
    hand = np.mean([abs(p[t] / p[t - 1] - 1) / (p[t] * v[t]) for t in range(1, n)])
    assert a["amihud"] == pytest.approx(hand, rel=1e-12) and a["bars"] == n - 1
    # |r_t| = c * DV_t by construction (DV_t = p_t * v_t), so the Amihud measure equals c up to the p_t / p_{t-1} detail
    assert a["amihud"] == pytest.approx(c, rel=0.05)


def test_kyle_lambda_recovers_known_impact_and_hac_se_is_calibrated():
    rng = np.random.default_rng(24)
    lam = 2e-4
    n = 20000
    x = rng.choice([-1.0, 1.0], n) * np.exp(rng.normal(5, 0.6, n))
    dp = lam * x + 0.01 * rng.standard_normal(n)
    k = S.kyle_lambda(dp, x)
    assert abs(k["lambda"] - lam) < 3.5 * k["se"]
    cover = 0
    for s in range(150):
        r2 = np.random.default_rng(500 + s)
        xs = r2.choice([-1.0, 1.0], 400) * np.exp(r2.normal(5, 0.6, 400))
        kk = S.kyle_lambda(lam * xs + 0.01 * r2.standard_normal(400), xs)
        cover += abs(kk["lambda"] - lam) < 1.96 * kk["se"]
    assert cover / 150 > 0.88  # nominal 95%; Newey-West is slightly liberal in small samples


def test_corwin_schultz_recovers_known_spread_and_zero_spread_gives_zero():
    rng = np.random.default_rng(25)
    n, m, sig = 3000, 300, 0.01
    z = rng.standard_normal((n, m)) * sig / math.sqrt(m)
    path = np.cumsum(z, axis=1)
    lp = path + np.concatenate([[0], np.cumsum(path[:-1, -1])])[:, None]
    H0, L0 = np.exp(lp.max(1)), np.exp(lp.min(1))
    for sp in (0.0, 0.01, 0.02):
        c = S.corwin_schultz(H0 * (1 + sp / 2), L0 * (1 - sp / 2))  # ask at the high, bid at the low
        # the raw mean is (nearly) unbiased; the 300-point discretisation of the continuous range adds a small bias
        assert abs(c["mean_raw"] - sp) < 4 * c["se_raw"] + 0.0006
    assert c["share_negative"] < 0.1
    zero = S.corwin_schultz(H0, L0)
    assert zero["mean_floored"] > zero["mean_raw"] + 0.002  # the floored version is biased up when the spread is 0 (stated)


def test_vpin_known_buy_fractions_and_bucketing():
    rng = np.random.default_rng(26)
    V = 100
    for pbuy in (0.5, 0.8):
        n = 200000
        buy = (rng.random(n) < pbuy).astype(float)
        v = S.vpin(np.ones(n), buy, V, 1)
        k = np.arange(V + 1)
        truth = float(np.sum(stats.binom.pmf(k, V, pbuy) * np.abs(2 * k - V))) / V  # E|buy - sell| / V
        sd = v["vpin"].std(ddof=1)
        assert abs(v["vpin"].mean() - truth) < 3.5 * sd / math.sqrt(len(v["vpin"]))
    # all-buy flow: VPIN = 1 whatever the bucketing (bars split across bucket boundaries proportionally)
    vol = rng.uniform(1, 37, 3000)
    assert S.vpin(vol, np.ones(3000), 53.0, 5)["vpin"] == pytest.approx(1.0)
    assert S.vpin(vol, np.full(3000, 0.5), 53.0, 5)["vpin"] == pytest.approx(0.0, abs=1e-12)  # balanced flow: 0
    # volume is conserved by the bucketing: buckets formed = floor(total volume / V)
    assert S.vpin(vol, np.ones(3000), 53.0, 5)["buckets"] == int(vol.sum() // 53.0)


def test_microstructure_analysis_uses_documented_columns_and_reports_what_it_skips():
    rng = np.random.default_rng(27)
    n, s_true, lam = 6000, 0.2, 2e-4
    q = rng.choice([-1.0, 1.0], n)
    vol = np.exp(rng.normal(5, 0.5, n))
    mid = 50 + np.cumsum(lam * q * vol + 0.02 * rng.standard_normal(n))  # impact lam per unit signed volume, quote mid after the trade
    price = mid + 0.5 * s_true * q
    frame = pd.DataFrame({"price": price, "volume": vol, "side": q, "bid": mid - 0.1, "ask": mid + 0.1})
    out = call("microstructure", frame, n_buckets=60, vpin_window=5)
    titles = [t["title"] for t in out["tables"]]
    assert any("Roll" in t for t in titles) and any("Amihud" in t for t in titles) and any("Kyle" in t for t in titles)
    assert any("VPIN" in t for t in titles) and any("Quoted" in t for t in titles)
    assert not any("Corwin" in t for t in titles)
    assert any(t.startswith("Not computed - Corwin-Schultz") for t in out["text"])
    k = kv(out, "Kyle-lambda")
    assert abs(k["lambda (price change per unit signed volume)"] - lam) < 3.5 * k["Newey-West s.e."]
    # without quotes the trade-price regression is biased by the bid-ask bounce (the documented limit): lambda is overstated
    nq = call("microstructure", frame[["price", "volume", "side"]], n_buckets=60, vpin_window=5)
    assert kv(nq, "Kyle-lambda")["lambda (price change per unit signed volume)"] > 2 * lam
    assert kv(out, "Quoted")["mean effective spread / mid  2 side (p - mid) / mid"] == pytest.approx(np.mean(s_true / mid), rel=1e-9)
    assert kv(out, "Quoted")["mean quoted spread / mid"] == pytest.approx(np.mean(0.2 / mid), rel=1e-9)
    with pytest.raises(InvalidInputError):
        call("microstructure", pd.DataFrame({"foo": price, "bar": vol}))
    with pytest.raises(InvalidInputError):
        call("microstructure", pd.DataFrame({"price": price, "volume": -vol}))


# ----------------------------------------------------------------------------------------------------------- API end to end
def _upload(c, frame, name="d.csv"):
    r = c.post("/api/uploads", files={"file": (name, frame.to_csv(index=False).encode(), "text/csv")})
    assert r.status_code == 200, r.text
    return r.json()["dataset_id"]


def test_end_to_end_provenance_and_json_safety():
    rng = np.random.default_rng(30)
    n = 700
    px = 100 * np.exp(np.cumsum(0.01 * rng.standard_normal(n)))
    d = pd.bdate_range("2019-01-01", periods=n).strftime("%Y-%m-%d")
    c = TestClient(create_app())
    did = _upload(c, pd.DataFrame({"date": d, "close": px}))
    for aid in ("hurst", "variance_ratio", "change_points", "entropy", "tail_diagnostics", "seasonality", "drawdowns", "acf_arch"):
        r = c.post(f"/api/analyses/{aid}/run", json={"dataset_id": did, "column": "close"})
        assert r.status_code == 200, (aid, r.text)
        j = r.json()
        assert set(j["result"]) >= {"tables", "series", "text"}
        prov = j["provenance"]
        assert prov[0]["dataset_id"] == did and len(prov[0]["table_sha256"]) == 64
        assert prov[-1]["analysis"] == aid and prov[-1]["dataset_sha256"][0] == prov[0]["sha256"]
    panel = pd.DataFrame({"date": d, **{f"A{i}": px * (1 + 0.1 * i) * np.exp(np.cumsum(0.005 * rng.standard_normal(n))) for i in range(4)}})
    did2 = _upload(c, panel, "p.csv")
    r = c.post("/api/analyses/corr_network/run", json={"dataset_id": did2, "columns": ["A0", "A1", "A2", "A3"]})
    assert r.status_code == 200 and r.json()["provenance"][-1]["columns"] == ["A0", "A1", "A2", "A3"]
    bad = c.post("/api/analyses/hurst/run", json={"dataset_id": did, "column": "close", "params": {"nope": 1}})
    assert bad.status_code == 422
    short = _upload(c, pd.DataFrame({"close": px[:40]}), "s.csv")
    assert c.post("/api/analyses/hurst/run", json={"dataset_id": short, "column": "close"}).status_code == 422
