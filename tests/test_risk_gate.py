"""Tests for the pre-trade risk gate: known answers, hypothesis property tests (P1-P7), mutation testing, Z3 proofs.

Hypothesis settings: every test uses an explicit ``@settings`` with a stated ``max_examples``, ``derandomize=True`` (fixed seed
derived from the test body, reproducible in CI), ``database=None`` and no deadline.  Examples are generated from the
strategies below, which include extreme magnitudes (1e300), zero caps, boundary drawdowns (dd == limit exactly) and
degenerate single-asset books.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import HealthCheck, Phase, given, settings
from hypothesis import strategies as st
from scipy import optimize
from scipy.stats import norm

from axiom.risk import gate as G
from axiom.risk import gate_smt as S

CI = dict(derandomize=True, database=None, deadline=None, suppress_health_check=list(HealthCheck))
N_EX = 300  # examples per property test
# examples per mutant hunt.  Measured over 20 random seeds (2026-11-25): at 600 examples the hunt found the mutant in 19/20 (drop_cash_floor)
# and 17/20 (breaker_ge) runs, so a derandomised 600-example run is seed-fragile (it flipped when unrelated modules were imported);
# at 3000 examples every mutant was found in 6/6 seeds.
N_MUT = 3000


# ------------------------------------------------------------------------------------------------ independent checker
def indep_violations(w, c, check_trade=True) -> list:
    """Re-implementation of every limit (plain Python), used as the oracle by the property tests."""
    lim: G.Limits = c["limits"]
    w = [float(x) for x in w]
    n = len(w)
    caps = np.broadcast_to(np.asarray(lim.max_weight, dtype=float), (n,))
    caps = [min(float(x), 1e6) for x in caps]
    gmax = min(lim.gross_cap, lim.leverage_cap, 1e6)
    nmax = min(lim.net_cap, 1e6)
    floor = lim.cash_floor if lim.allow_margin else max(lim.cash_floor, 0.0)
    out = []
    if any(math.isnan(x) or math.isinf(x) for x in w):
        return ["nan"]
    t = lambda x: 1e-9 * max(1.0, abs(x))  # noqa: E731
    if not lim.allow_short and any(x < -1e-9 for x in w):
        out.append("short")
    if any(abs(w[i]) > caps[i] + t(caps[i]) for i in range(n)):
        out.append("per_asset")
    if math.fsum(abs(x) for x in w) > gmax + t(gmax):
        out.append("gross")
    net = math.fsum(w)
    if abs(net) > nmax + t(nmax):
        out.append("net")
    if 1.0 - net < floor - t(floor):
        out.append("cash")
    wc = [float(x) for x in c["w_cur"]]
    if c["dd"] > lim.dd_limit:
        s = lim.breaker_derisk
        if any(
            w[i] < min(0.0, s * wc[i]) - 1e-9 * max(1.0, abs(s * wc[i]))
            or w[i] > max(0.0, s * wc[i]) + 1e-9 * max(1.0, abs(s * wc[i]))
            for i in range(n)
        ):
            out.append("breaker")
    if lim.var_limit is not None:
        R = np.asarray(c["R"])[-lim.var_window :]
        x = np.asarray(w)
        if _risk(R, x, lim) > lim.var_limit * (1 + 1e-9) + 1e-12:
            out.append("var")
    if (
        check_trade
        and lim.max_order_frac is not None
        and any(abs(w[i] - wc[i]) > lim.max_order_frac + 1e-9 for i in range(n))
    ):
        out.append("order_size")
    return out


def _risk(R, w, lim):
    if lim.var_method.startswith("hist"):
        loss = np.sort(-(R @ w))
        T = len(loss)
        v = loss[int(math.ceil((T - 1) * lim.var_p))]  # np.quantile(method="higher") index
        return v if lim.var_method == "hist_var" else float(np.mean(loss[loss >= v]))
    mu, S_ = R.mean(0), np.atleast_2d(np.cov(R.T))
    z = norm.ppf(lim.var_p)
    k = z if lim.var_method == "param_var" else norm.pdf(z) / (1 - lim.var_p)
    with np.errstate(over="ignore", invalid="ignore"):
        q = w @ S_ @ w
    return float(k * math.sqrt(max(q, 0)) - w @ mu) if np.isfinite(q) else float("inf")


# ------------------------------------------------------------------------------------------------ strategies
def fl(lo, hi):
    return st.floats(lo, hi, allow_nan=False, allow_infinity=False)


@st.composite
def cases(draw, mode=None, force_var=None):
    n = draw(st.integers(1, 5))
    caps = draw(st.one_of(fl(0, 3), st.sampled_from([0.0, 1e6]), st.lists(fl(0, 3), min_size=n, max_size=n).map(tuple)))
    short = draw(st.booleans())
    margin = draw(st.booleans())
    use_var = draw(st.booleans()) if force_var is None else force_var
    var_kw = {}
    R = None
    if use_var:
        T = draw(st.integers(25, 60))
        seed = draw(st.integers(0, 2**31 - 1))
        rng = np.random.default_rng(seed)
        sig = draw(fl(0.001, 0.05))
        R = rng.standard_t(4, size=(T, n)) * sig + draw(fl(-0.002, 0.002))
        R = np.clip(R, -0.9, 5.0)
        var_kw = dict(
            var_limit=draw(st.one_of(fl(0, 0.2), st.sampled_from([0.0, 1e-4]))),
            var_method=draw(st.sampled_from(G.VAR_METHODS)),
            var_p=draw(fl(0.9, 0.995)),
            var_window=draw(st.integers(20, 60)),
            var_min_obs=20,
        )
    eq = draw(st.floats(1e-2, 1e6))
    x = draw(st.one_of(st.just(0.0), fl(0, 1.5)))
    hwm = eq * (1.0 + x)
    dd = max(0.0, 1.0 - eq / hwm)
    ddl = draw(fl(0.01, 1.0))
    if hwm > eq and draw(st.booleans()) and 0 < dd <= 1:
        ddl = dd  # boundary: drawdown exactly at the threshold
    lim = G.Limits(
        max_weight=caps,
        gross_cap=draw(fl(0, 6)),
        net_cap=draw(fl(0, 4)),
        leverage_cap=draw(fl(0, 6)),
        cash_floor=draw(fl(-1, 1)),
        allow_short=short,
        allow_margin=margin,
        dd_limit=ddl,
        breaker_derisk=draw(st.one_of(st.just(1.0), fl(0, 1))),
        max_order_frac=draw(st.one_of(st.none(), fl(0.01, 5))),
        price_collar=draw(st.one_of(st.none(), fl(0.01, 0.5))),
        **var_kw,
    )
    prices = np.array(draw(st.lists(st.floats(0.01, 1e4), min_size=n, max_size=n)))
    ref = prices * (
        1 + np.array(draw(st.lists(fl(-0.6, 0.6), min_size=n, max_size=n))) * draw(st.sampled_from([0.0, 0.05, 1.0]))
    )
    ext = st.one_of(fl(-3, 3), fl(-1e300, 1e300), st.sampled_from([0.0, 1.0, -1.0, 0.5, -0.5, 1e-12]))
    arb = np.array(draw(st.lists(ext, min_size=n, max_size=n)))

    def base(lim_):
        return dict(n=n, limits=lim_, prices=prices, ref=ref, R=R, equity=eq, hwm=hwm, dd=dd)

    mode = mode or draw(st.sampled_from(["arbitrary", "zero", "compliant_cur", "reduce", "gate_out"]))
    wcur = np.zeros(n)
    if mode != "arbitrary" and mode != "zero":
        # a compliant current position: gate an arbitrary proposal from the flat state, with rules that depend on the path off
        lim0 = G.Limits(**{**lim.__dict__, "max_order_frac": None, "price_collar": None})
        s0 = G.AccountState(np.zeros(n), eq, eq, prices, None, R)
        wcur = gate_ok(s0, lim0, np.array(draw(st.lists(ext, min_size=n, max_size=n))))
    if mode == "arbitrary":
        wcur = np.array(draw(st.lists(fl(-3, 3), min_size=n, max_size=n)))
    c = base(lim)
    c["w_cur"] = wcur
    if mode == "reduce":
        prop = wcur * draw(fl(0, 1))
    elif mode == "gate_out":
        lim0 = G.Limits(**{**lim.__dict__, "max_order_frac": None, "price_collar": None})
        prop = gate_ok(
            G.AccountState(np.zeros(n), eq, eq, prices, None, R),
            lim0,
            np.array(draw(st.lists(ext, min_size=n, max_size=n))),
        )
    else:
        prop = arb
    c["prop"] = np.asarray(prop, dtype=float)
    c["mode"] = mode
    return c


def gate_ok(state, lim, prop):
    r = G.gate(state, lim, prop)
    assert r.accepted and not r.violations_remaining
    return r.target


def state_of(c):
    return G.AccountState(c["w_cur"], c["equity"], c["hwm"], c["prices"], c["ref"], c["R"])


def run(c, mutation=None, prop=None):
    return G.gate(state_of(c), c["limits"], c["prop"] if prop is None else prop, _mutation=mutation)


def check_case(c, mutation=None):
    """Properties P1 (limits), P2 (idempotence), P3 (breaker), P4 (clip monotone), P7 (compliant -> unchanged)."""
    r = run(c, mutation)
    assert r.accepted, r.reasons
    out = r.target
    assert np.isfinite(out).all()
    # P1 + P3: independent oracle (includes the breaker relation to the current position; trade size only if not a hold)
    v = indep_violations(out, c, check_trade=(r.kind != "hold"))
    assert not v, (v, r.rules)
    assert not r.violations_remaining and not r.failsafe
    # P2: idempotence
    r2 = run(c, mutation, prop=out)
    assert r2.accepted and np.allclose(r2.target, out, rtol=1e-12, atol=1e-12), (out, r2.target)
    # P4: the linear stage only shrinks per asset, preserves signs and never increases gross
    lim = c["limits"]
    caps, gmax, nmax, U, _, _, _ = G._bounds(lim, c["n"])
    w1, _ = G.clip_linear(c["prop"], caps, lim.allow_short, gmax, nmax, U, mutation)
    assert (np.abs(w1) <= np.abs(c["prop"]) + 1e-12).all() and (w1 * c["prop"] >= 0).all()
    assert np.abs(w1).sum() <= np.abs(c["prop"]).sum() + 1e-9 * max(1, np.abs(c["prop"]).sum())
    # P7: a proposal that is compliant (oracle) with a compliant current position is returned unchanged
    cur_ok = not indep_violations(c["w_cur"], {**c, "dd": 0.0}, check_trade=False)
    col = lim.price_collar is None or not (np.abs(c["prices"] / c["ref"] - 1) > lim.price_collar).any()
    if cur_ok and col and not indep_violations(c["prop"], c):
        assert np.array_equal(r.target, c["prop"]), (r.kind, r.rules, c["prop"], r.target)
    return r


# ------------------------------------------------------------------------------------------------ property tests
@settings(max_examples=N_EX, **CI)
@given(cases())
def test_p1_p2_p3_p4_p7_properties(c):
    check_case(c)


@settings(max_examples=N_EX, **CI)
@given(cases(mode="reduce"))
def test_p7_compliant_unchanged_reduce_mode(c):
    r = check_case(c)
    if c["mode"] == "reduce" and not indep_violations(c["prop"], c) and c["limits"].price_collar is None:
        assert r.kind == "pass"


@settings(max_examples=N_EX, **CI)
@given(cases(mode="compliant_cur"), st.floats(0.0, 1.0))
def test_p3_breaker_never_increases_risk(c, u):
    """With the breaker active, per-asset |w| and gross never exceed (derisk x) the current position, whatever the proposal."""
    lim = G.Limits(**{**c["limits"].__dict__, "price_collar": None})
    eq = c["equity"]
    cc = {**c, "limits": lim, "hwm": eq * 1.6, "dd": 1 - 1 / 1.6}
    lim2 = G.Limits(**{**lim.__dict__, "dd_limit": min(lim.dd_limit, 0.3)})
    cc["limits"] = lim2
    r = run(cc)
    assert r.breaker_active and r.accepted
    s = lim2.breaker_derisk
    assert (np.abs(r.target) <= s * np.abs(cc["w_cur"]) + 1e-9 * np.maximum(1, np.abs(cc["w_cur"]))).all()
    assert np.abs(r.target).sum() <= s * np.abs(cc["w_cur"]).sum() + 1e-9 * (1 + np.abs(cc["w_cur"]).sum()) * cc["n"]
    assert (
        r.target * cc["w_cur"] >= -1e-9 * np.maximum(1, np.abs(cc["w_cur"]))
    ).all()  # sign flips only within the 1e-9 slack


@settings(max_examples=N_EX, **CI)
@given(cases(force_var=True))
def test_var_limit_holds_and_alpha_in_range(c):
    r = check_case(c)
    assert 0.0 <= r.alpha <= 1.0 and 0.0 <= r.beta <= 1.0
    if r.kind != "hold":
        assert r.risk_after is None or r.risk_after <= c["limits"].var_limit * (1 + 1e-9) + 1e-12


@settings(max_examples=N_EX, **CI)
@given(cases(force_var=True), st.integers(1, 20))
def test_p5_determinism_and_no_lookahead(c, k):
    """Output is a pure function of the arguments: repeated calls agree bit for bit, inputs are not mutated, and rows after
    the decision time (kept by the caller outside the window passed in) have no effect."""
    T = c["R"].shape[0]
    rng = np.random.default_rng(1)
    full = np.vstack([c["R"], rng.normal(0, 0.05, (k, c["n"]))])
    cc1 = {**c, "R": full[:T]}
    snap = (cc1["w_cur"].copy(), cc1["R"].copy(), cc1["prop"].copy(), cc1["prices"].copy())
    a = run(cc1)
    full[T:] = rng.normal(0, 0.5, (k, c["n"]))  # change the future
    b = run({**c, "R": full[:T].copy()})
    d = run(cc1)
    assert np.array_equal(a.target, b.target) and np.array_equal(a.target, d.target) and a.rules == b.rules
    assert all(np.array_equal(x, y) for x, y in zip(snap, (cc1["w_cur"], cc1["R"], cc1["prop"], cc1["prices"])))


@settings(max_examples=N_EX, **CI)
@given(
    cases(force_var=True),
    st.sampled_from(["weights", "prices", "equity", "hwm", "proposal", "returns", "ref", "cap", "dd_limit"]),
    st.sampled_from([float("nan"), float("inf"), float("-inf"), -1.0, 0.0]),
    st.integers(0, 4),
)
def test_p6_malformed_inputs_rejected(c, field, bad, idx):
    n = c["n"]
    i = idx % n
    st_ = state_of(c)
    lim, prop = c["limits"], c["prop"].copy()
    expect_reject = True
    if field == "weights":
        w = c["w_cur"].copy()
        w[i] = bad if not (bad == 0.0 or bad == -1.0) else float("nan")
        st_ = G.AccountState(w, c["equity"], c["hwm"], c["prices"], c["ref"], c["R"])
    elif field == "prices":
        p = c["prices"].copy()
        p[i] = bad
        st_ = G.AccountState(c["w_cur"], c["equity"], c["hwm"], p, c["ref"], c["R"])
    elif field in ("equity", "hwm"):
        st_ = G.AccountState(
            c["w_cur"],
            bad if field == "equity" else c["equity"],
            bad if field == "hwm" else c["hwm"],
            c["prices"],
            c["ref"],
            c["R"],
        )
    elif field == "proposal":
        prop[i] = bad if not (bad == 0.0 or bad == -1.0) else float("nan")
    elif field == "returns":
        R = c["R"].copy()
        R[-1, i] = bad if bad != 0.0 else -1.0
        st_ = G.AccountState(c["w_cur"], c["equity"], c["hwm"], c["prices"], c["ref"], R)
    elif field == "ref":
        r_ = c["ref"].copy()
        r_[i] = bad
        st_ = G.AccountState(c["w_cur"], c["equity"], c["hwm"], c["prices"], r_, c["R"])
    elif field == "cap":
        lim = G.Limits(**{**lim.__dict__, "max_weight": float("nan") if not math.isfinite(bad) or bad == 0.0 else bad})
        expect_reject = not (bad == 0.0 and False) and (not math.isfinite(bad) or bad < 0)
        if bad == 0.0:
            expect_reject = False
    else:
        lim = G.Limits(**{**lim.__dict__, "dd_limit": bad})
        expect_reject = not (0.0 < bad <= 1.0)
    r = G.gate(st_, lim, prop)
    if expect_reject:
        assert not r.accepted and r.target is None and r.reasons and r.kind == "invalid"
    if r.accepted:
        assert np.isfinite(r.target).all()
    else:
        assert r.target is None


# ------------------------------------------------------------------------------------------------ mutation testing
def hypothesis_catches(mutation: str, max_examples: int = N_MUT) -> bool:
    """True iff the property tests (P1-P4, P7 on the mutated gate) find a counterexample within ``max_examples`` examples."""

    @settings(max_examples=max_examples, phases=[Phase.generate], **CI)
    @given(cases())
    def inner(c):
        check_case(c, mutation)

    try:
        inner()
    except AssertionError:
        return True
    return False


@pytest.mark.parametrize("mutation", G.MUTATIONS)
def test_hypothesis_catches_every_mutant(mutation):
    assert hypothesis_catches(mutation), f"property tests did NOT catch mutant {mutation}"


def test_unmutated_gate_survives_same_hunt():
    assert not hypothesis_catches(None)


# ------------------------------------------------------------------------------------------------ known answers
def S0(w=(0, 0, 0), eq=1.0, hwm=1.0, **kw):
    n = len(w)
    return G.AccountState(np.array(w, float), eq, hwm, np.ones(n) * 10, kw.get("ref"), kw.get("R"))


def test_known_answer_clips():
    lim = G.Limits(max_weight=0.5, gross_cap=1.2, net_cap=1.0, leverage_cap=2.0, allow_short=True)
    r = G.gate(S0(), lim, [2.0, -2.0, 0.25])  # per-asset -> [.5,-.5,.25]; gross 1.25>1.2 -> *0.96
    assert np.allclose(r.target, np.array([0.5, -0.5, 0.25]) * 1.2 / 1.25) and r.kind == "clipped"
    assert r.rules["per_asset"] == "clipped" and r.rules["gross"] == "clipped" and not r.violations_remaining
    # shorts banned
    r = G.gate(S0(), G.Limits(max_weight=1.0, gross_cap=1.0), [-0.3, 0.4, 0.2])
    assert np.allclose(r.target, [0, 0.4, 0.2]) and r.rules["short"] == "clipped"
    # cash floor 20%: net must be <= 0.8 ; long-only book of 1.0 scaled to 0.8
    r = G.gate(S0(), G.Limits(max_weight=1.0, gross_cap=1.0, net_cap=1.0, cash_floor=0.2), [0.5, 0.5, 0.0])
    assert np.isclose(r.target.sum(), 0.8) and r.rules["cash_floor"] == "clipped"
    # margin allowed: the cash floor may go negative
    r = G.gate(
        S0(),
        G.Limits(max_weight=2.0, gross_cap=2.0, net_cap=2.0, leverage_cap=2.0, cash_floor=-1.0, allow_margin=True),
        [1.0, 1.0, 0.0],
    )
    assert np.allclose(r.target, [1, 1, 0]) and r.kind == "pass"
    r = G.gate(
        S0(), G.Limits(max_weight=2.0, gross_cap=2.0, net_cap=2.0, leverage_cap=2.0, cash_floor=-1.0), [1.0, 1.0, 0.0]
    )  # no margin
    assert np.isclose(r.target.sum(), 1.0)


def test_known_answer_breaker():
    lim = G.Limits(max_weight=1.0, gross_cap=1.0, dd_limit=0.1)
    r = G.gate(S0([0.3, 0.2, 0.0], eq=0.8, hwm=1.0), lim, [0.6, 0.0, 0.3])  # dd 20% > 10%: only reductions
    assert r.breaker_active and np.allclose(r.target, [0.3, 0.0, 0.0])
    r = G.gate(
        S0([0.3, 0.2, 0.0], eq=0.8, hwm=1.0),
        G.Limits(max_weight=1.0, gross_cap=1.0, dd_limit=0.1, breaker_derisk=0.5),
        [0.3, 0.2, 0.0],
    )
    assert np.allclose(r.target, [0.15, 0.1, 0.0])  # forced de-risking
    r = G.gate(S0([0.3, 0.2, 0.0], eq=0.95, hwm=1.0), lim, [0.6, 0.0, 0.3])  # dd 5%: normal
    assert not r.breaker_active and np.allclose(r.target, [0.6, 0.0, 0.3])


def test_var_known_answers_and_exact_anchor_scaling():
    rng = np.random.default_rng(7)
    R = rng.normal(0.0, 0.01, (400, 2))
    w = np.array([0.5, 0.4])
    for m in G.VAR_METHODS:
        r1 = G.portfolio_risk(R, w, m, 0.975)
        assert np.isclose(G.portfolio_risk(R, 3 * w, m, 0.975), 3 * r1, rtol=1e-9)  # homogeneity
    # Gaussian closed form: sigma_w * z (zero mean case approximated by the sample moments)
    S_ = np.cov(R.T)
    z = norm.ppf(0.99)
    assert np.isclose(G.portfolio_risk(R, w, "param_var", 0.99), z * math.sqrt(w @ S_ @ w) - w @ R.mean(0))
    # empirical VaR on a hand-checkable sample: losses 0..99 per mille, p=0.95 -> 'higher' index ceil(99*.95)=95 -> 0.095
    R1 = -np.arange(100)[:, None] / 1000.0
    assert np.isclose(G.portfolio_risk(R1, np.array([1.0]), "hist_var", 0.95), 0.095)
    assert np.isclose(
        G.portfolio_risk(R1, np.array([1.0]), "hist_es", 0.95), np.mean([0.095, 0.096, 0.097, 0.098, 0.099])
    )
    # anchor too risky -> scaled EXACTLY to the limit
    lim = G.Limits(max_weight=1.0, gross_cap=1.0, var_limit=0.01, var_method="param_es", var_p=0.975, var_min_obs=60)
    st_ = G.AccountState(w, 1.0, 1.0, [1, 1], None, R)
    r = G.gate(st_, lim, w)
    assert r.beta < 1 and np.isclose(r.risk_after, 0.01, rtol=1e-6) and np.allclose(r.target, w * r.beta)


def test_var_bisection_tolerance_vs_root():
    rng = np.random.default_rng(3)
    R = rng.normal(0.0, 0.01, (250, 3))  # = the default var_window, so the gate sees all rows
    cur = np.array([0.1, 0.1, 0.1])
    prop = np.array([0.4, 0.3, 0.3])
    for tol in (1e-3, 1e-6):
        lim = G.Limits(max_weight=1.0, gross_cap=1.0, var_limit=0.01, var_method="param_es", var_p=0.975, alpha_tol=tol)
        st_ = G.AccountState(cur, 1.0, 1.0, [1, 1, 1], None, R)
        r = G.gate(st_, lim, prop)
        f = lambda a: G.portfolio_risk(R, cur + a * (prop - cur), "param_es", 0.975) - 0.01  # noqa: E731
        a_star = optimize.brentq(f, 0.0, 1.0, xtol=1e-14)
        assert 0 < r.alpha <= a_star + 1e-12 and a_star - r.alpha <= tol  # conservative and within the stated tolerance
        assert r.risk_after <= 0.01 * (1 + 1e-9)


def test_fat_finger_collar_and_orders():
    lim = G.Limits(max_weight=1.0, gross_cap=1.0, max_order_frac=0.3, price_collar=0.1)
    st_ = G.AccountState([0.2, 0.0], 1.0, 1.0, [10.0, 10.0], [10.0, 10.0])
    r = G.gate(st_, lim, [0.9, 0.0])
    assert r.kind == "hold" and np.allclose(r.target, [0.2, 0.0]) and r.rules["order_size"] == "rejected"
    r = G.gate(st_, lim, [0.4, 0.0])
    assert r.kind == "pass"
    bad_tick = G.AccountState([0.2, 0.0], 1.0, 1.0, [10.0, 13.0], [10.0, 10.0])
    r = G.gate(bad_tick, lim, [0.3, 0.0])
    assert r.kind == "hold" and r.rules["price_collar"] == "rejected"
    # single order interface
    st_ = G.AccountState([0.2, 0.0], 100.0, 100.0, [10.0, 10.0], [10.0, 10.0])
    r = G.gate_order(st_, lim, 0, 4.0, limit_price=10.2)  # 4 shares * 10 / 100 = 0.4 of equity
    assert r.kind == "pass" and np.isclose(r.target[0], 0.4)
    r = G.gate_order(st_, lim, 0, 4.0, limit_price=15.0)
    assert r.kind == "hold" and r.rules["price_collar"] == "rejected"
    assert not G.gate_order(st_, lim, 0, float("nan")).accepted and not G.gate_order(st_, lim, 7, 1.0).accepted


def test_shares_roundtrip_and_malformed_state():
    s = G.state_from_shares([10, 5], [10.0, 20.0], cash=800.0, hwm=1100.0)
    assert np.isclose(s.equity, 1000.0) and np.allclose(s.weights, [0.1, 0.1])
    assert np.allclose(G.shares_from_weights(s.weights, s.equity, s.prices), [10, 5])
    bad = G.state_from_shares([10, 5], [10.0, -20.0], cash=800.0, hwm=1100.0)
    r = G.gate(bad, G.Limits(), [0.1, 0.1])
    assert not r.accepted and r.target is None and r.reasons
    bad = G.state_from_shares([10, float("nan")], [10.0, 20.0], cash=800.0, hwm=1100.0)
    assert not G.gate(bad, G.Limits(), [0.1, 0.1]).accepted
    assert not G.gate(S0(), G.Limits(var_limit=0.05), [0, 0, 0]).accepted  # returns required
    assert not G.gate(S0(), G.Limits(cash_floor=2.0), [0, 0, 0]).accepted  # infeasible limit
    assert not G.gate(S0(), G.Limits(), [0, 0]).accepted  # shape mismatch
    assert not G.gate(S0(), G.Limits(), "abc").accepted


def test_extreme_magnitudes_do_not_overflow():
    lim = G.Limits(max_weight=1.0, gross_cap=1.0, allow_short=True, net_cap=1.0)
    r = G.gate(S0(), lim, [1e308, -1e308, 1e308])
    assert r.accepted and np.isfinite(r.target).all() and not r.violations_remaining
    assert not G.gate(S0(), lim, [1e308, float("inf"), 0]).accepted


# ------------------------------------------------------------------------------------------------ Z3
def test_z3_core_proved_n3_fast_properties():
    for k in S.PROPERTIES:
        if k == "IDEMPOT":
            continue  # direct nested proof takes ~40 s: covered by the benchmark / slow test
        r = S.check(3, k, None, timeout_ms=60000)
        assert r["result"] == "proved", (k, r)


@pytest.mark.slow
def test_z3_idempotence_direct_n2():
    assert S.check(2, "IDEMPOT", None, timeout_ms=120000)["result"] == "proved"


@pytest.mark.parametrize("mutation", S.MUTATIONS)
def test_z3_finds_counterexample_for_every_mutant(mutation):
    res = S.prove_all(2, mutation, 30000, direct_idempotence=False)
    assert any(r["result"] == "counterexample" for r in res), (mutation, [(r["property"], r["result"]) for r in res])
    assert not any(r["result"] == "unknown" and r["property"] != "IDEMPOT" for r in res)


def test_gate_python_matches_z3_model_semantics():
    """Replay: on random inputs (tolerance-free regime) the Python clip equals the model's output evaluated exactly (rationals)."""
    import z3

    mdl = S.Model(3)
    rng = np.random.default_rng(11)
    for _ in range(25):
        p = rng.normal(0, 1.2, 3)
        caps = rng.uniform(0.2, 1.0, 3)
        Gm, Nm, f = float(rng.uniform(0.3, 2)), float(rng.uniform(0.2, 1.5)), float(rng.uniform(-0.5, 0.9))
        a = rng.normal(0, 0.5, 3)
        dd, lim = float(rng.uniform(0, 0.4)), 0.2
        short = bool(rng.integers(0, 2))
        subst = [(mdl.p[i], z3.RealVal(float(p[i]))) for i in range(3)] + [
            (mdl.a[i], z3.RealVal(float(a[i]))) for i in range(3)
        ]
        subst += [(mdl.m[i], z3.RealVal(float(caps[i]))) for i in range(3)]
        subst += [
            (mdl.G, z3.RealVal(Gm)),
            (mdl.N, z3.RealVal(Nm)),
            (mdl.f, z3.RealVal(f)),
            (mdl.dd, z3.RealVal(dd)),
            (mdl.lim, z3.RealVal(lim)),
            (mdl.short, z3.BoolVal(short)),
        ]
        z = [float(z3.simplify(z3.substitute(o, *subst)).as_fraction()) for o in mdl.core(mdl.p)]
        q = np.minimum(np.maximum(p, np.minimum(0, a)), np.maximum(0, a)) if dd > lim else p
        U = min(Nm, 1 - f)
        w, _ = G.clip_linear(q, caps, short, Gm, Nm, U)
        assert np.allclose(w, z, rtol=1e-9, atol=1e-9), (w, z)


# ------------------------------------------------------------------------------------------------ backtest causality
def test_gated_backtest_prefix_invariance_and_invariants():
    from benchmarks.phase5_risk_gate import gated_backtest, momentum_rule

    rng = np.random.default_rng(5)
    import pandas as pd

    T = 420
    R = pd.DataFrame(rng.standard_t(4, (T, 3)) * 0.01, columns=list("abc"))
    lim = G.Limits(
        max_weight=0.6,
        gross_cap=1.5,
        net_cap=1.0,
        leverage_cap=1.5,
        allow_short=True,
        dd_limit=0.08,
        var_limit=0.03,
        var_method="hist_es",
        var_p=0.95,
        var_min_obs=40,
        var_window=120,
    )
    full = gated_backtest(R, momentum_rule(40, 3.0), lim, cost_bps=5.0, rf=0.0)
    part = gated_backtest(R.iloc[:300], momentum_rule(40, 3.0), lim, cost_bps=5.0, rf=0.0)
    assert np.allclose(full["weights"][:300], part["weights"], atol=1e-12)  # no look-ahead through the gate
    assert full["n_violations"] == 0 and full["n_failsafe"] == 0
