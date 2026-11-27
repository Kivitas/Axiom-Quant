"""Simulation Lab pack: ``option_payoff`` (axiom/app/simlab_options.py).

Known answers built here from first principles: closed-form payoff algebra and breakevens, brute-force grids, finite-difference Greeks,
put-call parity of the aggregated position, Monte Carlo against closed forms with standard-error tolerances, and an independent
replay of the seeded random draws.  Inputs are typed TEST parameters, never data.  ``axiom.app.analyses`` is imported first (it
discovers the analysis packs; the simulator pack is discovered from ``axiom.app.simlab``).
"""

from __future__ import annotations

import json
import math
import pathlib
import subprocess
import sys

import numpy as np
import pytest
from fastapi.testclient import TestClient

from axiom.app import (
    analyses,  # noqa: F401  first: registry discovery order
    simlab,
)
from axiom.app import simlab_options as so
from axiom.app.server import create_app
from axiom.app.simlab import BANNER_PURE, SIMULATORS, WATERMARK, run_simulation, validate_params
from axiom.app.state import AppState, InvalidInputError

SID = "option_payoff"


def n_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bs_ref(S, K, T, r, q, sig, cp):
    d1 = (math.log(S / K) + (r - q + 0.5 * sig * sig) * T) / (sig * math.sqrt(T))
    d2 = d1 - sig * math.sqrt(T)
    if cp > 0:
        return S * math.exp(-q * T) * n_cdf(d1) - K * math.exp(-r * T) * n_cdf(d2)
    return K * math.exp(-r * T) * n_cdf(-d2) - S * math.exp(-q * T) * n_cdf(-d1)


def sim(params=None, seed=1):
    return run_simulation(AppState(), {"simulator": SID, "params": params or {}, "seed": seed})


def tab(out, start):
    hits = [t for t in out["result"]["tables"] if t["title"].startswith(start)]
    assert len(hits) == 1, [t["title"] for t in out["result"]["tables"]]
    return hits[0]


def kv(t):
    return {r[0]: r[1] for r in t["rows"]}


def ser(out, start):
    hits = [s for s in out["result"]["series"] if s["title"].startswith(start)]
    assert len(hits) == 1, [s["title"] for s in out["result"]["series"]]
    return hits[0]


def pay(legs, S, mult=1.0):
    """Independent loop implementation of the net expiry P&L."""
    tot = 0.0
    for kind, K, q, pr in legs:
        intrinsic = max(S - K, 0.0) if kind == "call" else max(K - S, 0.0)
        tot += q * (intrinsic - pr)
    return mult * tot


def legs_text(legs):
    return "; ".join(f"{k},{K:.12g},{q:.12g},{p:.12g}" for k, K, q, p in legs)


# ---------------------------------------------------------------------------------------------- registration / labelling
def test_simulator_is_discovered_through_the_simlab_registry_in_a_fresh_interpreter():
    code = ("import axiom.app.analyses; import axiom.app.simlab as s; "
            "assert 'option_payoff' in s.SIMULATORS and not s.SIMULATORS['option_payoff'].needs_dataset; print('ok')")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr


def test_registered_meta_is_json_and_defaults_validate():
    s = SIMULATORS[SID]
    assert s is next(x for x in so.SIMULATORS_EXT if x.id == SID)
    m = s.meta()
    json.dumps(m)
    assert m["needs_dataset"] is False and m["accepts_dataset"] is False
    validate_params(s.params, {})
    assert "typed parameters only" in s.description and "not a forecast" in s.description


def test_response_carries_the_standard_watermark_banner_and_simulation_provenance():
    out = sim({"legs": "call,100,1,5"}, seed=7)
    assert out["watermark"] == WATERMARK == "SIMULATION - not market data"
    assert out["banner"] == BANNER_PURE and out["result"]["watermark"] == WATERMARK and out["result"]["kind"] == "simulation"
    prov = out["provenance"]
    assert len(prov) == 1 and prov[0]["kind"] == "simulation" and prov[0]["simulator"] == SID
    assert prov[0]["on_real_data"] is False and prov[0]["seed"] == 7 and prov[0]["params"]["seed"] == 7
    assert prov[0]["watermark"] == WATERMARK and prov[0]["params"]["legs"] == "call,100,1,5"
    json.dumps(out)


def test_runs_on_typed_parameters_only_and_never_touches_the_dataset_store():
    st = AppState()
    with pytest.raises(InvalidInputError, match="typed parameters only"):
        run_simulation(st, {"simulator": SID, "params": {}, "seed": 1, "dataset_id": "ds_x"})
    run_simulation(st, {"simulator": SID, "params": {}, "seed": 1})
    assert st.datasets.list() == []
    src = pathlib.Path(so.__file__).read_text()
    assert "add_upload" not in src and "DatasetStore" not in src and "add_provider_result" not in src


def test_http_endpoint_end_to_end():
    c = TestClient(create_app())
    listing = {s["id"]: s for s in c.get("/api/simlab/simulators").json()}
    assert SID in listing and listing[SID]["needs_dataset"] is False
    r = c.post("/api/simlab/run", json={"simulator": SID, "params": {"legs": "put,95,1,2.0", "n_paths": 500}, "seed": 3})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["watermark"] == WATERMARK and j["banner"] == BANNER_PURE and j["result"]["tables"]
    bad = c.post("/api/simlab/run", json={"simulator": SID, "params": {"legs": "call,100,0,5"}, "seed": 3})
    assert bad.status_code in (400, 422) and "qty" in json.dumps(bad.json())


# ---------------------------------------------------------------------------------------------- leg parsing
def test_parse_legs_and_validation_messages():
    assert so.parse_legs("call,100,1,4.5; P, 95, -2, 1") == [(1, 100.0, 1.0, 4.5), (-1, 95.0, -2.0, 1.0)]
    for text, msg in [("", "empty"), ("call,100,1", "expected"), ("straddle,100,1,1", "call or put"), ("call,abc,1,1", "numbers"),
                      ("call,-5,1,1", "positive"), ("call,100,0,1", "non-zero"), ("call,100,1,-1", "premium"),
                      ("call,100,nan,1", "finite"), ("; ".join(["call,100,1,1"] * 21), "at most")]:
        with pytest.raises(InvalidInputError, match=msg):
            so.parse_legs(text)
    with pytest.raises(InvalidInputError, match="horizon"):
        sim({"T": 0.5, "horizon": 0.6})
    with pytest.raises(InvalidInputError, match="spot_min_frac"):
        sim({"spot_min_frac": 1.0, "spot_max_frac": 1.0})
    with pytest.raises(InvalidInputError, match="scenario"):
        sim({"scenario": "jump"})


# ---------------------------------------------------------------------------------------------- exact payoff algebra
def exact(legs_t, mult=1.0):
    return so.exact_summary(so.parse_legs(legs_t), mult)


def test_long_straddle_known_answers():
    e = exact("call,100,1,6; put,100,1,4")
    assert e["breakevens"] == pytest.approx([90.0, 110.0], abs=1e-12)
    assert e["max_loss"] == pytest.approx(-10.0) and e["max_gain"] == "unbounded" and e["net_premium"] == pytest.approx(10.0)
    assert e["pnl_at_zero_spot"] == pytest.approx(90.0)  # put pays K at zero spot, minus 10 premium


def test_bull_call_spread_known_answers_and_multiplier():
    e = exact("call,100,1,6; call,110,-1,2", mult=100.0)
    assert e["breakevens"] == pytest.approx([104.0]) and e["max_gain"] == pytest.approx(100 * 6.0) and e["max_loss"] == pytest.approx(-400.0)
    assert e["slope_at_infinity"] == 0.0 and e["net_premium"] == pytest.approx(400.0)


def test_short_strangle_and_protective_put_known_answers():
    e = exact("call,110,-1,2; put,90,-1,3")
    assert e["max_gain"] == pytest.approx(5.0) and e["max_loss"] == "unbounded" and e["net_premium"] == pytest.approx(-5.0)
    assert e["breakevens"] == pytest.approx([85.0, 115.0])
    p = exact("put,100,1,3")
    assert p["breakevens"] == pytest.approx([97.0]) and p["max_loss"] == pytest.approx(-3.0) and p["max_gain"] == pytest.approx(97.0)


def test_butterfly_and_a_flat_zero_position():
    e = exact("call,90,1,12; call,100,-2,6; call,110,1,2")
    assert e["max_gain"] == pytest.approx(10 - 2.0) and e["max_loss"] == pytest.approx(-2.0)
    assert e["breakevens"] == pytest.approx([92.0, 108.0])
    z = exact("call,100,1,5; call,100,-1,5")
    assert z["breakevens"] == [] and z["max_gain"] == 0.0 and z["max_loss"] == 0.0 and z["flat_zero"]
    out = sim({"legs": "call,100,1,5; call,100,-1,5"})
    assert "exactly zero" in tab(out, "Position summary")["note"]


def test_exact_summary_agrees_with_brute_force_on_random_positions():
    rng = np.random.default_rng(11)
    for _ in range(40):
        n = int(rng.integers(1, 5))
        legs = [(("call", "put")[int(rng.integers(2))], float(np.round(rng.uniform(60, 140), 2)),
                 float(rng.choice([-2, -1, 1, 3])), float(np.round(rng.uniform(0, 15), 2))) for _ in range(n)]
        mult = float(rng.choice([1.0, 100.0]))
        e = so.exact_summary(so.parse_legs(legs_text(legs)), mult)
        S = np.linspace(0.0, 400.0, 400001)
        v = np.array([pay(legs, s, mult) for s in S[::200]])  # coarse loop reference for the shape ...
        full = so.payoff(so.parse_legs(legs_text(legs)), S, mult)  # ... and the vectorised value on the dense grid
        assert full[::200] == pytest.approx(v, rel=1e-12, abs=1e-9)  # vectorised payoff equals the loop implementation
        slope = e["slope_at_infinity"]
        if slope > 0:
            assert e["max_gain"] == "unbounded"
        else:
            assert e["max_gain"] == pytest.approx(full.max(), abs=1e-9)
        if slope < 0:
            assert e["max_loss"] == "unbounded"
        else:
            assert e["max_loss"] == pytest.approx(full.min(), abs=1e-9)
        # every sign change on the dense grid is bracketed by a reported breakeven (within one grid step)
        sc = np.flatnonzero(np.sign(full[:-1]) * np.sign(full[1:]) < 0)
        for i in sc:
            assert any(abs(b - S[i]) <= 0.001 + 1e-9 for b in e["breakevens"]), (legs, S[i], e["breakevens"])
        for b in e["breakevens"]:
            assert float(so.payoff(so.parse_legs(legs_text(legs)), b, mult)) == pytest.approx(0.0, abs=1e-8 * max(1.0, mult))


def test_payoff_diagram_series_contains_the_strikes_and_matches_the_loop_payoff():
    legs = [("call", 100.0, 1.0, 6.0), ("put", 95.0, -2.0, 1.5)]
    out = sim({"legs": legs_text(legs), "multiplier": 10.0, "n_grid": 51})
    s = ser(out, "Payoff diagram")
    x = np.array(s["x"])
    assert 100.0 in x and 95.0 in x
    pnl = np.array(s["columns"]["P&L at expiry"])
    assert pnl == pytest.approx([pay(legs, v, 10.0) for v in x], rel=1e-12, abs=1e-9)
    gross = np.array(s["columns"]["payoff at expiry (before premiums)"])
    assert gross == pytest.approx(pnl + 10.0 * (6.0 - 2 * 1.5), rel=1e-12)  # premium shifts the curve by the net premium
    assert s["columns"]["P&L today (model value minus premium)"][0] is not None


# ---------------------------------------------------------------------------------------------- Greeks and horizon
PAR = {"legs": "call,100,2,6; put,95,-1,2.5; call,110,-1,1.0", "S0": 100.0, "sigma": 0.25, "r": 0.03, "q": 0.01, "T": 0.75,
       "horizon": 0.25, "multiplier": 10.0}


def value(legs, S, tau, sigma, r, q, mult):
    return mult * sum(qty * bs_ref(S, K, tau, r, q, sigma, 1 if kind == "call" else -1) for kind, K, qty, _ in legs)


def fd(f, x, h):
    d = lambda hh: (f(x + hh) - f(x - hh)) / (2 * hh)  # noqa: E731
    return (4 * d(h / 2) - d(h)) / 3


def test_aggregated_greeks_match_finite_differences_of_the_position_value():
    legs = [("call", 100.0, 2.0, 6.0), ("put", 95.0, -1.0, 2.5), ("call", 110.0, -1.0, 1.0)]
    out = sim(PAR)
    tau = PAR["T"] - PAR["horizon"]
    x = np.array(ser(out, "Aggregated delta")["x"])
    S0, sg, r, q, m = 100.0, 0.25, 0.03, 0.01, 10.0
    for name, ref in [("delta", lambda s: fd(lambda y: value(legs, y, tau, sg, r, q, m), s, 1e-3 * s)),
                      ("vega", lambda s: fd(lambda y: value(legs, s, tau, y, r, q, m), sg, 1e-3)),
                      ("theta", lambda s: -fd(lambda y: value(legs, s, y, sg, r, q, m), tau, 1e-3)),
                      ("rho", lambda s: fd(lambda y: value(legs, s, tau, sg, y, q, m), r, 1e-4))]:
        col = ser(out, f"Aggregated {name}")["columns"][name]
        for i in (0, len(x) // 3, len(x) // 2, len(x) - 1):
            assert col[i] == pytest.approx(ref(x[i]), rel=1e-6, abs=1e-6), (name, x[i])
    gam = ser(out, "Aggregated gamma")["columns"]["gamma"]
    for i in (5, len(x) // 2, len(x) - 5):
        d2 = lambda hh, s=x[i]: (value(legs, s + hh, tau, sg, r, q, m) - 2 * value(legs, s, tau, sg, r, q, m)  # noqa: E731
                                 + value(legs, s - hh, tau, sg, r, q, m)) / hh**2
        assert gam[i] == pytest.approx((4 * d2(0.25) - d2(0.5)) / 3, rel=1e-6, abs=1e-8)
    g0 = kv(tab(out, "Aggregated Black-Scholes Greeks"))
    assert g0["delta"] == pytest.approx(fd(lambda y: value(legs, y, tau, sg, r, q, m), S0, 0.1), rel=1e-6)
    assert g0["theta per day (theta / 365)"] == pytest.approx(g0["theta"] / 365.0)


def test_long_call_short_put_is_a_forward_delta_exp_minus_qT_zero_gamma_and_vega():
    out = sim({"legs": "call,100,1,0; put,100,-1,0", "r": 0.04, "q": 0.02, "T": 1.0, "sigma": 0.3})
    d = np.array(ser(out, "Aggregated delta")["columns"]["delta"])
    assert d == pytest.approx(math.exp(-0.02), abs=1e-12)  # call delta - put delta = e^{-qT}
    assert np.abs(ser(out, "Aggregated gamma")["columns"]["gamma"]).max() < 1e-12
    assert np.abs(ser(out, "Aggregated vega")["columns"]["vega"]).max() < 1e-9
    x = np.array(ser(out, "Aggregated delta")["x"])
    today = np.array(ser(out, "Payoff diagram")["columns"]["P&L today (model value minus premium)"])
    assert today == pytest.approx(x * math.exp(-0.02) - 100.0 * math.exp(-0.04), abs=1e-10)  # put-call parity


def test_pnl_at_horizon_is_black_scholes_revaluation_and_collapses_to_expiry_when_horizon_equals_T():
    legs = [("call", 100.0, 2.0, 6.0), ("put", 95.0, -1.0, 2.5), ("call", 110.0, -1.0, 1.0)]
    out = sim(PAR)
    s = ser(out, "Payoff diagram")
    key = [k for k in s["columns"] if k.startswith("P&L at horizon")]
    assert len(key) == 1
    x, prem = np.array(s["x"]), 10.0 * sum(q * p for _, _, q, p in legs)
    assert np.array(s["columns"][key[0]]) == pytest.approx([value(legs, v, 0.5, 0.25, 0.03, 0.01, 10.0) - prem for v in x], rel=1e-10, abs=1e-9)
    assert np.array(s["columns"]["P&L today (model value minus premium)"]) == pytest.approx(
        [value(legs, v, 0.75, 0.25, 0.03, 0.01, 10.0) - prem for v in x], rel=1e-10, abs=1e-9)
    end = sim({**PAR, "horizon": PAR["T"]})
    se = ser(end, "Payoff diagram")
    assert not [k for k in se["columns"] if k.startswith("P&L at horizon")]  # horizon = expiry: the expiry curve is the answer
    assert "not defined" in json.dumps(end["result"]["tables"])
    # the value at tau -> 0 converges to the payoff
    L = so.parse_legs(PAR["legs"])
    xs = np.array([80.0, 97.0, 103.0, 120.0])
    assert so.value_now(L, xs, 1e-8, 0.25, 0.03, 0.01, 10.0) == pytest.approx(so.payoff(L, xs, 10.0, net=False), abs=1e-4)
    assert so.value_now(L, xs, 0.0, 0.25, 0.03, 0.01, 10.0) == pytest.approx(so.payoff(L, xs, 10.0, net=False))


# ---------------------------------------------------------------------------------------------- Monte Carlo
MC = {"legs": "call,100,1,6; put,95,-1,2.5", "S0": 100.0, "sigma": 0.3, "r": 0.03, "T": 0.5, "mu": 0.08, "n_paths": 40000}


def test_gbm_monte_carlo_matches_closed_form_within_standard_errors():
    out = sim(MC, seed=5)
    t = kv(tab(out, "Monte Carlo vs closed form"))
    # closed form from scratch: E[(S_T-K)+] = e^{mu T} BS(S0, K, T, r=mu, q=0, sigma) for lognormal S_T with growth rate mu
    cf = 0.0
    for kind, K, q, pr in [("call", 100.0, 1.0, 6.0), ("put", 95.0, -1.0, 2.5)]:
        cf += q * (math.exp(0.08 * 0.5) * bs_ref(100.0, K, 0.5, 0.08, 0.0, 0.3, 1 if kind == "call" else -1) - pr)
    assert t["closed-form mean expiry P&L"] == pytest.approx(cf, rel=1e-12)
    assert abs(t["simulated mean expiry P&L"] - cf) < 4 * t["standard error of the simulated mean"]
    assert abs(t["difference in standard errors"]) < 4
    se_s = 100.0 * 0.3 * math.sqrt(0.5) * math.exp(0.04) / math.sqrt(40000)  # rough sd of S_T / sqrt(n)
    assert abs(t["simulated mean S_T"] - t["closed-form E[S_T] = S0 exp(mu T)"]) < 5 * se_s


def test_monte_carlo_statistics_replicate_an_independent_replay_of_the_seeded_draws():
    n, seed = 6000, 9
    out = sim({**MC, "n_paths": n}, seed=seed)
    rng = np.random.default_rng(seed)
    z1, z2 = rng.standard_normal(n), rng.standard_normal(n)  # S_horizon draw first (unused at horizon 0), then S_T
    ST = 100.0 * np.exp((0.08 - 0.045) * 0.0 + 0.3 * math.sqrt(0.0) * z1)
    ST = ST * np.exp((0.08 - 0.5 * 0.09) * 0.5 + 0.3 * math.sqrt(0.5) * z2)
    pnl = np.array([pay([("call", 100.0, 1.0, 6.0), ("put", 95.0, -1.0, 2.5)], s) for s in ST])
    d = kv(tab(out, "Monte Carlo P&L distribution"))
    assert d["P&L at expiry: mean"] == pytest.approx(pnl.mean(), rel=1e-10)
    assert d["P&L at expiry: standard deviation"] == pytest.approx(pnl.std(ddof=1), rel=1e-10)
    for p in so.PCTS:
        assert d[f"P&L at expiry: p{p}"] == pytest.approx(np.percentile(pnl, float(p)), rel=1e-10, abs=1e-10)
    q5 = np.percentile(pnl, 5.0)
    assert d["P&L at expiry: 5% value-at-risk (loss at the 5th percentile)"] == pytest.approx(-q5)
    assert d["P&L at expiry: 5% expected shortfall (mean loss in the worst 5%)"] == pytest.approx(-pnl[pnl <= q5].mean())
    assert d["P&L at expiry: probability of a profit (P&L > 0)"] == pytest.approx(np.mean(pnl > 0))
    hist = tab(out, "Histogram")["rows"]
    assert sum(r[2] for r in hist) == n and hist[0][0] == pytest.approx(pnl.min()) and hist[-1][1] == pytest.approx(pnl.max())


def test_same_seed_reproduces_and_another_seed_differs():
    a, b, c = sim(MC, seed=4), sim(MC, seed=4), sim(MC, seed=5)
    strip = lambda o: json.dumps(o["result"], sort_keys=True)  # noqa: E731
    assert strip(a) == strip(b) and strip(a) != strip(c)


def test_gbm_horizon_distribution_mean_matches_the_martingale_closed_form():
    # with mu = r and q = 0 the discounted Black-Scholes value is a martingale: E[C(S_h, T-h)] = e^{r h} C(S0, T)
    p = {"legs": "call,100,1,5; call,115,-1,1", "S0": 100.0, "sigma": 0.25, "r": 0.04, "q": 0.0, "mu": 0.04, "T": 1.0, "horizon": 0.4,
         "n_paths": 40000}
    out = sim(p, seed=21)
    d = kv(tab(out, "Monte Carlo P&L at the horizon"))
    cf = sum(q * math.exp(0.04 * 0.4) * bs_ref(100.0, K, 1.0, 0.04, 0.0, 0.25, 1) for K, q in [(100.0, 1.0), (115.0, -1.0)]) - (5.0 - 1.0)
    se = d["P&L at horizon: standard error of mean"]
    assert abs(d["P&L at horizon: mean"] - cf) < 4 * se


def test_long_call_loss_is_bounded_by_the_premium_in_every_scenario():
    for scen in ("gbm", "heston"):
        out = sim({"legs": "call,105,1,3.2", "scenario": scen, "n_paths": 4000, "n_steps": 50}, seed=2)
        d = kv(tab(out, "Monte Carlo P&L distribution"))
        assert d["P&L at expiry: min"] == pytest.approx(-3.2, abs=1e-12)  # some paths end out of the money
        assert d["P&L at expiry: p5"] >= -3.2 - 1e-12 and d["P&L at expiry: max"] > 0
        assert d["P&L at expiry: probability of losing the whole net premium or more"] > 0.3


def test_heston_martingale_and_collapse_to_black_scholes_when_vol_of_vol_vanishes():
    out = sim({"scenario": "heston", "legs": "call,100,1,0", "n_paths": 30000, "n_steps": 100, "mu": 0.03, "T": 1.0}, seed=8)
    m = kv(tab(out, "Heston martingale check"))
    assert abs(m["difference in standard errors"]) < 4  # E[S_T] = S0 e^{mu T} within sampling error
    assert m["Feller condition 2 kappa theta >= xi^2"] is True
    # xi -> 0 with v0 = theta: variance is constant, so the call premium must equal e^{mu T} BS(r = mu, sigma = sqrt(v0))
    p = {"scenario": "heston", "legs": "call,100,1,0", "xi": 1e-4, "v0": 0.04, "theta": 0.04, "rho": 0.0, "mu": 0.05, "T": 1.0,
         "n_paths": 40000, "n_steps": 20}
    out2 = sim(p, seed=12)
    d = kv(tab(out2, "Monte Carlo P&L distribution"))
    cf = math.exp(0.05) * bs_ref(100.0, 100.0, 1.0, 0.05, 0.0, 0.2, 1)
    assert abs(d["P&L at expiry: mean"] - cf) < 4 * d["P&L at expiry: standard error of mean"]
    assert "Heston" in json.dumps(out2["result"]["text"]) and "discretisation" in json.dumps(out2["result"]["text"])


def test_assumptions_are_stated_in_every_output():
    for scen in ("gbm", "heston"):
        txt = " ".join(sim({"scenario": scen, "n_paths": 200}, seed=1)["result"]["text"])
        for must in ("typed by you", "no market data", "European", "flat volatility", "undiscounted", "Premium convention"):
            assert must in txt, (scen, must)


def test_module_is_data_free_and_the_pack_is_found_by_the_registry_only():
    assert simlab.SIMULATORS[SID].fn is so.s_option_payoff
    src = pathlib.Path(so.__file__).read_text()
    assert "read_csv" not in src and "requests" not in src and "httpx" not in src and ".csv" not in src
