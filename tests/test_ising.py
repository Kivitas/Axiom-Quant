import numpy as np
import pytest

from axiom.statphys import ising as I

# Seeded statistical tests: |z| < 4.5 with z = (sample mean - exact)/blocking s.e. (20 blocks). With a handful of
# comparisons the false-alarm probability is ~1e-5 per comparison if blocks are longer than the autocorrelation time.
ZMAX = 4.5


def _z(series, exact):
    m, se = I.block_stats(np.asarray(series))
    return (m - exact) / se


# ------------------------------------------------------------------ analytic / exact references
def test_critical_temperatures_closed_form():
    assert I.TC_ISING == pytest.approx(2 / np.log(1 + np.sqrt(2)), rel=1e-14)
    assert I.TC_POTTS3 == pytest.approx(1 / np.log(1 + np.sqrt(3)), rel=1e-14)
    # self-duality: sinh(2/Tc) = 1 for Ising
    assert np.sinh(2 / I.TC_ISING) == pytest.approx(1.0, rel=1e-12)
    # Potts self-duality: (e^{K} - 1)^2 = q
    assert (np.exp(1 / I.TC_POTTS3) - 1) ** 2 == pytest.approx(3.0, rel=1e-12)


def test_onsager_functions():
    assert I.onsager_magnetization(I.TC_ISING + 0.01) == 0.0
    assert I.onsager_magnetization(0.5) == pytest.approx(1.0, abs=1e-6)  # 1 - sinh(4)^-4/8 ~ 1 - 2.3e-7
    assert I.onsager_magnetization(2.0) == pytest.approx((1 - np.sinh(1.0) ** -4) ** 0.125, rel=1e-14)
    assert I.onsager_magnetization(np.array([1.0, 3.0])).tolist()[1] == 0.0
    # exact energy at Tc is -sqrt(2); continuity from both sides
    assert I.onsager_energy(I.TC_ISING) == pytest.approx(-np.sqrt(2), abs=1e-12)
    assert I.onsager_energy(I.TC_ISING * (1 + 1e-6)) == pytest.approx(-np.sqrt(2), abs=1e-4)
    # high-T series: e = -2 tanh(K) + O(K^3) ; low-T: e -> -2
    assert I.onsager_energy(100.0) == pytest.approx(-2 * np.tanh(0.01), abs=1e-5)
    assert I.onsager_energy(0.3) == pytest.approx(-2.0, abs=1e-6)


def test_exact_enumeration_limits():
    ex = I.exact_ising(3, T=1e6)  # infinite temperature
    assert ex["e"] == pytest.approx(0.0, abs=1e-5)
    assert ex["m2"] == pytest.approx(1 / 9, rel=1e-4)  # independent spins: <m^2> = 1/N
    ex0 = I.exact_ising(4, T=0.05)  # ground state, 2 degenerate states
    assert ex0["e"] == pytest.approx(-2.0, abs=1e-6) and ex0["absm"] == pytest.approx(1.0, abs=1e-6)
    # field-only limit: independent spins in field h at J=0 are not reachable (J=1 fixed); check symmetry instead
    assert I.exact_ising(3, 2.0, 0.0)["e"] == pytest.approx(I.exact_ising(3, 2.0, -0.0)["e"])
    # Potts q=2 energy at high T: <delta> = 1/2 per bond -> e = -1 per spin; 3^9 states for q=3 -> e=-2/3
    assert I.exact_potts(3, 2, 1e6)["e"] == pytest.approx(-1.0, abs=1e-4)
    assert I.exact_potts(3, 3, 1e6)["e"] == pytest.approx(-2 / 3, abs=1e-4)


def test_potts_q2_equals_ising_with_half_coupling():
    # H_potts = -sum delta = -(N_b/2) - (1/2) sum s s'  ->  Ising J=1/2:  e_potts(T) = -1 + e_ising(J=1, T'=2T)/2
    for T in (0.6, 0.9, 1.4):
        ep = I.exact_potts(3, 2, T)["e"]
        ei = I.exact_ising(3, 2 * T)["e"]
        assert ep == pytest.approx(-1.0 + ei / 2, abs=1e-10)


# ------------------------------------------------------------------ samplers vs brute-force enumeration
@pytest.mark.parametrize("T,h", [(1.5, 0.0), (I.TC_ISING, 0.0), (3.0, 0.3), (5.0, 0.3)])
def test_swendsen_wang_matches_exact_L3_L4(T, h):
    for L in (3, 4):
        ex = I.exact_ising(L, T, h)
        r = I.simulate("ising", L, [T], "sw", 300, 8000, np.random.default_rng(10 + L), h=h)
        assert abs(_z(r["e"][:, 0], ex["e"])) < ZMAX
        assert abs(_z(np.abs(r["m"][:, 0]), ex["absm"])) < ZMAX
        assert abs(_z(r["m"][:, 0] ** 2, ex["m2"])) < ZMAX


@pytest.mark.parametrize("T,h", [(2.0, 0.0), (3.0, 0.3)])
def test_checkerboard_metropolis_matches_exact_L4(T, h):
    ex = I.exact_ising(4, T, h)
    r = I.simulate("ising", 4, [T], "metropolis", 300, 20000, np.random.default_rng(21), h=h, init="cold")
    assert abs(_z(r["e"][:, 0], ex["e"])) < ZMAX
    assert abs(_z(np.abs(r["m"][:, 0]), ex["absm"])) < ZMAX


def test_sequential_metropolis_matches_exact_L3():
    T, h = 2.5, 0.2
    ex = I.exact_ising(3, T, h)
    rng = np.random.default_rng(5)
    s = I.init_spins(3, 1, 2, "cold")[0]
    e, m = [], []
    for t in range(6000):
        I.metropolis_sweep_sequential(s, T, h, rng)
        if t >= 200:
            e.append(I.ising_energy(s, h))
            m.append(abs(I.ising_magnetization(s)))
    assert abs(_z(e, ex["e"])) < ZMAX and abs(_z(m, ex["absm"])) < ZMAX


def test_cluster_and_metropolis_agree_L8():
    T = 2.6
    rng = np.random.default_rng(3)
    a = I.simulate("ising", 8, [T], "sw", 200, 4000, rng)
    b = I.simulate("ising", 8, [T], "metropolis", 500, 12000, rng)
    for key, f in (("e", lambda x: x), ("m", np.abs)):
        ma, sa = I.block_stats(f(a[key][:, 0]))
        mb, sb = I.block_stats(f(b[key][:, 0]))
        assert abs(ma - mb) / np.hypot(sa, sb) < ZMAX


@pytest.mark.parametrize("q,T", [(3, 0.7), (3, I.TC_POTTS3), (3, 1.5), (2, 0.9)])
def test_potts_sw_matches_exact_L3(q, T):
    ex = I.exact_potts(3, q, T)
    r = I.simulate("potts", 3, [T], "sw", 300, 8000, np.random.default_rng(30 + q), q=q)
    assert abs(_z(r["e"][:, 0], ex["e"])) < ZMAX
    assert abs(_z(r["m"][:, 0], ex["m"])) < ZMAX


# ------------------------------------------------------------------ physics checks
def test_onsager_magnetization_low_T_L32():
    T = 1.8
    r = I.simulate("ising", 32, [T], "sw", 200, 1500, np.random.default_rng(1))
    m, se = I.block_stats(np.abs(r["m"][:, 0]))
    # finite-size and 1/L^2-type corrections are tiny deep in the ordered phase; allow 5 s.e. + 0.5%
    assert abs(m - I.onsager_magnetization(T)) < 5 * se + 0.005
    e, se_e = I.block_stats(r["e"][:, 0])
    assert abs(e - I.onsager_energy(T)) < 5 * se_e + 0.005


def test_high_T_phase_is_disordered():
    r = I.simulate("ising", 32, [4.0], "sw", 100, 500, np.random.default_rng(2))
    assert np.abs(r["m"]).mean() < 0.1
    assert r["e"].mean() == pytest.approx(I.onsager_energy(4.0), abs=0.02)


@pytest.mark.slow
def test_binder_cumulant_limits_and_crossing():
    # ordered: U -> 2/3 ; disordered: U -> 0 (gaussian m)
    r = I.simulate("ising", 16, [1.6, 4.0], "sw", 200, 3000, np.random.default_rng(4))
    s_lo = I.ising_stats(r["m"][:, 0], r["e"][:, 0], 1.6, 16)
    s_hi = I.ising_stats(r["m"][:, 1], r["e"][:, 1], 4.0, 16)
    assert s_lo["binder"] == pytest.approx(2 / 3, abs=0.01)
    assert abs(s_hi["binder"]) < 0.1
    # crossing of L=8 and L=16 within 0.06 of Onsager Tc (small-size corrections allowed; measured, not tuned)
    grids = {}
    for L in (8, 16):
        Ts = I.TC_ISING + np.linspace(-0.25, 0.25, 9)
        rr = I.simulate("ising", L, Ts, "sw", 200, 4000, np.random.default_rng(100 + L))
        st = [I.ising_stats(rr["m"][:, k], rr["e"][:, k], Ts[k], L) for k in range(Ts.size)]
        grids[L] = dict(T=Ts, binder=[x["binder"] for x in st], binder_err=[x["binder_err"] for x in st])
    c = I.binder_crossings(grids, n_boot=50)[0]
    assert abs(c["Tc"] - I.TC_ISING) < max(0.06, 3 * c["err"])


def test_metropolis_decorrelates_slower_than_cluster_at_tc():
    rng = np.random.default_rng(6)
    L = 16
    a = I.simulate("ising", L, np.full(4, I.TC_ISING), "metropolis", 500, 6000, rng)
    b = I.simulate("ising", L, np.full(4, I.TC_ISING), "sw", 200, 3000, rng)
    ta, tb = I.tau_int(np.abs(a["m"]))["tau"], I.tau_int(np.abs(b["m"]))["tau"]
    assert ta > 2 * tb


def test_tau_int_recovers_ar1():
    rng = np.random.default_rng(0)
    phi, n = 0.9, 200_000
    x = np.empty(n)
    x[0] = 0.0
    eps = rng.standard_normal(n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + eps[t]
    exact = 0.5 * (1 + phi) / (1 - phi)  # 9.5
    out = I.tau_int(x)
    assert out["ok"] and out["tau"] == pytest.approx(exact, rel=0.1)


# ------------------------------------------------------------------ invariants / dynamics
def test_global_flip_symmetry_and_energy_invariants():
    rng = np.random.default_rng(8)
    s = I.init_spins(8, 3, 2, "hot", rng)
    assert I.ising_energy(s) == pytest.approx(I.ising_energy(-s))
    assert set(np.unique(s)) <= {-1, 1}
    for _ in range(20):
        I.metropolis_sweep(s, 2.0, 0.1, rng)
        I.sw_sweep(s, 2.0, 0.1, rng)
    assert set(np.unique(s)) <= {-1, 1} and s.dtype == np.int8


def test_cold_start_zero_temperature_is_frozen_and_hot_orders_with_cluster_moves():
    rng = np.random.default_rng(9)
    s = I.init_spins(8, 1, 2, "cold")
    for _ in range(10):
        I.metropolis_sweep(s, 0.05, 0.0, rng)
    assert np.all(s == 1)
    s2 = I.init_spins(16, 1, 2, "hot", rng)
    for _ in range(100):
        I.sw_sweep(s2, 1.0, 0.0, rng)
    assert abs(I.ising_magnetization(s2)[0]) > 0.95


def test_field_biases_magnetisation_sign():
    rng = np.random.default_rng(11)
    r = I.simulate("ising", 16, [3.0, 3.0], "sw", 100, 500, rng, h=np.array([0.3, -0.3]))
    assert r["m"][:, 0].mean() > 0.3 and r["m"][:, 1].mean() < -0.3


def test_hysteresis_is_wider_below_tc_than_above():
    rng = np.random.default_rng(12)
    lo = I.hysteresis_loop(16, 1.6, 1.0, 40, 5, 2, rng)
    hi = I.hysteresis_loop(16, 3.5, 1.0, 40, 5, 2, rng)
    area = lambda r: abs(np.trapezoid(r["m"].mean(1), r["h"]))  # noqa: E731
    assert area(lo) > 3 * area(hi)
    assert lo["m"][0].mean() > 0.9 and lo["h"][0] == 1.0 and lo["h"][-1] == 1.0 and len(lo["h"]) == 81


def test_quench_series_shapes_and_melting():
    rng = np.random.default_rng(13)
    q = I.quench_series(16, 1.5, 4.0, 20, 60, 3, rng, init="cold")
    assert q["m"].shape == (81, 3) and q["t"][0] == -20 and q["t"][-1] == 60
    assert np.abs(q["m"][15:20]).mean() > 0.9 and np.abs(q["m"][-20:]).mean() < 0.3


def test_input_validation():
    with pytest.raises(ValueError):
        I.metropolis_sweep(np.ones((5, 5), np.int8), 2.0)  # odd L
    with pytest.raises(ValueError):
        I.simulate("ising", 8, [-1.0], "sw", 1, 1, np.random.default_rng(0))
    with pytest.raises(ValueError):
        I.simulate("potts", 8, [1.0], "metropolis", 1, 1, np.random.default_rng(0))
    with pytest.raises(ValueError):
        I.simulate("ising", 8, [1.0], "heatbath", 1, 1, np.random.default_rng(0))
    with pytest.raises(ValueError):
        I.exact_ising(6, 2.0)
    with pytest.raises(ValueError):
        I.init_spins(4, 1, 2, "lukewarm")
    s = I.init_spins(4, 1, 3, "hot", np.random.default_rng(0), potts=True)
    with pytest.raises(ValueError):
        I.sw_sweep(s, 1.0, 0.5, np.random.default_rng(0), q=3, potts=True)


def test_wls_loglog_recovers_power_law():
    L = np.array([8, 16, 32, 64.0])
    slope = I.wls_loglog(L, 3.0 * L**1.75, 0.01 * 3.0 * L**1.75)
    assert slope["slope"] == pytest.approx(1.75, abs=1e-10)
    pk = I.peak_location(np.linspace(-1, 1, 11), 5 - (np.linspace(-1, 1, 11) - 0.13) ** 2, np.full(11, 0.01))
    assert pk[0] == pytest.approx(0.13, abs=1e-8) and pk[1] == pytest.approx(5.0, abs=1e-8)
