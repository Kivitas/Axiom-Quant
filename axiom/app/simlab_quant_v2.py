"""Simulation Lab pack ``quant_v2``: American/exotics, fixed-income rates, SABR smiles, and Heston QE-M.

Auto-discovered by ``axiom.app.simlab`` (exposes ``SIMULATORS_EXT``). Pure simulation only
(``needs_dataset=False``; no references to DatasetStore). Every output carries the Simulation Lab watermark.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from axiom.app.kernel import P, Simulator, kv_block, series_block, table_block
from axiom.app.state import InvalidInputError
from axiom.pricing import american_and_exotics as amex
from axiom.pricing import bs, rates, sabr
from axiom.stochastic import heston
from axiom.stochastic import heston_qe as hqe


def _run_american_exotics(p: dict[str, Any], seed: int, _res=None) -> dict[str, Any]:
    S0 = float(p["S0"])
    K = float(p["K"])
    r = float(p["r"])
    q = float(p["q"])
    sigma = float(p["sigma"])
    T = float(p["T"])
    kind = str(p["kind"])
    n_steps = int(p["n_steps"])
    H = float(p["barrier_H"])
    btype = str(p["barrier_type"])

    eur_tree = amex.crr_price(S0, K, r, sigma, T, n_steps=n_steps, kind=kind, american=False, q=q)
    eur = float(bs.call(S0, K, r, sigma, T) if kind == "call" else bs.put(S0, K, r, sigma, T)) if q == 0.0 else eur_tree
    crr_am = amex.crr_price(S0, K, r, sigma, T, n_steps=n_steps, kind=kind, american=True, q=q)
    baw_am = amex.baw_american(S0, K, r, sigma, T, kind=kind, q=q)
    pde = amex.psor_american(S0, K, r, sigma, T, kind=kind, q=q, nx=120, nt=80)
    bar_val = amex.barrier_price(S0, K, H, r, sigma, T, barrier_type=btype, q=q)

    strikes = np.linspace(0.7 * S0, 1.3 * S0, 11)
    crr_curve = [amex.crr_price(S0, float(k), r, sigma, T, n_steps=100, kind=kind, american=True, q=q) for k in strikes]
    eur_curve = [amex.crr_price(S0, float(k), r, sigma, T, n_steps=100, kind=kind, american=False, q=q) for k in strikes]
    return {
        "tables": [
            kv_block("American & Barrier Pricing Summary", {
                "european_ref": eur,
                "american_crr": crr_am,
                "american_baw": baw_am,
                "american_psor_pde": pde.price,
                "psor_converged": pde.converged,
                "early_exercise_premium": crr_am - eur_tree,  # same tree, so discretisation error cancels
                f"barrier_{btype}_H{H:g}": bar_val,
            })
        ],
        "series": [
            series_block("American vs European Value by Strike", {"american_crr": crr_curve, "european": eur_curve},
                 x=[round(float(k), 2) for k in strikes], x_label="strike"),
        ],
        "text": ["Pure model simulation (CRR binomial, Barone-Adesi-Whaley, PSOR PDE, Reiner-Rubinstein barrier)."],
    }


def _run_rates_bond_lab(p: dict[str, Any], seed: int, _res=None) -> dict[str, Any]:
    r0 = float(p["r0"])
    kappa = float(p["kappa"])
    theta = float(p["theta"])
    sigma = float(p["sigma"])
    face = float(p["face"])
    coupon = float(p["coupon_rate"])
    mat = float(p["maturity"])
    ytm = float(p["ytm"])
    freq = int(p["freq"])

    vp = rates.VasicekParams(kappa=kappa, theta=theta, sigma=sigma)
    cir_ok = r0 >= 0.0 and theta > 0.0  # CIR is undefined otherwise: omit it, do not substitute inputs
    cp = rates.CIRParams(kappa=kappa, theta=theta, sigma=sigma) if cir_ok else None
    mats = np.linspace(0.5, 30.0, 20)
    vy = rates.vasicek_yield(r0, mats, vp)
    curves = {"vasicek": vy}
    if cp is not None:
        curves["cir"] = rates.cir_yield(r0, mats, cp)
    nss_p = rates.NSSParams(beta0=theta, beta1=r0 - theta, beta2=0.01, tau1=2.0)
    ny = rates.nss_zero_yield(mats, nss_p)

    b_metrics = rates.bond_risk_metrics(face, coupon, mat, ytm, freq=freq)
    v_opt = rates.vasicek_bond_option(r0, 1.0, 5.0, 0.85, vp, kind="call")
    knots = np.linspace(min(0.5, mat / 2.0), mat, 5)
    z_cc = freq * np.log1p(ytm / freq)  # continuously compounded equivalent of the periodically compounded ytm
    krds = rates.key_rate_durations(face, coupon, mat, lambda t: np.full_like(np.asarray(t, float), z_cc), knots, freq=freq)
    return {
        "tables": [
            kv_block("Bond Risk Metrics & Vasicek Option", {
                **b_metrics,
                "vasicek_1y_5y_call_K085": v_opt,
                "cir_feller_satisfied": cp.feller() if cp is not None else None,
            }),
            table_block("Key-Rate Durations", ["knot_years", "krd"], [[float(knots[i]), float(krds[i])] for i in range(len(knots))]),
        ],
        "series": [
            series_block("Model Zero Yield Curves (Vasicek, CIR, Nelson-Siegel)",
                 {**curves, "nelson_siegel": ny},
                 x=[round(float(m), 2) for m in mats], x_label="maturity_years"),
        ],
        "text": ["Short-rate term structure and fixed-income bond analytics from typed parameters (KRDs bump the flat continuously compounded equivalent of ytm; they sum to the Macaulay, not the modified, duration)."]
        + ([] if cir_ok else ["CIR curve omitted: the model requires r0 >= 0 and theta > 0."]),
    }


def _run_sabr_smile_lab(p: dict[str, Any], seed: int, _res=None) -> dict[str, Any]:
    F0 = float(p["F0"])
    T = float(p["T"])
    sp = sabr.SABRParams(
        alpha=float(p["alpha"]),
        beta=float(p["beta"]),
        rho=float(p["rho"]),
        nu=float(p["nu"]),
        shift=float(p["shift"]),
    )
    k_lo = max(0.6 * F0, -sp.shift + max(1e-3, 0.05 * F0))
    k_hi = max(1.4 * F0, k_lo + max(0.1 * F0, 0.1))
    strikes = np.linspace(k_lo, k_hi, 13)
    try:
        iv_ln = sabr.implied_vol_lognormal(F0, strikes, T, sp)
        iv_n = sabr.implied_vol_normal(F0, strikes, T, sp)
    except ValueError as exc:
        raise InvalidInputError(str(exc)) from None
    cal = sabr.calibrate(F0, strikes, iv_ln, T, beta=sp.beta, shift=sp.shift, vol_type="lognormal")
    rng = np.random.default_rng(seed)
    FT = sabr.mc_simulate_terminal(F0, T, sp, n_paths=int(p["n_paths"]), n_steps=60, rng=rng)
    return {
        "tables": [
            kv_block("SABR Smile & Calibration Check", {
                "input_alpha": sp.alpha,
                "cal_alpha": cal.params.alpha,
                "input_rho": sp.rho,
                "cal_rho": cal.params.rho,
                "input_nu": sp.nu,
                "cal_nu": cal.params.nu,
                "cal_rmse": cal.rmse,
                "mc_mean_FT": float(np.mean(FT)),
                "mc_std_FT": float(np.std(FT, ddof=1)),
            })
        ],
        "series": [
            series_block("SABR Implied Volatility Smile (Hagan 2002)",
                 {"lognormal_iv": iv_ln, "normal_iv": iv_n},
                 x=[round(float(k), 3) for k in strikes], x_label="strike"),
        ],
        "text": ["Synthetic SABR smile generated from typed parameters (no market quotes)."],
    }


def _run_heston_qe_lab(p: dict[str, Any], seed: int, _res=None) -> dict[str, Any]:
    S0 = float(p["S0"])
    r = float(p["r"])
    q = float(p["q"])
    T = float(p["T"])
    hp = heston.HestonParams(
        kappa=float(p["kappa"]),
        theta=float(p["theta"]),
        xi=float(p["xi"]),
        rho=float(p["rho"]),
        v0=float(p["v0"]),
    )
    rng = np.random.default_rng(seed)
    ST, vT = hqe.qe_simulate(S0, r, T, hp, n_paths=int(p["n_paths"]), n_steps=int(p["n_steps"]), rng=rng, q=q)
    strikes = np.linspace(0.75 * S0, 1.25 * S0, 9)
    disc = float(np.exp(-r * T))
    mc_calls = [disc * float(np.mean(np.maximum(ST - k, 0.0))) for k in strikes]
    try:
        cf_calls = [float(heston.call_price(S0, float(k), r, T, hp, q=q)) for k in strikes]
    except RuntimeError as exc:
        raise InvalidInputError(str(exc)) from None
    fwd = S0 * float(np.exp((r - q) * T))
    return {
        "tables": [
            kv_block("Heston QE-M Summary", {
                "feller_satisfied": hp.feller(),
                "expected_forward": fwd,
                "mc_mean_ST": float(np.mean(ST)),
                "mc_mean_vT": float(np.mean(vT)),
                "frac_negative_vT": float(np.mean(vT < 0.0)),
            })
        ],
        "series": [
            series_block("Heston Call Price: Andersen QE-M vs Characteristic Function",
                 {"qe_mc": mc_calls, "cf_exact": cf_calls},
                 x=[round(float(k), 2) for k in strikes], x_label="strike"),
        ],
        "text": ["Andersen (2008) QE-M simulation with martingale correction."],
    }


SIMULATORS_EXT: list[Simulator] = [
    Simulator(
        id="american_exotics_pricer",
        title="American Options & Barrier Exotics",
        description="Compare European, CRR, Barone-Adesi-Whaley, PSOR PDE American prices and Reiner-Rubinstein barriers.",
        needs_dataset=False,
        params=[
            P("S0", "float", 100.0, 0.01, 1e6),
            P("K", "float", 100.0, 0.01, 1e6),
            P("r", "float", 0.05, -0.2, 0.5),
            P("q", "float", 0.0, 0.0, 0.5),
            P("sigma", "float", 0.2, 0.01, 3.0),
            P("T", "float", 1.0, 0.02, 20.0),
            P("kind", "str", "put", choices=["call", "put"]),
            P("n_steps", "int", 200, 20, 1000),
            P("barrier_H", "float", 85.0, 0.01, 1e6),
            P("barrier_type", "str", "dop", choices=["doc", "dic", "uoc", "uic", "dop", "dip", "uop", "uip"]),
        ],
        fn=_run_american_exotics,
    ),
    Simulator(
        id="rates_bond_lab",
        title="Short-Rate Curves & Bond Risk Lab",
        description="Vasicek, CIR, Nelson-Siegel yield curves, bond options, duration, convexity, DV01, and key-rate durations.",
        needs_dataset=False,
        params=[
            P("r0", "float", 0.04, -0.05, 0.5),
            P("kappa", "float", 0.5, 0.05, 10.0),
            P("theta", "float", 0.05, 0.001, 0.5),
            P("sigma", "float", 0.015, 0.0, 0.5),
            P("face", "float", 100.0, 1.0, 1e6),
            P("coupon_rate", "float", 0.05, 0.0, 0.5),
            P("maturity", "float", 10.0, 0.5, 50.0),
            P("ytm", "float", 0.045, -0.05, 0.5),
            P("freq", "int", 2, 1, 12),
        ],
        fn=_run_rates_bond_lab,
    ),
    Simulator(
        id="sabr_smile_lab",
        title="SABR Volatility Smile Lab",
        description="Hagan (2002) lognormal & normal implied volatility smiles, calibration round-trip, and terminal MC.",
        needs_dataset=False,
        params=[
            P("F0", "float", 100.0, 0.01, 1e6),
            P("T", "float", 1.0, 0.02, 20.0),
            P("alpha", "float", 0.25, 0.001, 5.0),
            P("beta", "float", 0.5, 0.0, 1.0),
            P("rho", "float", -0.3, -0.99, 0.99),
            P("nu", "float", 0.4, 0.0, 3.0),
            P("shift", "float", 0.0, 0.0, 10.0),
            P("n_paths", "int", 2000, 100, 20000),
        ],
        fn=_run_sabr_smile_lab,
    ),
    Simulator(
        id="heston_qe_lab",
        title="Heston Andersen QE-M Pricer",
        description="Quadratic-Exponential Heston Monte Carlo compared against exact Gil-Pelaez characteristic-function calls.",
        needs_dataset=False,
        params=[
            P("S0", "float", 100.0, 0.01, 1e6),
            P("r", "float", 0.05, -0.2, 0.5),
            P("q", "float", 0.0, 0.0, 0.5),
            P("T", "float", 1.0, 0.02, 20.0),
            P("kappa", "float", 2.0, 0.05, 20.0),
            P("theta", "float", 0.04, 0.001, 2.0),
            P("xi", "float", 0.5, 0.0, 3.0),
            P("rho", "float", -0.7, -0.99, 0.99),
            P("v0", "float", 0.04, 0.0001, 2.0),
            P("n_paths", "int", 2000, 100, 20000),
            P("n_steps", "int", 80, 10, 500),
        ],
        fn=_run_heston_qe_lab,
    ),
]
