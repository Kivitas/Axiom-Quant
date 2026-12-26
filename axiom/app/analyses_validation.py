"""Validation analyses (analysis pack, auto-discovered by ``axiom.app.analyses``): data-snooping tests, Sharpe ratio
inference, e-backtests of VaR / ES forecasts and online conformal bounds on the next absolute return.

Computed only from the user's data and typed parameters (docs/APP_DATA_POLICY.md). The maths lives in
``axiom.backtest.multiple_testing`` / ``sharpe_inference``, ``axiom.risk.ebacktest`` and
``axiom.forecasting.online_conformal``; their docstrings state the assumptions and measured limits repeated in the results.
Every forecast or bound for period t uses data strictly before t.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from axiom.app.kernel import (
    PERIODS,
    SEED,
    Analysis,
    P,
    Resolved,
    indexed_block,
    kv_block,
    need_rows,
    prep_panel,
    prep_series,
    table_block,
)
from axiom.app.state import InvalidInputError

SIMPLE_KIND = P("input_kind", "str", "price", choices=["price", "return"],
                description="price: simple returns are computed; return: the column(s) already hold simple returns")
RETURN_KIND = P("input_kind", "str", "price", choices=["price", "return"],
                description="price: log returns are computed; return: the column already holds returns")
ALPHA_P = P("alpha", "float", 0.05, 0.001, 0.5, description="significance level")

MAX_BOOTSTRAP_DRAWS = 100_000_000  # n_boot x observations: keeps a run in the order of seconds
MIN_BLOCKS = 20
LOG10_CAP = 100.0  # e-values beyond 10^cap are plotted at the cap


def _constant(x: np.ndarray) -> bool:
    return bool(np.ptp(x) <= 8 * np.finfo(float).eps * np.abs(x).max())


# ====================================================================================================================
# 1. data snooping
# ====================================================================================================================
def a_strategy_spa(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    from axiom.backtest import multiple_testing as mt

    pr = prep_panel(res, p["input_kind"])
    R, names = pr.values, list(pr.names)
    need_rows(len(R), 60, "superior predictive ability test")
    bench = None
    if p["benchmark"]:
        if p["benchmark"] not in names:
            raise InvalidInputError(f"benchmark column {p['benchmark']!r} is not among the selected columns: {names}")
        k = names.index(p["benchmark"])
        bench, R = R[:, k], np.delete(R, k, axis=1)
        names.pop(k)
    if not names:
        raise InvalidInputError("select at least one strategy column besides the benchmark")
    T, B = len(R), p["n_boot"]
    if B * T > MAX_BOOTSTRAP_DRAWS:
        raise InvalidInputError(f"n_boot x observations is {B * T}; the limit is {MAX_BOOTSTRAP_DRAWS}: lower n_boot or use a "
                                "shorter sample")
    b = p["block_length"] or None
    alpha = p["alpha"]
    try:
        d, used, excluded = mt._differentials(R, bench)
        spa = mt.spa_test(R, bench, B=B, mean_block=b, seed=p["seed"])
        rc = mt.reality_check(R, bench, B=B, mean_block=b, seed=p["seed"])
        step = mt.step_m(R, bench, alpha=alpha, B=B, mean_block=b, seed=p["seed"])
        # one-sided bootstrap p-value of each column on its own, from the same resamples as the joint tests
        root, omega, _, M, scale = mt._statistics(d, used, B, spa["mean_block"], p["seed"], True)
    except ValueError as exc:
        legend = ", ".join(f"{i}={n}" for i, n in enumerate(names[:30]))
        raise InvalidInputError(f"strategy test: {exc} (column numbers: {legend})") from None
    t = root / omega
    raw = (1 + np.count_nonzero(M / scale >= t, axis=0)) / (B + 1)
    adj = {m: mt.adjust_pvalues(raw, m) for m in ("holm", "bh", "by")}
    superior = set(step["superior"])
    tested = [int(k) for k in used]
    rows = [[names[k], float(R[:, k].mean()), float(d[:, j].mean()), float(t[j]), float(raw[j]), float(adj["holm"][j]),
             float(adj["bh"][j]), float(adj["by"][j]), float(step["p_adjusted"][j]), "yes" if k in superior else "no"]
            for j, k in enumerate(tested)]
    blocks = T / spa["mean_block"]
    target = f"column {p['benchmark']!r}" if p["benchmark"] else "zero"
    tabs = [
        kv_block("Is any column better than the benchmark?", {
            "benchmark": p["benchmark"] or "zero (mean return)",
            "SPA p-value, lower": spa["p_lower"], "SPA p-value, consistent": spa["p_consistent"],
            "SPA p-value, upper": spa["p_upper"], "Reality Check p-value": rc["p_value"], "SPA statistic": spa["statistic"],
            "column with the largest studentized mean": names[spa["best"]], "columns tested": spa["n_models"],
            "columns excluded": len(excluded), "observations": T, "mean block length": spa["mean_block"],
            "observations / mean block": blocks, "bootstrap samples": B},
            "Null: no tested column has a higher mean return than the benchmark. Quote the consistent p-value; lower and upper "
            "bracket the choice of recentring. p-values are never below 1 / (bootstrap samples + 1)."),
        table_block("Per column", ["column", "mean return", "mean minus benchmark", "studentized mean", "p-value (unadjusted)",
                                   "Holm-adjusted p", "BH-adjusted p", "BY-adjusted p", "StepM-adjusted p",
                                   f"StepM survivor at {alpha:g}"], rows,
                    "One-sided p-values for 'mean above the benchmark'. Holm and StepM control the chance of any false rejection; "
                    "BH controls the false discovery rate under independence or positive dependence, BY under any dependence."),
        table_block(f"StepM survivors (family-wise error rate {alpha:g})", ["column"], [[names[k]] for k in step["superior"]],
                    "" if step["superior"] else "No column survives."),
    ]
    if excluded:
        tabs.append(table_block("Excluded columns", ["column", "reason"],
                                [[names[k], f"its difference from {target} never varies: there is no standard error to test with"]
                                 for k in excluded]))
    text = list(pr.notes)
    if blocks < MIN_BLOCKS:
        text.insert(0, f"WARNING: only {blocks:.1f} blocks (observations / mean block length, fewer than {MIN_BLOCKS}). The tests "
                       "lose nearly all power here, so a large p-value says very little. Use more data or a shorter block.")
    text += ["The test covers ONLY the columns supplied. Variants, parameters or rules tried elsewhere and left out are data "
             "snooping that no test here can see.",
             "Assumes stationary, weakly dependent returns (stationary bootstrap). Compares mean returns, not risk-adjusted "
             "performance, and includes no costs beyond what the columns already contain."]
    return {"tables": tabs, "series": [], "text": text}


# ====================================================================================================================
# 2. Sharpe ratio inference
# ====================================================================================================================
def a_sharpe_inference(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    from axiom.backtest import sharpe_inference as si
    from axiom.backtest.validation import expected_max_sharpe

    pr = prep_series(res, p["input_kind"])
    if p["input_kind"] == "price":  # a Sharpe ratio is defined on the simple returns of a position
        pr.values = np.expm1(pr.values)
        pr.notes[-1] = "transformation: simple returns P_t / P_{t-1} - 1"
    x = pr.values
    need_rows(len(x), 30, "Sharpe ratio inference")
    if _constant(x):
        raise InvalidInputError("the returns do not vary: the Sharpe ratio is undefined")
    ppy, alpha, power, ntr = p["periods_per_year"], p["alpha"], p["power"], p["n_trials"]
    ann = math.sqrt(ppy)
    sr_star = p["sr_benchmark"] / ann
    try:
        full = si.sharpe_inference(x, sr_star, alpha, power)
        sr, n, g3, g4, rho = full["sr"], full["n"], full["skew"], full["kurt"], full["rho"]
        variants = {"with autocorrelation and skew / kurtosis": (g3, g4, rho),
                    "without autocorrelation": (g3, g4, 0.0),
                    "without skew / kurtosis (normal returns)": (0.0, 3.0, rho),
                    "without both (iid normal)": (0.0, 3.0, 0.0)}

        def value(fn, *args) -> float:  # NaN where the variance is not positive (shown as "not defined")
            try:
                return float(fn(*args))
            except ValueError:
                return math.nan

        rows = []
        for name, (a, b, c) in variants.items():
            se = math.sqrt(value(si.sharpe_variance, sr, n, a, b, c))
            se_null = math.sqrt(value(si.sharpe_variance, sr_star, n, a, b, c))
            rows.append([name, *map(_reach, (
                se * ann, se_null * ann, _norm_cdf((sr - sr_star) / se_null),
                value(si.min_track_record, sr, sr_star, a, b, c, alpha),
                value(si.min_detectable_sharpe, n, sr_star, a, b, c, alpha, power) * ann))])
        deflated = None
        if ntr > 1:
            if p["trials_sharpe_std"] > 0:
                var_tr, src = (p["trials_sharpe_std"] / ann) ** 2, "your typed spread of Sharpe across the trials"
            else:
                var_tr = si.sharpe_variance(0.0, n, g3, g4, rho)
                src = "the sampling variance of one Sharpe estimate of this length at a true Sharpe of 0"
            sr0 = sr_star + expected_max_sharpe(ntr, var_tr)
            se0 = math.sqrt(value(si.sharpe_variance, sr0, n, g3, g4, rho))
            deflated = {"number of trials you state": ntr, "variance across trials taken from": src,
                        "deflated benchmark Sharpe (ann.)": sr0 * ann,
                        "deflated PSR: confidence that the Sharpe exceeds it": _reach(_norm_cdf((sr - sr0) / se0))}
    except ValueError as exc:
        raise InvalidInputError(f"Sharpe ratio inference: {exc}") from None
    need = full["min_trl"]
    tabs = [
        kv_block("Sharpe ratio", {
            "per period": sr, "annualised": sr * ann, "benchmark (ann.)": p["sr_benchmark"], "observations held": n,
            "skewness": g3, "kurtosis (normal = 3)": g4, "lag-1 autocorrelation": rho,
            "probabilistic Sharpe ratio (PSR)": _reach(full["psr"]), "one-sided p-value": _reach(full["p_value"]),
            f"minimum track record at {alpha:g} (observations)": _reach(need),
            "minimum track record (years)": _reach(need / ppy),
            "held / needed": "not reached" if math.isinf(need) else _reach(n / need),
            f"minimum detectable Sharpe (ann.) at power {power:g}": _reach(full["min_detectable_sr"] * ann)},
            "Returns are used as excess returns (no risk-free rate is subtracted)."),
        table_block("Effect of autocorrelation and non-normality", [
            "standard error formula", "SE at the estimate (ann.)", "SE at the benchmark (ann.)", "PSR",
            "minimum track record (obs.)", "minimum detectable Sharpe (ann.)"], rows,
            "PSR, the track record and the detectable Sharpe use the variance at the benchmark (and, for power, at the "
            "alternative)."),
    ]
    if deflated:
        tabs.append(kv_block("Deflated for the number of trials", deflated,
                             "Expected maximum of that many independent trials of true Sharpe 0, added to the benchmark."))
    text = pr.notes + [
        "The variance is evaluated at the benchmark (the null), not at the estimate. The older PSR / Deflated Sharpe in this app "
        "uses the variance at the estimate over T - 1, so its numbers differ; at a benchmark of 0 skewness and kurtosis drop out "
        "here.",
        "Annualising by the square root of the periods per year ignores autocorrelation across periods.",
        "The formula is first order and covers linear (AR(1)) dependence only, not volatility clustering. In simulations the "
        "nominal 5% test rejected a true zero Sharpe 6-8% of the time at 60 Gaussian observations and 9-12% with negative skew.",
        "A minimum track record computed from the estimated Sharpe assumes that estimate is the truth."]
    shown = [c for t in tabs for row in t["rows"] for c in row]
    if "not defined" in shown:
        text.insert(len(pr.notes), "Entries reading 'not defined' have no value: with so few active periods (extreme skewness, "
                    "kurtosis or autocorrelation) the standard-error formula gives no positive variance there, so it is outside "
                    "its domain.")
    if sr <= sr_star:
        text.insert(len(pr.notes), "The estimate is not above the benchmark: no track record length would reject in its favour.")
    return {"tables": tabs, "series": [], "text": text}


def _norm_cdf(z: float) -> float:
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def _reach(v: float) -> float | str:
    if math.isnan(v):
        return "not defined"
    return float(v) if math.isfinite(v) else "not reached"


# ====================================================================================================================
# 3. e-backtest of VaR and ES
# ====================================================================================================================
def _ewma_sigma(r: np.ndarray, lam: float, start: int) -> np.ndarray:
    """Zero-mean EWMA volatility. ``out[t]`` (t = start..len(r)) uses returns before t only; the first value is the root
    mean square of ``r[:start]``. Entries before ``start`` are NaN."""
    out = np.full(len(r) + 1, np.nan)
    v = float(np.mean(r[:start] ** 2))
    out[start] = v
    for t in range(start, len(r)):
        v = lam * v + (1.0 - lam) * float(r[t]) ** 2
        out[t + 1] = v
    return np.sqrt(out)


def var_es_forecasts(r: np.ndarray, p: float, method: str, window: int, lam: float) -> tuple[np.ndarray, np.ndarray]:
    """One-step VaR and ES (positive losses) for positions ``window..len(r)-1``, each from returns before that position."""
    from axiom.risk import var_es

    if method == "ewma":
        sig = _ewma_sigma(r, lam, window)[window:len(r)]
        v1, e1 = var_es.normal_var_es(0.0, 1.0, p)
        v, e = sig * v1, sig * e1
    else:
        fc = var_es.rolling_forecasts(r, p, "hist" if method == "historical" else "normal", window=window)
        v, e = fc.var, fc.es
    # ES >= VaR by definition; remove rounding noise so that a tie is a tie
    e = np.where(e - v <= 1e-12 * np.abs(v), v, e)
    return v, e


def a_var_es_ebacktest(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    from axiom.risk.ebacktest import THRESHOLDS, e_backtest

    pr = prep_series(res, p["input_kind"])
    r, w, tail = pr.values, p["window"], p["p"]
    need_rows(len(r), w + 30, "e-backtest (window plus 30 forecasts)")
    if _constant(r):
        raise InvalidInputError("the returns do not vary: there is no risk to forecast")
    if p["method"] == "historical" and w * tail < 1.0:
        raise InvalidInputError(f"a window of {w} has fewer than one expected observation beyond the {tail:g} tail: raise window "
                                "or p, or use method 'normal' or 'ewma'")
    v, es = var_es_forecasts(r, tail, p["method"], w, p["lam"])
    if not (np.isfinite(v).all() and np.isfinite(es).all()):
        raise InvalidInputError("the forecasts are not finite on this data (check for extreme or constant stretches)")
    losses = -r[w:]
    dates = None if pr.index is None else pr.index[w:]
    n = len(losses)
    out = {"VaR": e_backtest(losses, v, level=1.0 - tail), "ES": e_backtest(losses, v, es, level=1.0 - tail)}

    def when(i: int | None) -> Any:
        if i is None:
            return "never"
        return dates[i] if dates else f"forecast {i + 1}"

    def shown(log_e: float) -> Any:
        x = log_e / math.log(10.0)
        if math.isinf(x):
            return "infinite" if x > 0 else 0.0
        return float(10.0**x) if x <= 12 else f"about 10^{x:.0f}"

    rows = [[name, shown(float(o["log_e_process"][-1])), shown(o["max_log_e"]), *[when(o["first_crossing"][c]) for c in THRESHOLDS]]
            for name, o in out.items()]
    tabs = [
        table_block("E-backtest", ["forecast tested", "e-value at the end", "largest e-value",
                                   *[f"first reached {c}" for c in THRESHOLDS]], rows,
                    "If the forecasts are adequate, the chance of EVER reaching 2, 5 or 10 is at most 50%, 20% and 10%."),
        kv_block("Forecasts", {
            "method": p["method"], "window": w, "tail probability": tail, "forecasts evaluated": n,
            "losses above VaR": out["VaR"]["n_exceedances"], "expected above VaR": n * tail,
            "forecasts with ES equal to VaR": out["ES"]["n_es_equal_var"],
            "infinite e-values (ES test)": out["ES"]["n_infinite"]}),
    ]
    logs = {f"log10 e-value, {name}": np.clip(o["log_e_process"] / math.log(10.0), -LOG10_CAP, LOG10_CAP)
            for name, o in out.items()}
    series = [indexed_block("E-process (log10 scale)", logs, dates, n),
              indexed_block("Losses against the forecasts", {"loss": losses, "VaR": v, "ES": es}, dates, n)]
    text = list(pr.notes)
    if any(np.any(np.abs(o["log_e_process"]) / math.log(10.0) > LOG10_CAP) for o in out.values()):
        text.append(f"The plot is capped at 10^{LOG10_CAP:g}; values beyond it (including infinite ones) are drawn at the cap.")
    if out["ES"]["n_infinite_bet"]:
        text.append("At least one loss exceeded VaR on a day when ES equalled VaR (a forecast that says no loss goes beyond "
                    "VaR): the ES e-value is infinite, which rejects that forecast outright.")
    missed = out["ES"]["n_infinite"] - out["ES"]["n_infinite_bet"]
    if missed:
        text.append(f"{missed} loss(es) exceeded VaR while ES equalled VaR at a moment when the bet was 0 (no earlier evidence), so "
                    "they did not move the e-process, although each contradicts that forecast. A small e-value does not clear it.")
    text += ["A small e-value is NOT evidence that the model is good: it only says this bet did not find a fault.",
             "The test is one-sided: forecasts that are too high (over-estimated risk) are never rejected.",
             "The ES test presumes the VaR forecast is correct; a rejection may come from either number.",
             "Every forecast uses returns strictly before its day; the bets use only earlier losses (e-backtesting of Wang, Wang "
             "and Ziegel). It can be read at any time without a correction for looking."]
    return {"tables": tabs, "series": series, "text": text}


# ====================================================================================================================
# 4. online conformal bound on the next absolute return
# ====================================================================================================================
def conformal_bounds(r: np.ndarray, alpha: float, lam: float, warmup: int) -> dict[str, Any]:
    """Online conformal upper bounds on ``|r_t|``: score ``|r_t| / sigma_t`` with a causal EWMA ``sigma_t``.

    The first ``warmup`` returns start the EWMA, the next ``warmup`` scores calibrate the two rules. Bounds are reported for
    positions ``2 warmup .. len(r)-1`` and for the next, unseen period; each uses returns before its period only.
    """
    from axiom.forecasting import online_conformal as oc
    from axiom.forecasting.conformal import conformal_quantile

    sig = _ewma_sigma(r, lam, warmup)
    if not (sig[warmup:] > 0).all():
        raise InvalidInputError("the volatility estimate is zero (a long run of unchanged prices): no score can be formed")
    s = np.abs(r[warmup:]) / sig[warmup:len(r)]
    head = s[:warmup]
    q1 = min(conformal_quantile(head, 1.0 - alpha), float(head.max()))
    eta0 = float(head.max())
    if not eta0 > 0:
        raise InvalidInputError("the returns in the warm-up are all zero: use a longer warm-up or other data")
    ext = np.append(s, 0.0)  # a placeholder score: the threshold of the next period does not depend on it
    runs = {
        "PI (fixed-step)": (lambda x: oc.conformal_pi(x, alpha, burn_in=warmup, horizon=1000)),
        "decaying step": (lambda x: oc.decaying_step_conformal(x[warmup:], alpha, eta0, q1=q1)),
    }
    out = {}
    for name, fn in runs.items():
        now, nxt = fn(s), fn(ext)
        off = 0 if len(now["q"]) == len(s) else warmup
        q = now["q"][warmup - off:]
        out[name] = {"q": q, "bound": q * sig[2 * warmup:len(r)], "covered": s[warmup:] <= q,
                     "next": float(nxt["q"][-1] * sig[len(r)]), "coverage": now["coverage"],
                     "coverage_bound": now["coverage_bound"], "n_infinite": int(np.isinf(q).sum())}
    return out


def a_conformal_volatility(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    pr = prep_series(res, p["input_kind"])
    r, warm, alpha, win = pr.values, p["warmup"], p["alpha"], p["rolling_window"]
    need_rows(len(r), 2 * warm + 50, "online conformal bound (two warm-ups plus 50 scored periods)")
    if _constant(r):
        raise InvalidInputError("the returns do not vary: there is nothing to bound")
    out = conformal_bounds(r, alpha, p["lam"], warm)
    actual = np.abs(r[2 * warm:])
    n = len(actual)
    dates = None if pr.index is None else pr.index[2 * warm:]
    cap = 2.0 * float(actual.max())
    rows = [[name, o["coverage"], abs(o["coverage"] - (1.0 - alpha)), _reach(o["coverage_bound"]), o["n_infinite"],
             max(o["next"], 0.0) if o["next"] < math.inf else "unbounded"] for name, o in out.items()]
    tabs = [
        table_block("Coverage and next-period bound", ["rule", "realised coverage", "distance from target",
                                                       "guaranteed distance (at most)", "infinite thresholds",
                                                       "next-period bound on |return|"], rows,
                    f"Target coverage {1.0 - alpha:g} over {n} scored periods. The guarantee holds for any sequence but is often "
                    "loose."),
    ]
    bounds = {"|return|": actual}
    cover = {"target": np.full(n, 1.0 - alpha)}
    unbounded = {}
    for name, o in out.items():
        bounds[f"bound, {name}"] = np.clip(o["bound"], 0.0, cap)
        c = np.concatenate([[0.0], np.cumsum(o["covered"])])
        roll = np.full(n, np.nan)
        if n >= win:
            roll[win - 1:] = (c[win:] - c[:-win]) / win
        cover[f"rolling, {name}"] = roll
        if o["n_infinite"]:
            unbounded[f"threshold infinite, {name} (1 = yes)"] = np.isinf(o["q"]).astype(float)
    series = [indexed_block("Absolute return and online upper bound", bounds, dates, n)]
    if n >= win:
        series.append(indexed_block(f"Rolling coverage ({win} periods)", cover, dates, n))
    text = list(pr.notes)
    if n >= win:
        text.append(f"Rolling coverage starts after the first {win} scored periods; it is empty before that.")
    if unbounded:
        series.append(indexed_block("Periods with an infinite threshold", unbounded, dates, n))
        text.append(f"The PI rule's integrator can set a threshold to +infinity (covers for certain) or -infinity (misses for "
                    f"certain). In the plot the bound is drawn at {cap:.4g} (twice the largest |return|) or 0 there, and marked "
                    "in a separate series; such periods inflate or deflate coverage without saying anything about volatility.")
    if n < win:
        text.append(f"No rolling coverage: only {n} scored periods, fewer than the window of {win}.")
    text += [f"The first {warm} returns start the EWMA volatility and the next {warm} calibrate the rules; none of them is scored.",
             "The coverage statement concerns the long-run average only: it is not a probability for tomorrow and not coverage "
             "conditional on the current volatility state.",
             "Each bound uses only returns before its period (causal EWMA, online update). Negative thresholds are shown as 0."]
    return {"tables": tabs, "series": series, "text": text}


ANALYSES_EXT: list[Analysis] = [
    Analysis("strategy_spa", "Data snooping: does any strategy beat the benchmark?",
             "Hansen's SPA and White's Reality Check, Romano-Wolf StepM survivors and Holm / BH / BY adjusted p-values for the "
             "strategy columns you select (returns, or prices converted to returns). Covers only the columns supplied.",
             "panel", 60,
             [SIMPLE_KIND, P("benchmark", "str", "", description="benchmark column among those selected; empty = zero"), ALPHA_P,
              P("n_boot", "int", 2000, 999, 20000),
              P("block_length", "float", 0.0, 0.0, 10000.0, description="mean block length; 0 = max(2, T^(1/3))"), SEED],
             a_strategy_spa),
    Analysis("sharpe_inference", "Sharpe ratio: standard error, PSR and track record",
             "Sharpe ratio with standard errors with and without autocorrelation and non-normality, probabilistic Sharpe ratio, "
             "minimum track record, minimum detectable Sharpe and an optional deflation for the number of trials.", "series", 30,
             [SIMPLE_KIND, PERIODS, P("sr_benchmark", "float", 0.0, -20.0, 20.0, description="annualised benchmark Sharpe"),
              ALPHA_P, P("power", "float", 0.8, 0.55, 0.99, description="power for the minimum detectable Sharpe"),
              P("n_trials", "int", 1, 1, 100000, description="strategy variants tried; 1 = no deflation"),
              P("trials_sharpe_std", "float", 0.0, 0.0, 100.0,
                description="annualised spread of Sharpe across the trials; 0 = use the null sampling variance")],
             a_sharpe_inference),
    Analysis("var_es_ebacktest", "E-backtest of rolling VaR and ES forecasts",
             "One-step VaR and ES forecasts (historical, normal or EWMA-normal) from past returns only, tested by betting "
             "e-processes that can be read at any time. One-sided: it finds under-estimated risk only.", "series", 100,
             [RETURN_KIND, P("method", "str", "historical", choices=["historical", "normal", "ewma"]),
              P("window", "int", 250, 30, 5000, description="forecast window; for ewma, the returns that start the recursion"),
              P("p", "float", 0.025, 0.001, 0.2, description="tail probability (0.025 = 97.5% VaR / ES)"),
              P("lam", "float", 0.94, 0.5, 0.999, description="EWMA decay (ewma only)")],
             a_var_es_ebacktest),
    Analysis("conformal_volatility", "Online conformal bound on the next absolute return",
             "Upper bound for the next period's absolute return, scaled by a causal EWMA volatility and calibrated online "
             "(PI controller and decaying step), with realised coverage. Long-run coverage only.", "series", 250,
             [RETURN_KIND, P("alpha", "float", 0.1, 0.01, 0.5, description="share of periods allowed above the bound"),
              P("lam", "float", 0.94, 0.5, 0.999, description="EWMA decay"), P("warmup", "int", 100, 30, 5000),
              P("rolling_window", "int", 250, 20, 5000)],
             a_conformal_volatility),
]
