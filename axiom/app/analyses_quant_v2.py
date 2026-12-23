"""Quant, econometrics, fixed-income/macro, and coherent-risk analyses (pack ``quant_v2``).

Auto-discovered by ``axiom.app.analyses`` (exposes ``ANALYSES_EXT``). Computed ONLY from the user's own
dataset(s) (docs/APP_DATA_POLICY.md). Zero RNG usage; wraps the validated v0.2.0 modules directly.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import norm

from axiom.app.kernel import (
    Analysis,
    P,
    Resolved,
    iso_dates,
    kv_block,
    need_rows,
    prep_panel,
    prep_series,
    series_block,
    table_block,
)
from axiom.app.state import InvalidInputError
from axiom.econometrics import cointegration as coint
from axiom.econometrics import factors as fac
from axiom.econometrics import iv_gmm as ivg
from axiom.econometrics import vol_multivariate as vm
from axiom.macro import recession as rec
from axiom.risk import coherent_and_drawdown as crd


def _raw_series(res: Resolved, min_rows: int) -> tuple[np.ndarray, list[str] | None, list[str]]:
    """Clean finite values without mislabelling non-return columns as returns."""
    col = res.names[0]
    s = res.frame[col]
    n_raw = len(s)
    arr = s.to_numpy(dtype=float)
    ok = np.isfinite(arr)
    n_missing = int((~ok).sum())
    notes = list(res.notes)
    if n_missing:
        notes.append(f"{n_missing} of {n_raw} observations are missing/non-finite in {col!r}: dropped for this computation")
    notes.append("values used as given (no return transformation)")
    vals = arr[ok]
    idx = res.frame.index[ok]
    need_rows(len(vals), min_rows, "usable observations")
    return vals, iso_dates(idx), notes


def _raw_panel(res: Resolved, min_rows: int, max_cols: int | None = None) -> tuple[np.ndarray, list[str], list[str] | None, list[str]]:
    """Listwise finite-row cleaning without mislabelling non-return panels as returns."""
    f = res.frame
    if max_cols is not None and f.shape[1] > max_cols:
        raise InvalidInputError(f"too many columns ({f.shape[1]}); maximum supported is {max_cols}")
    n_raw = len(f)
    arr = f.to_numpy(dtype=float)
    ok = np.isfinite(arr).all(axis=1)
    n_missing = int((~ok).sum())
    notes = list(res.notes)
    if n_missing:
        notes.append(f"{n_missing} of {n_raw} rows have missing/non-finite values: dropped for this computation")
    notes.append("values used as given (no return transformation)")
    vals = arr[ok]
    idx = f.index[ok]
    need_rows(len(vals), min_rows, "usable aligned rows")
    return vals, list(res.names), iso_dates(idx), notes


def _ret_series(res: Resolved, kind: str, min_rows: int) -> tuple[np.ndarray, list[str] | None, list[str]]:
    pr = prep_series(res, "price" if kind == "price" else "return")
    need_rows(len(pr.values), min_rows, "usable return observations")
    return pr.values, pr.index, pr.notes


def _ret_panel(res: Resolved, kind: str, min_rows: int, max_cols: int | None = None) -> tuple[np.ndarray, list[str], list[str] | None, list[str]]:
    if max_cols is not None and res.frame.shape[1] > max_cols:
        raise InvalidInputError(f"too many columns ({res.frame.shape[1]}); maximum supported is {max_cols}")
    pr = prep_panel(res, "price" if kind == "price" else "return")
    need_rows(len(pr.values), min_rows, "usable aligned rows")
    return pr.values, pr.names, pr.index, pr.notes


# --------------------------------------------------------------------------------------------- Johansen & VECM
_MC_NULL = {
    "simulated_lags": "it is simulated at this sample size and lag order with no true short-run dynamics, so strong dynamics in "
                      "small samples can still distort its size.",
    "reinsel_ahn": "simulating the lagged null at this size would take too long, so the lag-free null is used with the "
                   "Reinsel-Ahn (1992) small-sample correction, which is an approximation.",
    "lag_free": "it is simulated with no lagged differences, which is adequate only for large samples.",
}


def _run_johansen_vecm(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    arr, names, _, notes = _raw_panel(res, 60, max_cols=5)
    n = arr.shape[1]
    if n < 2:
        raise InvalidInputError("johansen_vecm supports 2 to 5 aligned columns (Osterwald-Lenum CVs)")
    if p["input_kind"] == "log_level":
        if np.any(arr <= 0):
            raise InvalidInputError("all values must be strictly positive when input_kind='log_level'")
        Y = np.log(arr)
    else:
        Y = arr
    det = int(p["det_order"])
    if det not in (-1, 0):
        raise InvalidInputError("det_order must be -1 (none) or 0 (unrestricted constant)")
    k_ar = int(p["k_ar_diff"])
    try:
        joh = coint.johansen_test(Y, k_ar_diff=k_ar, det_order=det)
    except (ValueError, RuntimeError) as exc:
        raise InvalidInputError(str(exc)) from None
    tables = [
        kv_block("Johansen Summary", {
            "variables": ", ".join(names),
            "nobs": joh.nobs,
            "k_ar_diff": k_ar,
            "det_order": det,
            "rank_trace_5pct": joh.rank_trace_5pct,
            "rank_max_eig_5pct": joh.rank_max_eig_5pct,
        }),
        table_block("Rank Tests (5% Osterwald-Lenum CVs)",
             ["r (H0: rank<=r)", "eigenvalue", "trace_stat", "trace_cv_95", "max_eig_stat", "max_eig_cv_95"],
             [[r, float(joh.eigenvalues[r]), float(joh.trace_stats[r]), float(joh.trace_cv_95[r]),
               float(joh.max_eig_stats[r]), float(joh.max_eig_cv_95[r])] for r in range(n)]),
    ]
    caveats: list[str] = []
    mc = None
    if det == 0 and len(Y) >= 40 + 5 * k_ar:
        from .analyses_pairs import johansen as johansen_mc

        mc = johansen_mc(Y, k_ar, lagged_null=True)
        tables.append(table_block("Drift-invariant trace test (Monte Carlo 5% CVs)",
             ["r (H0: rank<=r)", "trace_stat", "trace_cv_95_mc", "p_value_mc"],
             [[r, float(mc["trace"][r]), mc["crit5_trace"][r], mc["p_trace"][r]] for r in range(n)]))
        caveats.append("Osterwald-Lenum values (constant case) are asymptotic and assume drifting data; without drift they "
                       "over-reject.  The auto-selected VECM rank and 'rank_used' come from the Monte Carlo test, which does not "
                       "depend on drift; " + _MC_NULL[mc["null_method"]])
    else:
        caveats.append("Rank uses asymptotic Osterwald-Lenum 5% values" + (" that assume drifting data" if det == 0 else "")
                       + "; in small samples the actual rejection rate can be well above 5%.")
        if det == 0:
            caveats.append("Too few observations for the Monte Carlo cross-check at this lag order.")
    auto_rank = mc["rank"] if mc else joh.rank_trace_5pct
    tables[0] = kv_block("Johansen Summary", {
        "variables": ", ".join(names), "nobs": joh.nobs, "k_ar_diff": k_ar, "det_order": det,
        "rank_trace_5pct": joh.rank_trace_5pct, "rank_max_eig_5pct": joh.rank_max_eig_5pct,
        "rank_used": int(p["rank"]) or auto_rank,
    })
    rank = int(p["rank"])
    if rank == 0:
        rank = max(auto_rank, 0)
    if 1 <= rank <= n:
        try:
            vecm = coint.fit_vecm(Y, rank=rank, k_ar_diff=k_ar, det_order=det)
        except (ValueError, RuntimeError) as exc:
            raise InvalidInputError(str(exc)) from None
        tables.append(table_block(f"VECM Cointegrating Vectors beta (rank={rank})",
                           ["variable", *[f"ec_{j + 1}" for j in range(rank)]],
                           [[names[i], *[float(vecm.beta[i, j]) for j in range(rank)]] for i in range(n)]))
        tables.append(table_block(f"VECM Adjustment Speeds alpha (rank={rank})",
                           ["variable", *[f"ec_{j + 1}" for j in range(rank)]],
                           [[names[i], *[float(vecm.alpha[i, j]) for j in range(rank)]] for i in range(n)]))
    if n == 2:
        eg = coint.engle_granger(Y[:, 0], Y[:, 1])
        tables.append(kv_block("Engle-Granger Cross-Check", {
            "adf_stat": eg.adf_stat,
            "cv_5pct": eg.critical_values["5%"],
            "reject_5pct": eg.reject_5pct,
            "half_life_bars": eg.half_life if np.isfinite(eg.half_life) else None,
            "beta_slope": float(eg.beta[1]),
        }))
    return {
        "tables": tables,
        "series": [],
        "text": [f"Detected rank (trace 5%, Osterwald-Lenum): {joh.rank_trace_5pct}; (max-eigenvalue 5%): {joh.rank_max_eig_5pct}."
                 + (f" Monte Carlo trace rank: {mc['rank']}." if mc else ""), *caveats, *notes],
    }


# ---------------------------------------------------------------------------------- Factor / GRS / Fama-MacBeth
def _run_factor_grs_fmb(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    rets, names, _, notes = _ret_panel(res, p["input_kind"], 60, max_cols=25)
    nf = int(p["n_factors"])
    if rets.shape[1] <= nf:
        raise InvalidInputError(f"need more than n_factors={nf} columns (assets first, last {nf} columns are factors)")
    R_assets = rets[:, :-nf]
    F = rets[:, -nf:]
    a_names = names[:-nf]
    f_names = names[-nf:]
    try:
        reg = fac.factor_regression(R_assets, F, hac_lags=int(p["hac_lags"]))
    except (ValueError, RuntimeError) as exc:
        raise InvalidInputError(str(exc)) from None
    tables = [
        table_block("Time-Series Factor Regressions",
             ["asset", "alpha", "alpha_se_hac", "alpha_t", "alpha_p", "r2", "adj_r2", *[f"beta_{f}" for f in f_names]],
             [[a_names[i], float(reg.alphas[i]), float(reg.alpha_se[i]), float(reg.alpha_t[i]),
               float(reg.alpha_p[i]), float(reg.r2[i]), float(reg.adj_r2[i]),
               *[float(reg.betas[i, j]) for j in range(nf)]] for i in range(len(a_names))]),
    ]
    if rets.shape[0] > R_assets.shape[1] + nf:
        grs = fac.grs_test(R_assets, F)
        tables.append(kv_block("Gibbons-Ross-Shanken (1989) Joint Alpha Test", {
            "f_stat": grs.f_stat,
            "p_value": grs.p_value,
            "df1": grs.df1,
            "df2": grs.df2,
            "chi2_stat": grs.chi2_stat,
            "chi2_p_value": grs.chi2_p_value,
        }))
    if R_assets.shape[1] > nf + (1 if p["include_intercept"] else 0):
        fm = fac.fama_macbeth(R_assets, F, include_intercept=bool(p["include_intercept"]), hac_lags=int(p["hac_lags"]))
        labels = (["intercept"] if p["include_intercept"] else []) + f_names
        tables.append(table_block("Fama-MacBeth (1973) + Shanken (1992) Cross-Section",
                           ["factor", "lambda", "se_fm", "se_shanken", "t_shanken", "p_shanken"],
                           [[labels[j], float(fm.lambdas[j]), float(fm.se_fm[j]), float(fm.se_shanken[j]),
                             float(fm.t_shanken[j]), float(fm.p_shanken[j])] for j in range(len(labels))]))
    return {
        "tables": tables,
        "series": [],
        "text": [f"Assets: {', '.join(a_names)}. Factors: {', '.join(f_names)}.",
                 "Alphas, GRS and Fama-MacBeth assume every column is an EXCESS return (factors: excess or zero-cost returns); "
                 "no risk-free rate is subtracted here.  input_kind applies to all columns: with 'price' every column, factors "
                 "included, is differenced, so columns that are already returns must be given with input_kind='return'.", *notes],
    }


# --------------------------------------------------------------------------------------------- Corsi HAR-RV
def _run_har_rv(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    if p["input_kind"] == "price":
        r, dates, notes = _ret_series(res, "price", 60)
        rv = r * r
        notes.append("using squared log returns as daily realized-variance proxy")
    else:
        rv, dates, notes = _raw_series(res, 60)
        if np.any(rv < 0):
            raise InvalidInputError("realized-variance values must be non-negative")
    h = int(p["h"])
    log_sp = bool(p["log_space"])
    try:
        fit = vm.har_rv_fit(rv, h=h, hac_lags=int(p["hac_lags"]), log_space=log_sp)
    except (ValueError, RuntimeError) as exc:
        raise InvalidInputError(str(exc)) from None
    param_names = ["const", "beta_daily", "beta_weekly", "beta_monthly"]
    # Align fitted values to forecast-origin dates t (target covers t+1..t+h)
    origin_start = 21
    origin_end = origin_start + len(fit.fitted)
    x_tail = dates[origin_start:origin_end] if dates is not None and len(dates) >= origin_end else None
    tables = [
        kv_block("HAR-RV Summary", {
            "horizon_h": h,
            "log_space": log_sp,
            "nobs": fit.nobs,
            "r2": fit.r2,
            "qlike": fit.qlike,
            "next_forecast_variance_space": fit.next_forecast,
        }),
        table_block("HAR-RV Coefficients (Newey-West HAC)",
             ["term", "coef", "se_hac", "t_stat", "p_value"],
             [[param_names[j], float(fit.params[j]), float(fit.se[j]), float(fit.t_stats[j]), float(fit.p_values[j])]
              for j in range(len(param_names))]),
    ]
    stitle = "HAR-RV log(RV) Fitted vs Actual (origin dates)" if log_sp else "HAR-RV Fitted vs Actual (origin dates)"
    series = [series_block(stitle, {"fitted": fit.fitted, "actual": fit.fitted + fit.residuals}, dates=x_tail)]
    unit_note = ("In log_space=True, fitted/actual series are in log(RV) space; next_forecast_variance_space is back-transformed with Duan smearing."
                 if log_sp else "Fitted, actual, and next_forecast are in realized-variance space.")
    if not log_sp and fit.next_forecast <= 0:
        notes.append("WARNING: the linear HAR forecast is not positive and is not a usable variance.")
    return {"tables": tables, "series": series, "text": ["Corsi (2009) HAR-RV fit.", unit_note, *notes]}


# ---------------------------------------------------------------------------------------- Engle DCC-GARCH(1,1)
def _run_dcc_garch(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    rets, names, dates, notes = _ret_panel(res, p["input_kind"], 120, max_cols=8)
    if rets.shape[1] < 2:
        raise InvalidInputError("dcc_garch supports 2 to 8 aligned columns")
    try:
        fit = vm.dcc_garch_fit(rets, demean=bool(p["demean"]))
    except (ValueError, RuntimeError) as exc:
        raise InvalidInputError(str(exc)) from None
    cols: dict[str, Any] = {}
    for i in range(rets.shape[1]):
        for j in range(i + 1, rets.shape[1]):
            cols[f"{names[i]}_{names[j]}"] = fit.corr_t[:, i, j]
    tables = [
        kv_block("DCC-GARCH(1,1) Summary", {
            "assets": ", ".join(names),
            "dcc_a": fit.a,
            "dcc_b": fit.b,
            "persistence_a_plus_b": fit.a + fit.b,
            "loglik_corr_stage": fit.loglik,
            "converged": fit.success,
        }),
        table_block("Unconditional Standardized Residual Correlation (Qbar)",
             ["asset", *names],
             [[names[i], *[float(fit.Qbar[i, j]) for j in range(len(names))]] for i in range(len(names))]),
    ]
    series = [series_block("Dynamic Conditional Correlations", cols, dates=dates)]
    return {"tables": tables, "series": series, "text": ["Engle (2002) two-step QML DCC-GARCH(1,1).", *notes]}


# -------------------------------------------------------------------------------------------- IV / 2SLS / GMM
def _run_iv_gmm(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    arr, names, _, notes = _raw_panel(res, 40, max_cols=20)
    ne = int(p["n_endog"])
    ni = int(p["n_instr"])
    if ni < ne:
        raise InvalidInputError(f"under-identified system: n_instr ({ni}) must be >= n_endog ({ne})")
    if arr.shape[1] < 1 + ne + ni:
        raise InvalidInputError(f"need at least 1 + n_endog + n_instr ({1 + ne + ni}) columns: [y, endog..., instr..., exog...]")
    y = arr[:, 0]
    X_endog = arr[:, 1 : 1 + ne]
    Z_excl = arr[:, 1 + ne : 1 + ne + ni]
    X_exog = arr[:, 1 + ne + ni :]
    n = len(y)
    X = np.column_stack([np.ones(n), X_endog, X_exog]) if X_exog.shape[1] else np.column_stack([np.ones(n), X_endog])
    Z = np.column_stack([np.ones(n), Z_excl, X_exog]) if X_exog.shape[1] else np.column_stack([np.ones(n), Z_excl])
    x_names = ["const", *names[1 : 1 + ne], *names[1 + ne + ni :]]
    endog_idx = list(range(1, 1 + ne))
    lags = int(p["hac_lags"])
    cov_t = "hac" if lags > 0 else "hc1"
    try:
        if p["method"] == "gmm":
            out = ivg.linear_gmm(y, X, Z, cov_type=cov_t, hac_lags=lags, max_iter=5, endog_idx=endog_idx)
        else:
            out = ivg.iv_2sls(y, X, Z, cov_type=cov_t, hac_lags=lags, endog_idx=endog_idx)
    except (ValueError, RuntimeError) as exc:
        raise InvalidInputError(str(exc)) from None
    tables = [
        kv_block("IV / GMM Summary", {
            "method": out.method,
            "cov_type": cov_t,
            "nobs": out.nobs,
            "first_stage_f": out.first_stage_f,
            "hansen_j": out.hansen_j,
            "hansen_df": out.hansen_df,
            "hansen_p": out.hansen_p,
            "dwh_stat": out.dwh_stat,
            "dwh_p": out.dwh_p,
        }),
        table_block("Estimated Parameters",
             ["regressor", "coef", "se", "t_stat", "p_value"],
             [[x_names[j], float(out.params[j]), float(out.se[j]), float(out.t_stats[j]), float(out.p_values[j])]
              for j in range(len(x_names))]),
    ]
    return {"tables": tables, "series": [], "text": [f"Dependent variable: {names[0]}.", *notes]}


# --------------------------------------------------------------------------------- Macro Probit / Taylor / Okun
def _run_macro_rules(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    arr, names, dates, notes = _raw_panel(res, 36, max_cols=10)
    mode = p["mode"]
    if mode == "probit":
        if arr.shape[1] < 2:
            raise InvalidInputError("probit mode requires [binary_y, predictor(s)...]")
        uniq = set(np.unique(arr[:, 0]))
        if not uniq.issubset({0.0, 1.0}) or len(uniq) < 2:
            raise InvalidInputError("probit mode requires a binary dependent column containing both 0 and 1")
        try:
            pr = rec.fit_probit(arr[:, 0], arr[:, 1:])
        except (ValueError, RuntimeError) as exc:
            raise InvalidInputError(str(exc)) from None
        pnames = ["const", *names[1:]]
        tables = [
            kv_block("Probit Summary", {
                "converged": pr.converged,
                "mcfadden_r2": pr.mcfadden_r2,
                "brier_score": pr.brier_score,
                "roc_auc": pr.roc_auc,
                "loglik": pr.loglik,
            }),
            table_block("Probit Coefficients",
                 ["term", "coef", "se", "z_stat", "p_value", "avg_marginal_effect"],
                 [[pnames[j], float(pr.params[j]), float(pr.se[j]), float(pr.z_stats[j]),
                   float(pr.p_values[j]), float(pr.avg_marginal_effects[j])] for j in range(len(pnames))]),
        ]
        series = [series_block("Predicted Recession Probability", {"prob": pr.pred_probs}, dates=dates)]
        return {"tables": tables, "series": series, "text": ["Binary probit MLE.", *notes]}
    if mode == "taylor":
        if arr.shape[1] < 3:
            raise InvalidInputError("taylor mode requires 3 columns: [policy_rate, inflation, output_gap]")
        try:
            tr = rec.estimate_taylor_rule(arr[:, 0], arr[:, 1], arr[:, 2], inertial=bool(p["inertial"]))
        except (ValueError, RuntimeError) as exc:
            raise InvalidInputError(str(exc)) from None
        return {"tables": [kv_block("Taylor Rule Estimate", tr)], "series": [], "text": ["OLS Taylor rule.", *notes]}
    if arr.shape[1] < 2:
        raise InvalidInputError("okun mode requires 2 columns: [delta_unemployment, gdp_growth]")
    try:
        ok = rec.estimate_okuns_law(arr[:, 0], arr[:, 1])
    except (ValueError, RuntimeError) as exc:
        raise InvalidInputError(str(exc)) from None
    return {"tables": [kv_block("Okun's Law Estimate", ok)], "series": [], "text": ["Difference-form Okun's law.", *notes]}


# ------------------------------------------------------------------------ Coherent / Spectral Risk & Kelly
def _run_coherent_risk(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    r, _, notes = _ret_series(res, p["input_kind"], 60)
    alpha = float(p["alpha"])
    gamma = float(p["gamma"])
    ppy = float(p.get("periods_per_year", 252))
    losses = -r
    cf_var = crd.cornish_fisher_var(r, alpha=alpha)
    gauss_var = float(-(np.mean(r) + float(np.std(r, ddof=1)) * float(norm.ppf(1.0 - alpha))))

    def _spec(u: np.ndarray) -> np.ndarray:
        return crd.exponential_spectrum(u, gamma=gamma)

    sr_val = crd.spectral_risk(losses, _spec)
    half = len(losses) // 2
    axioms = crd.verify_coherence_axioms(losses[:half], losses[half : 2 * half], _spec)
    # Kelly needs the arithmetic drift: simple returns (log-return mean is mu - sigma^2/2)
    rs = np.expm1(r) if p["input_kind"] == "price" else r
    mu_ann = float(np.mean(rs) * ppy)
    sd_ann = float(np.std(rs, ddof=1) * np.sqrt(ppy))
    kelly = crd.fractional_kelly(mu_ann, max(sd_ann, 1e-8), fraction=float(p["kelly_fraction"]), rf=float(p["rf_annual"]))
    tables = [
        kv_block("Tail & Spectral Risk Measures", {
            "alpha": alpha,
            "gaussian_var_loss": gauss_var,
            "cornish_fisher_var_loss": cf_var,
            "exponential_spectral_risk": sr_val,
            "spectral_gamma": gamma,
        }),
        kv_block("Coherence Axiom Checks (Acerbi 2002)", axioms),
        kv_block("Fractional Kelly Sizing (Annualized)", kelly),
    ]
    return {"tables": tables, "series": [], "text": ["Coherent/spectral risk measures and fractional Kelly bounds.", *notes]}


# ---------------------------------------------------------------------------------- Minimum-CDaR Portfolio LP
def _run_cdar_portfolio(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    rets, names, dates, notes = _ret_panel(res, p["input_kind"], 60, max_cols=15)
    n_assets = rets.shape[1]
    if n_assets < 2:
        raise InvalidInputError("cdar_portfolio supports 2 to 15 aligned columns")
    long_only = bool(p["long_only"])
    max_w = float(p["max_weight"])
    if long_only and max_w * n_assets < 1.0 - 1e-12:
        raise InvalidInputError(f"infeasible constraints: long_only with max_weight={max_w} and {n_assets} assets cannot sum to 1.0")
    try:
        opt = crd.cdar_portfolio_min(rets, alpha=float(p["alpha"]), long_only=long_only, max_weight=max_w)
    except (ValueError, RuntimeError) as exc:
        raise InvalidInputError(str(exc)) from None
    w = opt["weights"]
    pr = rets @ w
    ppy = float(p.get("periods_per_year", 252))
    # Uncompounded cumulative return matches Chekhlov-Uryasev-Zabarankin (2005) drawdown definition directly
    cum_uncomp = 1.0 + np.cumsum(pr)
    tables = [
        kv_block("Minimum-CDaR Portfolio Summary", {
            "alpha": float(p["alpha"]),
            "cdar_uncompounded": opt["cdar"],
            "dar_uncompounded": opt["dar"],
            "max_drawdown_uncompounded": opt["max_drawdown"],
            "ann_return": float(np.mean(pr) * ppy),
            "ann_vol": float(np.std(pr, ddof=1) * np.sqrt(ppy)),
        }),
        table_block("Optimal Weights", ["asset", "weight"], [[names[i], float(w[i])] for i in range(len(names))]),
    ]
    series = [
        series_block("CDaR Portfolio Cumulative Return (uncompounded)", {"equity_uncompounded": cum_uncomp}, dates=dates),
        series_block("CDaR Portfolio Drawdown (uncompounded)", {"drawdown_uncompounded": opt["drawdowns"]}, dates=dates),
    ]
    return {"tables": tables, "series": series, "text": ["Chekhlov-Uryasev-Zabarankin (2005) sparse CDaR LP (uncompounded equity & drawdown).", *notes]}


ANALYSES_EXT: list[Analysis] = [
    Analysis(
        id="johansen_vecm",
        title="Johansen Cointegration & VECM",
        description="Johansen trace/max-eigenvalue rank tests, VECM alpha/beta estimates, and Engle-Granger cross-check.",
        kind="panel",
        min_rows=60,
        params=[
            P("k_ar_diff", "int", 1, 0, 10),
            P("det_order", "int", 0, -1, 0),
            P("rank", "int", 0, 0, 5, description="0 = auto-select trace 5% rank"),
            P("input_kind", "str", "log_level", choices=["log_level", "level"]),
        ],
        fn=_run_johansen_vecm,
    ),
    Analysis(
        id="factor_grs_fmb",
        title="Factor Regressions, GRS & Fama-MacBeth",
        description="Time-series factor regressions (HAC SEs), Gibbons-Ross-Shanken F-test, and Fama-MacBeth + Shanken EIV.",
        kind="panel",
        min_rows=60,
        params=[
            P("n_factors", "int", 1, 1, 6, description="Last n_factors columns are treated as factors"),
            P("hac_lags", "int", 4, 0, 24),
            P("include_intercept", "bool", True),
            P("input_kind", "str", "price", choices=["price", "return"]),
        ],
        fn=_run_factor_grs_fmb,
    ),
    Analysis(
        id="har_rv",
        title="HAR-RV Realized Volatility (Corsi 2009)",
        description="Daily/weekly/monthly heterogeneous autoregressive volatility forecast with Newey-West HAC SEs.",
        kind="series",
        min_rows=60,
        params=[
            P("h", "int", 1, 1, 22),
            P("hac_lags", "int", 5, 0, 30),
            P("log_space", "bool", False, description="log-HAR (smearing-corrected); needs strictly positive RV, so zero returns are refused"),
            P("input_kind", "str", "price", choices=["price", "rv"]),
        ],
        fn=_run_har_rv,
    ),
    Analysis(
        id="dcc_garch",
        title="DCC-GARCH(1,1) Dynamic Correlations",
        description="Engle (2002) two-step QML dynamic conditional correlations and covariances.",
        kind="panel",
        min_rows=120,
        params=[
            P("demean", "bool", True),
            P("input_kind", "str", "price", choices=["price", "return"]),
        ],
        fn=_run_dcc_garch,
    ),
    Analysis(
        id="iv_gmm_reg",
        title="IV / 2SLS & Efficient Linear GMM",
        description="2SLS and iterated GMM with weak-instrument F / Cragg-Donald, Hansen J, and Durbin-Wu-Hausman tests.",
        kind="panel",
        min_rows=40,
        params=[
            P("n_endog", "int", 1, 1, 5),
            P("n_instr", "int", 1, 1, 10),
            P("method", "str", "2sls", choices=["2sls", "gmm"]),
            P("hac_lags", "int", 4, 0, 24),
        ],
        fn=_run_iv_gmm,
    ),
    Analysis(
        id="macro_recession_rules",
        title="Macro Probit, Taylor Rule & Okun's Law",
        description="Binary recession probit MLE, static/inertial Taylor rule, and difference-form Okun's law.",
        kind="panel",
        min_rows=36,
        params=[
            P("mode", "str", "probit", choices=["probit", "taylor", "okun"]),
            P("inertial", "bool", True),
        ],
        fn=_run_macro_rules,
    ),
    Analysis(
        id="coherent_risk_cdar",
        title="Coherent / Spectral Risk & Fractional Kelly",
        description="Cornish-Fisher VaR, exponential spectral risk (Acerbi 2002), coherence axiom checks, and Kelly sizing.",
        kind="series",
        min_rows=60,
        params=[
            P("alpha", "float", 0.95, 0.51, 0.999),
            P("gamma", "float", 5.0, 0.5, 50.0),
            P("kelly_fraction", "float", 0.5, 0.1, 2.0),
            P("rf_annual", "float", 0.0, 0.0, 0.25),
            P("periods_per_year", "int", 252, 1, 100000),
            P("input_kind", "str", "price", choices=["price", "return"]),
        ],
        fn=_run_coherent_risk,
    ),
    Analysis(
        id="cdar_portfolio",
        title="Minimum-CDaR Portfolio Optimization",
        description="Conditional Drawdown-at-Risk LP portfolio optimizer (Chekhlov, Uryasev & Zabarankin 2005).",
        kind="panel",
        min_rows=60,
        params=[
            P("alpha", "float", 0.95, 0.5, 0.999),
            P("long_only", "bool", True),
            P("max_weight", "float", 1.0, 0.1, 1.0),
            P("periods_per_year", "int", 252, 1, 100000),
            P("input_kind", "str", "price", choices=["price", "return"]),
        ],
        fn=_run_cdar_portfolio,
    ),
]
