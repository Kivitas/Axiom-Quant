"""Portfolio, stress/scenario and strategy-robustness analyses (analysis pack, auto-discovered by ``axiom.app.analyses``).

Everything here is computed ONLY from the user's dataset(s) and the parameters the user types (docs/APP_DATA_POLICY.md): no
bundled data, no default that looks like data (default weights are 1/N, stated in the result), nothing is filled or invented.
All outputs are model output under stated assumptions, not data and not investment advice.

Units and conventions
* Panel analyses use per-period simple returns (``input_kind='price'`` -> P_t/P_{t-1}-1 per column, listwise deletion of rows
  with a missing value, reported). Annualised numbers multiply the mean and the covariance by ``periods_per_year``.
* Expected returns are the SAMPLE means. They are extremely noisy (standard error of an annual mean = sigma/sqrt(years)); a
  mean-variance portfolio built on them is an error-maximiser. The covariance can be shrunk; the mean cannot be rescued by it.
* Typed objects (weights, views, shocks, factor lists, parameter grids) are JSON strings, e.g. ``{"A": 0.6, "B": 0.4}``.

Where each piece is validated (tests/test_app_portfolio.py): Ledoit-Wolf (identity target) and OAS against scikit-learn, the
constant-correlation LW against an independent loop implementation of the published formulas, frontier / tangency / min-variance /
max-diversification against closed forms and KKT conditions, Black-Litterman against the closed-form posterior and a hand
computed single-view case, factor OLS + Newey-West HAC against an explicit loop and statsmodels, scenario propagation against
OLS slopes, reverse stress against a constrained numerical minimiser, tail dependence and copula selection on simulated data
with known copulas, ES contributions against Euler's theorem, bootstrap intervals on iid and AR(1) data with known truth,
Kelly against the exact Bernoulli solution, trade Monte-Carlo ruin against the gambler's-ruin closed form.
"""

from __future__ import annotations

import itertools
import json
import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize, stats

from axiom.app import strategy
from axiom.app.kernel import (
    PERIODS,
    SEED,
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
    validate_params,
)
from axiom.app.state import InvalidInputError
from axiom.backtest import validation as val
from axiom.core.stats import wilson
from axiom.portfolio import hrp as hrp_mod
from axiom.portfolio import optimizers as opt
from axiom.portfolio import views as views_mod
from axiom.portfolio.shrinkage import qis
from axiom.risk import copulas as cop

PANEL_KIND = P("input_kind", "str", "price", choices=["price", "return"],
               description="price: simple returns are computed per column; return: columns already hold simple returns")
COV_METHODS = ["sample", "lw_identity", "lw_constant_corr", "oas", "qis"]
COV_PARAM = P("cov_method", "str", "lw_constant_corr", choices=COV_METHODS,
              description="covariance estimator: sample, Ledoit-Wolf (identity or constant-correlation target), OAS, or "
                          "quadratic-inverse shrinkage (qis)")
WEIGHTS_PARAM = P("weights", "str", "", description='JSON {"column": weight, ...}; empty = equal weights 1/N (a stand-in, not your holdings)')
WEIGHTS_NOTE = "No weights typed: equal weights 1/N were used (a stand-in, not your actual holdings)."


# ====================================================================================================================
# shared helpers
# ====================================================================================================================
def _levels(text: str) -> np.ndarray:
    """Probability / percentile levels (labels, not data) from a comma-separated string."""
    return np.array([float(x) for x in text.split(",")])


def parse_json(name: str, text: Any) -> Any:
    if text is None or (isinstance(text, str) and not text.strip()):
        return None
    try:
        return json.loads(text)
    except (TypeError, json.JSONDecodeError) as e:
        raise InvalidInputError(f"parameter {name!r} must be valid JSON: {e}") from None


def _num(name: str, v: Any) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
        raise InvalidInputError(f"{name}: {v!r} is not a finite number")
    return float(v)


def parse_weights(names: list[str], text: str, notes: list[str], *, normalise: bool = True) -> np.ndarray:
    d = parse_json("weights", text)
    n = len(names)
    if d is None:
        notes.append(WEIGHTS_NOTE)
        return np.full(n, 1.0 / n)
    if not isinstance(d, dict) or not d:
        raise InvalidInputError('weights must be a JSON object {"column": weight}')
    unknown = [k for k in d if k not in names]
    if unknown:
        raise InvalidInputError(f"weights name unknown column(s) {unknown}; available: {names}")
    w = np.array([_num(f"weight[{k}]", d.get(k, 0.0)) for k in names])
    s = w.sum()
    if abs(s) < 1e-12:
        raise InvalidInputError("weights sum to zero")
    if normalise and abs(s - 1.0) > 1e-9:
        w = w / s
        notes.append(f"weights typed sum to {s:.6g}: rescaled to sum to 1")
    if (w < 0).any():
        notes.append("negative weights = short positions (no borrow cost modelled)")
    return w


def panel_returns(res: Resolved, p: dict[str, Any], min_rows: int, what: str):
    pr = prep_panel(res, p["input_kind"])
    need_rows(len(pr.values), min_rows, what)
    return pr


# --------------------------------------------------------------------------------------------------- covariance
def _emp_cov(X: np.ndarray) -> np.ndarray:
    Xc = X - X.mean(0)
    return Xc.T @ Xc / len(X)  # maximum-likelihood normalisation, as in the shrinkage literature


def lw_identity(X: np.ndarray) -> tuple[np.ndarray, float]:
    """Ledoit-Wolf (2004) shrinkage toward mu*I; identical formula to ``sklearn.covariance.LedoitWolf``."""
    T, n = X.shape
    Xc = X - X.mean(0)
    S = Xc.T @ Xc / T
    mu = np.trace(S) / n
    d2 = float(np.sum((S - mu * np.eye(n)) ** 2) / n)
    b2 = float((np.sum(np.sum(Xc**2, axis=1) ** 2) / T - np.sum(S**2)) / T / n)  # (1/T^2) sum_t ||x x' - S||^2 / n
    b2 = min(max(b2, 0.0), d2)
    delta = b2 / d2 if d2 > 0 else 0.0
    return delta * mu * np.eye(n) + (1 - delta) * S, delta


def oas(X: np.ndarray) -> tuple[np.ndarray, float]:
    """Oracle Approximating Shrinkage (Chen, Wiesel, Eldar, Hero 2010); identical to ``sklearn.covariance.OAS``."""
    T, n = X.shape
    S = _emp_cov(X)
    alpha = float(np.mean(S**2))
    mu = np.trace(S) / n
    num = alpha + mu**2
    den = (T + 1.0) * (alpha - mu**2 / n)
    delta = 1.0 if den == 0 else min(num / den, 1.0)
    return delta * mu * np.eye(n) + (1 - delta) * S, float(delta)


def lw_constant_corr(X: np.ndarray) -> tuple[np.ndarray, float]:
    """Ledoit-Wolf (2003) shrinkage toward the constant-correlation matrix (published formulas, vectorised).

    Target F: sample variances on the diagonal and r_bar*sd_i*sd_j off it. Intensity = max(0, min(1, (pi - rho)/(gamma T))).
    The formulas are implemented from the paper's definitions (UNVERIFIED against the authors' reference code; the test
    compares with an independent loop implementation of the same definitions and checks the intensity on a population with
    exactly constant correlation)."""
    T, n = X.shape
    if n < 2:
        return _emp_cov(X), 0.0
    Xc = X - X.mean(0)
    S = Xc.T @ Xc / T
    var = np.diag(S).copy()
    sd = np.sqrt(var)
    rbar = (np.sum(S / np.outer(sd, sd)) - n) / (n * (n - 1))
    F = rbar * np.outer(sd, sd)
    np.fill_diagonal(F, var)
    Y = Xc**2
    phi_mat = Y.T @ Y / T - S**2  # sum_t (x_it x_jt - s_ij)^2 / T
    pi_hat = float(phi_mat.sum())
    term1 = (Xc**3).T @ Xc / T
    theta = term1 - var[:, None] * S  # theta_ij = mean[(x_i^2 - s_ii) x_i x_j... ] covariance of x_i^2 and x_i x_j
    np.fill_diagonal(theta, 0.0)
    rho_hat = float(np.trace(phi_mat) + rbar * np.sum((sd[None, :] / sd[:, None]) * theta))
    gamma = float(np.sum((S - F) ** 2))
    if gamma <= 0:
        return S, 0.0
    kappa = (pi_hat - rho_hat) / gamma
    delta = float(max(0.0, min(1.0, kappa / T)))
    return delta * F + (1 - delta) * S, delta


def estimate_cov(X: np.ndarray, method: str) -> tuple[np.ndarray, float | None]:
    """Per-period covariance and the shrinkage intensity (None for the plain sample covariance, ddof=1, and for QIS,
    which shrinks each eigenvalue by its own amount)."""
    if method == "sample":
        return np.cov(X, rowvar=False).reshape(X.shape[1], X.shape[1]), None
    if method == "lw_identity":
        return lw_identity(X)
    if method == "oas":
        return oas(X)
    if method == "lw_constant_corr":
        return lw_constant_corr(X)
    if method == "qis":
        try:
            return qis(X), None
        except ValueError as exc:
            raise InvalidInputError(f"cov_method 'qis' cannot be used on these columns: {exc}. Drop constant or collinear columns, "
                                    "bring the columns to comparable units, or choose another cov_method.") from None
    raise InvalidInputError(f"unknown cov_method {method!r}")


# p / n band in which the smallest QIS eigenvalues are shrunk far too little (n = observations - 1); see axiom.portfolio.shrinkage
QIS_UNSAFE = (0.8, 1.25)


def _checked_cov(X: np.ndarray, method: str, notes: list[str], inverted: bool = False) -> np.ndarray:
    """``inverted``: the caller solves against the whole matrix (minimum-variance / mean-variance weights)."""
    ratio = X.shape[1] / max(len(X) - 1, 1)
    unsafe = method == "qis" and QIS_UNSAFE[0] <= ratio <= QIS_UNSAFE[1]
    why = (f"qis with assets / observations = {ratio:.2f}, inside {QIS_UNSAFE[0]}-{QIS_UNSAFE[1]}: the smallest eigenvalues are "
           "shrunk far too little there (measured: the minimum-variance portfolio of 100 independent assets had a median 17 "
           "times the optimal variance at 100 observations)")
    if unsafe and inverted:
        raise InvalidInputError(f"refused: {why}. These weights invert the covariance matrix: choose another cov_method, or use "
                                "clearly more (or clearly fewer) observations than assets.")
    S, delta = estimate_cov(X, method)
    S = (S + S.T) / 2.0
    if method == "qis":
        notes.append("covariance: quadratic-inverse shrinkage (Ledoit-Wolf 2022): sample eigenvectors, shrunk eigenvalues; "
                     "assumes independent observations with finite fourth moments")
        if unsafe:
            notes.insert(0, f"WARNING: {why}. Do not build optimised weights from this matrix.")
    elif delta is not None:
        notes.append(f"covariance: {method}, shrinkage intensity {delta:.4f}")
    else:
        notes.append("covariance: plain sample covariance (ddof=1)")
    ev = np.linalg.eigvalsh(S)
    if ev.min() <= 1e-12 * max(ev.max(), 1e-300):
        raise InvalidInputError("the covariance matrix is singular (more assets than observations, or collinear columns): "
                                "use a shrinkage cov_method or drop columns")
    return S


# --------------------------------------------------------------------------------------------------- portfolio maths
def port_stats(w: np.ndarray, mu: np.ndarray, S: np.ndarray, rf: float = 0.0) -> dict[str, float]:
    var = float(w @ S @ w)
    vol = math.sqrt(max(var, 0.0))
    ret = float(w @ mu)
    sig = np.sqrt(np.diag(S))
    return {"return": ret, "vol": vol, "sharpe": (ret - rf) / vol if vol > 0 else float("nan"),
            "diversification_ratio": float(w @ sig) / vol if vol > 0 else float("nan")}


def risk_decomposition(w: np.ndarray, S: np.ndarray) -> dict[str, np.ndarray]:
    """Euler decomposition of volatility: marginal risk MR_i = (S w)_i / sigma_p; component risk CR_i = w_i MR_i, sum = sigma_p."""
    Sw = S @ w
    vol = math.sqrt(float(w @ Sw))
    mr = Sw / vol
    cr = w * mr
    return {"vol": vol, "marginal": mr, "component": cr, "fraction": cr / vol}


def max_diversification(S: np.ndarray, long_only: bool) -> np.ndarray:
    """Maximise (w' sigma)/sqrt(w'Sw) with sum w = 1: tangency portfolio of the 'returns' sigma (Choueifaty-Coignard 2008)."""
    sig = np.sqrt(np.diag(S))
    w = opt.max_sharpe(sig, S, long_only=long_only)
    assert w is not None  # sigma > 0 always
    return w


def frontier_unconstrained(mu: np.ndarray, S: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Closed-form Markowitz frontier (Merton 1972): minimise w'Sw s.t. 1'w = 1, mu'w = m for each target m. Returns weights (k x n)."""
    one = np.ones(len(mu))
    a, b = np.linalg.solve(S, one), np.linalg.solve(S, mu)
    A, B, C = one @ a, one @ b, mu @ b
    D = A * C - B**2
    return np.array([((C - B * m) * a + (A * m - B) * b) / D for m in targets])


def frontier_long_only(mu: np.ndarray, S: np.ndarray, n_points: int) -> np.ndarray:
    """Long-only frontier: exact active-set QP solutions of max mu'w - (lam/2) w'Sw over a lam grid, plus both end points."""
    scale = max(float(mu.max() - mu.min()), 1e-12) / float(np.mean(np.diag(S)))
    ws = [opt.min_variance(S, True)]
    for lam in scale * 10 ** np.linspace(-2.5, 2.5, n_points):
        ws.append(opt.mean_variance(mu, S, float(lam), True))
    k = int(np.argmax(mu))
    e = np.zeros(len(mu))
    e[k] = 1.0
    ws.append(e)
    W = np.array(ws)
    vol = np.sqrt(np.einsum("ij,jk,ik->i", W, S, W))
    ret = W @ mu
    keep = ret >= ret[0] - 1e-12  # efficient part only
    W, vol = W[keep], vol[keep]
    order = np.argsort(vol)
    W, vol = W[order], vol[order]
    dedupe = np.concatenate([[True], np.diff(vol) > 1e-12])
    return W[dedupe]


# ====================================================================================================================
# 1. frontier, risk contributions, HRP, Black-Litterman, factors
# ====================================================================================================================
def a_frontier(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    pr = panel_returns(res, p, 60, "efficient frontier")
    X, names, ppy, rf = pr.values, pr.names, p["periods_per_year"], p["rf"]
    T, n = X.shape
    notes = list(pr.notes)
    S = _checked_cov(X, p["cov_method"], notes, inverted=True) * ppy
    mu = X.mean(0) * ppy
    sig = np.sqrt(np.diag(S))
    ex = mu - rf
    port: dict[str, tuple[str, np.ndarray]] = {}
    for lo, tag in ((False, "unconstrained (shorts allowed)"), (True, "long-only")):
        port[f"min-variance | {tag}"] = (tag, opt.min_variance(S, lo))
        if lo:
            wt = opt.max_sharpe(ex, S, True)
            if wt is None:
                notes.append("long-only tangency undefined: no asset has a positive sample excess return (rf too high or all "
                             "means negative); it is omitted")
            else:
                port[f"tangency (max Sharpe) | {tag}"] = (tag, wt)
        else:
            wt = np.linalg.solve(S, ex)
            if wt.sum() <= 1e-12:
                notes.append("unconstrained tangency undefined: 1' S^-1 (mu - rf) <= 0 (the max-Sharpe direction is net short); omitted")
            else:
                port[f"tangency (max Sharpe) | {tag}"] = (tag, wt / wt.sum())
        port[f"max-diversification | {tag}"] = (tag, max_diversification(S, lo))
    port["equal weight 1/N | long-only"] = ("long-only", np.full(n, 1.0 / n))
    rows, rc_rows = [], []
    for name, (tag, w) in port.items():
        s = port_stats(w, mu, S, rf)
        rows.append([name, tag, s["return"], s["vol"], s["sharpe"], s["diversification_ratio"]] + list(w))
    cols = ["portfolio", "constraint", "expected return (sample mean, ann.)", "volatility (ann.)", "Sharpe (vs rf)",
            "diversification ratio"] + names
    rd = {k: risk_decomposition(w, S) for k, (_, w) in port.items()}
    rc_rows = [[names[i]] + [rd[k]["fraction"][i] for k in port] for i in range(n)]
    mr_rows = [[names[i]] + [rd[k]["marginal"][i] for k in port] for i in range(n)]
    npts = p["n_points"]
    uc_targets = np.linspace(float(opt.min_variance(S, False) @ mu), float(mu.max()), npts)
    Wu = frontier_unconstrained(mu, S, uc_targets)
    Wl = frontier_long_only(mu, S, npts)
    vol_u = np.sqrt(np.einsum("ij,jk,ik->i", Wu, S, Wu))
    vol_l = np.sqrt(np.einsum("ij,jk,ik->i", Wl, S, Wl))
    series = [series_block("Efficient frontier, shorts allowed (closed form)", {"expected return": uc_targets}, x=vol_u,
                   x_label="volatility (annualised)"),
              series_block("Efficient frontier, long-only (active-set QP)", {"expected return": Wl @ mu}, x=vol_l,
                   x_label="volatility (annualised)"),
              series_block("Single assets (return vs volatility)", {"expected return": mu}, x=sig, x_label="volatility (annualised)")]
    se_mu = sig / math.sqrt(T / ppy)
    text = notes + [
        f"{T} observations ({T / ppy:.2f} years at {ppy} periods/year). The standard error of each annual mean return is "
        f"{se_mu.min():.4g} to {se_mu.max():.4g}: expected returns are the sample means and are very imprecise, so the "
        "tangency / frontier portfolios are estimation-error maximisers. Min-variance and max-diversification use only the covariance "
        "and are more stable.",
        "Long-only portfolios solve exact active-set QPs; shorts-allowed portfolios are closed forms (Merton). No transaction "
        "costs, taxes, leverage limits or position caps are modelled. Past sample moments are not forecasts.",
        "Shrinkage: Ledoit-Wolf/OAS reduce covariance estimation error; they do nothing for the noise in expected returns."]
    return {"tables": [table_block("Portfolios", cols, rows, "weights are in the right-hand columns (sum to 1)"),
                       table_block("Risk contribution (fraction of portfolio variance) by portfolio", ["asset"] + list(port), rc_rows,
                            "w_i (S w)_i / w'Sw; sums to 1 per column; negative for hedging positions"),
                       table_block("Marginal risk contribution d sigma_p / d w_i by portfolio", ["asset"] + list(port), mr_rows)],
            "series": series, "text": text}


def a_risk(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    pr = panel_returns(res, p, 40, "risk decomposition")
    X, names, ppy = pr.values, pr.names, p["periods_per_year"]
    notes = list(pr.notes)
    S = _checked_cov(X, p["cov_method"], notes) * ppy
    w = parse_weights(names, p["weights"], notes)
    rd = risk_decomposition(w, S)
    sig = np.sqrt(np.diag(S))
    mu = X.mean(0) * ppy
    st = port_stats(w, mu, S)
    tab = table_block("Risk decomposition (annualised)",
               ["asset", "weight", "stand-alone vol", "marginal risk", "component risk", "% of portfolio risk"],
               [[names[i], w[i], sig[i], rd["marginal"][i], rd["component"][i], rd["fraction"][i]] for i in range(len(names))],
               "component risks sum to the portfolio volatility (Euler); fractions sum to 1")
    summ = kv_block("Portfolio", {"volatility (ann.)": rd["vol"], "diversification ratio": st["diversification_ratio"],
                             "weighted-average stand-alone vol": float(w @ sig),
                             "effective number of risk bets 1/sum(fraction^2)": float(1.0 / np.sum(rd["fraction"] ** 2))})
    return {"tables": [summ, tab], "series": [series_block("Risk share by asset", {"fraction of risk": rd["fraction"]}, x=names, x_label="asset")],
            "text": notes + ["Decomposition is of VOLATILITY (a symmetric measure) under a fixed-weight, covariance-only model. It says "
                             "nothing about tail co-movement; see the expected-shortfall contribution analysis for that. Constant "
                             "weights imply continuous rebalancing."]}


def a_hrp(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    pr = panel_returns(res, p, 60, "hierarchical risk parity")
    X, names = pr.values, pr.names
    notes = list(pr.notes)
    S = _checked_cov(X, p["cov_method"], notes)
    out = hrp_mod.hrp_weights(S, p["linkage"])
    w, order, link = out["w"], out["order"], out["link"]
    n = len(names)
    iv = 1.0 / np.diag(S)
    iv /= iv.sum()
    rd_h, rd_e = risk_decomposition(w, S), risk_decomposition(np.full(n, 1.0 / n), S)
    tabs = [table_block("HRP weights", ["asset", "HRP weight", "inverse-variance weight", "equal weight"],
                 [[names[i], w[i], iv[i], 1.0 / n] for i in range(n)]),
            table_block("Dendrogram leaf order (quasi-diagonalisation)", ["position", "asset"], [[k + 1, names[i]] for k, i in enumerate(order)],
                 "similar assets are adjacent; recursive bisection allocates by inverse cluster variance (Lopez de Prado 2016)"),
            kv_block("Volatility (per period, same units as the data)", {"HRP": rd_h["vol"], "equal weight": rd_e["vol"]})]
    if link is not None:
        tabs.append(table_block("Linkage (merge tree for a dendrogram)", ["step", "left node", "right node", "distance", "size"],
                         [[k + 1, int(r[0]), int(r[1]), float(r[2]), int(r[3])] for k, r in enumerate(link)],
                         "node ids < N are the assets in column order; node N+k is the cluster created at step k+1"))
    return {"tables": tabs, "series": [series_block("HRP weight by leaf order", {"weight": w[order]}, x=[names[i] for i in order], x_label="asset")],
            "text": notes + ["HRP needs no matrix inversion and no expected returns; it is a heuristic (not an optimum of any stated "
                             f"objective). Linkage '{p['linkage']}' on the correlation distance sqrt((1-rho)/2); the order and the "
                             "weights depend on that choice."]}


def parse_views(names: list[str], text: str) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    v = parse_json("views", text)
    if v is None:
        return np.zeros((0, len(names))), np.zeros(0), None
    if isinstance(v, dict):
        v = [v]
    if not isinstance(v, list):
        raise InvalidInputError('views must be a JSON list of {"weights": {col: w}, "value": q, "sd": s (optional)}')
    Pm, Q, sd = [], [], []
    for k, item in enumerate(v):
        if not isinstance(item, dict) or "weights" not in item or "value" not in item or not isinstance(item["weights"], dict):
            raise InvalidInputError(f'view {k + 1}: need {{"weights": {{col: w}}, "value": q}}')
        row = np.zeros(len(names))
        for c, wv in item["weights"].items():
            if c not in names:
                raise InvalidInputError(f"view {k + 1}: unknown column {c!r}; available: {names}")
            row[names.index(c)] = _num(f"view {k + 1} weight[{c}]", wv)
        if not np.any(row):
            raise InvalidInputError(f"view {k + 1} has all-zero weights")
        Pm.append(row)
        Q.append(_num(f"view {k + 1} value", item["value"]))
        s = item.get("sd")
        sd.append(np.nan if s is None else _num(f"view {k + 1} sd", s))
        if s is not None and sd[-1] <= 0:
            raise InvalidInputError(f"view {k + 1}: sd must be positive")
    return np.array(Pm), np.array(Q), np.array(sd)


def a_black_litterman(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    pr = panel_returns(res, p, 60, "Black-Litterman")
    X, names, ppy = pr.values, pr.names, p["periods_per_year"]
    notes = list(pr.notes)
    S = _checked_cov(X, p["cov_method"], notes, inverted=True) * ppy
    n = len(names)
    wm = parse_weights(names, p["market_weights"], notes) if p["market_weights"].strip() else np.full(n, 1.0 / n)
    if not p["market_weights"].strip():
        notes.append("no market weights typed: the equilibrium prior uses equal weights 1/N, which is NOT a market-cap portfolio; "
                     "type the weights you want the prior to be consistent with")
    Pm, Q, sd = parse_views(names, p["views"])
    pi = views_mod.implied_equilibrium_returns(S, wm, p["delta"])
    tau = p["tau"]
    if len(Q) == 0:
        mu_post, M = pi, tau * S
        notes.append("no views typed: the posterior equals the equilibrium prior")
    else:
        Om = np.diag(p["omega_scale"] * np.diag(Pm @ (tau * S) @ Pm.T))
        for k in range(len(Q)):
            if np.isfinite(sd[k]):
                Om[k, k] = sd[k] ** 2
        bl = views_mod.black_litterman(S, pi, Pm, Q, Om, tau)
        mu_post, M = bl["mu"], bl["M"]
        notes.append("view uncertainty Omega_kk = typed sd^2 where given, otherwise omega_scale * (P tau S P')_kk (He-Litterman)")
    w_prior = np.linalg.solve(p["delta"] * S, pi)
    w_post = np.linalg.solve(p["delta"] * S, mu_post)
    tabs = [table_block("Prior vs posterior expected returns (annualised)", ["asset", "market weight", "equilibrium return pi",
                                                                      "posterior mean", "change", "posterior s.d. of the mean"],
                 [[names[i], wm[i], pi[i], mu_post[i], mu_post[i] - pi[i], math.sqrt(max(M[i, i], 0.0))] for i in range(n)]),
            table_block("Unconstrained mean-variance weights (w = (delta S)^-1 mu)", ["asset", "prior", "posterior", "difference"],
                 [[names[i], w_prior[i], w_post[i], w_post[i] - w_prior[i]] for i in range(n)],
                 "prior weights reproduce the typed market weights by construction (reverse optimisation); they are not rescaled "
                 "to sum to 1 (the remainder is cash)")]
    if len(Q):
        tabs.append(table_block("Views", ["#", "view (portfolio of columns)", "typed value (ann.)", "posterior value P mu", "prior value P pi"],
                         [[k + 1, " ".join(f"{Pm[k, i]:+g}*{names[i]}" for i in range(n) if Pm[k, i] != 0), Q[k], float(Pm[k] @ mu_post),
                           float(Pm[k] @ pi)] for k in range(len(Q))]))
    return {"tables": tabs, "series": [],
            "text": notes + ["Black-Litterman (He-Litterman 1999 'master formula'): mu = pi + tau S P' (P tau S P' + Omega)^-1 (Q - P pi). "
                             "The views, delta, tau and the market weights are YOURS: the output is only as good as they are, and "
                             "tau / Omega scaling is a modelling choice with no data-driven answer. Views are annualised returns on "
                             "the stated combination of columns; sample covariance is used for Sigma."]}


# --------------------------------------------------------------------------------------------------- factor regression
def ols_hac(y: np.ndarray, Z: np.ndarray, lags: int) -> dict[str, np.ndarray]:
    """OLS of y on Z (Z includes the constant). Newey-West (Bartlett) HAC covariance without small-sample correction:
    V = (Z'Z)^-1 [Gamma_0 + sum_l (1 - l/(L+1)) (Gamma_l + Gamma_l')] (Z'Z)^-1 with Gamma_l = sum_t u_t u_{t-l}' (u_t = z_t e_t)."""
    T, k = Z.shape
    beta, *_ = np.linalg.lstsq(Z, y, rcond=None)
    e = y - Z @ beta
    U = Z * e[:, None]
    Om = U.T @ U
    for lag in range(1, lags + 1):
        G = U[lag:].T @ U[:-lag]
        Om = Om + (1.0 - lag / (lags + 1.0)) * (G + G.T)
    Zi = np.linalg.inv(Z.T @ Z)
    V = Zi @ Om @ Zi
    se = np.sqrt(np.diag(V))
    ssr, sst = float(e @ e), float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ssr / sst if sst > 0 else float("nan")
    return {"beta": beta, "se": se, "resid": e, "r2": r2, "adj_r2": 1.0 - (1.0 - r2) * (T - 1) / (T - k), "cov": V}


def a_factor(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    pr = panel_returns(res, p, 60, "factor regression")
    X, names, ppy = pr.values, pr.names, p["periods_per_year"]
    notes = list(pr.notes)
    fl = parse_json("factor_columns", p["factor_columns"])
    if not isinstance(fl, list) or not fl or not all(isinstance(c, str) for c in fl):
        raise InvalidInputError('factor_columns must be a JSON list of column names, e.g. ["MKT", "SMB"]')
    bad = [c for c in fl if c not in names]
    if bad or len(set(fl)) != len(fl):
        raise InvalidInputError(f"factor_columns must be distinct selected columns; unknown: {bad}; available: {names}")
    fi = [names.index(c) for c in fl]
    ai = [i for i in range(len(names)) if i not in fi]
    if not ai:
        raise InvalidInputError("select at least one non-factor column to explain")
    T = len(X)
    k = len(fi)
    need_rows(T, k + 30, "factor regression")
    Fm = X[:, fi]
    lags = p["hac_lags"] if p["hac_lags"] >= 0 else int(np.floor(4 * (T / 100.0) ** (2.0 / 9.0)))
    Z = np.column_stack([np.ones(T), Fm])
    rows, att = [], []
    fits = {}
    for i in ai:
        f = ols_hac(X[:, i], Z, lags)
        fits[names[i]] = f
        b, se = f["beta"], f["se"]
        rows.append([names[i], b[0] * ppy, b[0] / se[0]] + [v for j in range(k) for v in (b[1 + j], b[1 + j] / se[1 + j])]
                    + [f["r2"], f["adj_r2"]])
        mean_ret = float(X[:, i].mean() * ppy)
        att.append([names[i], mean_ret, b[0] * ppy] + [b[1 + j] * float(Fm[:, j].mean()) * ppy for j in range(k)])
    cols = ["asset", "alpha (ann.)", "alpha t (HAC)"] + [c for f in fl for c in (f"beta {f}", f"t {f} (HAC)")] + ["R2", "adj R2"]
    tabs = [table_block(f"Factor regression (OLS, Newey-West HAC, {lags} lags)", cols, rows,
                 "alpha is annualised (per-period intercept x periods/year); t-statistics use the HAC covariance"),
            table_block("Return attribution (annualised mean return = alpha + sum beta_k * mean factor_k)",
                 ["asset", "mean return", "alpha"] + [f"{f} contribution" for f in fl], att,
                 "exact identity for OLS with an intercept (residuals average to zero); contributions are NOT a causal claim")]
    series = []
    w = p["rolling_window"]
    target = p["target"] or names[ai[0]]
    if target not in [names[i] for i in ai]:
        raise InvalidInputError(f"target {target!r} must be one of the non-factor columns {[names[i] for i in ai]}")
    if w > 0:
        if w <= k + 5 or w > T:
            raise InvalidInputError(f"rolling_window must be between {k + 6} and the number of observations {T}")
        y = X[:, names.index(target)]
        B = np.full((T, k), np.nan)
        for t in range(w - 1, T):
            B[t] = np.linalg.lstsq(Z[t - w + 1: t + 1], y[t - w + 1: t + 1], rcond=None)[0][1:]
        series.append(series_block(f"Rolling {w}-period factor exposures of {target}", {f"beta {f}": B[:, j] for j, f in enumerate(fl)}, pr.index,
                           x=None if pr.index else list(range(T))))
    ts = {"R2 of the fitted regression": fits[target]["r2"]}
    notes.append("all columns (factors included) were transformed the same way (input_kind); factors must be returns on the same "
                 "frequency/dates as the assets (rows with any missing value were dropped)")
    return {"tables": tabs + [kv_block(f"Detail for {target}", ts)], "series": series,
            "text": notes + [f"HAC (Bartlett kernel, {lags} lags) is robust to autocorrelation and heteroskedasticity but its finite-sample "
                             "behaviour is poor with few observations or many factors. Betas are in-sample associations, unstable "
                             "over time (see the rolling exposure); omitted factors bias them. R2 is not out-of-sample skill."]}


# ====================================================================================================================
# 2. stress and scenario analysis
# ====================================================================================================================
def window_pnl(X: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-asset compounded return over every k-bar window starting at each t (start .. start+k-1), shape (T-k+1, N)."""
    L = np.log1p(np.clip(X, -0.999999, None))
    c = np.vstack([np.zeros(X.shape[1]), np.cumsum(L, axis=0)])
    A = np.expm1(c[k:] - c[:-k])
    return A, np.arange(len(A))


def worst_windows(pnl: np.ndarray, k: int, n_worst: int) -> list[int]:
    """Greedy: lowest windows first, skipping any that overlap one already chosen."""
    chosen: list[int] = []
    for s in np.argsort(pnl, kind="stable"):
        if all(abs(int(s) - c) >= k for c in chosen):
            chosen.append(int(s))
            if len(chosen) == n_worst:
                break
    return chosen


def a_hist_stress(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    pr = panel_returns(res, p, 30, "historical stress")
    X, names = pr.values, pr.names
    notes = list(pr.notes)
    k = p["window"]
    T = len(X)
    need_rows(T, 3 * k, f"historical stress over {k}-bar windows")
    w = parse_weights(names, p["weights"], notes)
    A, _ = window_pnl(X, k)
    pnl = A @ w  # buy-and-hold from the window start with the typed weights: contributions add up exactly
    idx = worst_windows(pnl, k, p["n_worst"])
    labels = pr.index
    rows, crow = [], []
    for rank, s in enumerate(idx, 1):
        a, b = (labels[s], labels[s + k - 1]) if labels else (s, s + k - 1)
        rows.append([rank, a, b, float(pnl[s])] + [float(w[i] * A[s, i]) for i in range(len(names))])
        crow.append([rank, a, b] + [float(A[s, i]) for i in range(len(names))])
    q = np.quantile(pnl, _levels("1,5,25,50,75,95,99") / 100)
    tabs = [table_block(f"Worst {len(idx)} non-overlapping {k}-bar windows (buy-and-hold from window start)",
                 ["rank", "start", "end", "portfolio return"] + [f"{n} contribution (w x return)" for n in names], rows,
                 "contributions sum to the portfolio return of the window"),
            table_block("Asset returns in those windows", ["rank", "start", "end"] + names, crow),
            kv_block(f"Distribution of all {len(pnl)} overlapping {k}-bar portfolio returns",
                {"minimum": float(pnl.min()), "p1": q[0], "p5": q[1], "p25": q[2], "median": q[3], "p75": q[4], "p95": q[5],
                 "p99": q[6], "maximum": float(pnl.max())},
                "overlapping windows are strongly dependent: the effective number of independent windows is about T/k")]
    cum = np.cumsum(np.log1p(np.clip(X @ w, -0.999999, None)))
    series = [series_block("k-bar portfolio return (window start)", {"portfolio": pnl}, labels[: len(pnl)] if labels else None,
                   x=None if labels else list(range(len(pnl)))),
              series_block("Cumulative log return of the constant-weight portfolio", {"portfolio": cum}, labels,
                   x=None if labels else list(range(T)))]
    return {"tables": tabs, "series": series,
            "text": notes + [f"{T} observations: the worst window is the worst of what happened in YOUR sample, not a bound on what can happen. "
                             "Windows with the weights fixed at the window start (no rebalancing inside the window). Past crises not in "
                             "the sample are invisible here."]}


def parse_scenarios(names: list[str], text: str) -> dict[str, dict[str, float]]:
    v = parse_json("shocks", text)
    if v is None:
        raise InvalidInputError('type at least one scenario in "shocks", e.g. {"A": -0.10} or {"crash": {"A": -0.1, "B": -0.05}}')
    if not isinstance(v, dict) or not v:
        raise InvalidInputError("shocks must be a non-empty JSON object")
    if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v.values()):
        v = {"scenario": v}
    out: dict[str, dict[str, float]] = {}
    for sname, sh in v.items():
        if not isinstance(sh, dict) or not sh:
            raise InvalidInputError(f"scenario {sname!r} must be an object {{column: shocked return}}")
        for c in sh:
            if c not in names:
                raise InvalidInputError(f"scenario {sname!r}: unknown column {c!r}; available: {names}")
        if len(sh) >= len(names):
            raise InvalidInputError(f"scenario {sname!r} shocks every column: leave at least one column free to be inferred, or "
                                    "just apply the shocks directly")
        out[sname] = {c: _num(f"{sname}[{c}]", x) for c, x in sh.items()}
    return out


def conditional_shock(mu: np.ndarray, S: np.ndarray, shocked: list[int], values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Gaussian conditional mean and covariance of the free assets given the shocked ones:
    E[r_f | r_s = x] = mu_f + S_fs S_ss^-1 (x - mu_s);  Cov = S_ff - S_fs S_ss^-1 S_sf.  (= OLS slopes of r_f on r_s.)"""
    n = len(mu)
    free = [i for i in range(n) if i not in shocked]
    Sss = S[np.ix_(shocked, shocked)]
    Sfs = S[np.ix_(free, shocked)]
    B = np.linalg.solve(Sss, Sfs.T).T
    m = mu.copy()
    m[free] = mu[free] + B @ (values - mu[shocked])
    m[shocked] = values
    C = np.zeros((n, n))
    C[np.ix_(free, free)] = S[np.ix_(free, free)] - B @ Sfs.T
    return m, C


def a_scenario(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    pr = panel_returns(res, p, 60, "scenario analysis")
    X, names = pr.values, pr.names
    notes = list(pr.notes)
    S = _checked_cov(X, p["cov_method"], notes)
    mu = X.mean(0)
    w = parse_weights(names, p["weights"], notes)
    sc = parse_scenarios(names, p["shocks"])
    rows, tabs = [], []
    for sname, sh in sc.items():
        shocked = [names.index(c) for c in sh]
        m, C = conditional_shock(mu, S, shocked, np.array([sh[c] for c in sh]))
        sd_p = math.sqrt(max(float(w @ C @ w), 0.0))
        pnl = float(w @ m)
        rows.append([sname, ", ".join(f"{c}={v:+.4g}" for c, v in sh.items()), pnl, sd_p, pnl - 1.96 * sd_p, pnl + 1.96 * sd_p])
        tabs.append(table_block(f"Scenario {sname!r}: asset returns", ["asset", "shocked or implied", "return", "weight", "contribution"],
                         [[names[i], "typed shock" if names[i] in sh else "implied by estimated betas", float(m[i]), float(w[i]),
                           float(w[i] * m[i])] for i in range(len(names))]))
    summary = table_block("Scenario results (one period of the data's frequency)",
                   ["scenario", "typed shocks", "portfolio return", "s.d. of the unshocked part", "approx. 95% low", "approx. 95% high"], rows,
                   "s.d. and band come from the Gaussian residual covariance of the unshocked assets")
    return {"tables": [summary] + tabs, "series": [],
            "text": notes + ["Unshocked assets are set to their conditional expectation given the shock under a linear-Gaussian model fitted to your "
                             "sample (equal to OLS regression slopes). Betas are estimated on typical days at your data frequency: in crises "
                             "correlations and betas typically rise and tails are fatter, so this likely UNDERSTATES stress losses. "
                             "Shocks should be read as a return over one period of your data's frequency (e.g. one day for daily data)."]}


def reverse_stress(mu: np.ndarray, S: np.ndarray, w: np.ndarray, loss: float) -> dict[str, Any]:
    """Most likely shock (minimum Mahalanobis distance) that makes the portfolio return equal -loss:
    min (x-mu)'S^-1(x-mu) s.t. w'x = -loss  =>  x* = mu - S w (loss + w'mu)/(w'S w), distance d = |loss + w'mu|/sqrt(w'S w)."""
    sp2 = float(w @ S @ w)
    gap = loss + float(w @ mu)
    x = mu - (S @ w) * gap / sp2
    return {"x": x, "distance": abs(gap) / math.sqrt(sp2), "z": (-loss - float(w @ mu)) / math.sqrt(sp2), "sigma_p": math.sqrt(sp2)}


def a_reverse(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    pr = panel_returns(res, p, 60, "reverse stress test")
    X, names = pr.values, pr.names
    notes = list(pr.notes)
    h = p["horizon"]
    S = _checked_cov(X, p["cov_method"], notes) * h
    mu = X.mean(0) * h
    w = parse_weights(names, p["weights"], notes)
    loss = p["target_loss"]
    r = reverse_stress(mu, S, w, loss)
    prob = float(stats.norm.cdf(r["z"]))
    A, _ = window_pnl(X, h)
    emp = float(np.mean(A @ w <= -loss))
    n_ev = int(np.sum(A @ w <= -loss))
    tab = table_block("Most likely shock producing the target loss", ["asset", "weight", "shock", "shock in own s.d. units", "contribution"],
               [[names[i], w[i], r["x"][i], (r["x"][i] - mu[i]) / math.sqrt(S[i, i]), w[i] * r["x"][i]] for i in range(len(names))],
               "contributions sum to -target_loss (up to the typed weights); shock = minimum Mahalanobis-distance move")
    summ = kv_block(f"Target: portfolio loses {loss:.4g} over {h} period(s)",
               {"Mahalanobis distance (sigma units of the joint move)": r["distance"],
                "portfolio s.d. over the horizon": r["sigma_p"],
                "Gaussian probability of a loss at least this large": prob,
                f"empirical frequency in your data ({len(A)} overlapping windows)": emp,
                "empirical number of such windows": n_ev})
    txt = ["Gaussian reverse stress test (most probable scenario on the loss hyperplane, Studer / Breuer-Csiszar): it answers 'which "
           "market move is the least unlikely way to lose this much', under the fitted covariance.",
           "Horizon scaling multiplies mean and covariance by the horizon (iid assumption); the empirical frequency uses your overlapping "
           "windows (dependent, and zero events means the loss was not seen in this sample, not that it cannot happen)."]
    if n_ev == 0:
        txt.append("No window in your data reached this loss: the Gaussian probability may understate fat tails.")
    return {"tables": [summ, tab], "series": [], "text": notes + txt}


# ---- tail dependence and copulas -------------------------------------------------------------------------------------
def gumbel_logc(u: np.ndarray, theta: float) -> np.ndarray:
    x, y = -np.log(np.clip(u[:, 0], 1e-10, 1 - 1e-10)), -np.log(np.clip(u[:, 1], 1e-10, 1 - 1e-10))
    A = (x**theta + y**theta) ** (1.0 / theta)
    return -A + (theta - 1.0) * (np.log(x) + np.log(y)) + np.log(A + theta - 1.0) + (1.0 - 2.0 * theta) * np.log(A) + x + y


class CopulaFit(cop.CopulaFit):
    """axiom.risk.copulas.CopulaFit that also knows the one-parameter Gumbel family (for AIC / BIC)."""

    @property
    def k(self) -> int:
        return 1 if self.family == "gumbel" else super().k


def _wrap(f: cop.CopulaFit) -> CopulaFit:
    return CopulaFit(f.family, f.params, f.loglik, f.n)


def fit_gumbel(u: np.ndarray) -> cop.CopulaFit:
    r = optimize.minimize_scalar(lambda z: -gumbel_logc(u, 1.0 + math.exp(z)).sum(), bounds=(math.log(1e-3), math.log(49.0)),
                                 method="bounded", options={"xatol": 1e-8})
    return CopulaFit("gumbel", {"theta": 1.0 + math.exp(r.x)}, float(-r.fun), len(u))


def sim_gumbel(n: int, theta: float, rng: np.random.Generator) -> np.ndarray:
    """Marshall-Olkin: U_i = exp(-(E_i / V)^(1/theta)), V positive stable with Laplace transform exp(-t^(1/theta)) (Chambers-Mallows-Stuck)."""
    a = 1.0 / theta
    if a == 1.0:
        return rng.random((n, 2))
    th = rng.uniform(-math.pi / 2, math.pi / 2, n)
    w = rng.exponential(1.0, n)
    s = np.sin(a * (th + math.pi / 2))
    V = s / np.cos(th) ** (1.0 / a) * (np.cos(th - a * (th + math.pi / 2)) / w) ** ((1.0 - a) / a)
    E = rng.exponential(1.0, (n, 2))
    return np.exp(-((E / V[:, None]) ** a))


def gumbel_tail_dependence(theta: float) -> tuple[float, float]:
    return 0.0, float(2.0 - 2.0 ** (1.0 / theta))


def _simulate_family(fit: cop.CopulaFit, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if fit.family == "gumbel":
        return sim_gumbel(n, fit.params["theta"], rng)
    return cop.simulate(fit.family, n, rng, **fit.params)


def _asym_tail(fit: cop.CopulaFit) -> tuple[float, float]:
    return gumbel_tail_dependence(fit.params["theta"]) if fit.family == "gumbel" else fit.tail_dependence()


def _emp_copula_grid(u: np.ndarray, grid: np.ndarray) -> np.ndarray:
    return np.array([[np.mean((u[:, 0] <= a) & (u[:, 1] <= b)) for b in grid] for a in grid])


def tail_curve_row(u: np.ndarray, q: float) -> dict[str, float]:
    n = len(u)
    lo_den = int(np.sum(u[:, 0] <= q))
    up_den = int(np.sum(u[:, 0] > 1 - q))
    lo_k = int(np.sum((u[:, 0] <= q) & (u[:, 1] <= q)))
    up_k = int(np.sum((u[:, 0] > 1 - q) & (u[:, 1] > 1 - q)))
    llo, lhi = wilson(lo_k, lo_den)
    ulo, uhi = wilson(up_k, up_den)
    return {"q": q, "lower": lo_k / max(lo_den, 1), "lower_lo": llo, "lower_hi": lhi, "upper": up_k / max(up_den, 1),
            "upper_lo": ulo, "upper_hi": uhi, "n_joint_lower": lo_k, "n_joint_upper": up_k, "n": n}


def a_tail_dep(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    pr = panel_returns(res, p, 250, "tail dependence")
    X, names = pr.values, pr.names
    notes = list(pr.notes)
    a, b = p["col_a"] or names[0], p["col_b"] or names[1]
    for c in (a, b):
        if c not in names:
            raise InvalidInputError(f"column {c!r} not in the selection {names}")
    if a == b:
        raise InvalidInputError("col_a and col_b must differ")
    U_all = cop.pseudo_obs(X)
    qs = list(_levels("0.01,0.025,0.05,0.10,0.25"))
    pair_rows = []
    if len(names) <= 10:
        for i, j in itertools.combinations(range(len(names)), 2):
            r = tail_curve_row(U_all[:, [i, j]], p["q"])
            pair_rows.append([names[i], names[j], float(stats.kendalltau(X[:, i], X[:, j])[0]), r["lower"], r["upper"],
                              r["n_joint_lower"], r["n_joint_upper"]])
    u = U_all[:, [names.index(a), names.index(b)]]
    n = len(u)
    emp = [tail_curve_row(u, q) for q in qs]
    etab = table_block(f"Empirical tail dependence of {a} and {b}", ["q", "lower P(V<=q | U<=q)", "95% CI", "upper P(V>1-q | U>1-q)", "95% CI",
                                                              "joint exceedances (lower)", "joint exceedances (upper)"],
                [[r["q"], r["lower"], f"{r['lower_lo']:.3f} to {r['lower_hi']:.3f}", r["upper"], f"{r['upper_lo']:.3f} to {r['upper_hi']:.3f}",
                  r["n_joint_lower"], r["n_joint_upper"]] for r in emp],
                "pseudo-observations (ranks); the independence value of each entry is q; CIs are Wilson intervals that treat "
                "observations as independent (serial dependence widens them)")
    fits = {"gaussian": _wrap(cop.fit_gaussian(u)), "t": _wrap(cop.fit_t(u)), "clayton": _wrap(cop.fit_clayton(u)), "gumbel": fit_gumbel(u)}
    grid = _levels("0.05,0.1,0.25,0.5,0.75,0.9,0.95")
    Ce = _emp_copula_grid(u, grid)
    indep = np.outer(grid, grid)
    rms_indep = float(np.sqrt(np.mean((Ce - indep) ** 2)))
    q0 = p["q"]
    erow = tail_curve_row(u, q0)
    frows = []
    aic0 = min(f.aic for f in fits.values())
    for fam, f in fits.items():
        sim = _simulate_family(f, 100_000, p["seed"])
        Cm = _emp_copula_grid(sim, grid)
        rms = float(np.sqrt(np.mean((Ce - Cm) ** 2)))
        mt = tail_curve_row(sim, q0)
        lam = _asym_tail(f)
        frows.append([fam, ", ".join(f"{k}={v:.4g}" for k, v in f.params.items()), f.loglik, f.aic, f.aic - aic0, f.bic, lam[0], lam[1],
                      mt["lower"], mt["upper"], rms, 1.0 - rms / rms_indep if rms_indep > 0 else float("nan")])
    ftab = table_block("Copula fits (maximum pseudo-likelihood on ranks)",
                ["family", "parameters", "log-likelihood", "AIC", "delta AIC", "BIC", "asymptotic lambda_L", "asymptotic lambda_U",
                 f"model lower tail at q={q0}", f"model upper tail at q={q0}", "RMS gap to empirical copula (grid)",
                 "fit score 1 - RMS/RMS(independence)"], frows,
                f"empirical at q={q0}: lower {erow['lower']:.3f}, upper {erow['upper']:.3f}. Model finite-q values come from 100000 simulated "
                "pairs. 'fit score' near 1 = the fitted copula reproduces the empirical copula on a 7x7 grid; it is a descriptive "
                "distance with no p-value (no goodness-of-fit test is run).")
    best = min(fits, key=lambda k: fits[k].aic)
    qgrid = _levels("0.01,0.02,0.03,0.05,0.075,0.10,0.15,0.20")
    curves: dict[str, Any] = {"empirical lower": [tail_curve_row(u, q)["lower"] for q in qgrid],
                              "empirical upper": [tail_curve_row(u, q)["upper"] for q in qgrid]}
    simb = _simulate_family(fits[best], 100_000, p["seed"])
    curves[f"{best} lower"] = [tail_curve_row(simb, q)["lower"] for q in qgrid]
    curves[f"{best} upper"] = [tail_curve_row(simb, q)["upper"] for q in qgrid]
    txt = notes + [
        f"{n} observations, {int(round(n * q0))} per tail at q={q0}: tail-dependence estimates rest on few joint events, see the CI columns. "
        f"Lowest AIC: {best} (delta AIC to the next family: "
        f"{sorted(f.aic for f in fits.values())[1] - fits[best].aic:.2f}); AIC compares the four families on the same ranks but does not "
        "say any of them is correct.",
        "Asymptotic tail dependence (the limit q -> 0) is a model property and cannot be estimated reliably from finite samples; the "
        "empirical finite-q values are what the data show. Gaussian copulas have zero asymptotic tail dependence by construction, Clayton only "
        "lower, Gumbel only upper, t symmetric. Marginals are not modelled (ranks only); serial dependence is ignored in likelihoods and CIs."]
    return {"tables": [etab, ftab] + ([table_block(f"All pairs at q={q0}", ["a", "b", "Kendall tau", "lower tail", "upper tail", "joint lower", "joint upper"],
                                           pair_rows)] if pair_rows else []),
            "series": [series_block("Finite-q tail dependence: empirical vs best-AIC copula", curves, x=qgrid, x_label="q")], "text": txt}


def a_es_contrib(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    pr = panel_returns(res, p, 100, "expected shortfall contribution")
    X, names = pr.values, pr.names
    notes = list(pr.notes)
    w = parse_weights(names, p["weights"], notes)
    alpha = p["p"]
    T = len(X)
    k = max(1, int(math.ceil(alpha * T)))
    rp = X @ w
    tail = np.argsort(rp, kind="stable")[:k]
    es_h = float(-rp[tail].mean())
    comp_h = -(w[None, :] * X[tail]).mean(0)
    var_h = float(-np.sort(rp)[k - 1])
    mu = X.mean(0)
    S = _checked_cov(X, p["cov_method"], notes)
    g = es_gauss(w, mu, S, alpha)
    sp = math.sqrt(float(w @ S @ w))
    rows = [[names[i], w[i], comp_h[i], comp_h[i] / es_h if es_h else float("nan"), g["component"][i], g["component"][i] / g["es"],
             float(-(X[tail, i]).mean()), float(w[i] * (S @ w)[i] / sp**2)] for i in range(len(names))]
    tab = table_block(f"Expected shortfall contribution at tail probability {alpha}",
               ["asset", "weight", "historical ES contribution", "share (historical)", "Gaussian ES contribution", "share (Gaussian)",
                "asset's mean loss on tail days (unweighted)", "variance share (for comparison)"], rows,
               "contribution_i = -E[w_i r_i | portfolio return <= its alpha-quantile] (Euler allocation: sums to the portfolio ES)")
    summ = kv_block("Portfolio", {"observations": T, "tail observations used": k, "historical VaR": var_h, "historical ES": es_h,
                             "sum of historical contributions": float(comp_h.sum()), "Gaussian ES": g["es"],
                             "sum of Gaussian contributions": float(g["component"].sum())})
    txt = notes + [f"Historical ES averages the worst {k} of {T} portfolio returns; with only {k} tail days the contributions are noisy "
                   "(the asset split can change a lot with one extra crash). Gaussian contributions come from mean and covariance only and "
                   "understate fat tails; the gap between the two columns is a tail-dependence diagnostic. Negative contributions mean the "
                   "asset gained on average when the portfolio was in its tail (a hedge in this sample)."]
    return {"tables": [summ, tab], "series": [series_block("ES contribution by asset", {"historical": comp_h, "Gaussian": g["component"]}, x=names,
                                                   x_label="asset")], "text": txt}


def es_gauss(w: np.ndarray, mu: np.ndarray, S: np.ndarray, alpha: float) -> dict[str, Any]:
    """Gaussian ES = -w'mu + sigma_p phi(z_a)/a and its Euler components -w_i mu_i + w_i (S w)_i / sigma_p * phi(z_a)/a (sum = ES)."""
    sp = math.sqrt(float(w @ S @ w))
    z = stats.norm.ppf(alpha)
    c = float(stats.norm.pdf(z) / alpha)
    comp = -w * mu + w * (S @ w) / sp * c
    return {"es": float(-w @ mu + sp * c), "component": comp, "var": float(-w @ mu - sp * z)}


# ====================================================================================================================
# 3. strategy-robustness lab (series analyses; reuse axiom.app.strategy without editing it)
# ====================================================================================================================
RULE_CHOICES = ["none"] + strategy.RULES
RULE_PARAMS = [
    P("rule", "str", "none", choices=RULE_CHOICES,
      description="none = analyse the series' own returns; otherwise run this axiom.app.strategy rule on the price series (needs input_kind=price)"),
    P("rule_params", "str", "", description='JSON overrides of the rule parameters, e.g. {"sma_fast": 10, "sma_slow": 50}'),
    P("fee_bps", "float", 5.0, 0.0, 1000.0), P("slippage_bps", "float", 5.0, 0.0, 1000.0), P("allow_short", "bool", False),
]
SR_INPUT = P("input_kind", "str", "price", choices=["price", "return"],
             description="price: the column is a price series; return: it already holds simple returns (no rule possible)")


def strategy_params(p: dict[str, Any], overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    ov = dict(parse_json("rule_params", p.get("rule_params", "")) or {})
    if not isinstance(ov, dict):
        raise InvalidInputError("rule_params must be a JSON object")
    ov.update(overrides or {})
    sp = validate_params(strategy.PARAMS, {**ov, "rule": p["rule"] if p["rule"] != "none" else "buy_hold", "fee_bps": p["fee_bps"],
                                           "slippage_bps": p["slippage_bps"], "allow_short": p["allow_short"],
                                           "periods_per_year": p["periods_per_year"]})
    strategy.check_params(sp)
    return sp


def run_rule_returns(c: np.ndarray, sp: dict[str, Any]) -> tuple[np.ndarray, Any]:
    """Per-bar net returns (after costs) of ``sp['rule']`` on the close series ``c`` (reuses strategy._run_rule; no look-ahead)."""
    need = strategy.RULE_DEFS[sp["rule"]].warmup(sp) + 10
    need_rows(len(c), max(30, need), f"rule {sp['rule']!r}")
    bt, _, _ = strategy._run_rule(sp["rule"], sp, {"close": c}, pd.RangeIndex(len(c)))
    eq = np.concatenate([[bt.initial_cash], bt.equity])
    return eq[1:] / eq[:-1] - 1.0, bt


def series_returns(res: Resolved, p: dict[str, Any], min_rows: int) -> tuple[np.ndarray, list[str] | None, list[str], Any]:
    """Simple returns of the selected series, or of the chosen rule on it. Returns (r, dates, notes, backtest-or-None)."""
    pr = prep_series(res, p["input_kind"])
    notes = list(pr.notes)
    if p["rule"] == "none":
        r = np.expm1(pr.values) if p["input_kind"] == "price" else pr.values.copy()
        if p["input_kind"] == "price":
            notes.append("log returns converted to simple returns for compounding")
        need_rows(len(r), min_rows, "robustness analysis")
        return r, pr.index, notes, None
    if p["input_kind"] != "price":
        raise InvalidInputError("a rule needs input_kind='price'")
    col = res.names[0]
    s = res.frame[col]
    ok = s.notna().to_numpy() & np.isfinite(s.to_numpy(float))
    c = s.to_numpy(float)[ok]
    if (c <= 0).any():
        raise InvalidInputError("prices must be strictly positive")
    sp = strategy_params(p)
    r, bt = run_rule_returns(c, sp)
    need_rows(len(r), min_rows, "robustness analysis")
    notes.append(f"rule {p['rule']!r} run on the close series (signal at bar t, fill at bar t+1; close-only: no stops, open=high=low=close); "
                 f"net of {p['fee_bps']} bp fee + {p['slippage_bps']} bp slippage per fill; per-bar returns of the strategy equity")
    idx = iso_dates(res.frame.index[ok]) if isinstance(res.frame.index, pd.DatetimeIndex) else None
    return r, idx, notes, bt


def metrics_rows(R: np.ndarray, ppy: int) -> dict[str, np.ndarray]:
    """Row-wise annualised Sharpe, CAGR (geometric) and maximum drawdown of simple-return rows ``R`` (B x n)."""
    R = np.atleast_2d(R)
    n = R.shape[1]
    sd = R.std(axis=1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        sharpe = np.where(sd > 0, R.mean(axis=1) / sd * math.sqrt(ppy), np.nan)
    lr = np.log1p(np.clip(R, -1 + 1e-12, None))
    cum = np.cumsum(lr, axis=1)
    cagr = np.expm1(cum[:, -1] * ppy / n)
    peak = np.maximum.accumulate(np.concatenate([np.zeros((len(R), 1)), cum], axis=1), axis=1)[:, 1:]
    mdd = (1.0 - np.exp(cum - peak)).max(axis=1)
    return {"sharpe": sharpe, "cagr": cagr, "max_drawdown": mdd}


def circular_block_indices(T: int, B: int, block: int, rng: np.random.Generator) -> np.ndarray:
    nb = int(math.ceil(T / block))
    st = rng.integers(0, T, size=(B, nb))
    idx = (st[:, :, None] + np.arange(block)[None, None, :]) % T
    return idx.reshape(B, -1)[:, :T]


def boot_indices(T: int, B: int, method: str, block: float, rng: np.random.Generator) -> np.ndarray:
    if method == "iid":
        return rng.integers(0, T, size=(B, T))
    if method == "circular_block":
        return circular_block_indices(T, B, max(1, int(round(block))), rng)
    return val.stationary_bootstrap_indices(T, B, max(1.0, block), rng)


def iter_boot_indices(T: int, B: int, method: str, block: float, rng: np.random.Generator, chunk: int | None = None):
    """The rows of ``boot_indices(T, B, method, block, rng)`` in pieces, from the same random stream, so that resamples
    need not all be held in memory.  ``rng`` ends in the same state as after the single call."""
    chunk = chunk or max(1, 2_000_000 // max(T, 1))
    sizes = [min(chunk, B - lo) for lo in range(0, B, chunk)]
    if method in ("iid", "circular_block"):
        for m in sizes:
            yield boot_indices(T, m, method, block, rng)
        return
    # stationary bootstrap: the single call draws all B x T uniforms (one 64-bit output each), then all the starts
    bg = rng.bit_generator
    state = bg.state
    later = type(bg)()
    later.state = state
    later.advance(B * T)
    later.state = {**later.state, "has_uint32": state["has_uint32"], "uinteger": state["uinteger"]}
    starts = np.random.Generator(later)
    prob = 1.0 / max(1.0, block)
    for m in sizes:
        new = rng.random((m, T)) < prob
        new[:, 0] = True
        start = starts.integers(0, T, size=(m, T))
        pos = np.broadcast_to(np.arange(T), (m, T))
        last = np.maximum.accumulate(np.where(new, pos, 0), axis=1)
        yield (np.take_along_axis(start, last, axis=1) + (pos - last)) % T
    bg.state = later.state


def a_bootstrap(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    r, dates, notes, bt = series_returns(res, p, 60)
    ppy, B, alpha = p["periods_per_year"], p["n_boot"], p["alpha"]
    n = len(r)
    block = p["block_length"] if p["block_length"] > 0 else max(2.0, n ** (1.0 / 3.0))
    rng = np.random.default_rng(p["seed"])
    obs = {k: float(v[0]) for k, v in metrics_rows(r, ppy).items()}
    parts = [metrics_rows(r[idx], ppy) for idx in iter_boot_indices(n, B, p["method"], block, rng)]
    bs = {k: np.concatenate([q[k] for q in parts]) for k in obs}
    rows = []
    for k, label in (("sharpe", "Sharpe ratio (ann., rf=0)"), ("cagr", "CAGR"), ("max_drawdown", "maximum drawdown")):
        v = bs[k][np.isfinite(bs[k])]
        lo, hi = np.quantile(v, [alpha / 2, 1 - alpha / 2])
        rows.append([label, obs[k], float(lo), float(hi), float(v.std(ddof=1)), float(v.mean() - obs[k]), len(v)])
    mom = val.sharpe_moments(r)
    sr_star = p["sr_benchmark"] / math.sqrt(ppy)
    psr = val.psr(mom["sr"], n, mom["skew"], mom["kurt"], sr_star)
    mtrl = val.min_track_record_length(mom["sr"], sr_star, mom["skew"], mom["kurt"], 0.05)
    se_mertens2 = (1.0 - mom["skew"] * mom["sr"] + (mom["kurt"] - 1.0) / 4.0 * mom["sr"] ** 2) / (n - 1)
    if p["trials_sharpe_std"] > 0:
        var_tr, var_src = (p["trials_sharpe_std"] / math.sqrt(ppy)) ** 2, "your typed std of Sharpe across the trials"
    else:
        var_tr, var_src = se_mertens2, "the sampling variance of this one Sharpe (Mertens): a LOWER BOUND on the trial dispersion"
    dsr = val.deflated_sharpe(mom["sr"], n, p["n_trials"], var_tr, mom["skew"], mom["kurt"])
    summ = kv_block("Probabilistic and deflated Sharpe", {
        "observations": n, "per-period Sharpe": mom["sr"], "skewness": mom["skew"], "kurtosis (non-excess)": mom["kurt"],
        f"PSR: P(true Sharpe > {p['sr_benchmark']} ann.)": psr, "minimum track record length for PSR 95% (observations)": mtrl,
        "number of trials you state": p["n_trials"], "expected max Sharpe of that many null trials (ann.)": dsr["sr0"] * math.sqrt(ppy),
        "Deflated Sharpe ratio (probability the Sharpe beats that max)": dsr["dsr"]},
        f"trial-Sharpe variance taken from {var_src}")
    qs = np.linspace(0.01, 0.99, 99)
    series = [series_block(f"Bootstrap distribution of {k} (quantiles)", {k: np.quantile(bs[k][np.isfinite(bs[k])], qs)}, x=qs, x_label="probability")
              for k in ("sharpe", "cagr", "max_drawdown")]
    txt = notes + [
        f"{p['method']} bootstrap, {B} resamples, " + ("mean block length " if p["method"] == "stationary" else "block length ") +
        f"{block:.1f} (default T^(1/3); strongly autocorrelated returns need longer blocks): percentile intervals at {100 * (1 - alpha):.0f}%.",
        "Max drawdown is path dependent: resampling breaks long-range path structure and shortens the effective history, so its interval is the "
        "least reliable of the three (see the coverage test). Intervals describe sampling uncertainty of the past under stationarity, not "
        "regime change or selection.",
        "DSR needs the number of strategy variants you really tried (including discarded ones); AXIOM cannot know it and uses what you type "
        f"({p['n_trials']}). Typing 1 gives the plain PSR."]
    if bt is not None:
        txt.append("A rule's returns carry the rule's parameter-selection history, which these intervals do not account for.")
    return {"tables": [table_block(f"{100 * (1 - alpha):.0f}% bootstrap confidence intervals", ["metric", "observed", "lower", "upper", "bootstrap s.e.",
                                                                                         "bootstrap bias", "valid resamples"], rows), summ],
            "series": series, "text": txt}


# ---- walk-forward ---------------------------------------------------------------------------------------------------
def parse_grid(text: str) -> dict[str, list[Any]]:
    g = parse_json("grid", text)
    if not isinstance(g, dict) or not g:
        raise InvalidInputError('grid must be a JSON object of parameter -> list of values, e.g. {"sma_fast": [10, 20], "sma_slow": [50, 100]}')
    known = {s["name"]: s for s in strategy.PARAMS}
    for k, v in g.items():
        if k not in known or k in ("rule", "initial_cash", "fee_bps", "slippage_bps", "allow_short", "periods_per_year"):
            raise InvalidInputError(f"grid parameter {k!r} is not a tunable rule parameter")
        if not isinstance(v, list) or not v:
            raise InvalidInputError(f"grid[{k!r}] must be a non-empty list")
    return g


def sharpe_of(r: np.ndarray, ppy: int) -> float:
    sd = r.std(ddof=1) if len(r) > 1 else 0.0
    return float(r.mean() / sd * math.sqrt(ppy)) if sd > 0 else float("nan")


def make_folds(n: int, scheme: str, n_folds: int, min_train: float, purge: int, embargo: int) -> list[tuple[np.ndarray, np.ndarray]]:
    if scheme == "walk_forward":
        n0 = int(n * min_train)
        edges = np.linspace(n0, n, n_folds + 1).astype(int)
        folds = []
        for k in range(n_folds):
            a, b = edges[k], edges[k + 1]
            tr = np.arange(0, max(a - purge, 0))
            if len(tr) >= 30 and b - a >= 10:
                folds.append((tr, np.arange(a, b)))
        return folds
    t1 = np.minimum(np.arange(n) + purge, n - 1)
    return [(tr, te) for tr, te in val.purged_kfold_splits(n, t1, n_folds, embargo) if len(tr) >= 30]


def a_walkforward(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    pr = prep_series(res, "price")
    notes = list(pr.notes)
    col = res.names[0]
    s = res.frame[col]
    ok = s.notna().to_numpy() & np.isfinite(s.to_numpy(float))
    c = s.to_numpy(float)[ok]
    if (c <= 0).any():
        raise InvalidInputError("prices must be strictly positive")
    n = len(c)
    ppy = p["periods_per_year"]
    grid = parse_grid(p["grid"])
    keys = list(grid)
    cfgs, skipped = [], 0
    base = {"rule_params": "", "rule": p["rule"], "fee_bps": p["fee_bps"], "slippage_bps": p["slippage_bps"], "allow_short": p["allow_short"],
            "periods_per_year": ppy}
    total = int(np.prod([len(grid[k]) for k in keys]))
    if total > 200:
        raise InvalidInputError(f"the grid has {total} combinations; at most 200 are allowed")
    for combo in itertools.product(*[grid[k] for k in keys]):
        ov = dict(zip(keys, combo))
        try:
            sp = strategy_params(base, ov)
        except InvalidInputError:
            skipped += 1
            continue
        cfgs.append((ov, sp))
    if not cfgs:
        raise InvalidInputError("no valid parameter combination in the grid (e.g. fast >= slow everywhere)")
    need_rows(n, 120, "walk-forward optimisation")
    R = np.column_stack([run_rule_returns(c, sp)[0] for _, sp in cfgs])  # (n, K): each config run once, causally, on the full series
    K = R.shape[1]
    folds = make_folds(n, p["scheme"], p["n_folds"], p["min_train_fraction"], p["purge"], p["embargo"])
    if not folds:
        raise InvalidInputError("no usable folds: lower n_folds / min_train_fraction / purge or use a longer series")
    frows, oos_all, is_best, oos_best, oos_mean_cfg = [], [], [], [], []
    for fi, (tr, te) in enumerate(folds, 1):
        is_sr = np.array([sharpe_of(R[tr, j], ppy) for j in range(K)])
        sel = int(np.nanargmax(np.where(np.isfinite(is_sr), is_sr, -np.inf))) if np.isfinite(is_sr).any() else 0
        oos_sr = sharpe_of(R[te, sel], ppy)
        all_oos = np.array([sharpe_of(R[te, j], ppy) for j in range(K)])
        oos_all.append(R[te, sel])
        is_best.append(float(is_sr[sel]))
        oos_best.append(oos_sr)
        oos_mean_cfg.append(float(np.nanmean(all_oos)) if np.isfinite(all_oos).any() else float("nan"))
        frows.append([fi, f"{tr[0]}..{tr[-1]}" + (" (+ others)" if p["scheme"] == "purged_kfold" else ""), f"{te[0]}..{te[-1]}",
                      json.dumps(cfgs[sel][0]), float(is_sr[sel]), oos_sr,
                      float(np.nanmean(all_oos)) if np.isfinite(all_oos).any() else float("nan"),
                      float(np.nanmedian(all_oos)) if np.isfinite(all_oos).any() else float("nan")])
    pooled = np.concatenate(oos_all)
    pooled_sr = sharpe_of(pooled, ppy)
    mean_is = float(np.nanmean(is_best)) if np.isfinite(is_best).any() else float("nan")
    mean_oos = float(np.nanmean(oos_best)) if np.isfinite(oos_best).any() else float("nan")
    mom = val.sharpe_moments(pooled)
    ntr = K + p["prior_trials"]
    is_all = np.array([sharpe_of(R[:, j], ppy) for j in range(K)])
    var_tr = (float(np.nanvar(is_all / math.sqrt(ppy), ddof=1))
              if K > 1 and int(np.isfinite(is_all).sum()) > 1 else 1.0 / len(pooled))  # per-period variance of trial Sharpes
    if not math.isfinite(var_tr):
        var_tr = 1.0 / len(pooled)
    dsr = val.deflated_sharpe(mom["sr"], len(pooled), ntr, max(var_tr, 1e-12), mom["skew"], mom["kurt"])
    pbo = None
    if K >= 2 and n >= 8 * 20:
        try:
            pbo = val.pbo_cscv(R, S=8)["pbo"]
        except Exception as e:  # report, never hide
            notes.append(f"PBO not computed: {e}")
    summ = kv_block("Selection honesty", {
        "configurations tried (valid)": K, "grid combinations skipped as invalid": skipped,
        "prior configurations you say you tried elsewhere": p["prior_trials"], "trials used for deflation": ntr,
        "folds": len(folds), "mean in-sample Sharpe of the selected configuration (ann.)": mean_is,
        "mean out-of-sample Sharpe of the selected configuration (ann.)": mean_oos,
        "pooled out-of-sample Sharpe (ann.)": pooled_sr,
        "degradation: in-sample minus out-of-sample Sharpe": mean_is - mean_oos,
        "mean out-of-sample Sharpe of ALL configurations (ann.)": float(np.nanmean(oos_mean_cfg)) if np.isfinite(oos_mean_cfg).any() else float("nan"),
        "deflated Sharpe of the pooled out-of-sample returns": dsr["dsr"],
        "probability of backtest overfitting (CSCV, S=8)": pbo})
    best_full = int(np.nanargmax(np.where(np.isfinite(is_all), is_all, -np.inf))) if np.isfinite(is_all).any() else 0
    cfg_tab = table_block("All configurations (full-sample Sharpe; for reference only: selecting on it is the overfitting this test warns about)",
                   ["configuration", "full-sample Sharpe (ann.)"], [[json.dumps(cfgs[j][0]), float(is_all[j])] for j in range(K)])
    series = [series_block("In-sample vs out-of-sample Sharpe of the selected configuration by fold", {"in-sample": is_best, "out-of-sample": oos_best},
                   x=list(range(1, len(folds) + 1)), x_label="fold")]
    txt = notes + [
        f"{p['scheme']}: " + ("expanding training window, test blocks after it, training stops `purge` bars before each test block. "
                              if p["scheme"] == "walk_forward" else
                              "k-fold with contiguous test blocks; training data on both sides, purged by the label horizon (`purge` bars) and "
                              "embargoed `embargo` bars after each test block. It uses FUTURE data for training: stability check, not a causal replay. "),
        f"Each of the {K} configurations was run ONCE on the full series with causal signals; folds only slice the resulting return streams. "
        "Therefore indicator warm-up and open positions cross fold borders (purging limits, but does not remove, that leakage).",
        f"{K} configurations tried (+ {p['prior_trials']} you declare): the in-sample winner is a maximum over {K} noisy estimates, so in-sample "
        "Sharpe is biased upward and the out-of-sample number is the honest one. Best full-sample configuration (not used for any claim): "
        f"{json.dumps(cfgs[best_full][0])}.",
        "Short folds give very noisy Sharpe estimates; do not compare single folds. No claim of future performance."]
    return {"tables": [summ, table_block("Folds", ["fold", "train indices", "test indices", "selected configuration", "in-sample Sharpe",
                                            "out-of-sample Sharpe", "mean OOS Sharpe of all configs", "median OOS Sharpe of all configs"], frows),
                       cfg_tab], "series": series, "text": txt}


# ---- trade Monte Carlo ----------------------------------------------------------------------------------------------
def trade_returns(res: Resolved, p: dict[str, Any]) -> tuple[np.ndarray, list[str]]:
    notes: list[str] = []
    if p["source"] == "returns_as_trades":
        pr = prep_series(res, p["input_kind"])
        r = np.expm1(pr.values) if p["input_kind"] == "price" else pr.values
        notes += pr.notes + ["every observation is treated as one trade's simple return"]
        return r, notes
    if p["input_kind"] != "price":
        raise InvalidInputError("source 'rule_trades' needs a price series (input_kind='price') and a rule")
    if p["rule"] == "none":
        raise InvalidInputError("choose a rule, or use source 'returns_as_trades'")
    pr = prep_series(res, "price")
    notes += pr.notes
    s = res.frame[res.names[0]]
    c = s.to_numpy(float)[s.notna().to_numpy() & np.isfinite(s.to_numpy(float))]
    sp = strategy_params(p)
    _, bt = run_rule_returns(c, sp)
    r = np.array([t["return"] for t in bt.trades if t["closed"]], float)
    notes.append(f"{len(r)} closed trades of rule {p['rule']!r}; each trade's net return on its entry notional")
    return r, notes


def simulate_trade_paths(r: np.ndarray, n_paths: int, n_trades: int, frac: float, block: float, rng: np.random.Generator) -> np.ndarray:
    """Equity paths (n_paths x (n_trades+1)), start 1, multiplicative: E_k = E_{k-1} (1 + frac * r_{I_k}), I_k bootstrapped trade indices."""
    m = len(r)
    idx = boot_indices(m, n_paths, "iid" if block <= 1 else "stationary", block, rng)
    if n_trades > m:
        extra = boot_indices(m, n_paths, "iid" if block <= 1 else "stationary", block, rng)
        reps = int(math.ceil(n_trades / m))
        idx = np.concatenate([idx] + [boot_indices(m, n_paths, "iid" if block <= 1 else "stationary", block, rng) for _ in range(reps - 1)] +
                             [extra], axis=1)
    idx = idx[:, :n_trades]
    mult = np.clip(1.0 + frac * r[idx], 0.0, None)
    return np.concatenate([np.ones((n_paths, 1)), np.cumprod(mult, axis=1)], axis=1)


def a_trade_mc(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    r, notes = trade_returns(res, p)
    m = len(r)
    need_rows(m, 10, "trade Monte Carlo")
    rng = np.random.default_rng(p["seed"])
    n_tr = p["n_trades"] if p["n_trades"] > 0 else m
    E = simulate_trade_paths(r, p["n_paths"], n_tr, p["fraction"], p["block_length"], rng)
    floor = (1.0 - p["ruin_level"]) * (1.0 + 1e-9)  # tolerance so an exact lattice hit counts despite float rounding
    ruined = E.min(axis=1) <= floor
    peak = np.maximum.accumulate(E, axis=1)
    mdd = (1.0 - E / peak).max(axis=1)
    k_ruin = int(ruined.sum())
    lo, hi = wilson(k_ruin, len(E))
    fin = E[:, -1]
    q = np.quantile(E, _levels("5,25,50,75,95") / 100, axis=0)
    wins, losses = r[r > 0], r[r <= 0]
    se = r.std(ddof=1) / math.sqrt(m)
    obs = kv_block("Observed trades", {"trades": m, "win rate": float(np.mean(r > 0)), "mean trade return": float(r.mean()),
                                  "standard error of the mean": float(se), "t-statistic of mean": float(r.mean() / se) if se > 0 else None,
                                  "average win": float(wins.mean()) if len(wins) else None,
                                  "average loss": float(losses.mean()) if len(losses) else None, "worst trade": float(r.min()),
                                  "best trade": float(r.max())})
    res_tab = kv_block(f"Resampled equity paths ({p['n_paths']} paths x {n_tr} trades, fraction {p['fraction']} of equity per trade)", {
        f"risk of ruin: P(equity ever <= {floor:.4g} x start)": k_ruin / len(E), "ruin 95% CI (Wilson, MC error only)": f"{lo:.4g} to {hi:.4g}",
        "P(end below start)": float(np.mean(fin < 1.0)), "median terminal equity": float(np.median(fin)), "mean terminal equity": float(fin.mean()),
        "5th percentile terminal equity": float(np.quantile(fin, 0.05)), "median max drawdown": float(np.median(mdd)),
        "95th percentile max drawdown": float(np.quantile(mdd, 0.95)), "P(max drawdown >= ruin level)": float(np.mean(mdd >= p["ruin_level"]))})
    txt = notes + [
        "Trades are resampled " + ("independently (iid)" if p["block_length"] <= 1 else f"in stationary blocks of mean length {p['block_length']}") +
        " with replacement from the observed trades: the future is assumed to look like the past, trades independent of equity and of each "
        "other (set block_length > 1 for clustering), with no change of regime, edge decay or capacity.",
        f"Only {m} observed trades: the fan reflects what THOSE trades imply; the edge itself is uncertain by the t-statistic shown. "
        "Ruin probability is sensitive to the worst observed trade (the resampler cannot invent a worse one).",
        "Multiplicative compounding of 'fraction x trade return' per trade; fractions that allow 1 + fraction x return <= 0 clip equity at 0."]
    if m < 30:
        txt.append(f"WARNING: fewer than 30 trades ({m}); the resampled distribution is dominated by sampling noise.")
    return {"tables": [obs, res_tab], "series": [series_block("Equity fan (5/25/50/75/95th percentiles)", {"p5": q[0], "p25": q[1], "p50": q[2], "p75": q[3],
                                                                                                  "p95": q[4]}, x=list(range(n_tr + 1)), x_label="trade")],
            "text": txt}


# ---- Kelly ----------------------------------------------------------------------------------------------------------
def kelly_empirical(r: np.ndarray) -> float:
    """argmax_f mean log(1 + f r) over 0 <= f < 1/max(-r) (no distributional assumption; exact for any finite sample)."""
    worst = float(-r.min())
    if r.mean() <= 0:
        return 0.0
    hi = (1.0 / worst) * (1 - 1e-9) if worst > 0 else 1e3
    hi = min(hi, 1e3)
    res = optimize.minimize_scalar(lambda f: -np.mean(np.log1p(f * r)), bounds=(0.0, hi), method="bounded", options={"xatol": 1e-12})
    return float(res.x)


def growth_at(r: np.ndarray, f: float) -> float:
    z = 1.0 + f * r
    return float(np.mean(np.log(z))) if np.all(z > 0) else float("-inf")


def a_kelly(res: Resolved, p: dict[str, Any]) -> dict[str, Any]:
    pr = prep_series(res, p["input_kind"])
    r = np.expm1(pr.values) if p["input_kind"] == "price" else pr.values
    notes = list(pr.notes)
    ppy, n = p["periods_per_year"], len(r)
    need_rows(n, 60, "Kelly analysis")
    mu, var = float(r.mean()), float(r.var(ddof=1))
    se_mu = math.sqrt(var / n)
    f_g = mu / var if var > 0 else 0.0
    f_e = kelly_empirical(r)
    z = p["haircut_z"]
    f_lcb = max(mu - z * se_mu, 0.0) / var if var > 0 else 0.0
    rng = np.random.default_rng(p["seed"])
    block = max(2.0, n ** (1.0 / 3.0))
    moments = []
    for idx in iter_boot_indices(n, p["n_boot"], "stationary", block, rng):
        Rb = r[idx]
        moments.append((Rb.mean(1), Rb.var(1, ddof=1)))
    b_mean, b_var = (np.concatenate(v) for v in zip(*moments))
    f_boot = b_mean / b_var
    fq = np.quantile(f_boot, [0.05, 0.5, 0.95])
    rows = []
    for mult in sorted({k / 4 for k in range(1, 5)} | {p["fraction"]}):
        f = mult * f_e
        g = growth_at(r, f)
        eq = np.cumprod(1.0 + f * r)
        mdd = float(np.max(1.0 - eq / np.maximum.accumulate(eq))) if f > 0 else 0.0
        gb = b_mean * f - 0.5 * f * f * b_var  # Gaussian-approx growth on each resample
        rows.append([f"{mult:g} x Kelly", f, g, g * ppy, float(f * r.std(ddof=1) * math.sqrt(ppy)), mdd,
                     float(np.mean(gb <= 0)) if f > 0 else None])
    rows.append(["lower-confidence-bound Kelly", f_lcb, growth_at(r, f_lcb), growth_at(r, f_lcb) * ppy,
                 float(f_lcb * r.std(ddof=1) * math.sqrt(ppy)), None, None])
    summ = kv_block("Kelly fractions (fraction of equity per period)", {
        "observations": n, "mean return": mu, "standard error of the mean": se_mu, "t-statistic of the mean": mu / se_mu if se_mu > 0 else None,
        "full Kelly, empirical (maximises mean log growth in YOUR sample)": f_e, "full Kelly, Gaussian approximation mean/variance": f_g,
        f"estimation-error haircut: lower-bound Kelly using mean - {z} s.e.": f_lcb,
        "haircut ratio (lower-bound / full)": f_lcb / f_e if f_e > 0 else None,
        "bootstrap 5th / 50th / 95th percentile of mean/variance": f"{fq[0]:.3f} / {fq[1]:.3f} / {fq[2]:.3f}"})
    fgrid = np.linspace(0, max(2.0 * f_e, 1e-6), 41)
    ser = series_block("Mean log growth per period vs leverage fraction", {"growth": [growth_at(r, f) for f in fgrid]}, x=fgrid, x_label="fraction f")
    txt = notes + [
        "WARNING: Kelly sizing maximises long-run log growth ASSUMING the in-sample edge is the true edge. The estimated edge is noisy "
        f"(t = {mu / se_mu if se_mu > 0 else float('nan'):.2f}) and, if you picked this strategy because it looked good, biased upward; "
        "full Kelly is then too aggressive. Growth is asymmetric: betting twice the true Kelly gives zero growth, more gives negative growth, "
        "while half Kelly keeps about 3/4 of the growth with a much smaller drawdown. Practitioners use a fraction of the lower-bound value.",
        "Full-Kelly drawdowns of 50% or more are normal. 'Historical max drawdown' in the table is that of this one sample path at that "
        "fraction; 'P(growth <= 0)' counts block-bootstrap resamples whose Gaussian-approximate growth at that fraction is non-positive.",
        "Assumes independent periods, no leverage limits or financing cost, returns as given (not net of any cost you did not include), and a single "
        "asset; this is not investment advice."]
    return {"tables": [summ, table_block("Growth, risk and sampling uncertainty by sizing", ["sizing", "fraction f", "mean log growth / period",
                                                                                      "annualised log growth", "annualised volatility of the sized "
                                                                                      "returns", "historical max drawdown (this sample)",
                                                                                      "P(growth <= 0 on a bootstrap resample)"], rows)],
            "series": [ser], "text": txt}


# ====================================================================================================================
# registry
# ====================================================================================================================
_PORT = [PANEL_KIND, PERIODS]
ANALYSES_EXT: list[Analysis] = [
    Analysis("pf_frontier", "Efficient frontier, tangency, min-variance, max-diversification",
             "Closed-form (shorts allowed) and active-set (long-only) frontiers with Ledoit-Wolf / OAS shrinkage, tangency, minimum-variance and "
             "maximum-diversification portfolios, risk contributions and marginal risk. Expected returns are noisy sample means: the tangency "
             "portfolio maximises estimation error. No costs or constraints beyond long-only.", "panel", 60,
             _PORT + [COV_PARAM, P("rf", "float", 0.0, -1.0, 1.0, description="annual risk-free rate"), P("n_points", "int", 25, 5, 100)], a_frontier),
    Analysis("pf_risk", "Risk contributions, marginal risk, diversification ratio",
             "Euler volatility decomposition of weights you type (equal weights if empty) under a shrinkage covariance. Symmetric volatility only: "
             "says nothing about tail co-movement.", "panel", 40, _PORT + [COV_PARAM, WEIGHTS_PARAM], a_risk),
    Analysis("pf_hrp", "Hierarchical risk parity and dendrogram order",
             "HRP weights and leaf order from hierarchical clustering of the correlation distance. A heuristic that needs no expected returns "
             "and no inversion; the result depends on the linkage choice.", "panel", 60,
             _PORT + [COV_PARAM, P("linkage", "str", "single", choices=["single", "average", "complete", "ward"])], a_hrp),
    Analysis("pf_black_litterman", "Black-Litterman with your views",
             "Posterior returns from an equilibrium prior (reverse optimisation of market weights you type) and the views you type as JSON "
             "portfolios with values and optional standard deviations. Prior and views are assumptions you supply: outputs depend entirely on them.", "panel", 60,
             _PORT + [COV_PARAM, P("delta", "float", 2.5, 0.01, 100.0, description="risk aversion"), P("tau", "float", 0.05, 0.001, 10.0),
                      P("market_weights", "str", "", description='JSON {"col": w} for the prior; empty = equal weights (NOT market caps)'),
                      P("views", "str", "", description='JSON [{"weights": {"A": 1, "B": -1}, "value": 0.02, "sd": 0.03}]; value is an annual return'),
                      P("omega_scale", "float", 1.0, 0.001, 1000.0, description="Omega = scale x (P tau S P')_kk where no sd is typed")],
             a_black_litterman),
    Analysis("pf_factor", "Factor regression, attribution and rolling exposure",
             "OLS of each non-factor column on factor columns YOU designate, Newey-West HAC standard errors, exact return attribution and rolling "
             "betas. Associations in your sample, not causal; betas drift and omitted factors bias them.", "panel", 60,
             _PORT + [P("factor_columns", "str", "", description='JSON list of the columns that are factors, e.g. ["MKT", "SMB"]'),
                      P("hac_lags", "int", -1, -1, 250, description="Newey-West lags; -1 = floor(4 (T/100)^(2/9))"),
                      P("rolling_window", "int", 120, 0, 5000, description="0 = off"),
                      P("target", "str", "", description="asset for the rolling exposure (default: first non-factor column)")], a_factor),
    Analysis("st_historical", "Historical stress: worst k-bar windows in your data",
             "Worst non-overlapping k-bar windows of the (weighted) portfolio with exact per-asset contributions and the window-return distribution. "
             "Shows only what happened in your sample; it is not a bound on future losses.", "panel", 90,
             _PORT + [WEIGHTS_PARAM, P("window", "int", 5, 1, 250), P("n_worst", "int", 5, 1, 50)], a_hist_stress),
    Analysis("st_scenario", "Shock scenarios via estimated betas",
             "Apply shocks you type to some columns and infer the rest by Gaussian conditional expectation (OLS betas). Linear and calibrated "
             "on ordinary days: likely understates crisis losses.", "panel", 60,
             _PORT + [COV_PARAM, WEIGHTS_PARAM, P("shocks", "str", "", description='JSON {"col": shocked return} or {"name": {"col": r, ...}, ...}')],
             a_scenario),
    Analysis("st_reverse", "Reverse stress test",
             "Which joint move is the least unlikely way to lose a loss you type (minimum Mahalanobis distance, Gaussian), with its sigma-distance, "
             "Gaussian probability and the empirical frequency in your data.", "panel", 60,
             _PORT + [COV_PARAM, WEIGHTS_PARAM, P("target_loss", "float", 0.1, 0.0001, 0.99, description="portfolio loss as a positive fraction"),
                      P("horizon", "int", 1, 1, 250, description="periods; mean and covariance are scaled by it (iid assumption)")], a_reverse),
    Analysis("st_tail_dependence", "Tail dependence and copula fits",
             "Empirical lower/upper tail dependence with confidence intervals and Gaussian / t / Clayton / Gumbel copula fits by pseudo-likelihood with "
             "AIC and a descriptive fit score. Tail estimates rest on very few joint events; asymptotic tail dependence is not estimable from "
             "finite samples.", "panel", 250,
             _PORT + [SEED, P("col_a", "str", "", description="first column (default: first selected)"),
                      P("col_b", "str", "", description="second column (default: second selected)"),
                      P("q", "float", 0.05, 0.005, 0.25, description="tail level for the headline comparison")], a_tail_dep),
    Analysis("st_es_contribution", "Expected shortfall contribution by asset",
             "Euler allocation of historical and Gaussian expected shortfall to assets for weights you type. Historical contributions rest on a "
             "handful of tail days.", "panel", 100,
             _PORT + [COV_PARAM, WEIGHTS_PARAM, P("p", "float", 0.05, 0.005, 0.25, description="tail probability")], a_es_contrib),
    Analysis("rb_bootstrap", "Robustness: bootstrap intervals, PSR and Deflated Sharpe",
             "Block / stationary bootstrap confidence intervals for Sharpe, CAGR and max drawdown of a series or of a rule on it, plus the "
             "Probabilistic and Deflated Sharpe Ratio given the number of trials you state. Max-drawdown intervals are the least reliable.",
             "series", 60,
             [SR_INPUT, PERIODS, SEED] + RULE_PARAMS + [
                 P("method", "str", "stationary", choices=["stationary", "circular_block", "iid"]),
                 P("block_length", "float", 0.0, 0.0, 10000.0, description="mean (stationary) or fixed block length; 0 = T^(1/3)"),
                 P("n_boot", "int", 1000, 100, 20000), P("alpha", "float", 0.05, 0.001, 0.5),
                 P("n_trials", "int", 1, 1, 100000, description="how many strategy variants you tried to arrive at this one (for the Deflated Sharpe)"),
                 P("trials_sharpe_std", "float", 0.0, 0.0, 100.0, description="annualised std of Sharpe across your trials; 0 = unknown (uses a lower bound)"),
                 P("sr_benchmark", "float", 0.0, -10.0, 10.0, description="annualised Sharpe to test against in the PSR")], a_bootstrap),
    Analysis("rb_walkforward", "Robustness: walk-forward / purged parameter search",
             "Grid search of a strategy rule's parameters with in-sample selection and out-of-sample evaluation on purged / embargoed folds; "
             "reports in-sample vs out-of-sample degradation, the number of configurations tried, PBO and a Deflated Sharpe. Fold estimates are noisy and leakage across fold borders is limited, not removed.", "series", 150,
             [PERIODS, P("rule", "str", "sma_cross", choices=strategy.RULES),
              P("grid", "str", '{"sma_fast": [5, 10, 20], "sma_slow": [50, 100, 150]}', description="JSON parameter -> list of values (at most 200 combinations)"),
              P("scheme", "str", "walk_forward", choices=["walk_forward", "purged_kfold"]), P("n_folds", "int", 5, 2, 20),
              P("min_train_fraction", "float", 0.4, 0.1, 0.9, description="walk_forward: initial share of the data used only for training"),
              P("purge", "int", 5, 0, 500, description="bars removed around each test block (>= the longest holding / indicator memory)"),
              P("embargo", "int", 5, 0, 500, description="purged_kfold: bars removed after each test block"),
              P("prior_trials", "int", 0, 0, 100000, description="other configurations you tried before this run"),
              P("fee_bps", "float", 5.0, 0.0, 1000.0), P("slippage_bps", "float", 5.0, 0.0, 1000.0), P("allow_short", "bool", False)], a_walkforward),
    Analysis("rb_trade_mc", "Robustness: Monte Carlo equity fan and risk of ruin from bootstrapped trades",
             "Resamples the closed trades of a rule (or every observation of a return series as a trade) into equity paths; percentile fan, "
             "risk of ruin, drawdown distribution. Assumes the future resembles the sampled trades.", "series", 60,
             [SR_INPUT, PERIODS, SEED] + RULE_PARAMS + [
                 P("source", "str", "rule_trades", choices=["rule_trades", "returns_as_trades"]),
                 P("n_paths", "int", 2000, 100, 20000), P("n_trades", "int", 0, 0, 5000, description="trades per path; 0 = as many as observed"),
                 P("fraction", "float", 1.0, 0.001, 10.0, description="fraction of equity risked per trade return"),
                 P("ruin_level", "float", 0.5, 0.01, 0.999, description="ruin = equity falling this fraction below the start"),
                 P("block_length", "float", 1.0, 1.0, 1000.0, description="1 = iid trades; >1 = stationary blocks (clustering)")], a_trade_mc),
    Analysis("rb_kelly", "Robustness: Kelly fraction with estimation-error haircut",
             "Full, fractional and lower-confidence-bound Kelly for a return series with bootstrap uncertainty. Kelly assumes the estimated edge "
             "is the true edge: a strong warning accompanies the numbers.", "series", 60,
             [SR_INPUT, PERIODS, SEED, P("fraction", "float", 0.5, 0.01, 1.0, description="your fractional-Kelly multiplier"),
              P("haircut_z", "float", 1.0, 0.0, 5.0, description="standard errors subtracted from the mean for the lower-bound Kelly"),
              P("n_boot", "int", 1000, 100, 20000)], a_kelly),
]
