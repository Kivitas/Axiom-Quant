"""Vectorised daily backtest engine with structural no-look-ahead enforcement.

Timing convention
-----------------
``weights_fn(panel)`` receives the return panel and returns a DataFrame of *target weights* of the same shape. Row ``t``
of the output must be computable from rows ``<= t`` of the panel only (information at the close of day ``t``). The
engine applies ``W[t]`` to the returns of day ``t+1``: position held over day ``t`` is ``W[t-1]``.

Look-ahead is caught structurally: before running, :func:`assert_causal` re-evaluates ``weights_fn`` on truncated panels
``panel.iloc[:k+1]`` for several random cut-offs ``k`` and requires the first ``k+1`` rows to be identical (NaN equal)
to those computed on the full panel. Any function whose row ``t`` depends on data after ``t`` (``shift(-1)``, centred
rolling windows, full-sample normalisation, ...) fails this prefix-invariance test with :class:`LookAheadError`.
(A function that reads future data from a *closure over the original array* rather than from its argument cannot be
detected this way; that is a limit of any black-box check, stated here rather than hidden.)

Accounting (all returns are simple, per-period)
-----------------------------------------------
* Held weight over day ``t``: ``h_t = W[t-1]`` (after constraints), ``h_0 = 0`` (all cash).
* Gross return: ``g_t = h_t . r_t + (1 - sum h_t) * rf_t - borrow_spread * max(sum h_t - 1, 0)`` (cash earns ``rf``; leverage
  beyond 100% net long is financed at ``rf + borrow_spread``; short proceeds earn ``rf`` -- a simplification, no short fee).
* Drift: the weights just before the next trade are ``d_t = h_t (1 + r_t) / (1 + g_t)`` (cash share drifts with the rest).
* Turnover at the trade closing day ``t``: ``to_t = sum_i |W[t]_i - d_t,i|`` (``d`` for the first trade is zero).
* Cost: ``cost_t = cost_bps/1e4 * to_t + impact * sum_i (W[t]_i - d_t,i)^2`` charged against the NEXT day's net return
  (the day the new position is first held). With ``impact = 0`` the net return is exactly ``g - cost_bps/1e4 * turnover``.
  The quadratic term is a stylised impact/spread proxy, not a calibrated market-impact model.
* Constraints (applied to target weights before trading): no shorts (``allow_short=False`` clips at 0), per-asset cap
  ``max_weight``, gross leverage cap ``max_leverage`` (proportional scale-down of the whole vector).

Because the targets do not depend on the portfolio state, the whole backtest is vectorised (no Python loop over days).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

TRADING_DAYS = 252


class LookAheadError(RuntimeError):
    """Raised when a weights function is found to use information from the future."""


@dataclass(frozen=True)
class CostModel:
    cost_bps: float = 0.0  # proportional cost, basis points of traded notional
    impact: float = 0.0  # quadratic impact coefficient: cost += impact * sum (dw)^2
    borrow_spread: float = 0.0  # annual spread over rf paid on net leverage > 1 (per-year, decimal)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Constraints:
    allow_short: bool = True
    max_leverage: float = np.inf  # cap on sum |w|
    max_weight: float = np.inf  # cap on |w_i|

    def to_dict(self) -> dict:
        d = asdict(self)
        return {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in d.items()}


@dataclass
class BacktestResult:
    gross: pd.Series
    net: pd.Series
    rf: pd.Series
    weights: pd.DataFrame  # target weights after constraints (row t = decided at close t)
    held: pd.DataFrame  # weights held over day t
    turnover: pd.Series  # turnover of the trade made at the close of day t
    cost: pd.Series  # cost charged on day t (from the trade at t-1)
    params: dict = field(default_factory=dict)

    def stats(self, **kw) -> dict:
        return performance_stats(self.net, self.rf, **kw)


def _as_panel(returns) -> pd.DataFrame:
    df = returns.to_frame() if isinstance(returns, pd.Series) else pd.DataFrame(returns)
    if df.isna().any().any():
        raise ValueError("return panel contains NaN: align/clean explicitly before backtesting (no silent filling)")
    if not np.isfinite(df.to_numpy()).all():
        raise ValueError("return panel contains inf")
    return df


def assert_causal(weights_fn, panel: pd.DataFrame, n_checks: int = 6, seed: int = 0, atol: float = 1e-10) -> None:
    """Prefix-invariance test: rows <= k of weights on panel[:k+1] must equal those on the full panel."""
    full = pd.DataFrame(weights_fn(panel.copy()))
    if full.shape != panel.shape:
        raise ValueError(f"weights_fn must return shape {panel.shape}, got {full.shape}")
    T = len(panel)
    rng = np.random.default_rng(seed)
    ks = sorted({int(k) for k in rng.integers(max(2, T // 10), T - 1, size=n_checks)} | {T - 2})
    F = full.to_numpy(dtype=float)
    for k in ks:
        part = pd.DataFrame(weights_fn(panel.iloc[: k + 1].copy())).to_numpy(dtype=float)
        a, b = F[: k + 1], part
        same = (np.isnan(a) & np.isnan(b)) | (np.abs(np.nan_to_num(a) - np.nan_to_num(b)) <= atol)
        if not same.all():
            t_bad = int(np.argwhere(~same.all(axis=1))[0, 0])
            raise LookAheadError(
                f"weights at row {t_bad} change when data after row {k} is removed: the weights function uses the future"
            )


def _apply_constraints(W: np.ndarray, c: Constraints) -> np.ndarray:
    W = np.nan_to_num(W, nan=0.0)
    if not c.allow_short:
        W = np.clip(W, 0.0, None)
    if np.isfinite(c.max_weight):
        W = np.clip(W, -c.max_weight, c.max_weight)
    if np.isfinite(c.max_leverage):
        gross = np.abs(W).sum(axis=1)
        scale = np.where(gross > c.max_leverage, c.max_leverage / np.maximum(gross, 1e-300), 1.0)
        W = W * scale[:, None]
    return W


def run_backtest(
    returns,
    weights_fn,
    rf=0.0,
    costs: CostModel | None = None,
    constraints: Constraints | None = None,
    check_causal: bool = True,
    n_causal_checks: int = 6,
    periods: float = TRADING_DAYS,
) -> BacktestResult:
    """Run a backtest. ``returns``: DataFrame/Series of simple returns (no NaN). ``rf``: scalar per-period or a Series/array.

    ``periods`` is the annualisation factor used to convert annual ``CostModel.borrow_spread`` to a per-period rate.
    """
    costs = costs or CostModel()
    constraints = constraints or Constraints()
    R = _as_panel(returns)
    if check_causal:
        assert_causal(weights_fn, R, n_checks=n_causal_checks)
    T, N = R.shape
    rfa = np.full(T, float(rf)) if np.isscalar(rf) else np.asarray(rf, dtype=float).reshape(-1)
    if rfa.shape[0] != T or not np.isfinite(rfa).all():
        raise ValueError("rf must be a finite scalar or a length-T array")
    W = _apply_constraints(pd.DataFrame(weights_fn(R.copy())).to_numpy(dtype=float), constraints)
    Rv = R.to_numpy()
    H = np.zeros((T, N))
    H[1:] = W[:-1]  # position held over day t is decided at the close of t-1
    net_pos = H.sum(axis=1)
    borrow_daily = costs.borrow_spread / float(periods)
    g = (H * Rv).sum(axis=1) + (1.0 - net_pos) * rfa - borrow_daily * np.maximum(net_pos - 1.0, 0.0)
    denom = 1.0 + g
    safe_denom = np.where(denom > 0.0, denom, 1.0)[:, None]
    D = np.where((denom > 0.0)[:, None], H * (1.0 + Rv) / safe_denom, 0.0)  # drifted weights before the trade at t
    dW = W - D
    to = np.abs(dW).sum(axis=1)
    trade_cost = costs.cost_bps / 1e4 * to + costs.impact * (dW**2).sum(axis=1)
    cost_charged = np.zeros(T)
    cost_charged[1:] = trade_cost[:-1]  # trade at close t-1 paid on day t
    net = g - cost_charged
    idx = R.index
    return BacktestResult(
        gross=pd.Series(g, idx, name="gross"),
        net=pd.Series(net, idx, name="net"),
        rf=pd.Series(rfa, idx, name="rf"),
        weights=pd.DataFrame(W, idx, R.columns),
        held=pd.DataFrame(H, idx, R.columns),
        turnover=pd.Series(to, idx, name="turnover"),
        cost=pd.Series(cost_charged, idx, name="cost"),
        params={"costs": costs.to_dict(), "constraints": constraints.to_dict(), "check_causal": check_causal},
    )


# ------------------------------------------------------------------------------------------------ statistics
def newey_west_lrv(x: np.ndarray, lags: int | None = None) -> float:
    """Newey-West (Bartlett) long-run variance of a series (scalar) with automatic lag ``floor(4 (T/100)^(2/9))``."""
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    T = len(x)
    L = int(np.floor(4 * (T / 100.0) ** (2.0 / 9.0))) if lags is None else lags
    s = x @ x / T
    for k in range(1, L + 1):
        s += 2.0 * (1.0 - k / (L + 1.0)) * (x[k:] @ x[:-k]) / T
    return float(s)


def sharpe_hac_se(x, lags: int | None = None) -> tuple[float, float]:
    """Per-period Sharpe ratio ``SR = mu/sigma`` of excess returns ``x`` and its HAC standard error (delta method).

    With ``m1 = E x``, ``m2 = E x^2`` and ``SR = m1/sqrt(m2 - m1^2)``, the estimator is a smooth function of the sample
    moments ``(m1, m2)``; their joint asymptotic covariance is estimated with a Newey-West kernel on the series
    ``(x_t, x_t^2)`` (Lo 2002-style, UNVERIFIED citation), and ``se = sqrt(grad' S grad / T)``. For iid normal data
    this reduces to ``sqrt((1 + SR^2/2)/T)``.
    """
    x = np.asarray(x, dtype=float)
    T = len(x)
    m1, m2 = x.mean(), (x**2).mean()
    var = m2 - m1**2
    sd = np.sqrt(var)
    sr = m1 / sd
    g1 = 1.0 / sd + m1 * m1 / sd**3  # d SR / d m1
    g2 = -0.5 * m1 / sd**3  # d SR / d m2
    Z = np.column_stack([x - m1, x**2 - m2])
    L = int(np.floor(4 * (T / 100.0) ** (2.0 / 9.0))) if lags is None else lags
    S = Z.T @ Z / T
    for k in range(1, L + 1):
        G = Z[k:].T @ Z[:-k] / T
        S += (1.0 - k / (L + 1.0)) * (G + G.T)
    grad = np.array([g1, g2])
    return float(sr), float(np.sqrt(max(grad @ S @ grad, 0.0) / T))


def max_drawdown(returns) -> float:
    """Maximum drawdown (positive fraction) of the compounded equity curve."""
    eq = np.cumprod(1.0 + np.asarray(returns, dtype=float))
    peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    with np.errstate(divide="ignore", invalid="ignore"):
        dd = np.where(peak > 0.0, 1.0 - eq / peak, 1.0)
    return float(np.max(dd))


def performance_stats(net, rf=0.0, periods: int = TRADING_DAYS) -> dict:
    """Annualised statistics of net returns. ``ann_vol`` is the sample std of ``net``; Sharpe uses excess returns ``net - rf`` and a HAC standard error."""
    net = np.asarray(net, dtype=float)
    rfa = np.full_like(net, float(rf)) if np.isscalar(rf) else np.asarray(rf, dtype=float)
    ex = net - rfa
    T = len(net)
    eq_end = float(np.prod(1.0 + net))
    if eq_end > 0.0:
        cagr = float(eq_end ** (periods / T) - 1.0)
    elif eq_end == 0.0:
        cagr = -1.0
    else:
        cagr = float("nan")
    vol = float(net.std(ddof=1) * np.sqrt(periods)) if T > 1 else float("nan")
    sr, se = sharpe_hac_se(ex)
    mdd = max_drawdown(net)
    return {
        "n": T,
        "ann_return_arith": float(net.mean() * periods),
        "cagr": cagr,
        "ann_vol": vol,
        "sharpe": float(sr * np.sqrt(periods)),
        "sharpe_se_hac": float(se * np.sqrt(periods)),
        "max_drawdown": mdd,
        "calmar": float(cagr / mdd) if mdd > 0 else float("nan"),
        "hit_rate": float((net > 0).mean()),
    }
