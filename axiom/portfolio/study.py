r"""Rolling out-of-sample portfolio study machinery (strategy set, weight construction, causal by construction).

Timing: a rebalance happens at the close of the FIRST trading day of each month (decided from calendar dates up to that day only,
so a truncated panel never creates a rebalance that the full panel lacks). The estimation window is the last ``window`` days
INCLUDING the rebalance day; the new weights are held from the next day (``axiom.backtest.engine`` applies ``W[t]`` to day ``t+1``).
Between rebalances the weights drift with returns (no trade, zero turnover), exactly mirroring the engine's drift accounting, so the
engine's turnover is non-zero only on rebalance days. Gross leverage is capped at ``max_gross`` at rebalance only.

All strategy parameters live in :class:`StudyConfig` and are fixed in advance (nothing is tuned on the results).
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from axiom.portfolio import hrp as H
from axiom.portfolio import optimizers as O
from axiom.portfolio import views as V

COV_KINDS = ("sample", "lw", "clip")


@dataclass(frozen=True)
class StudyConfig:
    window: int = 500  # estimation window (days)
    mv_lambda: float = 5.0  # risk aversion of the mean-variance strategies (period-free)
    kelly_fraction: float = 0.5  # half Kelly
    cvar_beta: float = 0.95
    vol_target: float = 0.10  # annualised
    vol_window: int = 60
    vol_cap: float = 1.0  # no leverage in the vol-target overlay
    gp_rate: float = 0.25  # fraction of the gap to the aim portfolio traded per monthly rebalance
    regime_window: int = 21
    regime_threshold: float = 0.8
    regime_min_periods: int = 504
    regime_off_cash: float = 0.5  # risk-off exposure of the 'regime_cash' strategy (rest in cash)
    bl_delta: float = 2.5
    bl_tau: float = 0.05
    bl_leg_frac: float = 0.2  # momentum view: top/bottom 20% of assets
    bl_q_annual: float = 0.02  # view: winners beat losers by 2% a year
    herc_cluster_div: int = 5  # n_clusters = max(2, N // 5)
    max_gross: float = 2.0

    def to_dict(self) -> dict:
        return asdict(self)


STRATEGIES: tuple[str, ...] = (
    "ew",
    *[f"minvar_lo_{k}" for k in COV_KINDS],
    "minvar_ls_lw",
    *[f"maxsharpe_lo_{k}" for k in COV_KINDS],
    "mv_lo_lw",
    "mv_ls_lw",
    *[f"rp_{k}" for k in COV_KINDS],
    "cvar_lo",
    "kelly_half_lw",
    "voltarget_ew",
    "gp_mv_lw",
    "hrp_sample",
    "hrp_lw",
    "herc_sample",
    "herc_lw",
    "bl_lw",
    "regime_cash",
    "regime_minvar",
)
CANDIDATES = tuple(s for s in STRATEGIES if s != "ew")  # the strategies 'tried'; 1/N is the benchmark/null


def rebalance_positions(index: pd.DatetimeIndex, window: int) -> np.ndarray:
    """Positions ``p >= window - 1`` that are the first trading day of a calendar month (uses dates <= p only)."""
    ym = index.year * 12 + index.month
    first = np.zeros(len(index), dtype=bool)
    first[1:] = ym[1:] != ym[:-1]
    pos = np.flatnonzero(first)
    return pos[pos >= window - 1]


def window_targets(X: np.ndarray, cfg: StudyConfig, stats: dict | None = None) -> dict[str, np.ndarray]:
    """Target weights of every window-only strategy from the excess-return window ``X`` (T x N). Pure function of ``X``."""
    stats = stats if stats is not None else {}
    T, N = X.shape
    mu = X.mean(0)
    S = {k: O.cov_estimate(X, k) for k in COV_KINDS}
    out: dict[str, np.ndarray] = {"ew": np.full(N, 1.0 / N)}
    for k in COV_KINDS:
        out[f"minvar_lo_{k}"] = O.min_variance(S[k], True)
        out[f"rp_{k}"] = O.risk_parity(S[k])
        w = O.max_sharpe(mu, S[k], True)
        if w is None:
            stats["maxsharpe_fallback_minvar"] = stats.get("maxsharpe_fallback_minvar", 0) + 1
            w = out[f"minvar_lo_{k}"]
        out[f"maxsharpe_lo_{k}"] = w
    out["minvar_ls_lw"] = O.min_variance(S["lw"], False)
    out["mv_lo_lw"] = O.mean_variance(mu, S["lw"], cfg.mv_lambda, True)
    out["mv_ls_lw"] = O.mean_variance(mu, S["lw"], cfg.mv_lambda, False)
    out["cvar_lo"] = O.cvar_min(X, cfg.cvar_beta, True)["w"]
    # growth-optimal long-only with leverage <= 1 (the rest in cash), then a fraction of it
    wk = O.solve_qp_nonneg(S["lw"], -mu, None, None, np.zeros(N))["x"]
    if wk.sum() > 1.0:
        wk = O.mean_variance(mu, S["lw"], 1.0, True)
    out["kelly_half_lw"] = cfg.kelly_fraction * wk
    for k in ("sample", "lw"):
        out[f"hrp_{k}"] = H.hrp_weights(S[k])["w"]
        out[f"herc_{k}"] = H.herc_weights(S[k], max(2, N // cfg.herc_cluster_div))["w"]
    # Black-Litterman: equilibrium = 1/N market portfolio, one momentum view (12-1 months), He-Litterman Omega
    Sg = S["lw"]
    pi = V.implied_equilibrium_returns(Sg, np.full(N, 1.0 / N), cfg.bl_delta)
    mom = np.prod(1.0 + X[-252:-21], axis=0) - 1.0  # excess-return momentum, skip the last month
    P = V.momentum_view(mom, max(1, int(round(cfg.bl_leg_frac * N))))
    Omega = V.view_uncertainty(Sg, P, cfg.bl_tau)
    bl = V.black_litterman(Sg, pi, P, np.array([cfg.bl_q_annual / 252.0]), Omega, cfg.bl_tau)
    out["bl_lw"] = O.mean_variance(bl["mu"], bl["Sigma_pred"], cfg.bl_delta, True)
    return out


def _cap_gross(w: np.ndarray, cap: float) -> np.ndarray:
    g = np.abs(w).sum()
    return w * (cap / g) if g > cap else w


class Study:
    """Builds weights for all strategies on a return panel; ``weights_fn(name)`` plugs into ``axiom.backtest.engine.run_backtest``."""

    def __init__(self, rf: pd.Series, cfg: StudyConfig | None = None, borrow_spread: float = 0.0, periods: float = 252.0):
        self.cfg = cfg or StudyConfig()
        self.rf = rf
        self.borrow_spread = float(borrow_spread)
        self.periods = float(periods)
        self._tcache: dict[str, dict[str, np.ndarray]] = {}
        self._memo: dict[tuple, dict[str, np.ndarray]] = {}
        self.stats: dict = {}

    def _targets(self, X: np.ndarray) -> dict[str, np.ndarray]:
        key = hashlib.md5(np.ascontiguousarray(X).tobytes()).hexdigest()
        if key not in self._tcache:
            self._tcache[key] = window_targets(X, self.cfg, self.stats)
        return self._tcache[key]

    def build_all(self, panel: pd.DataFrame, use_cache: bool = True) -> dict[str, np.ndarray]:
        """Weights (T x N arrays) for every strategy. Depends on ``panel`` rows <= t at row t only."""
        digest = hashlib.md5(np.ascontiguousarray(panel.to_numpy()).tobytes()).hexdigest()  # every row, not just the tail
        key = (len(panel), panel.index[-1], digest)
        if use_cache and key in self._memo:
            return self._memo[key]
        cfg = self.cfg
        R = panel.to_numpy(dtype=float)
        T, N = R.shape
        rf = self.rf.reindex(panel.index).to_numpy(dtype=float)
        if np.isnan(rf).any():
            raise ValueError("rf has gaps on the panel calendar")
        names = STRATEGIES
        iS = {n: i for i, n in enumerate(names)}
        rebal = set(rebalance_positions(panel.index, cfg.window).tolist())
        ew_ret = R.mean(1)
        flags = V.regime_flags(ew_ret, cfg.regime_window, cfg.regime_threshold, cfg.regime_min_periods)
        vol_ew = V.trailing_vol(ew_ret, cfg.vol_window)
        borrow_daily = self.borrow_spread / self.periods
        Wc = np.zeros((len(names), N))
        Wall = np.zeros((len(names), T, N))
        for t in range(T):
            if t > 0:
                net_pos = Wc.sum(1)
                g = Wc @ R[t] + (1.0 - net_pos) * rf[t] - borrow_daily * np.maximum(net_pos - 1.0, 0.0)
                denom = 1.0 + g
                safe_denom = np.where(denom > 0.0, denom, 1.0)[:, None]
                Wc = np.where((denom > 0.0)[:, None], Wc * (1.0 + R[t]) / safe_denom, 0.0)
            if t in rebal:
                tg = self._targets(R[t - cfg.window + 1 : t + 1] - rf[t - cfg.window + 1 : t + 1, None])
                new = np.zeros_like(Wc)
                for n, i in iS.items():
                    if n in tg:
                        new[i] = tg[n]
                scale = 1.0 if not np.isfinite(vol_ew[t]) or vol_ew[t] <= 0 else min(cfg.vol_cap, cfg.vol_target / (vol_ew[t] * np.sqrt(252)))
                new[iS["voltarget_ew"]] = tg["ew"] * scale
                i_gp = iS["gp_mv_lw"]
                # the very first trade goes all the way to the aim portfolio (no artificial cash start); afterwards partial adjustment
                new[i_gp] = tg["mv_lo_lw"] if not np.any(Wc[i_gp]) else O.gp_partial_adjust(Wc[i_gp], tg["mv_lo_lw"], cfg.gp_rate)
                off = bool(flags[t])
                new[iS["regime_cash"]] = tg["ew"] * (cfg.regime_off_cash if off else 1.0)
                new[iS["regime_minvar"]] = tg["minvar_lo_lw"] if off else tg["ew"]
                for i in range(len(names)):
                    new[i] = _cap_gross(new[i], cfg.max_gross)
                Wc = new
            Wall[:, t] = Wc
        res = {n: Wall[i] for n, i in iS.items()}
        if use_cache:
            self._memo[key] = res
            while len(self._memo) > 2:  # memory bound: keep the longest panel and the most recent one
                longest = max(self._memo, key=lambda k: k[0])
                oldest = next(k for k in self._memo if k != longest and k != key)
                del self._memo[oldest]
        return res

    def weights_fn(self, name: str):
        def fn(panel: pd.DataFrame) -> pd.DataFrame:
            W = self.build_all(panel)[name]
            return pd.DataFrame(W, index=panel.index, columns=panel.columns)

        fn.__name__ = f"weights_{name}"
        return fn


# --------------------------------------------------------------------------------------------- inference helpers
def sharpe_diff_hac(x: np.ndarray, y: np.ndarray, lags: int | None = None) -> dict:
    """HAC test of ``SR(x) - SR(y)`` (per-period units) for two (excess-)return series on the same dates.

    ``SR = m1/sqrt(m2 - m1^2)`` is a smooth function of ``(E x, E y, E x^2, E y^2)``; the joint covariance of the sample moments is
    estimated with a Newey-West (Bartlett) kernel on the demeaned series ``(x, y, x^2, y^2)`` (delta method; Ledoit-Wolf 2008 /
    Lo 2002 style, UNVERIFIED citations). Returns the difference, its standard error, z and the two-sided normal p-value.
    """
    from scipy import stats

    x, y = np.asarray(x, float), np.asarray(y, float)
    T = len(x)
    m = np.array([x.mean(), y.mean(), (x**2).mean(), (y**2).mean()])
    sx, sy = np.sqrt(m[2] - m[0] ** 2), np.sqrt(m[3] - m[1] ** 2)
    grad = np.array([1 / sx + m[0] ** 2 / sx**3, -(1 / sy + m[1] ** 2 / sy**3), -0.5 * m[0] / sx**3, 0.5 * m[1] / sy**3])
    Z = np.column_stack([x - m[0], y - m[1], x**2 - m[2], y**2 - m[3]])
    L = int(np.floor(4 * (T / 100.0) ** (2.0 / 9.0))) if lags is None else lags
    S = Z.T @ Z / T
    for k in range(1, L + 1):
        G = Z[k:].T @ Z[:-k] / T
        S += (1.0 - k / (L + 1.0)) * (G + G.T)
    diff = m[0] / sx - m[1] / sy
    se = float(np.sqrt(max(grad @ S @ grad, 0.0) / T))
    z = diff / se if se > 0 else float("nan")
    return {"diff": float(diff), "se": se, "z": float(z), "p": float(2 * stats.norm.sf(abs(z)))}


def paired_bootstrap_sharpes(X: np.ndarray, B: int, mean_block: float, seed: int, chunk: int = 50) -> np.ndarray:
    """Per-period Sharpe ratios (B x K) of the columns of ``X`` (T x K) on ``B`` stationary-bootstrap resamples; the SAME resampled
    dates are used for every column (paired), in chunks to bound memory."""
    from axiom.backtest.validation import stationary_bootstrap_indices

    T, K = X.shape
    rng = np.random.default_rng(seed)
    out = np.empty((B, K))
    done = 0
    while done < B:
        b = min(chunk, B - done)
        idx = stationary_bootstrap_indices(T, b, mean_block, rng)
        for k in range(K):
            xs = X[:, k][idx]
            out[done : done + b, k] = xs.mean(1) / xs.std(1, ddof=1)
        done += b
    return out


def holm(p: np.ndarray) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values."""
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    m = len(p)
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i])
        adj[i] = min(1.0, run)
    return adj
