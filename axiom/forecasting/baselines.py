"""Baseline forecasters that emit the SAME object as TimesFM: a point forecast plus nine quantiles (0.1..0.9).

Every forecaster maps a 1-D history ``y[0..n-1]`` (finite, no NaN) to a :class:`QuantileForecast` for horizons
``h = 1..H``. The *point forecast is the median* (the 0.5 quantile), so a model that wins on the point forecast cannot
win by being scored with a different centring. All models are therefore scored identically by
:mod:`axiom.forecasting.evaluation`.

Predictive distributions
------------------------
* ``naive`` / ``seasonal_naive`` / ``drift`` / ``ar_aic`` / ``ets`` / ``arima``: Gaussian predictive distribution
  ``N(mu_h, s_h^2)`` with the model's own analytic (or statsmodels) h-step variance.
* ``naive_empq`` (random walk with empirical quantiles, in the spirit of RHEN's NaiveQuantileForecaster): the
  quantiles are ``last + sqrt(h) * Q_tau(e)`` with ``e`` the median-centred one-step differences of the history. The
  sqrt(h) scaling is exact only for iid increments; it is the standard cheap choice and is a stated approximation.
* ``empirical_iid``: the unconditional empirical quantiles of the history (no dynamics). The natural "do nothing"
  benchmark for a stationary, noisy series (returns, daily yield changes).

Assumptions / limits: histories are regular grids (no calendar logic); statsmodels fits can fail or return
non-finite variances, in which case the forecaster falls back to ``naive`` and counts the event in
``n_fallback`` (reported, never hidden).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy import stats

LEVELS = np.round(np.arange(1, 10) / 10.0, 10)  # 0.1 ... 0.9
Z = stats.norm.ppf(LEVELS)
MEDIAN_IDX = 4


@dataclass
class QuantileForecast:
    """Point forecast ``point`` (H,) and quantiles ``quantiles`` (H, 9) at :data:`LEVELS`; ``point`` is the median."""

    point: np.ndarray
    quantiles: np.ndarray
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.point = np.asarray(self.point, dtype=float)
        q = np.asarray(self.quantiles, dtype=float)
        if q.ndim != 2 or q.shape[1] != len(LEVELS) or q.shape[0] != self.point.shape[0]:
            raise ValueError(f"quantiles must have shape (H, {len(LEVELS)}), got {q.shape}")
        if not (np.all(np.isfinite(q)) and np.all(np.isfinite(self.point))):
            raise ValueError("non-finite forecast")
        # enforce non-crossing by sorting (and say so if it was needed)
        if np.any(np.diff(q, axis=1) < 0):
            q = np.sort(q, axis=1)
            self.meta["crossing_repaired"] = True
        self.quantiles = q


def _check_history(y, min_len: int) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    if y.ndim != 1:
        raise ValueError("history must be 1-D")
    if not np.all(np.isfinite(y)):
        raise ValueError("history contains NaN/inf: drop or handle missing values explicitly before forecasting")
    if len(y) < min_len:
        raise ValueError(f"history too short: {len(y)} < {min_len}")
    return y


def gaussian_quantiles(point: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """Quantile matrix (H, 9) of N(point_h, sd_h^2)."""
    return np.asarray(point)[:, None] + np.asarray(sd)[:, None] * Z[None, :]


class Forecaster:
    """Base class. Subclasses implement :meth:`forecast`; :meth:`forecast_batch` may be overridden for speed."""

    name = "base"
    min_len = 3

    def __init__(self, window: int | None = None):
        self.window = window
        self.n_fallback = 0
        self.n_calls = 0

    def _prep(self, history) -> np.ndarray:
        y = _check_history(history, self.min_len)
        return y[-self.window :] if self.window else y

    def forecast(self, history, H: int) -> QuantileForecast:  # pragma: no cover - interface
        raise NotImplementedError

    def forecast_batch(self, histories, H: int) -> list[QuantileForecast]:
        return [self.forecast(h, H) for h in histories]


class Naive(Forecaster):
    """Random walk: median = last value, Gaussian band ``sigma * sqrt(h)`` with ``sigma`` the sd of one-step differences."""

    name = "naive"
    min_len = 3

    def forecast(self, history, H):
        y = self._prep(history)
        d = np.diff(y)
        sigma = float(np.std(d, ddof=1)) if len(d) > 1 else 0.0
        h = np.arange(1, H + 1)
        point = np.full(H, y[-1])
        return QuantileForecast(point, gaussian_quantiles(point, sigma * np.sqrt(h)))


class NaiveEmpQ(Forecaster):
    """Random walk with empirical-quantile bands (RHEN-style): ``last + sqrt(h) * Q_tau(d - median(d))``."""

    name = "naive_empq"
    min_len = 12

    def forecast(self, history, H):
        y = self._prep(history)
        d = np.diff(y)
        e = d - np.median(d)
        base = np.quantile(e, LEVELS)  # median of centred residuals is 0 -> median forecast = last value
        h = np.arange(1, H + 1)
        q = y[-1] + np.sqrt(h)[:, None] * base[None, :]
        return QuantileForecast(np.full(H, y[-1]), q)


class SeasonalNaive(Forecaster):
    """Seasonal naive with period ``m``: ``y_{n+h} = y_{n+h-m*ceil(h/m)}``; band sd = sd(y_t - y_{t-m}) * sqrt(ceil(h/m))."""

    name = "seasonal_naive"

    def __init__(self, period: int = 12, window: int | None = None):
        super().__init__(window)
        self.period = int(period)
        self.min_len = self.period + 3

    def forecast(self, history, H):
        y = self._prep(history)
        m = self.period
        h = np.arange(1, H + 1)
        k = np.ceil(h / m).astype(int)
        point = y[len(y) + h - m * k - 1]
        s = y[m:] - y[:-m]
        sigma = float(np.std(s, ddof=1))
        return QuantileForecast(point, gaussian_quantiles(point, sigma * np.sqrt(k)))


class Drift(Forecaster):
    """Random walk with drift (Hyndman): ``mu_h = last + h*dbar``, ``var_h = s^2 h (1 + h/(n-1))``."""

    name = "drift"
    min_len = 4

    def forecast(self, history, H):
        y = self._prep(history)
        d = np.diff(y)
        n1 = len(d)
        dbar = float(np.mean(d))
        s = float(np.std(d, ddof=1))
        h = np.arange(1, H + 1)
        point = y[-1] + h * dbar
        return QuantileForecast(point, gaussian_quantiles(point, s * np.sqrt(h * (1.0 + h / n1))))


class EmpiricalIID(Forecaster):
    """Unconditional empirical quantiles of the history (point = median). The right 'no dynamics' benchmark for noisy
    stationary series; uses the whole window, ignores the horizon."""

    name = "empirical_iid"
    min_len = 12

    def forecast(self, history, H):
        y = self._prep(history)
        q = np.quantile(y, LEVELS)
        return QuantileForecast(np.full(H, q[MEDIAN_IDX]), np.tile(q, (H, 1)))


def ar_ols(y: np.ndarray, p: int, start: int | None = None) -> tuple[float, np.ndarray, float, int]:
    """OLS fit of ``y_t = c + sum_j phi_j y_{t-j} + e_t`` on observations ``t >= start`` (default ``p``).

    Returns (c, phi, sigma2, n_obs) with ``sigma2 = RSS / n_obs`` (the ML-style estimate used in the AIC).
    """
    n = len(y)
    s = p if start is None else start
    if p == 0:
        t = y[s:]
        c = float(np.mean(t))
        return c, np.zeros(0), float(np.mean((t - c) ** 2)), len(t)
    Y = y[s:]
    X = np.column_stack([np.ones(n - s)] + [y[s - j : n - j] for j in range(1, p + 1)])
    beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
    r = Y - X @ beta
    return float(beta[0]), beta[1:], float(np.mean(r**2)), len(Y)


def ar_forecast_moments(y: np.ndarray, c: float, phi: np.ndarray, sigma2: float, H: int) -> tuple[np.ndarray, np.ndarray]:
    """h-step mean (by recursion) and sd (``sigma2 * cumsum(psi_j^2)``, psi = MA(inf) weights) of a fitted AR(p)."""
    p = len(phi)
    hist = list(y[-p:]) if p else []
    mean = np.empty(H)
    for i in range(H):
        v = c + sum(phi[j] * hist[-1 - j] for j in range(p)) if p else c
        mean[i] = v
        hist.append(v)
    psi = np.zeros(H)
    psi[0] = 1.0
    for k in range(1, H):
        psi[k] = sum(phi[j] * psi[k - 1 - j] for j in range(min(p, k)))
    return mean, np.sqrt(sigma2 * np.cumsum(psi**2))


class AR(Forecaster):
    """AR(p), p in 0..pmax chosen by AIC on a COMMON sample (the last ``n - pmax`` observations, so the criteria are
    comparable), then refit on the full sample. Gaussian predictive distribution. AR on a unit-root level series mean-
    reverts to the sample mean, so it is only a sensible competitor for stationary series."""

    name = "ar_aic"

    def __init__(self, pmax: int = 8, window: int | None = None):
        super().__init__(window)
        self.pmax = int(pmax)
        self.min_len = self.pmax + 10

    def select_order(self, y: np.ndarray) -> int:
        n = len(y) - self.pmax
        aics = []
        for p in range(self.pmax + 1):
            _, _, s2, nobs = ar_ols(y, p, start=self.pmax)
            aics.append(nobs * np.log(max(s2, 1e-300)) + 2 * (p + 1))
        assert nobs == n
        return int(np.argmin(aics))

    def forecast(self, history, H):
        y = self._prep(history)
        p = self.select_order(y)
        c, phi, s2, _ = ar_ols(y, p)
        mean, sd = ar_forecast_moments(y, c, phi, s2, H)
        return QuantileForecast(mean, gaussian_quantiles(mean, sd), {"order": p})


class _StatsmodelsForecaster(Forecaster):
    def _fallback(self, y, H):
        self.n_fallback += 1
        f = Naive().forecast(y, H)
        f.meta["fallback"] = True
        return f

    def _fit_forecast(self, y, H):  # pragma: no cover - interface
        raise NotImplementedError

    def forecast(self, history, H):
        y = self._prep(history)
        self.n_calls += 1
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mean, sd = self._fit_forecast(y, H)
            mean, sd = np.asarray(mean, float), np.asarray(sd, float)
            if not (np.all(np.isfinite(mean)) and np.all(np.isfinite(sd)) and np.all(sd > 0)):
                return self._fallback(y, H)
            # guard against exploding fits: forecasts absurdly far from the data range are treated as failures
            span = float(np.ptp(y)) + 1e-12
            if np.max(np.abs(mean - y[-1])) > 50 * span:
                return self._fallback(y, H)
        except Exception:
            return self._fallback(y, H)
        return QuantileForecast(mean, gaussian_quantiles(mean, sd))


class ETS(_StatsmodelsForecaster):
    """Additive-error ETS(A,Ad,N) (damped additive trend, no seasonality) via statsmodels ``ETSModel``; the h-step
    predictive variance is statsmodels' analytic ``forecast_variance``. Falls back to naive on failure."""

    name = "ets"
    min_len = 12

    def __init__(self, damped: bool = True, window: int | None = None):
        super().__init__(window)
        self.damped = damped

    def _fit_forecast(self, y, H):
        import pandas as pd
        from statsmodels.tsa.exponential_smoothing.ets import ETSModel

        s = pd.Series(y, index=pd.RangeIndex(len(y)))
        res = ETSModel(s, error="add", trend="add", damped_trend=self.damped).fit(disp=False, maxiter=200)
        pr = res.get_prediction(start=len(y), end=len(y) + H - 1)
        return pr.predicted_mean.to_numpy(), np.sqrt(np.asarray(pr.forecast_variance, float))


class ARIMA(_StatsmodelsForecaster):
    """ARIMA(p,d,q) via statsmodels (``order`` fixed, default (1,1,1); use d=0 for stationary series). Predictive sd from
    ``get_forecast().se_mean``. Falls back to naive on failure."""

    name = "arima"
    min_len = 20

    def __init__(self, order: tuple[int, int, int] = (1, 1, 1), window: int | None = None):
        super().__init__(window)
        self.order = tuple(order)
        self.name = "arima" + "".join(map(str, self.order))

    def _fit_forecast(self, y, H):
        from statsmodels.tsa.arima.model import ARIMA as _ARIMA

        res = _ARIMA(y, order=self.order).fit()
        fc = res.get_forecast(H)
        return np.asarray(fc.predicted_mean), np.asarray(fc.se_mean)
