r"""Inference on one Sharpe ratio: standard error, PSR, minimum track record and minimum detectable Sharpe.

Everything is PER PERIOD (multiply a Sharpe ratio by ``sqrt(periods per year)`` to annualise it). For returns that follow a
stationary AR(1) with autocorrelation ``rho`` and iid innovations, with skewness ``g3`` and non-excess kurtosis ``g4`` OF THE
RETURNS (not of the innovations), the delta method gives

``Var(SR_hat) ~= V(SR) = [a - b g3 SR + c (g4 - 1)/4 SR^2] / T``,
``a = (1+rho)/(1-rho)``, ``b = 1 + rho/(1-rho) + rho^2/(1-rho^2)``, ``c = 1 + 2 rho^2/(1-rho^2)``.

Coefficients from the code of Lopez de Prado, Lipton & Zoonekynd (2025, "How to Use the Sharpe Ratio"; paper not read). They
are the long-run variances and covariance of ``z_t`` and ``z_t^2`` (``z`` = standardised return), using
``cov(z_0, z_h^2) = rho^(2h) g3``, ``cov(z_0^2, z_h) = rho^h g3`` and ``cov(z_0^2, z_h^2) = rho^(2h) (g4 - 1)`` for ``h > 0``;
``tests/test_v3_multiple_testing.py`` checks them by simulation. ``rho = 0`` is the formula of Mertens (2002).

LIMITS, measured by simulation (true standard error / formula). The formula is first order in 1/T: with Gaussian innovations
the ratio is 1.01 to 1.05 at T = 60 for ``|rho| <= 0.6`` but 1.19 at ``rho = 0.9``; with skewed (exponential) innovations 1.05
to 1.10 and 1.24. At T = 2000 it is within 2% everywhere. It covers LINEAR dependence only: volatility clustering makes
``cov(z_0^2, z_h^2)`` larger than assumed, and under a GARCH(1,1) with persistence 0.95 the ratio is 1.03 at a per-period Sharpe
of 0.1, 1.10 at 0.2 and 1.95 at 1. With estimated moments the nominal 5% test of ``SR <= 0`` rejects 6% to 8% of the time at
T = 60 with Gaussian returns, 9% to 12% with negatively skewed ones, and 5% to 6.5% at T = 1000.

Tests of ``SR0`` use the variance at ``SR0`` over ``T``. ``validation.psr`` and ``min_track_record_length`` use the variance at
the ESTIMATE over ``T - 1``, so their numbers differ: at ``SR0 = 0`` skewness and kurtosis drop out here.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

from axiom.backtest.validation import sharpe_moments


def sharpe_variance(sr: float, n: float, skew: float = 0.0, kurt: float = 3.0, rho: float = 0.0) -> float:
    """Asymptotic variance of the Sharpe estimate from ``n`` observations when the true Sharpe is ``sr``."""
    if not -1.0 < rho < 1.0:
        raise ValueError("rho must be in (-1, 1)")
    if not n > 0:
        raise ValueError("n must be positive")
    a, b, c = _coefficients(rho)
    v = a - b * skew * sr + c * (kurt - 1.0) / 4.0 * sr**2
    if not v > 0:
        raise ValueError(f"skew = {skew:.4g}, kurt = {kurt:.4g}, rho = {rho:.4g} give no positive variance at Sharpe {sr:.4g}")
    return float(v / n)


def _coefficients(rho: float) -> tuple[float, float, float]:
    r2 = rho**2 / (1.0 - rho**2)
    return (1.0 + rho) / (1.0 - rho), 1.0 + rho / (1.0 - rho) + r2, 1.0 + 2.0 * r2


def _check_level(alpha: float) -> None:
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")


def min_track_record(
    sr: float, sr_star: float = 0.0, skew: float = 0.0, kurt: float = 3.0, rho: float = 0.0, alpha: float = 0.05
) -> float:
    """Observations at which an estimate equal to ``sr`` rejects ``SR <= sr_star`` at level ``alpha`` (inf if it is not above)."""
    _check_level(alpha)
    v = sharpe_variance(sr_star, 1, skew, kurt, rho)
    if sr <= sr_star:
        return float("inf")
    return float(v * (stats.norm.ppf(1.0 - alpha) / (sr - sr_star)) ** 2)


def sharpe_power(
    sr_true: float, n: float, sr_star: float = 0.0, skew: float = 0.0, kurt: float = 3.0, rho: float = 0.0, alpha: float = 0.05
) -> float:
    """Probability that the one-sided level-``alpha`` test of ``SR <= sr_star`` rejects when the true Sharpe is ``sr_true``."""
    _check_level(alpha)
    crit = sr_star + stats.norm.ppf(1.0 - alpha) * np.sqrt(sharpe_variance(sr_star, n, skew, kurt, rho))
    return float(stats.norm.sf((crit - sr_true) / np.sqrt(sharpe_variance(sr_true, n, skew, kurt, rho))))


def min_detectable_sharpe(
    n: float,
    sr_star: float = 0.0,
    skew: float = 0.0,
    kurt: float = 3.0,
    rho: float = 0.0,
    alpha: float = 0.05,
    power: float = 0.8,
) -> float:
    """Smallest true Sharpe ``S > sr_star`` with ``sharpe_power(S) = power``.

    Solves ``S - crit = z_power sqrt(V(S))``, a quadratic once squared. Returns inf when no Sharpe reaches ``power``: with few
    observations and heavy tails ``V(S)`` grows faster than ``S^2``.
    """
    _check_level(alpha)
    if not alpha < power < 1.0:
        raise ValueError("power must be in (alpha, 1)")
    crit = sr_star + stats.norm.ppf(1.0 - alpha) * np.sqrt(sharpe_variance(sr_star, n, skew, kurt, rho))
    z = float(stats.norm.ppf(power))
    _, b, c = _coefficients(rho)
    # with u = S - crit: u^2 = z^2 V(crit + u), i.e. (1 - k) u^2 - p u - q = 0; u takes the sign of z and is the root nearest 0
    k = z**2 * c * (kurt - 1.0) / (4.0 * n)
    p = 2.0 * k * crit - z**2 * b * skew / n
    q = z**2 * sharpe_variance(crit, n, skew, kurt, rho)
    disc = p**2 + 4.0 * (1.0 - k) * q
    if z == 0.0:
        return float(crit)
    if disc < 0:
        return float("inf")
    den = p - np.sign(z) * np.sqrt(disc)
    return float(crit - 2.0 * q / den) if den * z < 0 else float("inf")


def sharpe_inference(x, sr_star: float = 0.0, alpha: float = 0.05, power: float = 0.8, rho: float | None = None) -> dict:
    """One-sided inference on the per-period Sharpe ratio of ``x`` against ``sr_star``.

    ``x`` holds excess returns. ``rho=None`` uses the sample lag-1 autocorrelation; pass 0 to assume no autocorrelation.
    ``se`` is the standard error at the estimate, ``se_null`` at ``sr_star`` (the one the test uses); ``psr`` is the probabilistic
    Sharpe ratio and ``p_value = 1 - psr``; ``min_trl`` and ``min_detectable_sr`` are in observations and per-period units.

    With extreme moments (a series with few active periods) V(SR) is not positive at some Sharpe ratios: the formula is
    outside its domain there. The fields that need such a value are NaN and ``undefined`` maps each to the reason; ValueError
    only when neither standard error exists.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or len(x) < 10:
        raise ValueError("x must be 1-D with at least 10 observations")
    if not np.isfinite(x).all():
        raise ValueError("x has NaN or infinite values")
    if not np.isfinite(sr_star):
        raise ValueError("sr_star must be finite")
    _check_level(alpha)
    if not alpha < power < 1.0:
        raise ValueError("power must be in (alpha, 1)")
    if rho is not None and not -1.0 < rho < 1.0:
        raise ValueError("rho must be in (-1, 1)")
    size = np.abs(x).max()
    if np.ptp(x) <= 8 * np.finfo(float).eps * size:
        raise ValueError("x has zero variance: the Sharpe ratio is undefined")
    x = x / size
    m = sharpe_moments(x)
    sr, n, shape = m["sr"], m["n"], (m["skew"], m["kurt"])
    if rho is None:
        z = x - x.mean()
        rho = float(z[1:] @ z[:-1] / (z @ z))
    undefined: dict[str, str] = {}

    def value(key: str, fn) -> float:
        try:  # the arguments are validated above: a ValueError here is a non-positive variance
            return float(fn())
        except ValueError as exc:
            undefined[key] = str(exc)
            return float("nan")

    se = value("se", lambda: np.sqrt(sharpe_variance(sr, n, *shape, rho)))
    se_null = value("se_null", lambda: np.sqrt(sharpe_variance(sr_star, n, *shape, rho)))
    if "se" in undefined and "se_null" in undefined:
        raise ValueError(undefined["se_null"])
    stat = (sr - sr_star) / se_null
    if "se_null" in undefined:
        undefined["z"] = undefined["psr"] = undefined["p_value"] = undefined["se_null"]
    min_trl = value("min_trl", lambda: min_track_record(sr, sr_star, *shape, rho, alpha))
    mds = value("min_detectable_sr", lambda: min_detectable_sharpe(n, sr_star, *shape, rho, alpha, power))
    return {
        **m,
        "rho": float(rho),
        "se": se,
        "se_null": se_null,
        "z": float(stat),
        "psr": float(stats.norm.cdf(stat)),
        "p_value": float(stats.norm.sf(stat)),
        "min_trl": min_trl,
        "min_detectable_sr": mds,
        "sr_star": float(sr_star),
        "alpha": alpha,
        "power": power,
        "undefined": undefined,
    }
