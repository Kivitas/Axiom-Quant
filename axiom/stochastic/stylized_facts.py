"""Stylized-facts checklist for return series, used to COMPARE MODELS (not to assert facts about markets).

SOURCE OF THE FACT LIST: Cont (2001), "Empirical properties of asset returns: stylized facts and
statistical issues", Quantitative Finance 1, 223-236 -- UNVERIFIED (cited from memory; this environment
cannot check the reference, and the specific empirical magnitudes sometimes quoted for it, e.g. tail
index 2-5 or power-law ACF exponent 0.2-0.4, are NOT used here as targets). Nothing in this module was
checked against real market data: the checklist is applied to SIMULATED returns only, to see which model
reproduces which qualitative regularity. A "pass" therefore means "the simulated series satisfies the
pre-specified numerical criterion", never "the model is validated against markets".

All criteria are fixed BEFORE running any model, each with a statistical (not magic-number) justification:

 (1) heavy_tails      PASS iff excess kurtosis > 3*sqrt(24/n) (3 standard errors above the Gaussian value 0)
                      AND Hill tail index of |r - mean| (k = floor(0.05 n) upper order statistics) < 4.5.
                      Rationale for 4.5: Monte Carlo of Gaussian samples (n in 1000..5000, k = 5%) gives Hill
                      alpha-hat ~ 6.0 with 2.5% quantile >= 4.8 (finite-sample bias of Hill on a light tail), so
                      < 4.5 is below the Gaussian null. Sensitivity (k = 2.5%, 10%) is reported, not gated.
 (2) no_autocorr      PASS iff the heteroskedasticity-robust Ljung-Box-type test (Diebold/Lobato form: each
                      rho_k standardised by sqrt(n^-1 sum r_t^2 r_{t-k}^2 / sigma^4), Q = sum_k z_k^2 ~ chi2(m),
                      m=20) does NOT reject at 5% (p > 0.05). The classical Ljung-Box p-value and the fraction
                      of lags outside +-2/sqrt(n) are also reported. DISCLOSURE: the first draft of this module
                      gated on the classical LB; a first look at replicated Heston/rBergomi series showed that it
                      rejects far above 5% under volatility clustering (its iid null is wrong there), so the
                      gate was switched to the robust version; the classical pass rate is still tabulated.
 (3) vol_clustering   PASS iff the sample ACF of |r| exceeds 2/sqrt(n) at >= 80% of lags 1..20 AND the ACF of r^2
                      at lag 1 exceeds 2/sqrt(n) ("positive and slowly decaying"). A power-law decay exponent
                      gamma (ACF(k) ~ c k^-gamma, log-log OLS over lags 1..50, positive ACF values only) is
                      REPORTED but not gated (an exponential ACF also yields some gamma; the fit alone does not
                      discriminate power law from exponential).
 (4) leverage         PASS iff the average over k = 1..5 of corr(r_t, r_{t+k}^2) < -2/sqrt(5 n)
                      (under independence each term has s.e. 1/sqrt(n), uncorrelated across k).
 (5) agg_gaussianity  PASS iff the base excess kurtosis (h=1) is significant (> 3*sqrt(24/n)) AND the excess
                      kurtosis of non-overlapping h-sums at h = h_max (default 20) is < 0.5 * kurtosis(h=1).
                      Consequence: a Gaussian model FAILS this test (nothing to Gaussianise) -- "fail" means "does
                      not exhibit the phenomenon". Kurtosis at h_max has s.e. ~ sqrt(24 n_h^-1), so single-series
                      pass rates are noisy; we report pass RATES over seeds.

Also provided: path/return simulators for the reference models (GBM, Heston full-truncation Euler,
rough Bergomi, Hawkes-driven counts) returning arrays of per-period log returns, shape (n_paths, n_periods).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

CITATION = "Cont (2001) Quant. Finance 1:223-236 -- UNVERIFIED (not checked here)"


# ----------------------------------------------------------------------------------------------
# basic statistics


def _centered(r, min_n: int = 50) -> np.ndarray:
    x = np.asarray(r, dtype=float)
    if x.ndim != 1 or x.size < min_n:
        raise ValueError(f"need a 1-D return series with at least {min_n} observations")
    if not np.all(np.isfinite(x)):
        raise ValueError("returns contain non-finite values")
    if np.all(x == x[0]):
        return np.zeros_like(x)
    return x - x.mean()


def acf(x, max_lag: int) -> np.ndarray:
    """Sample autocorrelations at lags 1..max_lag (mean removed, biased denominator n)."""
    x = np.asarray(x, dtype=float)
    x = np.zeros_like(x) if (x.size > 0 and np.all(x == x[0])) else (x - x.mean())
    n = x.size
    if max_lag >= n:
        raise ValueError("max_lag must be < n")
    den = float(x @ x)
    if den == 0.0:
        return np.zeros(max_lag)
    return np.array([float(x[:-k] @ x[k:]) / den for k in range(1, max_lag + 1)])


def excess_kurtosis(r) -> float:
    x = _centered(r, min_n=8)
    m2 = np.mean(x**2)
    if m2 == 0.0:
        return float("nan")
    return float(np.mean(x**4) / m2**2 - 3.0)


def hill_tail_index(r, k: int | None = None, frac: float = 0.05) -> float:
    """Hill estimator of the tail index alpha of |r - mean| (both tails pooled):
    1/alpha_hat = (1/k) sum_{i=1}^k log(X_(i) / X_(k+1)), X_(1) >= X_(2) >= ... order statistics.
    Threshold rule: k = floor(frac * n) (default 5%, min 10). Biased on non-power-law tails (the estimate
    for a Gaussian is ~6 at 5%); use only as a comparative statistic."""
    x = np.sort(np.abs(_centered(r)))[::-1]
    n = x.size
    if k is None:
        k = max(10, int(frac * n))
    if not 1 <= k < n:
        raise ValueError("k out of range")
    if x[k] <= 0:
        return float("nan")
    denom = float(np.mean(np.log(x[:k] / x[k])))
    if denom == 0.0:
        return float("nan")
    return float(1.0 / denom)


def ljung_box(r, m: int = 20) -> tuple[float, float]:
    """Ljung-Box Q statistic and p-value (chi-square, m dof) for the null of no autocorrelation up to lag m."""
    x = np.asarray(r, dtype=float)
    n = x.size
    rho = acf(x, m)
    Q = n * (n + 2) * float(np.sum(rho**2 / (n - np.arange(1, m + 1))))
    return Q, float(stats.chi2.sf(Q, m))


def robust_ljung_box(r, m: int = 20) -> tuple[float, float]:
    """Heteroskedasticity-robust portmanteau: z_k = sqrt(n) rho_k / sqrt(tau_k), tau_k = mean(x_t^2 x_{t-k}^2)/s^4,
    Q = sum z_k^2 ~ chi2(m) under no autocorrelation with (conditionally) heteroskedastic martingale-difference
    returns. Returns (Q, p-value)."""
    x = np.asarray(r, dtype=float)
    if x.size > 0 and np.all(x == x[0]):
        return 0.0, 1.0
    x = x - x.mean()
    n = x.size
    s2 = float(np.mean(x**2))
    if s2 == 0.0:
        return 0.0, 1.0
    rho = acf(x, m)
    tau = np.array([np.sum(x[k:] ** 2 * x[:-k] ** 2) / n / s2**2 for k in range(1, m + 1)])
    terms = np.where(tau > 0.0, rho**2 / np.where(tau > 0.0, tau, 1.0), 0.0)
    Q = float(n * np.sum(terms))
    return Q, float(stats.chi2.sf(Q, m))


def powerlaw_decay_exponent(a: np.ndarray) -> tuple[float, int]:
    """OLS slope of log ACF(k) on log k over the lags with positive ACF; returns (gamma = -slope, n_used)."""
    k = np.arange(1, len(a) + 1)
    ok = a > 0
    if ok.sum() < 5:
        return float("nan"), int(ok.sum())
    slope = np.polyfit(np.log(k[ok]), np.log(a[ok]), 1)[0]
    return float(-slope), int(ok.sum())


def aggregate(r, h: int) -> np.ndarray:
    x = np.asarray(r, dtype=float)
    m = x.size // h
    return x[: m * h].reshape(m, h).sum(axis=1)


# ----------------------------------------------------------------------------------------------
# the five facts


def fact_heavy_tails(r) -> dict:
    n = len(r)
    thr = 3.0 * np.sqrt(24.0 / n)
    kurt = excess_kurtosis(r)
    hill = hill_tail_index(r, frac=0.05)
    return dict(
        passed=bool(kurt > thr and hill < 4.5),
        excess_kurtosis=kurt,
        kurtosis_threshold=float(thr),
        hill_alpha=hill,
        hill_alpha_k2p5=hill_tail_index(r, frac=0.025),
        hill_alpha_k10=hill_tail_index(r, frac=0.10),
    )


def fact_no_autocorr(r, m: int = 20) -> dict:
    n = len(r)
    Q, p = ljung_box(r, m)
    Qr, pr = robust_ljung_box(r, m)
    a = acf(r, m)
    return dict(
        passed=bool(pr > 0.05),
        robust_lb_Q=Qr,
        robust_lb_p=pr,
        classical_lb_pass=bool(p > 0.05),
        ljung_box_Q=Q,
        ljung_box_p=p,
        frac_lags_outside_band=float(np.mean(np.abs(a) > 2.0 / np.sqrt(n))),
        acf_lag1=float(a[0]),
    )


def fact_vol_clustering(r, max_lag: int = 50, gate_lags: int = 20) -> dict:
    n = len(r)
    band = 2.0 / np.sqrt(n)
    a_abs = acf(np.abs(_centered(r)), max_lag)
    a_sq = acf(_centered(r) ** 2, max_lag)
    frac = float(np.mean(a_abs[:gate_lags] > band))
    gam, nused = powerlaw_decay_exponent(a_abs)
    return dict(
        passed=bool(frac >= 0.8 and a_sq[0] > band),
        frac_abs_acf_above_band=frac,
        acf_abs_lag1=float(a_abs[0]),
        acf_abs_lag20=float(a_abs[gate_lags - 1]),
        acf_sq_lag1=float(a_sq[0]),
        powerlaw_gamma=gam,
        powerlaw_n_positive_lags=nused,
    )


def fact_leverage(r, kmax: int = 5) -> dict:
    x = _centered(r)
    n = x.size
    c = np.array([np.corrcoef(x[:-k], x[k:] ** 2)[0, 1] for k in range(1, kmax + 1)])
    thr = -2.0 / np.sqrt(kmax * n)
    return dict(passed=bool(c.mean() < thr), mean_corr_r_r2=float(c.mean()), threshold=float(thr), corr_by_lag=c)


def fact_agg_gaussianity(r, horizons=(1, 5, 20)) -> dict:
    n = len(r)
    thr = 3.0 * np.sqrt(24.0 / n)
    k = {h: excess_kurtosis(aggregate(r, h)) for h in horizons}
    hmax = max(horizons)
    return dict(
        passed=bool(k[1] > thr and k[hmax] < 0.5 * k[1]),
        kurtosis_by_horizon={int(h): float(v) for h, v in k.items()},
        base_threshold=float(thr),
    )


FACTS = ("heavy_tails", "no_autocorr", "vol_clustering", "leverage", "agg_gaussianity")


def scorecard(returns, *, lb_lags: int = 20, acf_max_lag: int = 50, horizons=(1, 5, 20)) -> dict:
    """Pass/fail and measured statistics for the five facts, using the criteria in the module docstring.

    Returns {fact_name: {'passed': bool, ...statistics}} plus 'n' and 'n_passed'."""
    r = np.asarray(returns, dtype=float)
    _centered(r)  # validation
    out = {
        "heavy_tails": fact_heavy_tails(r),
        "no_autocorr": fact_no_autocorr(r, lb_lags),
        "vol_clustering": fact_vol_clustering(r, acf_max_lag),
        "leverage": fact_leverage(r),
        "agg_gaussianity": fact_agg_gaussianity(r, horizons),
    }
    out["n"] = int(r.size)
    out["n_passed"] = int(sum(out[f]["passed"] for f in FACTS))
    return out


# ----------------------------------------------------------------------------------------------
# reference-model return simulators (per-period log returns, shape (n_paths, n_periods))


def gbm_returns(n_paths: int, n_periods: int, dt: float, mu: float, sigma: float, rng: np.random.Generator):
    """Exact GBM log-returns: (mu - sigma^2/2) dt + sigma sqrt(dt) Z."""
    return (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * rng.standard_normal((n_paths, n_periods))


@dataclass(frozen=True)
class HestonSpec:
    kappa: float = 2.0
    theta: float = 0.04
    xi: float = 0.4
    rho: float = -0.7
    v0: float = 0.04  # started at theta (stationary mean)
    mu: float = 0.0


def heston_returns(
    n_paths: int, n_periods: int, dt: float, spec: HestonSpec, rng: np.random.Generator, substeps: int = 4
):
    """Full-truncation Euler Heston (same scheme as axiom.stochastic.heston.mc_call) with `substeps` Euler steps
    per return period; returns period log-returns. Under the physical drift mu (no risk-neutral claim)."""
    h = dt / substeps
    sq = np.sqrt(h)
    v = np.full(n_paths, spec.v0)
    out = np.empty((n_paths, n_periods))
    for t in range(n_periods):
        acc = np.zeros(n_paths)
        for _ in range(substeps):
            z1 = rng.standard_normal(n_paths)
            z2 = spec.rho * z1 + np.sqrt(1 - spec.rho**2) * rng.standard_normal(n_paths)
            vp = np.maximum(v, 0.0)
            acc += (spec.mu - 0.5 * vp) * h + np.sqrt(vp) * sq * z1
            v = v + spec.kappa * (spec.theta - vp) * h + spec.xi * np.sqrt(vp) * sq * z2
        out[:, t] = acc
    return out


def rbergomi_returns(model, n_paths: int, rng: np.random.Generator):
    """Daily log-returns from an axiom.stochastic.rough.RoughBergomi instance (S0 = 1, r = 0), one per grid step."""
    S, _ = model.simulate(n_paths, 1.0, 0.0, rng)
    logS = np.concatenate([np.zeros((n_paths, 1)), np.log(S)], axis=1)
    return np.diff(logS, axis=1)


def hawkes_count_returns(
    n_paths: int,
    n_bins: int,
    mu: float,
    alpha: float,
    beta: float,
    jump_sd: float,
    rng: np.random.Generator,
    burn_in: float = 200.0,
):
    """Hawkes-driven toy return model: events from a (near-stationary) exponential Hawkes process in
    time units of one bin, every event carries an i.i.d. N(0, jump_sd^2) price jump; bin return = sum of
    jumps in the bin. Volatility clusters and tails are heavy by construction; jumps are symmetric and
    independent of the intensity, so there is NO leverage effect by construction."""
    from axiom.stochastic.hawkes import simulate_cluster

    out = np.zeros((n_paths, n_bins))
    for p in range(n_paths):
        ev = simulate_cluster(mu, alpha, beta, float(n_bins), rng, burn_in=burn_in)
        idx = np.minimum(ev.astype(int), n_bins - 1)
        jumps = rng.standard_normal(ev.size) * jump_sd
        np.add.at(out[p], idx, jumps)
    return out
