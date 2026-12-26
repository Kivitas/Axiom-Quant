"""How the app presents its analyses: one category and one input shape per analysis, and a readable label per parameter.

Shape (what the dataset must hold):
* ``series``: one numeric column;
* ``panel``: two or more numeric columns (assets, factors, or fields the user assigns or names);
* ``ohlc``: columns named open, high, low and close;
* ``chain``: an option chain (strike, type, expiry and quotes, matched by name).
"""

from __future__ import annotations

from typing import Any

DEFAULT_CATEGORY = "Validation"  # an analysis without an entry below
SERIES, VOLATILITY, RISK = "Returns & time series", "Volatility & options", "Risk & stress"
PAIRS, PORTFOLIO, STRATEGY = "Pairs & relationships", "Portfolio & factors", "Strategy testing"
MACRO = "Forecasting & macro"  # eight names in all with DEFAULT_CATEGORY: what a menu can show at once

CATALOG: dict[str, tuple[str, str]] = {
    "describe": (SERIES, "series"),
    "tail_diagnostics": (SERIES, "series"),
    "acf_arch": (SERIES, "series"),
    "hurst": (SERIES, "series"),
    "variance_ratio": (SERIES, "series"),
    "entropy": (SERIES, "series"),
    "change_points": (SERIES, "series"),
    "seasonality": (SERIES, "series"),
    "regimes": (SERIES, "series"),
    "microstructure": (SERIES, "panel"),  # any of price, volume, side, bid, ask, high, low: trade files need no OHLC
    "volatility": (VOLATILITY, "series"),
    "har_rv": (VOLATILITY, "series"),
    "dcc_garch": (VOLATILITY, "panel"),
    "rv_estimators": (VOLATILITY, "ohlc"),
    "rv_cone": (VOLATILITY, "ohlc"),
    "rv_volofvol": (VOLATILITY, "ohlc"),
    "rv_regimes": (VOLATILITY, "ohlc"),
    "chain_iv": (VOLATILITY, "chain"),
    "chain_parity": (VOLATILITY, "chain"),
    "chain_greeks": (VOLATILITY, "chain"),
    "chain_svi": (VOLATILITY, "chain"),
    "chain_localvol": (VOLATILITY, "chain"),
    "var_es": (RISK, "series"),
    "evt": (RISK, "series"),
    "coherent_risk_cdar": (RISK, "series"),
    "drawdowns": (RISK, "series"),
    "st_historical": (RISK, "panel"),
    "st_scenario": (RISK, "panel"),
    "st_reverse": (RISK, "panel"),
    "st_tail_dependence": (RISK, "panel"),
    "st_es_contribution": (RISK, "panel"),
    "rolling_beta": (PAIRS, "panel"),
    "lead_lag": (PAIRS, "panel"),
    "granger": (PAIRS, "panel"),
    "cointegration": (PAIRS, "panel"),
    "johansen_vecm": (PAIRS, "panel"),
    "kalman_hedge": (PAIRS, "panel"),
    "ou_fit": (PAIRS, "series"),
    "pairs_spread": (PAIRS, "panel"),
    "corr_network": (PAIRS, "panel"),
    "portfolio": (PORTFOLIO, "panel"),
    "pf_frontier": (PORTFOLIO, "panel"),
    "pf_risk": (PORTFOLIO, "panel"),
    "pf_hrp": (PORTFOLIO, "panel"),
    "pf_black_litterman": (PORTFOLIO, "panel"),
    "cdar_portfolio": (PORTFOLIO, "panel"),
    "pf_factor": (PORTFOLIO, "panel"),
    "factor_grs_fmb": (PORTFOLIO, "panel"),
    "rmt": (PORTFOLIO, "panel"),
    "paper_backtest": (STRATEGY, "series"),
    "rb_bootstrap": (STRATEGY, "series"),
    "rb_walkforward": (STRATEGY, "series"),
    "rb_trade_mc": (STRATEGY, "series"),
    "rb_kelly": (STRATEGY, "series"),
    "forecast": (MACRO, "series"),
    "macro_recession_rules": (MACRO, "panel"),
    "iv_gmm_reg": (MACRO, "panel"),
}

LABELS: dict[str, str] = {
    "F0": "Forward price", "H": "Hurst exponent H", "K": "Strike price", "N": "Number of trading periods", "S0": "Starting price",
    "T": "Horizon (years)", "X": "Shares to sell", "absorption_k": "Eigenvectors in the absorption ratio",
    "acf_lags": "Autocorrelation lags", "adf_lags": "ADF test lags", "algo": "Sampling algorithm", "allow_short": "Allow short positions",
    "alpha": "Significance level", "arch_lags": "ARCH test lags", "bands": "Percentile bands", "barrier_H": "Barrier level",
    "bb_k": "Bollinger band width (s.d.)", "bb_period": "Bollinger window (bars)", "benchmark": "Benchmark column",
    "block_length": "Block length (bars or trades)", "borrow_bps_annual": "Borrow cost (bps per year)", "branching": "Branching ratio",
    "col_a": "First column", "col_b": "Second column", "compare_rules": "Rules to compare", "cost_bps": "Commission (bps)",
    "cov": "Covariance estimator", "cov_method": "Covariance estimator", "delta": "Risk aversion", "demean": "Subtract the mean",
    "det_order": "Deterministic trend order", "dist": "Error distribution", "donchian_entry": "Donchian entry window (bars)",
    "donchian_exit": "Donchian exit window (bars)", "ema_fast": "Fast EMA (bars)", "ema_slow": "Slow EMA (bars)",
    "embargo": "Embargo after each test block (bars)", "end_bar": "Last bar", "entry_z": "Entry z-score", "eps": "Fixed cost per share",
    "estimator": "Volatility estimator", "eta": "Volatility of volatility (eta)", "exit_z": "Exit z-score",
    "expected_run_length": "Expected bars between changes", "extension": "Extra strike range checked", "face": "Face value",
    "factor_columns": "Factor columns", "fast": "Fast average (bars)", "fee_bps": "Fee (bps)", "fraction": "Fraction of equity at risk",
    "freq": "Coupons per year", "gamma": "Risk aversion (gamma)", "grid": "Parameter grid (JSON)", "h": "Forecast horizon (bars)",
    "hac_lags": "Newey-West lags", "haircut_z": "Kelly haircut (standard errors)", "hedge": "Hedge-ratio method",
    "high_q": "High-volatility quantile", "holdout": "Hold-out length (bars)", "horizon": "Horizon (bars)", "horizons": "Horizons (bars)",
    "include_intercept": "Include an intercept", "inertial": "Interest-rate smoothing", "initial_cash": "Starting cash",
    "input_kind": "The column holds", "k_ar_diff": "Lagged differences", "kalman_q": "Kalman state noise", "kappa": "Mean-reversion speed",
    "kelly_multiples": "Kelly multiples to compare", "kind": "Option type", "lag": "Lag order", "lam": "EWMA decay (lambda)",
    "legs": "Option legs", "linkage": "Clustering linkage", "log": "Use logarithms", "log_space": "Fit in logs", "long_only": "Long only",
    "lookback": "Lookback (bars)", "loss_fraction": "Stake lost on a loss", "loss_return": "Loss per unit staked",
    "low_q": "Low-volatility quantile", "macd_fast": "MACD fast EMA (bars)", "macd_signal": "MACD signal EMA (bars)",
    "macd_slow": "MACD slow EMA (bars)", "market_weights": "Market weights (JSON)", "maturity": "Maturity (years)",
    "max_ar": "Largest AR order for pre-whitening", "max_changes": "Most change points", "max_fit_rmse": "Largest accepted fit error",
    "max_lag": "Largest lag", "max_leverage": "Largest leverage", "max_weight": "Largest weight per asset",
    "min_points": "Fewest quotes per expiry", "min_segment": "Shortest segment (bars)", "min_train_fraction": "First training share",
    "min_windows": "Fewest windows per horizon", "mode": "Model", "mom_lookback": "Momentum lookback (bars)", "mu": "Drift (per year)",
    "multiplier": "Contract multiplier", "n": "Number of auctions", "n_bets": "Number of bets", "n_boot": "Bootstrap samples",
    "n_buckets": "Number of volume buckets", "n_endog": "Endogenous regressors", "n_events": "Number of events",
    "n_factors": "Number of factor columns (last)", "n_folds": "Number of folds", "n_grid": "Grid points", "n_instr": "Instruments",
    "n_k": "Strike grid points", "n_meas": "Measurement sweeps", "n_paths": "Number of paths", "n_perm": "Permutations",
    "n_points": "Points on the frontier", "n_qubits": "Number of qubits", "n_regimes": "Number of regimes",
    "n_shot": "Shots per circuit", "n_shuffles": "Shuffle replicates", "n_sim": "Simulations for critical values",
    "n_starts": "Random restarts", "n_steps": "Time steps", "n_surrogates": "Surrogate series", "n_therm": "Warm-up sweeps",
    "n_trades": "Trades per path", "n_trials": "Strategy variants tried", "n_worst": "Worst windows shown", "nu": "Volatility of volatility (nu)",
    "omega_scale": "View uncertainty scale", "orders": "Orders", "p": "Tail probability", "p_estimation_sd": "Error in the estimated win rate (s.d.)",
    "p_win": "Win probability", "parity_tol": "Parity tolerance (fraction of spot)", "payout": "Gain per unit staked on a win",
    "pe_delay": "Permutation-entropy delay", "pe_order": "Permutation-entropy order", "periods_per_year": "Bars per year",
    "position_fraction": "Position size (fraction of equity)", "price_source": "Quote used", "prior_trials": "Configurations tried before",
    "purge": "Purge around test blocks (bars)", "q": "Dividend yield (per year)", "r": "Risk-free rate (per year)", "r0": "Starting short rate",
    "rank": "Cointegration rank", "rebalance_band": "Rebalance band", "reps": "Repetitions",
    "require_positive_bid": "Require a positive bid", "rf": "Risk-free rate (per year)", "rf_annual": "Risk-free rate (per year)",
    "rho": "Correlation (rho)", "rolling_window": "Rolling window (bars)", "rsi_buy": "RSI buy level", "rsi_exit": "RSI exit level",
    "rsi_period": "RSI window (bars)", "rsi_sell": "RSI sell level", "ruin_level": "Loss that counts as ruin", "rule": "Trading rule",
    "rule_params": "Rule parameters (JSON)", "scenario": "Price model", "scheme": "Validation scheme", "se_m": "Sample-entropy length m",
    "se_r": "Sample-entropy tolerance r", "seed": "Random seed", "series_a": "First column", "series_b": "Second column",
    "shift": "Rate shift", "shocks": "Shocks (JSON)", "sigma": "Volatility (per year)", "sigma0_sq": "Prior variance of the value",
    "sigma_ticks": "Order price spread (ticks)", "sigma_u": "Noise-trade volatility", "slippage_bps": "Slippage (bps)",
    "slow": "Slow average (bars)", "sma_fast": "Fast SMA (bars)", "sma_slow": "Slow SMA (bars)", "source": "What to resample",
    "spot": "Underlying price", "spot_max_frac": "Highest price shown (x spot)", "spot_min_frac": "Lowest price shown (x spot)",
    "spurious_paths": "Random-walk pairs simulated", "sr_benchmark": "Benchmark Sharpe ratio (per year)", "start_bar": "First bar",
    "statistic": "Effect measured", "step": "Bars between refits", "stop_loss_pct": "Stop-loss (%)", "stop_z": "Stop z-score",
    "tail": "Tail", "tail_fraction": "Share of the tail used", "take_profit_pct": "Take-profit (%)", "target_loss": "Portfolio loss",
    "tau": "Prior uncertainty (tau)", "theta": "Long-run level", "theta0": "Prior probability of the high value",
    "threshold_quantile": "Tail threshold quantile", "timesfm_license_acknowledged": "Accept the TimesFM licence",
    "top_n": "Drawdowns listed", "train_fraction": "Training share", "trials_sharpe_std": "Spread of Sharpe across trials (s.d.)",
    "use_timesfm": "Use TimesFM", "v0": "Starting variance", "v_high": "High value", "v_low": "Low value",
    "valuation_date": "Valuation date", "views": "Your views (JSON)", "vol_target": "Volatility target (per year)",
    "vol_window": "Volatility window (bars)", "vpin_window": "VPIN window (buckets)", "warmup": "Warm-up (bars)",
    "weights": "Portfolio weights (JSON)", "win_return": "Gain per unit staked", "window": "Window (bars)", "x": "Explanatory column (x)",
    "xi": "Volatility of variance (xi)", "xi0": "Forward variance", "y": "Dependent column (y)", "ytm": "Yield to maturity",
    "z_entry": "Entry z-score",
}

# where the same name means something else
OWN_LABELS: dict[tuple[str, str], str] = {
    ("almgren_chriss", "T"): "Time to sell", ("almgren_chriss", "eta"): "Temporary impact (eta)",
    ("almgren_chriss", "gamma"): "Permanent impact (gamma)", ("almgren_chriss", "lam"): "Risk aversion (lambda)",
    ("almgren_chriss", "sigma"): "Price volatility",
    ("amplitude_estimation", "L"): "Amplification stages",
    ("cdar_portfolio", "alpha"): "Confidence level", ("change_points", "target"): "Look for changes in",
    ("coherent_risk_cdar", "alpha"): "Confidence level",
    ("glosten_milgrom", "mu"): "Share of informed traders",
    ("hawkes", "T"): "Time span", ("hawkes", "alpha"): "Excitation (alpha)", ("hawkes", "beta"): "Decay rate (beta)",
    ("hawkes", "mu"): "Base event rate (mu)",
    ("ising", "L"): "Lattice side", ("ising", "T"): "Temperature", ("ising", "h"): "External field",
    ("order_book", "beta"): "Decay rate (beta)", ("order_book", "mu"): "Base event rate (mu)",
    ("pf_factor", "target"): "Asset for the rolling exposure", ("rb_kelly", "fraction"): "Kelly multiplier",
    ("sabr_smile_lab", "alpha"): "Volatility level (alpha)", ("sabr_smile_lab", "beta"): "Elasticity (beta)",
    ("st_tail_dependence", "q"): "Tail level",
}


def lookup(analysis_id: str, kind: str) -> tuple[str, str]:
    """(category, shape). An analysis without an entry is listed under ``DEFAULT_CATEGORY`` with its registry kind."""
    return CATALOG.get(analysis_id, (DEFAULT_CATEGORY, kind))


def label(name: str, owner: str = "") -> str:
    """Readable name of a parameter; unknown names are spelled out from the identifier."""
    text = OWN_LABELS.get((owner, name)) or LABELS.get(name)
    return text or (name[:1].upper() + name[1:]).replace("_", " ")


def with_labels(params: list[dict[str, Any]], owner: str = "") -> list[dict[str, Any]]:
    return [{**p, "label": label(p["name"], owner)} for p in params]
