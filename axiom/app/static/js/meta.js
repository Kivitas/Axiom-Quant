// Presentation metadata: names, families, labels, examples. No data and no defaults that stand in for data.

export const FAMILIES = [
  ["Core", (id) => ["describe", "volatility", "regimes", "var_es", "evt", "forecast", "paper_backtest"].includes(id)],
  ["Volatility and options", (id) => id.startsWith("rv_") || id.startsWith("chain_") || id === "har_rv" || id === "dcc_garch"],
  ["Pairs and cointegration", (id) => ["rolling_beta", "cointegration", "johansen_vecm", "kalman_hedge", "ou_fit", "pairs_spread", "lead_lag", "granger"].includes(id)],
  ["Econometrics and factors", (id) => ["factor_grs_fmb", "pf_factor", "iv_gmm_reg", "macro_recession_rules"].includes(id)],
  ["Portfolio and risk", (id) => id.startsWith("pf_") || id.startsWith("st_") || id.startsWith("rb_") || ["coherent_risk_cdar", "cdar_portfolio", "rmt", "portfolio"].includes(id)],
  ["Time-series structure", (id) => ["hurst", "variance_ratio", "change_points", "entropy", "tail_diagnostics", "seasonality", "drawdowns", "acf_arch", "corr_network", "microstructure"].includes(id)],
  ["Other", () => true],
];
export const familyOf = (id) => FAMILIES.find(([, f]) => f(id))[0];

const LABELS = {
  input_kind: "Column holds", periods_per_year: "Periods per year", acf_lags: "ACF lags", lam: "EWMA decay (lambda)", dist: "Innovation distribution",
  seed: "Random seed", n_regimes: "Regimes", n_starts: "EM starts", p: "Tail probability", method: "Method",
  window: "Window (bars)", step: "Refit every (bars)", threshold_quantile: "Threshold quantile", tail: "Tail", holdout: "Hold-out (bars)",
  log: "Use log values", train_fraction: "Training fraction", cov: "Covariance estimator", cov_method: "Covariance estimator", rf: "Risk-free rate (annual)",
  n_points: "Frontier points", weights: "Weights (JSON)", market_weights: "Market weights (JSON)", views: "Views (JSON)", shocks: "Shocks (JSON)",
  grid: "Parameter grid (JSON)", rule_params: "Rule parameters (JSON)", orders: "Orders (JSON)", factor_columns: "Factor columns", benchmark: "Benchmark column",
  se_m: "Sample entropy m", se_r: "Sample entropy tolerance r (x sd)", pe_order: "Permutation order", pe_delay: "Permutation delay", y: "Y column", x: "X column",
  series_a: "Series A", series_b: "Series B", col_a: "Column A", col_b: "Column B", target: "Target", max_lag: "Max lag", max_ar: "Max AR order",
  hac_lags: "HAC lags", n_boot: "Bootstrap draws", n_sim: "Monte Carlo draws", n_perm: "Permutations", alpha: "Significance level (alpha)",
  fee_bps: "Fee (bps)", slippage_bps: "Slippage (bps)", cost_bps: "Cost (bps)", borrow_bps_annual: "Borrow cost (bps/yr)", initial_cash: "Initial cash",
  position_fraction: "Position fraction", stop_loss_pct: "Stop loss (%)", take_profit_pct: "Take profit (%)", allow_short: "Allow short",
  entry_z: "Entry |z|", exit_z: "Exit |z|", stop_z: "Stop |z|", q: "Quantile q", r: "Rate r", spot: "Spot price", valuation_date: "Valuation date",
  price_source: "Quote used", kalman_q: "Kalman state variance q", warmup: "Warm-up (bars)", h: "Forecast horizon h",
  spurious_paths: "Random-walk check paths", sma_fast: "SMA fast", sma_slow: "SMA slow", ema_fast: "EMA fast", ema_slow: "EMA slow",
  macd_fast: "MACD fast", macd_slow: "MACD slow", macd_signal: "MACD signal", rsi_period: "RSI period", rsi_buy: "RSI buy below", rsi_sell: "RSI sell above",
  rsi_exit: "RSI exit", bb_period: "Bollinger period", bb_k: "Bollinger k (sd)", donchian_entry: "Donchian entry", donchian_exit: "Donchian exit",
  mom_lookback: "Momentum lookback", vol_target: "Volatility target (annual)", vol_window: "Volatility window", max_leverage: "Max leverage",
  rebalance_band: "Rebalance band", n_paths: "Paths", n_steps: "Time steps", sigma: "Volatility sigma", mu: "Drift / rate mu", T: "Horizon T (years)",
};
export function labelFor(name, description = "") {
  // "horizon" means years, periods or bars depending on the tool; the server's description says which.
  if (name === "horizon") {
    const unit = /year/i.test(description) ? "years" : /period/i.test(description) ? "periods" : "bars";
    return "Horizon (" + unit + ")";
  }
  if (LABELS[name]) return LABELS[name];
  const s = String(name).replace(/_/g, " ");
  return s.length <= 2 ? s : s.charAt(0).toUpperCase() + s.slice(1);
}

export function jsonExample(name, cols) {
  const a = cols[0] || "A";
  const b = cols[1] || "B";
  const ex = {
    weights: { [a]: 0.6, [b]: 0.4 }, market_weights: { [a]: 0.6, [b]: 0.4 }, shocks: { [a]: -0.1 },
    views: [{ portfolio: { [a]: 1, [b]: -1 }, value: 0.02 }], grid: { sma_fast: [5, 10], sma_slow: [50, 100] }, rule_params: { sma_fast: 10, sma_slow: 50 },
  }[name];
  return ex ? "e.g. " + JSON.stringify(ex) : "";
}
export const JSON_PARAMS = new Set(["weights", "market_weights", "shocks", "views", "grid", "rule_params"]);

export const SLOW = {
  pairs_tester: "Also runs the same rule on random walks to measure false positives; this can take one to two minutes.",
  pairs_spread: "Includes a bootstrap; may take a while.", rb_walkforward: "Grid search over folds; may take a while.",
  rb_bootstrap: "Bootstrap; may take a while.", change_points: "Permutation test; may take a while.", entropy: "Surrogate test; may take a while.",
  hurst: "Shuffle null; may take a while.", regimes: "Iterative fit; may take a while.", cointegration: "Simulates critical values; may take a while.",
};

// Strategy rule each parameter belongs to, used only when the server does not send a `rules` list for the parameter.
const RULE_PREFIX = [["sma_", "sma_cross"], ["ema_", "ema_cross"], ["macd_", "macd_cross"], ["rsi_", "rsi_reversion"], ["bb_", "bollinger_reversion"],
  ["donchian_", "donchian_breakout"], ["mom_", "momentum"], ["vol_", "vol_target"]];
export function rulesFor(p) {
  if (p.rules) return p.rules;
  if (p.name === "max_leverage" || p.name === "rebalance_band") return ["vol_target"];
  const hit = RULE_PREFIX.find(([pre]) => p.name.startsWith(pre));
  return hit ? [hit[1]] : null;
}

const NAMES = {
  sma: "SMA", ema: "EMA", wma: "WMA", rsi: "RSI", macd: "MACD", bollinger: "Bollinger bands", atr: "ATR", stochastic: "Stochastic", adx: "ADX",
  donchian: "Donchian channel", vwap: "VWAP", obv: "On-balance volume", rolling_vol: "Rolling volatility",
  buy_hold: "Buy and hold", sma_cross: "SMA crossover", ema_cross: "EMA crossover", macd_cross: "MACD signal-line cross",
  rsi_reversion: "RSI mean reversion", bollinger_reversion: "Bollinger mean reversion", donchian_breakout: "Donchian channel breakout",
  momentum: "Momentum", mean_reversion: "Mean reversion", vol_target: "Volatility targeting",
  full_stock: "Full stock", quick: "Quick", risk_focus: "Risk focus",
};
export const niceName = (id) => NAMES[id] || labelFor(id);

// Values that the server reports as fractions (verified in strategy.py / analyses.py); only these exact labels become percentages.
export const PERCENT_LABELS = new Set([
  "total return", "CAGR", "annualised volatility", "maximum drawdown", "max drawdown", "win rate (closed trades)",
  "ann_return_arith", "cagr", "ann_vol", "max_drawdown", "hit_rate",
  "gross cumulative return", "net cumulative return", "buy-and-hold cumulative return",
]);
