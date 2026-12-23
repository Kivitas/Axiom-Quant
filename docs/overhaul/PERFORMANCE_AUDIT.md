# Performance audit: AXIOM app (baseline)

## 1. Conditions and caveats

- 4-core VM, 16 GB, Python 3.13.18, `OMP_NUM_THREADS=1` (also OPENBLAS/MKL), server = real `python -m axiom.app` (uvicorn) on loopback, client = httpx, empty temporary HOME.
- **Noisy machine.** Other agents and a test suite ran concurrently; 1-minute load was about 3.4 to 11 on 4 cores. Treat absolute times as upper-ish (perhaps 1.5-2x slower than an idle machine; not measured). Compare before/after with the same script under similar load, and use `min`.
- **The tree moved while measuring.** Startup and static numbers: commit `1ea729a`. Endpoint and supplementary runs: started at that commit, finished before `axiom/app/limits.py` appeared, but other agents had begun editing some files (the server is restarted after each timeout and then loads the working tree). The memory run and the capped-input probes were made on the later working tree (HEAD `a79211b` plus uncommitted edits). The endpoint table is therefore the pre-optimisation baseline, not an exact snapshot of one commit.
- Since the baseline, an uncommitted `axiom/app/limits.py` adds row caps (refusal, e.g. regimes 5,000, dcc 3,000, chain 20,000), a 3-slot concurrency semaphore and a bundle time budget (`bundle.py:27`). These bound PERF-01 to 12 but do not make the computations faster; a capped case will now return 422 instead of the time below. No after-measurement was made here.
- Seeded synthetic data: OHLCV random walk (seed 1), 5-asset factor panel (seed 2), Black-Scholes option chain (seed 3; `dte,strike,type,bid,ask,underlying`; up to 40 expiries). Daily dates up to 20,000 bars, hourly above.
- Cells are `min/median seconds (response size; repeats)`. Slow cells have 1-2 repeats (no spread). `>60 s` = client timeout; the server has no cancellation, so it was killed. Default parameters except where the endpoint requires choices (see `extra.py`). Simulators that take no dataset were run once (250 column).

Scripts (outside the repo), in `/tmp/claude-0/s/001564373689/scratchpad/perf/`:

```
export OMP_NUM_THREADS=1; cd /tmp/claude-0/s/001564373689/scratchpad/perf
PY=/home/user/Axiom-Quant/.venv/bin/python
$PY bench.py startup|endpoints|memory|all [--sizes ..] [--only id,id] [--out f.jsonl]
$PY extra.py                      # endpoints needing params, replay, chart paging, latency under load
$PY prof.py <rows> <name>...      # cProfile in-process (analysis id, sim:<id>, upload, get, bundle)
$PY micro.py; $PY peak.py <rows> <analysis>; $PY report.py   # table.md from endpoints.log + extra.log
```
The scratchpad can be cleared by a reboot; copy it somewhere durable if the after-measurement is later.

## 2. Startup, static assets, memory

| measure | min / median |
|---|---|
| import numpy / pandas / fastapi | 0.05/0.05, 0.29/0.31, 0.26/0.32 s |
| import axiom.app.analyses | 0.96/1.30 s |
| import axiom.app.server | 0.93/1.80 s |
| first registry load (analyses + simulators) | 0.11/0.16 s |
| server process start to first `/api/health` | 1.42/1.50 s; RSS 216 MB |
| first `GET /api/analyses` (62 kB) / then | 0.21 s / 0.003 s |
| replay step, any cursor, 250 to 100k bars | 0.002 to 0.004 s |
| `/api/health` while regimes / dcc_garch runs | median 8 / 12 ms, max 32 / 52 ms (idle 2 ms) |
| chart page `loadAll` | 1 / 3 / 50 requests; 0.005 / 0.04 / 1.20 s; 23 kB / 454 kB / 10.0 MB |

Static (commit `1ea729a`): 26 JS files 260 kB, CSS 17.7 kB, HTML 1.9 kB. First load from the import graph (excluding the data.js/chartpage.js route chunk): 8 requests, 48 kB (16 kB gzipped). Data page: 13 requests, 99 kB (32 kB gz). Chart page: 19 requests, 188 kB (62 kB gz). Served uncompressed, with ETag, no `Cache-Control`. Request counts are computed from imports, not captured in a browser; browser rendering time was not measured.

Memory (server RSS): 100 repeats each of describe(5k), RSI(5k), GBM: +4.7, +1.1, +1.6 MB, flat after the first quarter (no leak seen). Eight retained 100k-row uploads: 200 to 316 MB (about 15 MB each, first two more); deleting them did not return RSS to the OS (316 MB).

## 3. Findings

Severity: P0 = can take the service down or lose the request with no bound; P1 = a core feature unusable at realistic sizes; P2 = noticeably slow or wasteful; P3 = minor. Line numbers are those of the working tree at the time of writing. "Profile" = cProfile in-process (inflates Python-heavy code).

| ID | Sev | Measurement | Root cause (file:line) | Proposed optimisation | Risk |
|---|---|---|---|---|---|
| PERF-01 | P0 | At baseline many requests ran >60 s at 100k with no bound, and `ou_fit` returned 500 MemoryError. | No compute/memory budget or cancellation on sync handlers. | Keep the new caps; add peak-memory-aware limits and cooperative deadlines; make the UI show the cap before running. **Partly addressed** in `limits.py`. | Caps refuse legitimate work. |
| PERF-02 | P1 | regimes: 0.72 s (250), 16.7 s (5k), >60 s (100k). Profile 5k: 23.6 s, `hamilton_filter` 19.0 s of it (1,021 calls), `kim_smoother` 4.2 s. | Python per-observation loops `econometrics/regime_switching.py:80`, `:98`; called by EM (`:267`), numeric-gradient L-BFGS and Hessian SE (`:340`, `:376`). | Compile the recursions (numba only if already a dependency, otherwise the Rust engine or a 2x2/3x3 scalar loop without `ndarray.sum`, which is about 5 of the 23 s); analytic (EM-score) gradient. | Numerical drift; pin log-likelihoods to current values and statsmodels. |
| PERF-03 | P1 | dcc_garch (5 assets): 1.24 s (250), 25.3 s (5k), >60 s (100k). Profile 1k: 19.4 s, 267 `_dcc_filter` calls, 267k `solve` + `slogdet`. | Loop over t with per-step LAPACK calls `econometrics/vol_multivariate.py:182`; three Nelder-Mead starts (`:244`). | Run the Q recursion (linear, can use `lfilter`), then batched Cholesky over (T,N,N) once per evaluation; one good start plus L-BFGS-B. | Optimiser may land on a different optimum; compare likelihoods. |
| PERF-04 | P1 | chain_svi 2.45 s and chain_localvol 1.7 s on 250 quotes; >60 s at 5k and 100k. Profile 1k: 39.7 s, 380k residual calls. | `app/analyses_vol.py:827-833`: up to 27 starts per expiry, finite-difference Jacobian, tolerances 1e-14, max_nfev 400; early exit only if cost < 1e-24, which noisy quotes never reach. | Analytic Jacobian, tolerances about 1e-10, quasi-explicit (Zeliade) reduction or 3-5 starts, stop when starts agree. | Worse local minima; test fit RMSE on a corpus. |
| PERF-05 | P1 | var_es garch_n 13.1 s, fhs 15.0 s at 5k (`rolling_forecasts` alone 17.4 s in-process); >60 s at 100k. | `risk/var_es.py:195-202`: a full GARCH MLE refit every `step`=21 bars (226 fits at 5k, about 4,750 at 100k). | Warm-start each fit from the previous one; cap the number of refits (raise step with T, and say so in the output). | Changes back-test results slightly; document. |
| PERF-06 | P1 | Research bundle: 0.68 s (250), 10.4 s / 3.2 MB (5k), >60 s (100k). In-process 5k: regimes 12.5 s of about 15 s; hurst 1.0 s. | Sequential sections `app/bundle.py:112`; dominated by PERF-02. | Fix PERF-02; return or stream sections individually; per-section time estimate or opt-in for heavy ones. | Low. |
| PERF-07 | P1 | pairs_tester: 0.25 s (250), 4.5 s (5k), >60 s (100k). Profile 5k: 3,433 `lstsq` calls, `adf_resid` 3.7 of 5.5 s cumulative. | `app/simlab_pairs.py:144` (called `:226`): 100 spurious random-walk paths, each with a full EG test and pipeline; lag search `app/analyses_pairs.py:411` refits from scratch per lag. | Choose the lag once (or one QR of the largest design and nested updates), batch the 100 paths; cap the demo length and state it. | Demo statistics change if length/lag rule changes. |
| PERF-08 | P1 | Large dense arrays: `ou_fit` MemoryError at 100k (483 kB response at 5k). rb_bootstrap 7.5 s and rb_kelly 6.0 s at 100k. | `app/analyses_pairs.py:696-698` (n_boot x n path, about 0.4 GB per array at 500 x 100k); `app/analyses_portfolio.py:990` `r[idx]` with 1000 x n (about 0.8 GB, estimated, peak not measured). | Process bootstrap draws in chunks (e.g. 50) accumulating sufficient statistics. **Caps added** (20k / 50k). | RNG stream must be kept identical when chunking. |
| PERF-09 | P2 | chain_iv 22.6 s, chain_greeks 20.7 s, parity 4.3 s at 100k; 0.86 / 1.06 s at 5k. Profile 5k: 79k scalar `bs_price` calls inside `brentq`. | `app/analyses_vol.py:640` loop over `itertuples`, scalar root find (`:431`). | Vectorised Newton/bisection (or Jaeckel "Let's be rational") over all quotes; keep the same refusal rules. | Edge quotes near bounds; differential test. |
| PERF-10 | P2 | tail dependence 1.4 s (5k), 31.2 s (100k). Profile 5k: `t.ppf` 1.1 of 2.3 s. | `risk/copulas.py:43` inverts the t CDF for the whole sample at every likelihood evaluation. | Cache/interpolate the quantile per nu (grid in nu), or profile nu on a coarse grid. | Small change in fitted nu. |
| PERF-11 | P2 | hurst 1.0 s (5k), 16.2 s (100k); entropy 3.0 s (5k). Profile 5k entropy: 505k `np.unique` calls, 4.7 of 6.1 s. | `app/analyses_structure.py:137` builds an s x s projector per box size (times 50 shuffles, `:165`); `:431` `np.unique` per window only to count ties; `:417` O(n^2) sample entropy (n capped 5,000). | DFA: `res = b - (b @ Q_) @ Q_.T` from a thin QR (O(s) memory). Ties: `np.diff(np.sort(win,1),axis=1)==0`. Both are exact-equivalent up to rounding. | Very low. |
| PERF-12 | P2 | cointegration 24.2 s and pairs_spread 13.4 s at 100k; cdar_portfolio 0.92 s (5k), >60 s (100k); kalman_hedge 3.6 s at 5k. | `app/analyses_pairs.py:411` lag search (by reading; profile was blocked by the new cap), `:698` Python loop of length n; `risk/coherent_and_drawdown.py:167` LP with one drawdown variable and constraints per bar (by reading); `app/analyses_pairs.py:632` Nelder-Mead over a Python Kalman filter. | Incremental lag search; `scipy.signal.lfilter` for the AR(1) paths; for CDaR use a sparse constraint matrix or cutting planes; compile the Kalman filter. | CDaR weights must match the dense LP. |
| PERF-13 | P2 | Full-resolution series in every response: 100k strategy_tester and manual_replay 19.5 MB, rv_estimators 12.5, var_es 11.1, paper_backtest 10.4, pairs_spread 10.4 MB. No compression. Gzip level 1 shrinks a 10.0 MB OHLCV JSON to 3.9 MB in 0.08 s (level 6: 3.75 MB, 0.49 s). | No downsampling option; `app/server.py:108`. | Server-side min/max decimation for chart series (full data via export); GZip level 1 above about 100 kB if the app is ever used non-locally (on loopback it costs CPU). | Decimation must keep extremes and be labelled. |
| PERF-14 | P2 | `GET dataset` 100k: 0.86 s; profile 1.6 s: `to_series` 0.84 s + second pass `clean` 0.79 s. describe 100k 0.66 s, `clean` 0.56 of 0.97 s in profile. Indicators 0.3 to 1.25 s at 100k. `clean` on a 100k float array 31 ms vs 6 ms vectorised. | `app/analyses.py:106` recursive per-element walk, then `app/server.py:108` walks already-clean data again; `app/serialization.py:48` per-cell function calls. | Convert arrays with `np.isfinite` + `tolist` once at the source and skip `clean` for them (or orjson, a new dependency). | A NaN slipping through breaks JSON; keep tests. |
| PERF-15 | P2 | Upload 100k: 0.69 s HTTP; profile 1.0 s of which `to_csv` about 0.8 s. `table_sha256` alone 0.42 s. | `app/state.py:61` serialises the whole table to CSV to hash it. | Hash column buffers (`hash_pandas_object` or raw bytes plus dtypes/names). | **Changes the published hash**: version it, or keep CSV and hash lazily. |
| PERF-16 | P3 | Chart load at 100k: 50 sequential requests, 1.2 s server side. | `app/static/js/chartpage.js:26-33`. | One request (limit up to 100,000 is already allowed) or 20k chunks. | Low. |
| PERF-17 | P3 | 19 uncached requests for the chart page; no `Cache-Control` (revalidation each load). | `app/server.py:719` plain `StaticFiles`. | Versioned URLs with a long max-age, only if remote use matters; negligible on loopback. | Stale assets if not versioned. |
| PERF-18 | P3 | Server start 1.4 s, RSS 216 MB; import of analyses 0.96 s. | Eager scipy/pandas imports. | Leave unless startup matters; lazy-import `scipy.stats`. | Low value. |
| PERF-19 | P3 | By reading, not measured: candles are drawn for every visible bar (lines are strided), so zooming out on 100k bars builds very long SVG paths. | Candle loop `app/static/js/pchart.js:225` has no stride; the line-series loops at `:266`, `:287` do. | Aggregate OHLC per pixel column when bars exceed pixels. | Visual change; test. |

Not problems: indicators at 5k (15-75 ms; EMA/RSI/ADX use Python loops, `app/indicators.py:95,105`, and only matter at 100k), replay stepping, `/api/state`, health responsiveness during heavy jobs, repeated-request memory.

Suggested order: PERF-02 (also fixes most of 06), 11 (cheap, exact), 04, 03, 05, 09, 07, 14, then raise the caps in `limits.py` to match.

## 4. Endpoint measurements

`bad params` = the default request lacks a required choice (rerun with parameters appears under the same name where `extra.py` covered it). `rb_trade_mc` at 250 has too few trades; `macro_recession_rules` needs a binary column and was not timed. `pf_factor` and `st_scenario` were rerun with parameters.

| request | 250 bars | 5,000 bars | 100,000 bars |
|---|---|---|---|
| upload ohlcv CSV (s; file size) | 0.025 (24 kB) | 0.037 (487 kB) | 0.686 (9.8 MB) |
| upload panel CSV (s; file size) | 0.046 (28 kB) | 0.036 (552 kB) | 0.774 (11.2 MB) |
| upload chain CSV (s; file size) | 0.005 (14 kB) | 0.022 (300 kB) | 0.412 (6.1 MB) |
| dataset_get:1000 | 0.003/0.003 (23 kB; n=5) | 0.009/0.009 (91 kB; n=5) | 0.011/0.011 (100 kB; n=5) |
| dataset_get:all | 0.003/0.004 (23 kB; n=5) | 0.037/0.045 (453 kB; n=5) | 0.759/0.861 (9.9 MB; n=5) |
| state:get | 0.002/0.002 (3 kB; n=5) | 0.002/0.003 (3 kB; n=5) | 0.003/0.003 (3 kB; n=5) |
| indicator:sma | 0.003/0.005 (12 kB; n=5) | 0.021/0.022 (220 kB; n=5) | 0.307/0.509 (6.1 MB; n=5) |
| indicator:ema | 0.003/0.005 (12 kB; n=5) | 0.022/0.022 (220 kB; n=5) | 0.307/0.320 (6.1 MB; n=5) |
| indicator:wma | 0.003/0.003 (12 kB; n=5) | 0.022/0.022 (220 kB; n=5) | 0.290/0.313 (6.1 MB; n=5) |
| indicator:rsi | 0.004/0.006 (12 kB; n=5) | 0.045/0.046 (222 kB; n=5) | 0.532/0.657 (6.1 MB; n=5) |
| indicator:macd | 0.004/0.004 (22 kB; n=5) | 0.031/0.039 (443 kB; n=5) | 0.463/0.570 (10.6 MB; n=5) |
| indicator:bollinger | 0.003/0.004 (20 kB; n=5) | 0.028/0.028 (399 kB; n=5) | 0.409/0.436 (9.7 MB; n=5) |
| indicator:atr | 0.004/0.004 (12 kB; n=5) | 0.029/0.033 (229 kB; n=5) | 0.400/0.410 (6.3 MB; n=5) |
| indicator:stochastic | 0.003/0.003 (16 kB; n=5) | 0.025/0.025 (313 kB; n=5) | 0.445/0.482 (8.0 MB; n=5) |
| indicator:adx | 0.004/0.004 (21 kB; n=5) | 0.045/0.064 (409 kB; n=5) | 1.079/1.250 (9.9 MB; n=5) |
| indicator:donchian | 0.003/0.004 (20 kB; n=5) | 0.021/0.022 (398 kB; n=5) | 0.457/0.771 (9.7 MB; n=5) |
| indicator:vwap | 0.003/0.003 (12 kB; n=5) | 0.016/0.017 (220 kB; n=5) | 0.326/0.390 (6.1 MB; n=5) |
| indicator:obv | 0.003/0.003 (10 kB; n=5) | 0.015/0.015 (184 kB; n=5) | 0.307/0.352 (5.5 MB; n=5) |
| indicator:rolling_vol | 0.003/0.003 (13 kB; n=5) | 0.021/0.021 (234 kB; n=5) | 0.372/0.382 (6.4 MB; n=5) |
| indicator:vwap_day | 0.005/0.005 (12 kB; n=5) | 0.069/0.075 (221 kB; n=5) | 0.420/0.472 (6.1 MB; n=5) |
| describe | 0.005/0.006 (21 kB; n=5) | 0.038/0.041 (354 kB; n=5) | 0.583/0.658 (8.6 MB; n=5) |
| volatility | 422 too few rows | 0.367/0.432 (274 kB; n=5) | 1.206/1.348 (6.3 MB; n=5) |
| regimes | 0.670/0.725 (19 kB; n=5) | 16.740/16.740 (342 kB; n=1) | >60 s |
| var_es:hist | 422 too few rows | 0.067/0.082 (448 kB; n=5) | 1.012/1.087 (11.1 MB; n=5) |
| var_es:garch_n | 422 too few rows | 13.124/13.124 (448 kB; n=1) | >60 s |
| var_es:fhs | 422 too few rows | 15.018/15.018 (449 kB; n=1) | >60 s |
| evt | 422 too few rows | 0.098/0.106 (15 kB; n=5) | 0.869/0.877 (249 kB; n=5) |
| forecast | 0.005/0.006 (9 kB; n=5) | 0.008/0.012 (9 kB; n=5) | 0.083/0.083 (10 kB; n=5) |
| portfolio | 0.005/0.006 (10 kB; n=5) | 0.028/0.029 (142 kB; n=5) | 0.349/0.368 (3.1 MB; n=5) |
| rmt | 0.004/0.004 (2 kB; n=5) | 0.020/0.021 (2 kB; n=5) | 0.166/0.186 (2 kB; n=5) |
| paper_backtest | 0.005/0.005 (17 kB; n=5) | 0.043/0.045 (424 kB; n=5) | 0.609/0.676 (10.4 MB; n=5) |
| rolling_beta | 0.004/0.005 (17 kB; n=3) | 0.057/0.058 (322 kB; n=3) | 0.615/0.678 (8.2 MB; n=3) |
| lead_lag | 0.007/0.008 (6 kB; n=3) | 0.030/0.034 (7 kB; n=3) | 0.285/0.286 (7 kB; n=3) |
| granger | 0.013/0.014 (3 kB; n=3) | 0.074/0.080 (3 kB; n=3) | 1.416/1.538 (3 kB; n=3) |
| cointegration | 0.008/0.008 (4 kB; n=3) | 0.117/0.139 (4 kB; n=3) | 24.226/24.226 (4 kB; n=1) |
| kalman_hedge | 0.135/0.143 (28 kB; n=3) | 3.250/3.594 (571 kB; n=2) | 422 5k cap |
| ou_fit | 0.008/0.012 (27 kB; n=5) | 0.121/0.134 (483 kB; n=5) | 500 MemoryError |
| pairs_spread | 0.010/0.010 (23 kB; n=3) | 0.131/0.191 (436 kB; n=3) | 13.402/13.402 (10.4 MB; n=1) |
| pf_frontier | 0.010/0.014 (8 kB; n=5) | 0.025/0.028 (8 kB; n=5) | 0.196/0.245 (9 kB; n=5) |
| pf_risk | 0.004/0.004 (3 kB; n=5) | 0.016/0.016 (3 kB; n=5) | 0.195/0.231 (3 kB; n=5) |
| pf_hrp | 0.004/0.004 (3 kB; n=5) | 0.021/0.036 (3 kB; n=5) | 0.238/0.247 (3 kB; n=5) |
| pf_black_litterman | 0.004/0.004 (3 kB; n=5) | 0.040/0.042 (3 kB; n=5) | 0.233/0.235 (3 kB; n=5) |
| pf_factor | 0.008/0.008 (13 kB; n=3) | 0.090/0.119 (259 kB; n=3) | 2.102/2.327 (6.0 MB; n=2) |
| st_historical | 0.005/0.005 (22 kB; n=5) | 0.037/0.039 (352 kB; n=5) | 0.446/0.555 (8.6 MB; n=5) |
| st_scenario | 0.004/0.005 (3 kB; n=3) | 0.019/0.024 (3 kB; n=3) | 0.251/0.281 (3 kB; n=3) |
| st_reverse | 0.004/0.004 (3 kB; n=5) | 0.021/0.021 (3 kB; n=5) | 0.200/0.213 (3 kB; n=5) |
| st_tail_dependence | 422 too few rows | 1.291/1.360 (5 kB; n=5) | 31.177/31.177 (6 kB; n=1) |
| st_es_contribution | 0.004/0.004 (4 kB; n=5) | 0.018/0.022 (4 kB; n=5) | 0.195/0.198 (4 kB; n=5) |
| rb_bootstrap | 0.015/0.020 (12 kB; n=5) | 0.301/0.317 (12 kB; n=5) | 7.069/7.493 (12 kB; n=2) |
| rb_walkforward | 0.007/0.007 (5 kB; n=5) | 0.048/0.051 (5 kB; n=5) | 0.613/0.697 (5 kB; n=5) |
| rb_trade_mc | 422 too few rows | 0.024/0.024 (8 kB; n=3) | 0.425/0.426 (116 kB; n=3) |
| rb_kelly | 0.012/0.016 (5 kB; n=5) | 0.265/0.293 (5 kB; n=5) | 5.946/5.991 (5 kB; n=2) |
| johansen_vecm | 0.004/0.004 (2 kB; n=5) | 0.019/0.020 (2 kB; n=5) | 0.178/0.180 (2 kB; n=5) |
| factor_grs_fmb | 0.010/0.010 (3 kB; n=5) | 0.090/0.117 (3 kB; n=5) | 2.003/2.295 (3 kB; n=2) |
| har_rv | 0.006/0.007 (14 kB; n=5) | 0.052/0.053 (264 kB; n=5) | 0.952/0.988 (6.1 MB; n=5) |
| dcc_garch | 1.187/1.244 (53 kB; n=5) | 25.267/25.267 (1.0 MB; n=1) | >60 s |
| iv_gmm_reg | 0.003/0.004 (2 kB; n=5) | 0.019/0.021 (2 kB; n=5) | 0.208/0.244 (2 kB; n=5) |
| macro_recession_rules | 422 bad params | 422 bad params | 422 bad params |
| coherent_risk_cdar | 0.004/0.004 (2 kB; n=5) | 0.016/0.021 (2 kB; n=5) | 0.177/0.203 (2 kB; n=5) |
| cdar_portfolio | 0.015/0.017 (18 kB; n=5) | 0.862/0.923 (327 kB; n=5) | >60 s |
| hurst | 0.076/0.091 (4 kB; n=5) | 0.888/1.020 (4 kB; n=5) | 16.167/16.167 (4 kB; n=1) |
| variance_ratio | 0.003/0.004 (3 kB; n=5) | 0.030/0.030 (3 kB; n=5) | 0.243/0.301 (3 kB; n=5) |
| change_points | 0.014/0.017 (24 kB; n=5) | 0.271/0.350 (255 kB; n=5) | 0.585/0.610 (333 kB; n=5) |
| entropy | 0.122/0.140 (2 kB; n=5) | 2.974/3.041 (2 kB; n=2) | 3.469/4.218 (3 kB; n=2) |
| tail_diagnostics | 0.046/0.050 (20 kB; n=5) | 0.062/0.078 (25 kB; n=5) | 1.010/1.170 (25 kB; n=5) |
| seasonality | 0.034/0.047 (4 kB; n=5) | 0.132/0.139 (4 kB; n=5) | 3.717/4.104 (6 kB; n=2) |
| drawdowns | 0.004/0.009 (24 kB; n=5) | 0.033/0.035 (424 kB; n=5) | 0.659/1.167 (10.1 MB; n=5) |
| acf_arch | 0.004/0.008 (7 kB; n=5) | 0.017/0.020 (7 kB; n=5) | 0.205/0.252 (7 kB; n=5) |
| corr_network | 0.004/0.006 (3 kB; n=5) | 0.017/0.018 (3 kB; n=5) | 0.198/0.224 (3 kB; n=5) |
| microstructure | 0.003/0.003 (3 kB; n=5) | 0.004/0.004 (3 kB; n=5) | 0.009/0.011 (3 kB; n=5) |
| rv_estimators | 0.007/0.011 (30 kB; n=5) | 0.041/0.051 (583 kB; n=5) | 0.644/0.822 (12.5 MB; n=5) |
| rv_cone | 0.007/0.011 (5 kB; n=5) | 0.009/0.011 (5 kB; n=5) | 0.061/0.062 (5 kB; n=5) |
| rv_volofvol | 0.009/0.010 (19 kB; n=5) | 0.043/0.052 (338 kB; n=5) | 0.629/0.721 (8.4 MB; n=5) |
| rv_regimes | 0.006/0.011 (16 kB; n=5) | 0.041/0.042 (256 kB; n=5) | 0.637/0.666 (6.8 MB; n=5) |
| chain_iv | 0.133/0.143 (35 kB; n=5) | 0.800/0.865 (348 kB; n=5) | 22.625/22.625 (2.7 MB; n=1) |
| chain_parity | 0.043/0.045 (19 kB; n=5) | 0.188/0.239 (272 kB; n=5) | 3.866/4.286 (271 kB; n=2) |
| chain_greeks | 0.135/0.153 (47 kB; n=5) | 1.014/1.063 (370 kB; n=5) | 20.710/20.710 (412 kB; n=1) |
| chain_svi | 2.314/2.452 (21 kB; n=2) | >60 s | >60 s |
| chain_localvol | 1.703/1.715 (18 kB; n=3) | >60 s | >60 s |
| sim:gbm | 0.009/0.010 (98 kB; n=5) | 0.026/0.033 (98 kB; n=5) | 0.282/0.330 (99 kB; n=5) |
| sim:heston | 0.019/0.021 (207 kB; n=5) | - | - |
| sim:rough_bergomi | 0.082/0.084 (81 kB; n=5) | - | - |
| sim:ising | 0.173/0.192 (20 kB; n=5) | - | - |
| sim:hawkes | 0.002/0.002 (17 kB; n=5) | - | - |
| sim:almgren_chriss | 0.002/0.002 (2 kB; n=5) | - | - |
| sim:order_book | 0.030/0.032 (7 kB; n=5) | - | - |
| sim:kyle | 0.009/0.009 (5 kB; n=5) | - | - |
| sim:glosten_milgrom | 0.008/0.009 (3 kB; n=5) | - | - |
| sim:amplitude_estimation | 0.105/0.106 (2 kB; n=5) | - | - |
| sim:paper_trading | 0.005/0.005 (17 kB; n=5) | 0.051/0.058 (424 kB; n=5) | 0.728/0.915 (10.4 MB; n=5) |
| sim:strategy_tester | 0.007/0.010 (38 kB; n=5) | 0.070/0.093 (803 kB; n=5) | 1.603/1.767 (19.5 MB; n=4) |
| sim:option_payoff | 0.004/0.005 (33 kB; n=5) | - | - |
| sim:pairs_tester | 0.165/0.248 (38 kB; n=5) | 4.131/4.481 (751 kB; n=2) | >60 s |
| sim:american_exotics_pricer | 0.084/0.087 (2 kB; n=5) | - | - |
| sim:rates_bond_lab | 0.002/0.002 (3 kB; n=5) | - | - |
| sim:sabr_smile_lab | 0.008/0.008 (2 kB; n=5) | - | - |
| sim:heston_qe_lab | 0.043/0.044 (2 kB; n=5) | - | - |
| sim:manual_replay | 0.007/0.007 (41 kB; n=5) | 0.050/0.054 (847 kB; n=5) | 1.111/1.125 (19.5 MB; n=5) |
| sim:risk_of_ruin_sim | 0.068/0.073 (240 kB; n=5) | - | - |
| sim:kelly_sim | 0.204/0.209 (53 kB; n=5) | - | - |
| bundle | 0.570/0.677 (165 kB; n=5) | 10.351/10.351 (3.2 MB; n=1) | >60 s |
| replay_start | 0.004/0.005 (5 kB; n=3) | 0.016/0.018 (5 kB; n=3) | 0.214/0.220 (5 kB; n=3) |
| resample:1w | 0.007/0.007 (5 kB; n=3) | 0.015/0.017 (5 kB; n=3) | 0.025/0.032 (5 kB; n=3) |

## Results (after optimisation)

### Conditions
Same 4-core VM, `OMP/OPENBLAS/MKL_NUM_THREADS=1`, Python 3.13, numpy 2.5.5, scipy 1.18.1. Before = a copy of the tree at `a2611bd`; after = working tree. Each case is one process calling the analysis in-process (no HTTP), 1 to 7 repeats, `scratchpad/perf/ab.sh` / `ab.py`. Seconds are `min` (median where it differs much). 1-minute load was about 1 for most runs and 3 for the final ones; single runs on this VM still vary by up to 1.5x, so small differences are not claimed. These numbers are not comparable with the HTTP table in section 4.

| case (rows) | before | after |
|---|---|---|
| regimes 250 | 0.62 | 0.19 |
| regimes 5,000 | 18.6 to 21.3 | 3.1 to 3.6 (one noisy run 9.7) |
| dcc_garch 5 assets, 250 / 1,000 / 3,000 | 1.40 / 5.8 / 17.8 | 0.17 / 0.52 / 1.0 to 1.3 |
| var_es garch_n 5,000 | 16.4 to 20.2 | 8.2 to 15.2 (typically about 1.3x to 2x faster) |
| var_es fhs 5,000 | 15.4 to 19.4 | 7.9 to 15.0 (same) |
| hurst 5,000 / 10,000 (peak RSS) | 1.20 / 4.2 (345 MB) | 0.22 / 0.35 (186 MB) |
| entropy 5,000 | 3.3 | 0.83 to 0.91 |
| chain_svi / chain_localvol, 250 quotes | 1.95 to 2.1 / 2.0 | 1.48 to 1.52 |
| pairs_tester 250 / 5,000 | 0.21 / 4.7 | 0.14 / 1.9 to 2.4 |
| rb_bootstrap 50,000, peak RSS | 2,887 MB | 347 MB (time unchanged within noise) |
| rb_kelly 50,000, peak RSS / time | 2,172 MB / 3.8 | 302 MB / 2.3 to 2.5 |
| ou_fit 20,000, peak RSS | 886 MB | 304 MB (time unchanged) |
| upload / table hash, 100,000 | 0.6 | unchanged |

### What changed
- Regimes: scalar Hamilton filter and Kim smoother for 2 and 3 regimes (numpy loop kept for more). The fused multiply-add order matches BLAS here.
- DCC: the Q recursion is one `lfilter`, correlations / `slogdet` / `solve` are batched over time. Optimiser and starts unchanged.
- GARCH QML (var_es): cheaper objective (sample variance computed once, direct call of scipy's C filter with a `signal.lfilter` fallback). Same Nelder-Mead fits.
- Hurst: DFA without the s x s projector; cached Anis-Lloyd. Entropy: tie fraction by sorting. ADF lag choice: one QR instead of one `lstsq` per lag (per-lag fallback if rank deficient).
- SVI: a `jac` that reproduces scipy's bounded 2-point difference in one array operation.
- Bootstraps and the causal z-score: processed in chunks from the same random stream. Derived datasets are hashed once instead of twice.
- gzip level 1 above 100 kB, only for non-loopback `Host` names, inside the security middleware (6.2 MB of JSON to 2.9 MB in 0.12 s). No effect on local use.

### Equivalence
`tests/test_overhaul_perf.py` compares each kernel with a copy of the old code. Additionally, a dump of all optimised analyses on seeded data from both trees (about 46,000 numbers) was bit-identical on this machine. On other CPUs/BLAS builds or Python < 3.13 (no `math.fma`) the regime recursions can differ by rounding; because the maximum-likelihood step uses numerical gradients, later digits of fitted values may then differ.

### Row caps (`axiom/app/limits.py`)
regimes 5,000 -> 10,000 (2 regimes: 5.7 to 10.8 s over three seeds; one seed reached 17.6 s at 15,000, so not raised further); 3 regimes stays at 3,333 (about 28 to 39 s at 6,666). dcc_garch 3,000 -> 10,000 (5.6 s with 5 columns, 11.6 s with 8). hurst 10,000 -> the 100,000 default (0.9 s; 4.6 s with 500 shuffles). Other caps unchanged: rb_* memory is now bounded but 20,000 resamples would still be slow above 50,000 rows; ou_fit / pairs_spread / cointegration / chains were not re-measured for a higher cap.

### Not optimised
- var_es still refits GARCH every `step` bars (warm starts would change results); 100,000 rows remains far too slow.
- chain_svi keeps up to 27 starts per expiry at tolerance 1e-14, so large chains (PERF-04) are still slow; chain_iv/greeks/parity (PERF-09), tail dependence (PERF-10), Kalman / CDaR / cointegration loops (PERF-12), full-resolution series and clean() (PERF-13, 14, 16), static caching and candles (PERF-17 to 19) are untouched.
- CSV hashing on upload: a faster serialiser was prototyped (0.51 -> 0.35 s at 100,000 rows) and rejected: small gain and a risk of changing the published `table_sha256`.
- Trade Monte Carlo, `portfolio/study.py` and `backtest/validation.py` bootstraps still hold all resamples in memory.
