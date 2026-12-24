# Final performance report (2026-12-24)

Measured on a shared 4-core VM with BLAS threads set to 1, calling analyses in-process (no HTTP), 1 to 7 repeats. "Before" is
`a2611bd` (after the first fixes, before optimisation). Timings on other machines will differ. Full table and conditions:
`PERFORMANCE_AUDIT.md`, "Results".

| Case | Before | After |
|---|---|---|
| regimes, 5 000 rows | 18.6 to 21.3 s | 3.1 to 3.6 s (one noisy run 9.7 s) |
| DCC-GARCH, 5 assets, 3 000 rows | 17.8 s | 1.0 to 1.3 s |
| VaR/ES GARCH, 5 000 rows | 16.4 to 20.2 s | 8.2 to 15.2 s |
| Hurst, 10 000 rows | 4.2 s, 345 MB | 0.35 s, 186 MB |
| Block bootstrap, 50 000 rows, peak memory | 2 887 MB | 347 MB |
| Johansen 5 variables, 10 lags, 5 000 rows (measured later, against `1c3ca26`) | over 400 s | about 4.5 s, using an approximation that the output names |

Optimised kernels are compared with copies of the old code in `tests/test_overhaul_perf.py`.

## Still slow or unmeasured

VaR/ES with GARCH refits is capped rather than fast; large option chains (SVI) and several loops listed under "Not optimised" are
unchanged; no load test, start-up or page-render measurement, and no automated time or memory regression guard.
