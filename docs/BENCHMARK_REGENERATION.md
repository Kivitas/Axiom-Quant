# Benchmark regeneration, 2026-12-26

The recorded results in `benchmarks/results/` were made between 2026-11-23 and 2026-11-25. Since then the numerical corrections of
releases 0.2 and 0.3 changed some of the code behind them ([CHANGELOG](../CHANGELOG.md)). Every benchmark was run again with the
corrected code on 2026-12-26 (Python 3.13, numpy 2.5.5, scipy 1.18.1, as in the original runs).

| | Records |
|---|---|
| Replaced, no value differs | 91 |
| Replaced, some values differ | 35 |
| **Not replaced** (an input file could not be recovered) | 33 |

A value counts as different when it moves by more than one part in a million; timings and machine load are left out.

## Input data

Each real-data record depends on files whose SHA-256 is pinned in `data/MANIFEST.json`. Publishers have revised or extended many of
them, so a plain download no longer matches. 133 of the 139 files were recovered bit for bit: 93 unchanged, 28 by removing rows added
since, 12 from the ALFRED archive as of 2026-11-23. Six could not be:

* `fred_BAMLH0A0HYM2`, `fred_BAMLC0A0CM` (credit spreads; FRED publishes only the last three years) and `fred_SP500` (last ten years).
* Fama-French daily factors, 25 portfolios and 48 industries: past values were revised.

No hash was changed. Records that use one of these files were run on the closest available version **only to see how far they move**.
Those runs are not stored, because they would mix data revisions with the code corrections.

## Records that were not replaced

The owner decided to keep them. They still show the results of November 2026, made before the corrections, and `docs/RESULTS.md` lists them at the top.
In the trial runs on substitute data:

* Backtest overfitting: estimated probability 0.363 -> 0.367; none of the 392 strategies is significant after correction, as before.
  Strategy Sharpe ratios move by at most 0.005.
* Portfolio construction: Sharpe ratios move by at most 0.023 (25 portfolios) and 0.052 (48 industries).
* TimesFM against the baselines: significantly better in 26 comparisons after the Holm correction, as before; 51 instead of 52 without it.
* Crisis indicators: AUC moves by at most 0.002 (signatures) and 0.0014 (random matrix), and by up to 0.014 (persistent homology).
* **Decision heads are unstable.** Two verdicts disappear: 8 slots beating 1 on `r1` (+0.0525, SE 0.0202 -> -0.0110, SE 0.0193), which H8
  relies on, and option-set attention on `r4` (+0.0027, SE 0.0008 -> +0.0006, SE 0.0004). Single training seeds of RHEN move by up to
  0.09 in AUROC. Differences of this size between models of this size should not be read as findings.
* The credit-spread series starts a month later, which reverses one KPSS stationarity verdict and moves its tail dependence with the
  market (t copula, GARCH-filtered: 0.219 -> 0.195).
* Decision pipeline: the same models and abstention rules are chosen, and the probability of overfitting is 0.442 instead of 0.445. The
  combined strategy with abstention trails buy-and-hold in both runs (Sharpe difference -0.50 -> -0.57); in the trial run the 95%
  interval no longer includes zero.

| Record | File that could not be recovered | Values that differ in the trial run |
|---|---|---|
| `arlo_head_real` | fred_BAMLH0A0HYM2, french_25_Portfolios_5x5_Daily, french_F-F_Research_Data_Factors_daily | 4541 of 7613 |
| `btr_real_classic_strategies` | french_F-F_Research_Data_Factors_daily | 5399 of 20628 |
| `btr_real_evt_market` | french_F-F_Research_Data_Factors_daily | 1156 of 1522 |
| `btr_real_multiple_testing` | french_F-F_Research_Data_Factors_daily | 2487 of 4803 |
| `btr_real_tail_dependence` | fred_BAMLH0A0HYM2, french_F-F_Research_Data_Factors_daily | 5681 of 11800 |
| `btr_real_var_backtest` | french_F-F_Research_Data_Factors_daily | 9366 of 56289 |
| `decide_data_real` | fred_BAMLH0A0HYM2, french_25_Portfolios_5x5_Daily, french_F-F_Research_Data_Factors_daily | 2142 of 4628 |
| `decision_pipeline_abstention` | fred_BAMLH0A0HYM2, french_25_Portfolios_5x5_Daily, french_F-F_Research_Data_Factors_daily | 1278 of 1892 |
| `decision_pipeline_audit` | fred_BAMLH0A0HYM2, french_25_Portfolios_5x5_Daily, french_F-F_Research_Data_Factors_daily | 19 of 186 |
| `decision_pipeline_augmentation` | fred_BAMLH0A0HYM2, french_25_Portfolios_5x5_Daily, french_F-F_Research_Data_Factors_daily | 492 of 873 |
| `decision_pipeline_backtest` | fred_BAMLH0A0HYM2, french_25_Portfolios_5x5_Daily, french_F-F_Research_Data_Factors_daily | 8048 of 50231 |
| `fisher_real_trigger` | french_F-F_Research_Data_Factors_daily | 6649 of 19768 |
| `forecasting_real_abs_mkt` | french_F-F_Research_Data_Factors_daily | 33915 of 38278 |
| `forecasting_real_mkt_ret` | french_F-F_Research_Data_Factors_daily | 33637 of 38278 |
| `forecasting_real_summary` | french_F-F_Research_Data_Factors_daily | 311 of 2410 |
| `p5pf_real_oos_25` | french_25_Portfolios_5x5_Daily, french_48_Industry_Portfolios_daily | 16260 of 61914 |
| `p5pf_real_oos_48` | french_48_Industry_Portfolios_daily, french_F-F_Research_Data_Factors_daily | 25383 of 36433 |
| `p5pf_real_snapshot` | french_25_Portfolios_5x5_Daily, french_F-F_Research_Data_Factors_daily | 782 of 1245 |
| `p5rg_real_25` | french_25_Portfolios_5x5_Daily, french_F-F_Research_Data_Factors_daily | 7465 of 121295 |
| `p5rg_real_market` | french_F-F_Research_Data_Factors_daily | 6073 of 121284 |
| `rhen_engine_real` | fred_BAMLH0A0HYM2, french_25_Portfolios_5x5_Daily, french_F-F_Research_Data_Factors_daily | 5417 of 13309 |
| `rhen_scaleup_real` | fred_BAMLH0A0HYM2, french_25_Portfolios_5x5_Daily, french_F-F_Research_Data_Factors_daily | 55 of 113 |
| `rmtr_real_crisis_25` | french_25_Portfolios_5x5_Daily, french_F-F_Research_Data_Factors_daily | 3792 of 9011 |
| `rmtr_real_crisis_48` | french_48_Industry_Portfolios_daily, french_F-F_Research_Data_Factors_daily | 4218 of 9011 |
| `rmtr_real_portfolio` | french_25_Portfolios_5x5_Daily, french_48_Industry_Portfolios_daily, french_F-F_Research_Data_Factors_daily | 1819 of 3906 |
| `rmtr_real_rolling` | french_25_Portfolios_5x5_Daily, french_F-F_Research_Data_Factors_daily | 21103 of 261304 |
| `sig_real_regime` | french_25_Portfolios_5x5_Daily, french_F-F_Research_Data_Factors_daily | 579 of 831 |
| `statespace_real_garch` | french_F-F_Research_Data_Factors_daily | 33779 of 47379 |
| `statespace_real_unitroot` | fred_BAMLH0A0HYM2, french_F-F_Research_Data_Factors_daily | 15 of 144 |
| `tda_real_regime` | french_25_Portfolios_5x5_Daily, french_48_Industry_Portfolios_daily, french_F-F_Research_Data_Factors_daily | 12167 of 72090 |
| `wass_real_market` | french_F-F_Research_Data_Factors_daily | 7971 of 31699 |
| `wass_real_panel` | french_48_Industry_Portfolios_daily, french_F-F_Research_Data_Factors_daily | 5706 of 23682 |
| `wass_real_timesfm` | french_F-F_Research_Data_Factors_daily | 506 of 1064 |

## Replaced records with different values

| Record | Values that differ | Main reason |
|---|---|---|
| `arlo_head_synthetic` | 2999 of 6473 | trained on the changed simulated decision data (next row). Hypothesis H8 (8 slots beat 1) moves from FAILS to HOLDS: its S1 difference went from 1.7 to 2.1 standard errors, so it is a borderline verdict, not a new finding |
| `bayes_validation` | 6158 of 19497 | last-digit differences send the random chains along other paths; posterior means agree within Monte Carlo error |
| `decide_data_synthetic` | 249 of 2183 | the GARCH volatility feature uses the corrected GARCH fit; stored file paths are now relative |
| `dsge_real_gm` | 5455 of 6315 | last-digit differences send the random chains along other paths; posterior means agree within Monte Carlo error |
| `dsge_real_zlbmask` | 5455 of 6631 | last-digit differences send the random chains along other paths; posterior means agree within Monte Carlo error |
| `dsge_sbc` | 472 of 525 | last-digit differences send the random chains along other paths; posterior means agree within Monte Carlo error |
| `dsge_sim_recovery` | 5886 of 6439 | last-digit differences send the random chains along other paths; posterior means agree within Monte Carlo error |
| `exec_hjb_simulation` | 140 of 298 | exact fill probability instead of a first-order one; the remaining time-step bias is now visible (LIMITATIONS 60) |
| `fisher_cramer_rao` | 2 of 238 | convergence flag of the estimators |
| `fisher_trigger_synthetic` | 72 of 3888 | GARCH rolling fits: rejects non-stationary starts |
| `ising_autocorr` | 17 of 77 | timings only |
| `ising_fss` | 6 of 855 | numerical derivative noise in the error estimate |
| `lob_engine_perf` | 120 of 9661 | speed measurements on a shared four-core machine with some other load; tail latencies vary by orders of magnitude between runs |
| `p5pf_synthetic_validation` | 1 of 135 | risk-parity solver error, now at rounding level |
| `p5rg_smt` | 34 of 396 | newer Z3 and Hypothesis versions: timings and search order; every proof has the same result |
| `p6lob_mutants` | 538 of 965 | newer Z3 and Hypothesis versions: other counterexamples. Z3 still catches 8 of 8 broken variants; random testing missed one of 40 (variant, seed) pairs within its budget, before none |
| `p6lob_proofs` | 31 of 425 | newer Z3 version and timings; every proof has the same result |
| `p7qfin_qae_scaling` | 116 of 302 | new columns: exact CNOT counts |
| `p7qfin_qae_validation` | 294 of 675 | end points of the price grid get half weight (trapezoidal rule) |
| `pde` | 1 of 15 | local volatility evaluated differently at the grid edge (change of 0.0002 in the price) |
| `rhen_engine_synthetic` | 203 of 8604 | trained on the changed simulated decision data |
| `rhen_scaleup_synthetic` | 22 of 198 | trained on the changed simulated decision data |
| `rmtr_synthetic_validation` | 9 of 8290 | corrected finite-size Tracy-Widom edge (n = T - 1 throughout) |
| `schrodinger_targetzone` | 153 of 2404 | Monte Carlo check follows another random path; still agrees with the exact result |
| `statespace_garch_recovery` | 93 of 227 | corrected GARCH fit and standard errors |
| `statespace_garch_validation` | 70 of 281 | corrected GARCH fit; agreement with `arch` as before |
| `statespace_kalman_recovery` | 27 of 119 | optimiser stops closer to the maximum |
| `statespace_kalman_validation` | 2 of 780 | optimiser stops closer to the maximum |
| `statespace_ms_validation` | 1 of 64 | last digits |
| `statespace_real_uc` | 1047 of 2937 | optimiser fix: same likelihood maximum for the fixed-drift model, corrected standard errors; its cycle is close to a unit root and stays unidentified |
| `var_family_sweden` | 1962 of 2809 | corrected Minnesota prior scale and bootstrap |
| `var_family_us_monetary_full` | 735 of 10078 | smooth local projections respect the zero impact restriction |
| `var_family_us_monetary_post1990` | 6250 of 9985 | corrected Minnesota prior scale and zero impact restriction |
| `var_family_us_monetary_prezlb` | 6237 of 9881 | corrected Minnesota prior scale and zero impact restriction |
| `wass_val_barycenter` | 255 of 2138 | starting potentials re-centred: 10 iterations instead of 12 |

## Replaced records with no different value

`bayes_leapfrog`, `bayes_sbc_conjugate`, `btr_engine_validation`, `btr_validation_copula`, `btr_validation_cv`, `btr_validation_evt`, `btr_validation_sharpe`, `btr_validation_varbt`, `decision_pipeline_sim_rows`, `dsge_solution`, `exec_ac_dp`, `exec_ac_montecarlo`, `exec_ac_nonlinear`, `exec_ac_validation`, `exec_hjb_solution`, `exec_mfg_convergence`, `exec_mfg_equilibrium`, `exec_ow`, `fisher_geometry`, `fisher_identification`, `fisher_natural_gradient`, `fisher_validation`, `forecasting_real_cpi_mm`, `forecasting_real_dgs10_chg`, `forecasting_real_unrate`, `forecasting_real_vix`, `forecasting_synth_ar1_gauss`, `forecasting_synth_ar_garch_t`, `forecasting_timesfm_api`, `fp_absorbing`, `fp_convergence`, `fp_double_well`, `fp_montecarlo`, `fp_ou`, `fp_positivity`, `fp_shock`, `greeks`, `hawkes_estimation`, `hawkes_validation`, `ising_hysteresis`, `ising_phase`, `ising_quench`, `ising_validation`, `lob_engine_loom`, `lob_engine_mutants`, `lob_engine_verification`, `mc_convergence`, `p5rg_adversarial`, `p7games_abm`, `p7games_cognition`, `p7games_ewl`, `p7games_micro`, `p7games_nash`, `p7gq_fx_real`, `p7gq_holonomy_sim`, `p7gq_qft_dynamic`, `p7gq_qft_loop`, `p7gq_qft_series`, `p7qfin_qaoa`, `p7qfin_qubo_baselines`, `p7tnet_compress`, `p7tnet_cross`, `p7tnet_dmrg`, `p7tnet_pde`, `p7tnet_pde_rank`, `potts3`, `rmt`, `rough`, `schrodinger_cir`, `schrodinger_ou`, `schrodinger_wells`, `sig_synthetic_classification`, `sig_validation`, `statespace_ms_recovery`, `statespace_real_msgdp`, `statespace_unitroot`, `stylized_facts`, `tda_synth_regime`, `tda_validation`, `var_family_bvar_sim`, `var_family_esg_sim`, `var_family_lp_var_sim`, `var_family_svar_sim`, `var_family_us_esg`, `var_family_us_forecast`, `var_family_us_vintage`, `var_family_var_sim`, `wass_synth_detect`, `wass_val_1d`, `wass_val_sinkhorn`, `wass_val_sliced`.
