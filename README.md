# AXIOM

[![CI](https://github.com/Kivitas/Axiom-Quant/actions/workflows/ci.yml/badge.svg)](https://github.com/Kivitas/Axiom-Quant/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python >=3.10](https://img.shields.io/badge/Python-%3E%3D3.10-3776AB.svg)](pyproject.toml)
[![Rust Engine](https://img.shields.io/badge/Rust-2021-orange.svg)](engine/Cargo.toml)

**A reproducible, physics-informed quantitative finance, econometrics, and macroeconomics research platform.** Stochastic calculus, derivatives & fixed-income pricing, PDEs, quasi-Monte Carlo, Malliavin/likelihood-ratio Greeks, random matrix theory, empirical asset pricing, cointegration/VECM, IV/GMM, Bayesian DSGE, coherent risk, optimal execution, a formally verified risk gate and Rust matching engine, and a no-fabricated-data research dashboard — each validated against a known answer with its failures reported.

> **Status: v0.3.0 (2026-12-26).** Simulated benchmarks are flagged `synthetic=True`; real-data studies use public series (FRED/ALFRED, Fama-French, ECB) pinned by SHA-256 in `data/MANIFEST.json` and flagged `synthetic=False`. Nothing here is financial advice. See [LIMITATIONS.md](LIMITATIONS.md), [CHANGELOG.md](CHANGELOG.md), and the [roadmap](docs/PLAN.md).

## Run the dashboard

**Step-by-step installation for [Windows 10/11](docs/INSTALL.md#windows), [macOS 12 or newer](docs/INSTALL.md#macos-12-or-newer)
and [Linux](docs/INSTALL.md#linux).** In short, with Python 3.10 or newer and Git, on macOS or Linux:

```bash
git clone --recurse-submodules https://github.com/Kivitas/Axiom-Quant.git
cd Axiom-Quant
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[app]'
.venv/bin/python -m axiom.app   # then open http://127.0.0.1:8765
```

On Windows (PowerShell):

```powershell
git clone --recurse-submodules https://github.com/Kivitas/Axiom-Quant.git
cd Axiom-Quant
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -e ".[app]"
.venv\Scripts\python -m axiom.app
```

It starts empty: add your own provider key or upload a CSV, Parquet or `.xlsx` file. It is a single-user local tool with **no login**.
Long computations run in separate processes, can be cancelled and stop after `AXIOM_COMPUTE_TIMEOUT_S` seconds (default 120).
Configuration, testing, deployment and troubleshooting: [docs/OPERATIONS.md](docs/OPERATIONS.md). Models and their limits:
[docs/METHODOLOGY.md](docs/METHODOLOGY.md).

## What is implemented in v0.3.0

| Area | What exists | How it is validated |
|---|---|---|
| Pricing references | Black-Scholes call/put/Greeks (`T=0` & `sigma=0` safe), digital option closed forms, geometric Asian closed form | derivatives vs numerical differentiation; limits; textbook values |
| SABR & exotics | Hagan (2002) lognormal/normal/shifted SABR implied vol + calibration + MC; CRR binomial, Barone-Adesi-Whaley, PSOR free-boundary American PDE; Reiner-Rubinstein single-barrier closed forms (+ BGK discrete monitoring shift) | ATM limit continuity, round-trip calibration, MC vs Hagan, CRR/BAW/PSOR cross-agreement, exact in-out parity |
| Fixed income & rates | Vasicek (1977) & CIR (1985) ZCBs and European bond options, Nelson-Siegel / Svensson curves + calibration, bond pricing/YTM/duration/convexity/DV01/key-rate durations | bond-option put-call parity, curve recovery, numerical duration/convexity & parallel KRD sum |
| Heston | characteristic-function price (Gil-Pelaez, "little trap" form, adaptive `inf` limit, `xi=0` BS limit), full-truncation Euler MC, and **Andersen (2008) QE-M MC** with martingale correction | reduces to Black-Scholes as vol-of-vol → 0; CF vs QE-M even when Feller is violated |
| Rough volatility | exact Gaussian simulation of the Riemann-Liouville (Volterra) process, rough Bergomi Monte Carlo, Hurst exponent estimator | covariance diagonal, martingale properties, Hurst recovery |
| PDE | Crank-Nicolson with Rannacher start-up for (local-vol) Black-Scholes in log-spot; PSOR American free-boundary LCP | measured second-order convergence; Feynman-Kac equality with Monte Carlo under local volatility |
| Quasi-Monte Carlo | Sobol points + hash-based nested-uniform scrambling (Burley 2020), Brownian-bridge construction | net structure, uniform marginals, unbiased randomised estimates, exact bridge covariance |
| Variance reduction | antithetic, control variate (geometric Asian), QMC, combinations | log-log convergence benchmark at equal sample count |
| Greeks | Malliavin/likelihood-ratio weights vs finite differences for digital and barrier payoffs | closed forms; independent-estimator agreement; **measured cases where it does not win** |
| Random matrix theory | Marchenko-Pastur law, eigenvalue clipping, Ledoit-Wolf, IPR, absorption ratio | KS test vs MP; Ledoit-Wolf cross-checked against scikit-learn; out-of-sample portfolio risk with known truth |
| Fokker-Planck | conservative finite-volume solver, Crank-Nicolson, central and Chang-Cooper fluxes, reflecting/absorbing walls, a "rate shock" density-evolution scenario | exact OU transient and stationary law, mass conservation, measured convergence order, double-well equilibrium, Monte Carlo agreement; positivity failure of the central scheme measured |
| Statistical-mechanics "market" | 2-D Ising and 3-state Potts, checkerboard Metropolis and Swendsen-Wang cluster sampler, hysteresis and quench experiments (a model analogy, not calibrated to data) | exact enumeration (76 comparisons), Onsager Tc and magnetization, Binder-cumulant crossing, finite-size-scaling exponents with the L-range dependence reported, autocorrelation times |
| Hawkes processes | exp-kernel simulation (thinning and cluster), exact O(N) likelihood, MLE with standard errors and bootstrap, time-change goodness of fit | stationary intensity, two simulators agree, estimator consistency and interval coverage, near-critical degradation, misspecified cases where the test fails to reject |
| Stylized-facts checklist | five pre-specified tests applied to simulated GBM, Heston, rough Bergomi and Hawkes counts, pass rates over 200 seeds | GBM fails the non-null facts (tests have power); the list itself is UNVERIFIED against its source |
| Schrodinger mapping | Fokker-Planck generator of mean-reverting diffusions mapped to a Schrodinger operator; spectrum, gap, relaxation, target-zone box, Kramers slowdown | exact oscillator spectrum n*kappa (and an independent check), CIR, box spectrum, survival vs Monte Carlo with bridge correction |
| Real-data layer | hash-pinned downloads (FRED, ALFRED real-time vintages, Fama-French, ECB), integrity checks *before* overwriting cache, path-traversal guards | tests with tampered/changed files; every real-data record lists pinned hashes |
| TimesFM 3.0 forecasting | wrapper (research-only licence acknowledged), baselines, pinball/CRPS/PIT/DM evaluation, split-CQR and adaptive conformal repair | direct-vs-wrapper identical output; known-truth AR/GARCH processes; real rolling-origin tests after the documented pretraining cutoffs, with all comparisons counted |
| State space and volatility | Kalman filter/smoothers (Joseph update, PD Hessian check), GARCH/GJR/EGARCH (normal, t), **HAR-RV (Corsi 2009)**, **DCC-GARCH(1,1) (Engle 2002)**, Markov switching, ADF/KPSS/PP | matched to statsmodels/arch; parameter recovery; regime accuracy vs separation; failures reported |
| Factor pricing, cointegration & IV/GMM | **CAPM/FF factor regressions + GRS F-test + Fama-MacBeth w/ Shanken EIV**, **Engle-Granger + Johansen/VECM**, **2SLS & efficient linear GMM** (weak-IV F / Cragg-Donald, Hansen J, DWH) | simulated DGP recovery, exact null/alt rejection, cross-checks on synthetic panels |
| VAR family | VAR, Minnesota BVAR, Cholesky/long-run/sign-restricted SVAR, local projections, scenario generator (with feasibility check); US monetary transmission and a Swedish small-open-economy VAR | VAR matched to statsmodels at 1e-16; BVAR exactness; known-truth recovery; price puzzle and set-identification width reported |
| Bayesian sampling, DSGE & macro empirics | leapfrog HMC and multinomial NUTS from scratch, diagnostics (R-hat, ESS, divergences, E-BFMI), 3-equation New-Keynesian DSGE (QZ and closed form, safe JAX double-`where`), Bayesian estimation, **binary recession probit, Taylor rule & Okun's law** | leapfrog order 2.00; known posteriors; SBC; solution residual 1e-14; Taylor-principle determinacy; NUTS failure cases and real-data misfit reported |
| Backtest, coherent risk & tail risk | no-look-ahead engine, purged/CPCV validation, Deflated Sharpe, PBO, EVT, VaR/ES backtests, copulas, **Cornish-Fisher VaR, Acerbi spectral risk + coherence checker, CDaR portfolio LP, fractional Kelly bounds** | formulas validated by simulation; explicit Artzner coherence checks; 392-strategy real-data multiple-testing demonstration |
| Optimal transport | exact 1-D Wasserstein, log-domain Sinkhorn and Sinkhorn divergence, sliced Wasserstein, barycenters, a no-look-ahead regime-change detector with permutation null and CUSUM | closed forms, exact LP and POT; detector power vs matched parametric tests (it never beat them); real-data crisis detection vs volatility and VIX (no gain) |
| Information geometry | Fisher information by autodiff (Gaussian, AR(1), GARCH, Hawkes, Markov switching), Cramer-Rao efficiency, Fisher-Rao geodesics, natural gradient, a Fisher-information abstain trigger | closed forms; geodesic ODE vs closed form to 7e-13; **the abstain trigger adds nothing beyond trailing volatility on real data** |
| Real-data random matrices | rolling spectra, MP and Tracy-Widom edges, absorption ratio, mean correlation on 100 years of 25 portfolios and 48 industries; crisis and out-of-sample portfolio studies | pipeline validated on synthetic factor steps; **eigenvalue statistics coincide with, but do not predict, drawdowns; eigenvalue clipping hurts out of sample on real data** |
| Topological data analysis | own H0/H1 persistence (cross-checked against ripser and gudhi), landscapes, bottleneck/Wasserstein distances, a Gidea-Katz-style crash study | shapes with known topology, stability theorem tested 240 times; **topological norms are high in calm markets, fall in stress, and add nothing to volatility** |
| Path signatures | tensor algebra, Chen identity, log-signature (Lyndon basis), lead-lag, signature kernels | exact identities to 1e-12; matched to iisignature to 5e-16; **alone they do not beat trailing volatility on daily real data; the tick-data use case is not tested** |
| Decision tasks (inputs to the decision engine) | past-only evidence builder (no look-ahead, tested), five typed task families (one simulated with known regimes and an out-of-distribution split, four on real data), hardened classification metrics, classical baselines and volatility-based abstention gates | metrics match scikit-learn; prefix-invariance of evidence; **the informative task is next-20-day volatility; a 10% drawdown within 60 days is near chance for every model; every learned model loses to the majority class on the noisy "stance" label** |
| Optimal execution | Almgren-Chriss (discrete and continuous, linear and nonlinear impact, overflow-safe closed forms), Obizhaeva-Wang transient impact, Avellaneda-Stoikov HJB market making, a mean-field execution game | closed forms vs numerical optimisation and Monte Carlo of the stated price process; **simulated only (no real order-book data available), the Avellaneda-Stoikov closed-form skew overstates the exact HJB solution, and the MFG fixed point diverges without damping** |
| Portfolio construction | mean-variance, min-variance, risk parity, CVaR LP, CDaR LP, Kelly, HRP/HERC, Black-Litterman, vol targeting, regime allocation; a real out-of-sample study with the true number of configurations counted | KKT/closed forms, LP duality, prefix invariance; **nothing robustly and materially beats 1/N after costs and multiple-testing correction** |
| Decision engines (RHEN, Arlo-style head) | RHEN pinned as a git submodule (MIT, unmodified) with a typed wrapper; a standalone MIT port of the Arlo latent-slot head on frozen encoders, a hybrid with temperature scaling, conformal sets, free-energy out-of-distribution scoring and a `validated` status saved with the checkpoint (`weights_only=True`) | pre-registered hypotheses with failures reported: **RHEN trained from scratch on a CPU budget shows no skill on the full 15-number state; the Arlo-style head matches logistic regression on the informative volatility task (AUROC 0.80 vs 0.79) at about 1 ms per decision; free-energy scoring detects simulated distribution shift (AUROC 0.85 vs 0.52)** |
| Decision pipeline and audit | past-only evidence -> engine -> calibration -> conformal set -> abstention gate -> policy -> paper-trading backtest with costs on real data; every decision is an HMAC-signed RHEN action card in a Merkle ledger | prefix-invariance; independent recomputation of buy-and-hold; five tamper tests fail verification as required; **nothing beats buy-and-hold or trailing-volatility targeting after costs** |
| Formally verified risk gate | deterministic gate (short ban, per-asset/gross/net/leverage caps, cash floor, drawdown breaker, VaR/ES scaling, fat-finger/collar holds, malformed-input rejection) | Hypothesis properties + **Z3 proofs of the linear core at 2-3 assets**, mutation testing, zero violations over real-data backtest and 30,000 adversarial fuzz trials |
| Rust limit-order-book engine | price-time-priority matching engine in Rust (`engine/`), lock-free SPSC/MPMC queues, runtime-gated AVX2 SIMD scan, loom model checking, differential testing against Python reference | cargo tests, proptest, fuzz, alloc, SIMD props, loom; **about 110 ns p50 limit insert (median of 10 runs); lock-free queues beat a mutex on median tick-to-trade; tail latencies on a shared VM vary too much between recordings to rank** |
| Formally verified matching spec | Z3 model of the book with invariants I0-I7, one-step inductive proofs and bounded model checking; Rust engine replayed against the spec | **8/8 deliberately broken variants caught by Z3 and replay-confirmed; 0 differences over 400 random streams (3,603 fills)** |
| Quantum finance (classically simulated) | amplitude estimation for call pricing (canonical and QPE-free), QUBO portfolio selection solved by QAOA, simulated annealing, path-integral quantum annealing, exact MILP | oracle and Grover step match dense unitaries to 1e-15; **penalty-QAOA is no better than uniform sampling of feasible portfolios; no quantum advantage claimed** |
| Tensor networks | tensor-train/QTT compression, TT-cross, multi-asset PDE solver in tensor-train form, DMRG for the Ising chain | DMRG matches exact diagonalisation to 1e-14; TT PDE matches dense solver; **memory is the only clear win** |
| Game theory and quantum games | Nash solvers (scale-invariant conditioning), replicator dynamics, Kyle, Glosten-Milgrom, auctions, agent-based market, EWL quantum prisoner's dilemma, quantum-probability order effects | Kyle/GM/auction closed forms matched by simulation; EWL by three independent codes to 6e-16 |
| Gauge and Feynman analogies | FX triangle holonomy (simulated and real FRED and ECB data), perturbative expansion of an anharmonic process, loop and dynamic corrections | holonomy recovered to 1e-16; series coefficients match quadrature; **FRED crosses have zero holonomy by construction; 20-38 bp gap to ECB crosses is a fixing-time effect** |
| Data providers and uploads (app back end) | adapters for **Alpaca** (dual-secret), FRED, Alpha Vantage, Tiingo, Polygon (Massive), Twelve Data, Finnhub, Nasdaq Data Link, EODHD and FMP with URL-escaped symbols, strict case-insensitive parameter allowlists, key testing, multi-symbol batch fetch, typed errors, multi-secret redaction; CSV/Parquet/Excel + **TradingView CSV export** auto-detection; opt-in authenticated **TradingView Pine alert webhook inbox** (strictly isolated from datasets) | contract, policy & adversarial security tests; **no live calls made here; TradingView has no public retail OHLCV API (no scraping)** |
| Automated papers & docs site | number-bound LaTeX/Markdown/HTML papers (`scripts/build_papers.py`) and static docs site generator (`scripts/build_docs_site.py`, output to `docs/site/`) | three papers built byte-identically; HTML escaping hardened; **LaTeX never compiled (no TeX engine installed)** |
| Dashboard (AXIOM by kivitas) | local FastAPI server + dependency-free web UI: 10 providers (keyed-first, dual-key Alpaca, key test, batch fetch, date presets, ticker hints), file upload (incl. TradingView CSV), TradingView-style candlestick charts (13 indicators + Trend/Momentum/Volatility presets, drawings, compare/ratio/spread, resampling, multi-chart layouts, bar replay, 1-click watchlist Fetch/Open, command palette), **61 analyses** (picker by category and data shape; **one-click Full Stock Tearsheet bundle**), permanently marked Simulation Lab (**21 simulators**), saved research with **run again and compare**, `research_bundle` exports (JSON/Markdown/HTML), cancellable computations with a time limit, CSV delimiter and decimal options, a session trial log with a deflated Sharpe ratio | empty state by default; policy & security tests; thread-safe registries & replay locks; **no live provider calls made here** |
| Provenance | run registry, `synthetic` flag, code version in every record and figure | tests; figures are built only from recorded JSON |
| Deep Quant (v0.2.1) | **Fourier & vol surfaces** (`fourier_and_surfaces.py`: COS, Carr-Madan FFT, Lewis, SVI + butterfly `g(k)` + RN density, Dupire local vol), **jumps & SVJ** (`jumps_and_svj.py`: Merton, Kou, Bates), **variance reduction** (`variance_reduction.py`: scrambled Halton, LHS, PCA paths, RQMC, pathwise/Vibrato Greeks, bridge barriers), **tail & ES backtests** (`tail_and_backtests.py`: Ferro-Segers, declustered POT, GPD Fisher SEs, GEV, CAViaR, DQ, Acerbi-Szekely Z1, exact FZ0 + DM, Berkowitz, Basel traffic light) | `tests/test_pillar_quant_deep.py` |
| Deep Math & Physics (v0.2.1) | **spectral RMT** (`rmt/spectral.py`: Tracy-Widom F1/F2, BBP inversion, LW-2020 nonlinear shrinkage, free convolution), **SPD & OT geometry** (`geometry/spd_ot.py`: AIRM/LE/BW metrics, Frechet mean, curvature, unbalanced Sinkhorn, exact HiGHS EMD, Gromov-Wasserstein), **nonequilibrium & spin glasses** (`noneq_langevin.py`, `critical_and_spinglass.py`: BAOAB, Jarzynski/Crooks, FDT, MFPT, Eyring-Kramers, Onsager Ising, Wolff, SK exact/RS/TAP/PT), **open quantum & TEBD** (`open_and_ite.py`: Lindblad, Choi/CPTP, noisy EWL, MPS/TEBD) | `tests/test_pillar_math_physics_deep.py`, `tests/test_pillar_physics_deep.py` |
| Deep Econ & Market Design (v0.2.1) | **causal inference** (`causal.py`: 2x2 DiD, Callaway-Sant'Anna, Sun-Abraham, sharp RDD + IK bandwidth + McCrary test, synthetic control), **panel & breaks** (`diagnostics_panel.py`: FE/RE/Hausman, clustered & Driscoll-Kraay SEs, Andrews Sup-Wald, Bai-Perron DP, quantile regression LP, Clark-West, MCS), **growth & open macro** (`growth_and_open.py`: RCK steady state/saddle path, IS-LM, Mundell-Fleming, Dornbusch, HP & Hamilton filters), **market design** (`market_design.py`: VCG auction, Gale-Shapley, Arrow-Debreu) | `tests/test_pillar_econ_deep.py` |
| Data snooping & Sharpe inference (v0.3) | Hansen SPA, White Reality Check, Romano-Wolf StepM, Holm/BH/BY (`backtest/multiple_testing.py`); Sharpe standard error with skew, kurtosis and AR(1), minimum track record and detectable Sharpe (`backtest/sharpe_inference.py`) | agreement with `arch`, simulated size; **conservative with few bootstrap blocks; the Sharpe test over-rejects in short, skewed samples** (LIMITATIONS 54, 55) |
| E-backtests, online conformal, QIS (v0.3) | anytime-valid VaR/ES backtests (`risk/ebacktest.py`), conformal PI and decaying-step thresholds (`forecasting/online_conformal.py`), quadratic-inverse shrinkage (`portfolio/shrinkage.py`) | simulation and deterministic bounds; **e-backtest is one-sided; coverage is long-run only; QIS not compared with the authors' output** (LIMITATIONS 56-58) |

**Results** (figures and tables, generated from recorded runs): [docs/RESULTS.md](docs/RESULTS.md)

![MC convergence](docs/figures/mc_convergence.png)

## Not implemented yet

- Authentication, and storing uploaded datasets on disk (both need the owner's decision).
- Compiling the generated LaTeX papers to PDF (no TeX engine in CI).
- Testing on macOS 12 itself (CI uses macOS 15), or with Firefox, Safari or a screen reader.
- Live verification of the 10 market-data provider adapters (requires user API keys).
- Covariate doubly-robust Callaway-Sant'Anna ATT(g, t) (the current version uses unconditional parallel trends). The McCrary test uses a rule-of-thumb bandwidth without undersmoothing, so it can be somewhat over-sized in small samples.

## Developer quickstart (macOS, Linux)

```bash
git clone --recurse-submodules https://github.com/Kivitas/Axiom-Quant.git
cd Axiom-Quant
make install-all  # creates .venv with dev, verify, app, quantum extras
make lint         # ruff check .
make check-docs   # documented counts, API routes and links against the code
make test-fast    # non-slow, non-browser pytest suite (no network needed)
make engine       # Rust limit-order-book tests (requires cargo)
make papers       # rebuild number-bound papers (--no-compile)
make docs         # build static docs site into docs/site/
make data         # (optional, network) fetch pinned series; fails once a publisher revises one, see below
make reproduce    # re-run all benchmarks; needs the forecast and other ML extras and the pinned raw files
```

**Reproducing the real-data studies.** Raw files are not committed, and `data/MANIFEST.json` pins their exact bytes. When a
publisher revises or extends a series, a fresh download no longer matches and `make data` stops with `DataIntegrityError` (seen
for `VIXCLS` on 2026-12-24). So the real-data results cannot be regenerated from a clean clone. On 2026-12-26 all benchmarks were run
again with the corrected code: 133 of the 139 pinned files could be recovered, and results that need one of the other six still
predate the corrections. [docs/BENCHMARK_REGENERATION.md](docs/BENCHMARK_REGENERATION.md) lists what changed. Do not edit a hash to
get past the error.

Optional extras defined in `pyproject.toml`: `econ`, `forecast`, `bayes` (`jax`), `decide` (`torch`, `transformers`), `verify` (`hypothesis`, `z3-solver`), `app` (`fastapi`, `uvicorn`, `pyarrow`, `openpyxl`, `httpx`), `dev` (tests, lint, `playwright`), `quantum` (`sympy`), `geometry` (`POT`, `ripser`, `gudhi`), `crosscheck` (`iisignature`). See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).

## Screenshots

> **These are not market data.** No provider keys exist in the build environment, so every screenshot in this section uses files of seeded random numbers that were generated and uploaded (file names start with `synthetic_`; the red tag in each image says so). They show the interface, not any market, and nothing here is evidence about real prices.

Taken from the 0.3.0 front end on the real server (`python -m axiom.app`) with a Playwright script that is not part of the repository; `tests/test_app_e2e.py` shows how to drive the app that way. The script adds the red tag, and in full-page images it lets the status bar, normally pinned to the bottom of the window, sit at the end of the page.

### Desktop, dark theme

| | |
|---|---|
| <a href="docs/figures/app_current_desktop_dark_01_data_empty.png"><img src="docs/figures/app_current_desktop_dark_01_data_empty.png" width="480" alt="Data page, empty state (no provider, no upload: no numbers) (desktop, dark theme)"></a><br><sub>Data page, empty state (no provider, no upload: no numbers)</sub> | <a href="docs/figures/app_current_desktop_dark_02_data_loaded.png"><img src="docs/figures/app_current_desktop_dark_02_data_loaded.png" width="480" alt="Data page after uploading a file (provenance badge, raw-table viewer) (desktop, dark theme)"></a><br><sub>Data page after uploading a file (provenance badge, raw-table viewer)</sub> |
| <a href="docs/figures/app_current_desktop_dark_03_chart_indicators.png"><img src="docs/figures/app_current_desktop_dark_03_chart_indicators.png" width="480" alt="Candlestick chart with SMA, Bollinger, MACD and RSI (desktop, dark theme)"></a><br><sub>Candlestick chart with SMA, Bollinger, MACD and RSI</sub> | <a href="docs/figures/app_current_desktop_dark_04_analysis_volatility.png"><img src="docs/figures/app_current_desktop_dark_04_analysis_volatility.png" width="480" alt="Analysis: EWMA and GARCH(1,1) with provenance (desktop, dark theme)"></a><br><sub>Analysis: EWMA and GARCH(1,1) with provenance</sub> |
| <a href="docs/figures/app_current_desktop_dark_05_lab_warning_modal.png"><img src="docs/figures/app_current_desktop_dark_05_lab_warning_modal.png" width="480" alt="Simulation Lab: blocking not-real-market-data notice (desktop, dark theme)"></a><br><sub>Simulation Lab: blocking not-real-market-data notice</sub> | <a href="docs/figures/app_current_desktop_dark_06_lab_strategy_tester.png"><img src="docs/figures/app_current_desktop_dark_06_lab_strategy_tester.png" width="480" alt="Simulation Lab: strategy tester (watermarked, simulated on your data) (desktop, dark theme)"></a><br><sub>Simulation Lab: strategy tester (watermarked, simulated on your data)</sub> |

### Desktop, light theme

| | |
|---|---|
| <a href="docs/figures/app_current_desktop_light_01_data_empty.png"><img src="docs/figures/app_current_desktop_light_01_data_empty.png" width="480" alt="Data page, empty state (no provider, no upload: no numbers) (desktop, light theme)"></a><br><sub>Data page, empty state (no provider, no upload: no numbers)</sub> | <a href="docs/figures/app_current_desktop_light_02_data_loaded.png"><img src="docs/figures/app_current_desktop_light_02_data_loaded.png" width="480" alt="Data page after uploading a file (provenance badge, raw-table viewer) (desktop, light theme)"></a><br><sub>Data page after uploading a file (provenance badge, raw-table viewer)</sub> |
| <a href="docs/figures/app_current_desktop_light_03_chart_indicators.png"><img src="docs/figures/app_current_desktop_light_03_chart_indicators.png" width="480" alt="Candlestick chart with SMA, Bollinger, MACD and RSI (desktop, light theme)"></a><br><sub>Candlestick chart with SMA, Bollinger, MACD and RSI</sub> | <a href="docs/figures/app_current_desktop_light_04_analysis_volatility.png"><img src="docs/figures/app_current_desktop_light_04_analysis_volatility.png" width="480" alt="Analysis: EWMA and GARCH(1,1) with provenance (desktop, light theme)"></a><br><sub>Analysis: EWMA and GARCH(1,1) with provenance</sub> |
| <a href="docs/figures/app_current_desktop_light_05_lab_warning_modal.png"><img src="docs/figures/app_current_desktop_light_05_lab_warning_modal.png" width="480" alt="Simulation Lab: blocking not-real-market-data notice (desktop, light theme)"></a><br><sub>Simulation Lab: blocking not-real-market-data notice</sub> | <a href="docs/figures/app_current_desktop_light_06_lab_strategy_tester.png"><img src="docs/figures/app_current_desktop_light_06_lab_strategy_tester.png" width="480" alt="Simulation Lab: strategy tester (watermarked, simulated on your data) (desktop, light theme)"></a><br><sub>Simulation Lab: strategy tester (watermarked, simulated on your data)</sub> |

### Mobile (390 px), dark theme

| | |
|---|---|
| <a href="docs/figures/app_current_mobile_dark_01_data_empty.png"><img src="docs/figures/app_current_mobile_dark_01_data_empty.png" width="320" alt="Data page, empty state (no provider, no upload: no numbers) (mobile (390 px), dark theme)"></a><br><sub>Data page, empty state (no provider, no upload: no numbers)</sub> | <a href="docs/figures/app_current_mobile_dark_02_data_loaded.png"><img src="docs/figures/app_current_mobile_dark_02_data_loaded.png" width="320" alt="Data page after uploading a file (provenance badge, raw-table viewer) (mobile (390 px), dark theme)"></a><br><sub>Data page after uploading a file (provenance badge, raw-table viewer)</sub> |
| <a href="docs/figures/app_current_mobile_dark_03_chart_indicators.png"><img src="docs/figures/app_current_mobile_dark_03_chart_indicators.png" width="320" alt="Candlestick chart with SMA, Bollinger, MACD and RSI (mobile (390 px), dark theme)"></a><br><sub>Candlestick chart with SMA, Bollinger, MACD and RSI</sub> | <a href="docs/figures/app_current_mobile_dark_04_analysis_volatility.png"><img src="docs/figures/app_current_mobile_dark_04_analysis_volatility.png" width="320" alt="Analysis: EWMA and GARCH(1,1) with provenance (mobile (390 px), dark theme)"></a><br><sub>Analysis: EWMA and GARCH(1,1) with provenance</sub> |
| <a href="docs/figures/app_current_mobile_dark_05_lab_warning_modal.png"><img src="docs/figures/app_current_mobile_dark_05_lab_warning_modal.png" width="320" alt="Simulation Lab: blocking not-real-market-data notice (mobile (390 px), dark theme)"></a><br><sub>Simulation Lab: blocking not-real-market-data notice</sub> | <a href="docs/figures/app_current_mobile_dark_06_lab_strategy_tester.png"><img src="docs/figures/app_current_mobile_dark_06_lab_strategy_tester.png" width="320" alt="Simulation Lab: strategy tester (watermarked, simulated on your data) (mobile (390 px), dark theme)"></a><br><sub>Simulation Lab: strategy tester (watermarked, simulated on your data)</sub> |

### New in 0.3.0

| | |
|---|---|
| <a href="docs/figures/app_v030_picker.png"><img src="docs/figures/app_v030_picker.png" width="480" alt="Analysis picker grouped by category; analyses this dataset cannot run are marked (desktop, dark theme)"></a><br><sub>Analysis picker grouped by category; analyses this dataset cannot run are marked</sub> | <a href="docs/figures/app_v030_spa.png"><img src="docs/figures/app_v030_spa.png" width="480" alt="Data snooping (SPA, Reality Check, StepM) on seeded return columns; the per-column table scrolls sideways (desktop, dark theme)"></a><br><sub>Data snooping (SPA, Reality Check, StepM) on seeded return columns; the per-column table scrolls sideways</sub> |
| <a href="docs/figures/app_v030_rerun.png"><img src="docs/figures/app_v030_rerun.png" width="480" alt="Saved result, then Run again: same data, same code, identical results (Reproduced) (desktop, dark theme)"></a><br><sub>Saved result, then Run again: same data, same code, identical results (Reproduced)</sub> | <a href="docs/figures/app_v030_csv_options.png"><img src="docs/figures/app_v030_csv_options.png" width="480" alt="A semicolon file refused without options, with the column separator, decimal mark and date sort then chosen before Retry (desktop, dark theme)"></a><br><sub>A semicolon file refused without options, with the column separator, decimal mark and date sort then chosen before Retry</sub> |

## Screenshots: advanced features

> **These predate the current (0.3.0) front end**, unlike the images above.
>
> **Also not market data.** These come from the real server running on uploaded files of seeded random numbers (`rng_testfile_*.csv`, visible in the status bar and dataset names). They show the interface only.

### Desktop (1280 px)

| | |
|---|---|
| <a href="docs/figures/app_v3_realserver_testfile_chart_drawings_1280.png"><img src="docs/figures/app_v3_realserver_testfile_chart_drawings_1280.png" width="480" alt="Chart drawing tools: trendline, Fibonacci, rectangle, measure, text note (note text shown as text, never as markup)"></a><br><sub>Chart drawing tools: trendline, Fibonacci, rectangle, measure, text note (note text shown as text, never as markup)</sub> | <a href="docs/figures/app_v3_realserver_testfile_compare_1280.png"><img src="docs/figures/app_v3_realserver_testfile_compare_1280.png" width="480" alt="Compare / ratio / spread chart, rebased to 100"></a><br><sub>Compare / ratio / spread chart, rebased to 100</sub> |
| <a href="docs/figures/app_v3_realserver_testfile_replay_1280.png"><img src="docs/figures/app_v3_realserver_testfile_replay_1280.png" width="480" alt="Bar replay with manual paper trading (future bars hidden)"></a><br><sub>Bar replay with manual paper trading (future bars hidden)</sub> | <a href="docs/figures/app_v3_realserver_testfile_replay_score_1280.png"><img src="docs/figures/app_v3_realserver_testfile_replay_score_1280.png" width="480" alt="Replay session scored server-side with costs, watermarked"></a><br><sub>Replay session scored server-side with costs, watermarked</sub> |
| <a href="docs/figures/app_v3_realserver_testfile_layout_1280.png"><img src="docs/figures/app_v3_realserver_testfile_layout_1280.png" width="480" alt="Multi-chart layout with synchronised crosshair"></a><br><sub>Multi-chart layout with synchronised crosshair</sub> | <a href="docs/figures/app_v3_realserver_testfile_data_watchlist_1280.png"><img src="docs/figures/app_v3_realserver_testfile_data_watchlist_1280.png" width="480" alt="Watchlists (provider, symbol, asset class only; no prices)"></a><br><sub>Watchlists (provider, symbol, asset class only; no prices)</sub> |
| <a href="docs/figures/app_v3_realserver_testfile_report_1280.png"><img src="docs/figures/app_v3_realserver_testfile_report_1280.png" width="480" alt="Combined research report builder"></a><br><sub>Combined research report builder</sub> | <a href="docs/figures/app_v3_realserver_testfile_palette_1280.png"><img src="docs/figures/app_v3_realserver_testfile_palette_1280.png" width="480" alt="Command palette (Ctrl/Cmd+K)"></a><br><sub>Command palette (Ctrl/Cmd+K)</sub> |
| <a href="docs/figures/app_v3_realserver_testfile_shortcuts_1280.png"><img src="docs/figures/app_v3_realserver_testfile_shortcuts_1280.png" width="480" alt="Keyboard shortcuts"></a><br><sub>Keyboard shortcuts</sub> |  |

### Mobile (390 px)

| | |
|---|---|
| <a href="docs/figures/app_v3_realserver_testfile_chart_drawings_390.png"><img src="docs/figures/app_v3_realserver_testfile_chart_drawings_390.png" width="240" alt="Chart drawing tools: trendline, Fibonacci, rectangle, measure, text note (note text shown as text, never as markup)"></a><br><sub>Chart drawing tools: trendline, Fibonacci, rectangle, measure, text note (note text shown as text, never as markup)</sub> | <a href="docs/figures/app_v3_realserver_testfile_compare_390.png"><img src="docs/figures/app_v3_realserver_testfile_compare_390.png" width="240" alt="Compare / ratio / spread chart, rebased to 100"></a><br><sub>Compare / ratio / spread chart, rebased to 100</sub> |
| <a href="docs/figures/app_v3_realserver_testfile_replay_390.png"><img src="docs/figures/app_v3_realserver_testfile_replay_390.png" width="240" alt="Bar replay with manual paper trading (future bars hidden)"></a><br><sub>Bar replay with manual paper trading (future bars hidden)</sub> | <a href="docs/figures/app_v3_realserver_testfile_replay_score_390.png"><img src="docs/figures/app_v3_realserver_testfile_replay_score_390.png" width="240" alt="Replay session scored server-side with costs, watermarked"></a><br><sub>Replay session scored server-side with costs, watermarked</sub> |
| <a href="docs/figures/app_v3_realserver_testfile_layout_390.png"><img src="docs/figures/app_v3_realserver_testfile_layout_390.png" width="240" alt="Multi-chart layout with synchronised crosshair"></a><br><sub>Multi-chart layout with synchronised crosshair</sub> | <a href="docs/figures/app_v3_realserver_testfile_data_watchlist_390.png"><img src="docs/figures/app_v3_realserver_testfile_data_watchlist_390.png" width="240" alt="Watchlists (provider, symbol, asset class only; no prices)"></a><br><sub>Watchlists (provider, symbol, asset class only; no prices)</sub> |
| <a href="docs/figures/app_v3_realserver_testfile_report_390.png"><img src="docs/figures/app_v3_realserver_testfile_report_390.png" width="240" alt="Combined research report builder"></a><br><sub>Combined research report builder</sub> | <a href="docs/figures/app_v3_realserver_testfile_palette_390.png"><img src="docs/figures/app_v3_realserver_testfile_palette_390.png" width="240" alt="Command palette (Ctrl/Cmd+K)"></a><br><sub>Command palette (Ctrl/Cmd+K)</sub> |
| <a href="docs/figures/app_v3_realserver_testfile_shortcuts_390.png"><img src="docs/figures/app_v3_realserver_testfile_shortcuts_390.png" width="240" alt="Keyboard shortcuts"></a><br><sub>Keyboard shortcuts</sub> |  |

## Design rules (enforced by tests where possible)

1. **No fabricated data.** Simulator output is flagged `synthetic=True` in the run record and in every figure footer.
2. **No hand-typed results.** Figures and `docs/RESULTS.md` are generated from `benchmarks/results/*.json`.
3. **Validate against a known answer** (closed form, convergence order, independent implementation) before benchmarking.
4. **Report failures.** Where a method does not win, the benchmark says so.

## Layout

```
axiom/
  core/          provenance, run registry, seeded RNG
  data/          hash-pinned real-data layer (FRED, ALFRED, Fama-French, ECB) + 10 provider adapters
  pricing/       Black-Scholes, Asian, SABR, Vasicek/CIR/NSS rates & bonds, CRR/BAW/PSOR American, barriers
  stochastic/    Heston (CF, Euler, Andersen QE-M), rough Bergomi, Hawkes, stylized-facts checklist
  pde/           Crank-Nicolson, Fokker-Planck, Schrodinger mapping
  mc/            QMC (Sobol + Burley scrambling + Brownian bridge), Malliavin/LR Greeks
  rmt/           random matrix theory (synthetic and real-data rolling studies)
  statphys/      2-D Ising and 3-state Potts samplers and analysis
  econometrics/  Kalman, GARCH/GJR/EGARCH, HAR-RV, DCC-GARCH, regime switching, unit roots,
                 VAR/BVAR/SVAR, local projections, factors/GRS/Fama-MacBeth, cointegration/VECM, IV/2SLS/GMM
  bayes/         leapfrog HMC, multinomial NUTS, diagnostics (R-hat, ESS, E-BFMI)
  macro/         3-equation New-Keynesian DSGE, conditional scenarios, recession probit, Taylor rule, Okun's law
  forecasting/   TimesFM 3.0 wrapper, baselines, evaluation, split-CQR, adaptive and online conformal
  backtest/      no-look-ahead backtest engine, purged/CPCV validation, DSR, PBO, SPA/StepM, Sharpe inference
  risk/          VaR/ES backtests and e-backtests, EVT, copulas, formally verified risk gate,
                 Cornish-Fisher VaR, Acerbi spectral risk, CDaR LP, fractional Kelly
  portfolio/     mean-variance, min-variance, risk parity, CVaR LP, HRP/HERC, Black-Litterman, QIS covariance
  geometry/      optimal transport (Wasserstein/Sinkhorn/sliced/barycenters), Fisher information geometry
  tda/           persistent homology (H0/H1), landscapes, bottleneck/Wasserstein distances
  signatures/    tensor algebra, Chen identity, log-signature, lead-lag, signature kernels
  execution/     Almgren-Chriss, Obizhaeva-Wang, Avellaneda-Stoikov HJB, mean-field execution game
  decide/        evidence builder, decision tasks, RHEN wrapper, Arlo head, hybrid, policy, Merkle audit
  lob/ formal/   Python reference order book, Z3 matching-engine specification & proofs
  quantum/       QAE, QUBO/QAOA/SA/SQA/MILP, tensor-train/QTT/TT-cross/DMRG/TT-PDE
  games/         Nash solvers, replicator, Kyle, Glosten-Milgrom, auctions, ABM, quantum games
  gauge/         FX triangle holonomy, perturbative anharmonic expansion
  paper/         number-bound LaTeX/Markdown/HTML paper builder and linter
  app/           FastAPI dashboard server, uploads, 61 analyses, 21 simulators, dependency-free JS frontend
  viz/           figures generated strictly from recorded JSON
engine/          Rust price-time-priority LOB matching engine, lock-free queues, AVX2 SIMD, loom/proptest/fuzz
benchmarks/      run_all.py, phase2_*.py through phase7_*.py, and recorded results (JSON)
data/            MANIFEST.json (139 hash-pinned public datasets; raw files gitignored)
papers/          templates, specs, and generated number-bound papers
scripts/         build_report.py, build_papers.py, build_docs_site.py, check_docs.py, and 29 report_*.py scripts
tests/           pytest suite (unit, statistical, formal, policy, frontend, and E2E tests)
docs/            INSTALL.md, OPERATIONS.md, METHODOLOGY.md, ARCHITECTURE.md, APP_API.md, APP_DATA_POLICY.md, PLAN.md, RESULTS.md, figures/
third_party/     rhen git submodule (MIT, unmodified)
```

## License

MIT (see [LICENSE](LICENSE)).
