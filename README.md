# AXIOM

**A reproducible, physics-informed quantitative research platform.** Stochastic calculus, PDEs, quasi-Monte Carlo, Malliavin/likelihood-ratio Greeks, random matrix theory and rough volatility, each validated against a known answer and benchmarked with its failures reported.

> **Status: v1.0-rc (Phases 1-9 built; publication checks pending).** Phases 1-2 run on simulated data; Phase 3 adds real public data (FRED/ALFRED, Fama-French) pinned by SHA-256 in `data/MANIFEST.json`, kept strictly separate from simulations in every record. Nothing here is financial advice. See [LIMITATIONS.md](LIMITATIONS.md) and the full [roadmap](docs/PLAN.md).

## What is implemented in v0.1

| Area | What exists | How it is validated |
|---|---|---|
| Pricing references | Black-Scholes call/put/Greeks, digital option closed forms, geometric Asian closed form | derivatives vs numerical differentiation; limits; a textbook value |
| Heston | characteristic-function price (Gil-Pelaez, "little trap" form) and full-truncation Euler Monte Carlo | reduces to Black-Scholes as vol-of-vol → 0; CF vs Monte Carlo |
| Rough volatility | exact Gaussian simulation of the Riemann-Liouville (Volterra) process, rough Bergomi Monte Carlo, Hurst exponent estimator | covariance diagonal, martingale properties, Hurst recovery |
| PDE | Crank-Nicolson with Rannacher start-up for (local-vol) Black-Scholes in log-spot | measured second-order convergence; Feynman-Kac equality with Monte Carlo under local volatility |
| Quasi-Monte Carlo | Sobol points + hash-based nested-uniform scrambling (Burley 2020), Brownian-bridge construction | net structure, uniform marginals, unbiased randomised estimates, exact bridge covariance |
| Variance reduction | antithetic, control variate (geometric Asian), QMC, combinations | log-log convergence benchmark at equal sample count |
| Greeks | Malliavin/likelihood-ratio weights vs finite differences for digital and barrier payoffs | closed forms; independent-estimator agreement; **measured cases where it does not win** |
| Random matrix theory | Marchenko-Pastur law, eigenvalue clipping, Ledoit-Wolf, IPR, absorption ratio | KS test vs MP; Ledoit-Wolf cross-checked against scikit-learn; out-of-sample portfolio risk with known truth |
| Fokker-Planck | conservative finite-volume solver, Crank-Nicolson, central and Chang-Cooper fluxes, reflecting/absorbing walls, a "rate shock" density-evolution scenario | exact OU transient and stationary law, mass conservation, measured convergence order, double-well equilibrium, Monte Carlo agreement; positivity failure of the central scheme measured |
| Statistical-mechanics "market" | 2-D Ising and 3-state Potts, checkerboard Metropolis and Swendsen-Wang cluster sampler, hysteresis and quench experiments (a model analogy, not calibrated to data) | exact enumeration (76 comparisons), Onsager Tc and magnetization, Binder-cumulant crossing, finite-size-scaling exponents with the L-range dependence reported, autocorrelation times |
| Hawkes processes | exp-kernel simulation (thinning and cluster), exact O(N) likelihood, MLE with standard errors and bootstrap, time-change goodness of fit | stationary intensity, two simulators agree, estimator consistency and interval coverage, near-critical degradation, misspecified cases where the test fails to reject |
| Stylized-facts checklist | five pre-specified tests applied to simulated GBM, Heston, rough Bergomi and Hawkes counts, pass rates over 200 seeds | GBM fails the non-null facts (tests have power); the list itself is UNVERIFIED against its source |
| Schrodinger mapping | Fokker-Planck generator of mean-reverting diffusions mapped to a Schrodinger operator; spectrum, gap, relaxation, target-zone box, Kramers slowdown | exact oscillator spectrum n*kappa (and an independent check), CIR, box spectrum, survival vs Monte Carlo with bridge correction |
| Real-data layer | hash-pinned downloads (FRED, ALFRED real-time vintages, Fama-French), integrity errors on changed data, never fills or fabricates | tests with tampered/changed files; every real-data record lists pinned hashes |
| TimesFM 3.0 forecasting | wrapper (research-only licence acknowledged), baselines, pinball/CRPS/PIT/DM evaluation, split-CQR and adaptive conformal repair | direct-vs-wrapper identical output; known-truth AR/GARCH processes; real rolling-origin tests after the documented pretraining cutoffs, with all comparisons counted |
| State space and volatility | Kalman filter/smoothers, GARCH/GJR/EGARCH (normal, t), Markov switching, ADF/KPSS/PP | matched to statsmodels/arch; parameter recovery; regime accuracy vs separation; failures reported |
| VAR family | VAR, Minnesota BVAR, Cholesky/long-run/sign-restricted SVAR, local projections, scenario generator; US monetary transmission and a Swedish small-open-economy VAR | VAR matched to statsmodels at 1e-16; BVAR exactness; known-truth recovery; price puzzle and set-identification width reported |
| Bayesian sampling and DSGE | leapfrog HMC and multinomial NUTS from scratch, diagnostics (R-hat, ESS, divergences, E-BFMI), 3-equation New-Keynesian DSGE (QZ and closed form), Bayesian estimation | leapfrog order 2.00; known posteriors; SBC; solution residual 1e-14; Taylor-principle determinacy; NUTS failure cases (banana, funnel) and real-data misfit reported |
| Backtest and tail risk | no-look-ahead engine, purged/CPCV validation, Deflated Sharpe, PBO, EVT, VaR/ES backtests, copulas | formulas validated by simulation; a 392-strategy real-data multiple-testing demonstration |
| Optimal transport | exact 1-D Wasserstein, log-domain Sinkhorn and Sinkhorn divergence, sliced Wasserstein, barycenters, a no-look-ahead regime-change detector with permutation null and CUSUM | closed forms, exact LP and POT; detector power vs matched parametric tests (it never beat them); real-data crisis detection vs volatility and VIX (no gain) |
| Information geometry | Fisher information by autodiff (Gaussian, AR(1), GARCH, Hawkes, Markov switching), Cramer-Rao efficiency, Fisher-Rao geodesics, natural gradient, a Fisher-information abstain trigger | closed forms; geodesic ODE vs closed form to 7e-13; **the abstain trigger adds nothing beyond trailing volatility on real data** |
| Real-data random matrices | rolling spectra, MP and Tracy-Widom edges, absorption ratio, mean correlation on 100 years of 25 portfolios and 48 industries; crisis and out-of-sample portfolio studies | pipeline validated on synthetic factor steps; **eigenvalue statistics coincide with, but do not predict, drawdowns; eigenvalue clipping hurts out of sample on real data** |
| Topological data analysis | own H0/H1 persistence (cross-checked against ripser and gudhi), landscapes, bottleneck/Wasserstein distances, a Gidea-Katz-style crash study | shapes with known topology, stability theorem tested 240 times; **topological norms are high in calm markets, fall in stress, and add nothing to volatility** |
| Path signatures | tensor algebra, Chen identity, log-signature (Lyndon basis), lead-lag, signature kernels | exact identities to 1e-12; matched to iisignature to 5e-16; **alone they do not beat trailing volatility on daily real data; the tick-data use case is not tested** |
| Decision tasks (inputs to the decision engine) | past-only evidence builder (no look-ahead, tested), five typed task families (one simulated with known regimes and an out-of-distribution split, four on real data), hardened classification metrics, classical baselines and volatility-based abstention gates | metrics match scikit-learn; prefix-invariance of evidence; **the informative task is next-20-day volatility; a 10% drawdown within 60 days is near chance for every model; every learned model loses to the majority class on the noisy "stance" label** |
| Optimal execution | Almgren-Chriss (discrete and continuous, linear and nonlinear impact), Obizhaeva-Wang transient impact, Avellaneda-Stoikov HJB market making, a mean-field execution game | closed forms vs numerical optimisation and Monte Carlo of the stated price process; **simulated only (no real order-book data available), the Avellaneda-Stoikov closed-form skew overstates the exact HJB solution, and the MFG fixed point diverges without damping** |
| Portfolio construction | mean-variance, min-variance, risk parity, CVaR LP, Kelly, HRP/HERC, Black-Litterman, vol targeting, regime allocation; a real out-of-sample study with the true number of configurations counted | KKT/closed forms, LP duality, prefix invariance; **nothing robustly and materially beats 1/N after costs and multiple-testing correction** |
| Decision engines (RHEN, Arlo-style head) | RHEN pinned as a git submodule (MIT, unmodified) with a typed wrapper; a standalone MIT port of the Arlo latent-slot head on frozen encoders (a small text encoder and a numeric-token encoder), a hybrid with temperature scaling, conformal sets, free-energy out-of-distribution scoring and a `validated` status saved with the checkpoint | pre-registered hypotheses with failures reported: **RHEN trained from scratch on a CPU budget shows no skill on the full 15-number state (the likeliest cause is the length of the rendered state; RHEN at scale or pretrained is untested); the Arlo-style head matches logistic regression on the informative volatility task (AUROC 0.80 vs 0.79, within wide intervals) at about 1 ms per decision; option-set attention and eight slots did not reliably help; free-energy scoring detects the simulated distribution shift (AUROC 0.85 vs 0.52 for max-softmax)** |
| Decision pipeline and audit | past-only evidence -> engine (chosen by validation log-loss) -> calibration -> conformal set -> abstention gate -> policy (EXECUTE/ABSTAIN/BLOCKED) -> paper-trading backtest with costs on real data; every decision is an HMAC-signed RHEN action card in a Merkle ledger | prefix-invariance (no look-ahead); my independent recomputation of buy-and-hold; five tamper tests fail verification as required; **nothing beats buy-and-hold or trailing-volatility targeting, the engines gain mostly through lower exposure, abstention shows no reliable net utility gain, and simulated-tail augmentation is inconclusive** |
| Formally verified risk gate | a deterministic gate (short ban, per-asset/gross/net/leverage caps, cash floor, drawdown breaker, VaR/ES scaling, fat-finger and price-collar holds, malformed-input rejection) that no engine can override | Hypothesis properties (idempotence, never-looser under the breaker, no NaN outputs, ...) and **Z3 proofs of the linear core at 2-3 assets**, with mutation testing: every broken variant yields a Z3 counterexample; zero violations over a long real-data backtest and 30,000 adversarial fuzz trials of my own. **The VaR step, holds, floating point and general n are tested, not proven** |
| Rust limit-order-book engine | price-time-priority matching engine in Rust (`engine/`), lock-free SPSC/MPMC queues, SIMD scan, loom model checking, differential testing against a Python reference | cargo tests, proptest, loom (6 models pass, 2 deliberately broken variants rejected); **~96 ns p50 limit insert; lock-free queues win the median tick-to-trade but not the p99+ tails on this shared VM; SIMD gave no clear end-to-end win** |
| Formally verified matching spec | Z3 model of the book with invariants I0-I7, one-step inductive proofs and bounded model checking; the Rust engine is replayed against the spec | **8/8 deliberately broken variants caught by Z3 and replay-confirmed; 0 differences over 400 random streams (3,603 fills); finding: the 32-bit running counter needs a precondition. Only the spec is proven, at bounded size, not the Rust code** |
| Quantum finance (classically simulated) | amplitude estimation for call pricing (canonical and QPE-free), QUBO portfolio selection solved by QAOA (penalty and XY-mixer), simulated annealing, path-integral quantum annealing, exact MILP | oracle and Grover step match dense unitaries to 1e-15; median error slope -1.03 vs -0.5 for Monte Carlo (query count only); **penalty-QAOA is no better than uniform sampling of feasible portfolios, and an exact MILP solved every instance; no quantum advantage claimed** |
| Tensor networks | tensor-train/QTT compression, TT-cross, multi-asset PDE solver in tensor-train form, DMRG for the Ising chain | DMRG matches exact diagonalisation to 1e-14; TT PDE matches the dense solver; **the dense solver was faster at every size run; TT-cross loses to QMC on kinked payoffs; memory is the only clear win** |
| Game theory and quantum games | Nash solvers (two independent), replicator dynamics, Kyle, Glosten-Milgrom, auctions, agent-based market, EWL quantum prisoner's dilemma, quantum-probability order effects | Kyle/GM/auction closed forms matched by simulation; EWL by three independent codes to 6e-16, Q(x)Q is Nash for gamma >= arcsin(sqrt(2/5)); **the quantum game is a classical game with a larger strategy set; BIC separates generators except where the quantum family is misspecified** |
| Gauge and Feynman analogies | FX triangle holonomy (simulated and real FRED and ECB data), perturbative expansion of an anharmonic process, loop and dynamic corrections | holonomy recovered to 1e-16; series coefficients match quadrature; **FRED crosses have zero holonomy by construction; the 20-38 bp gap to ECB crosses is a fixing-time effect, not arbitrage; the series is asymptotic** |
| Data providers and uploads (app back end) | adapters for FRED, Alpha Vantage, Tiingo, Polygon, Twelve Data, Finnhub, Nasdaq Data Link, EODHD and FMP with the user's own key, typed errors, key redaction; CSV/Parquet/Excel upload parsing with hashes | 115 tests incl. policy enforcement; **no live calls were made (no keys here); only FRED, EODHD and Tiingo were checked against provider docs** |
| Automated papers | number-bound LaTeX/Markdown papers: placeholders resolved from recorded runs, conditional prose, a hand-typed-number linter | three papers built; builds are byte-identical; **never compiled (no LaTeX engine installed)** |
| Dashboard (AXIOM by kivitas) | local FastAPI server plus a dependency-free web UI: provider connection with your own keys (stocks, ETFs, indices, crypto, FX, commodities, macro across 9 providers; symbol search is each provider's own), file upload, TradingView-style charts (candles, 13 indicators, drawing tools, compare/ratio/spread, resampling, multi-chart layouts, bar replay with manual paper trading, watchlists, command palette), 49 analyses on your data (volatility and option-chain analytics with SVI and local vol, market structure, pairs and cointegration, portfolio and stress tools, robustness lab), a permanently marked Simulation Lab (17 simulators incl. strategy, pairs and option-payoff testers), saved research and combined reports (local files; JSON/Markdown/HTML) | empty state by default; policy tests (no bundled data, no numeric literals, typed errors without fallback, keys never logged, saves never contain raw provider rows or become datasets); each method validated against a known answer built in its tests; end-to-end browser tests against the real server; **no live provider call has been made (no keys here); every screenshot uses a seeded random-number test file; backtests and replays of past data are not evidence of future performance** |
| Provenance | run registry, `synthetic` flag, code version in every record and figure | tests; figures are built only from recorded JSON |

**Results** (figures and tables, generated from recorded runs): [docs/RESULTS.md](docs/RESULTS.md)

![MC convergence](docs/figures/mc_convergence.png)

## Not implemented yet (see the roadmap)

a LaTeX compile step, the docs site, and live verification of the provider adapters. These are planned, not claimed. Halton sequences and Dupire local-vol calibration are also not in this release.

## Quickstart

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
make test         # unit and statistical tests (no network needed)
make data         # (optional) pre-fetch the pinned real datasets
make reproduce    # re-run all benchmarks, rebuild figures and docs/RESULTS.md
```

## Screenshots

> **These are not market data.** No provider keys exist in the build environment, so every screenshot uses a file of seeded random numbers that I generated and uploaded (the red tag in each image says so). They show the interface, not any market, and nothing here is evidence about real prices. Regenerate with the Playwright script described in `tests/test_app_e2e.py`.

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

## Screenshots: advanced features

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

## Running the dashboard

```bash
pip install -e '.[app]'   # or: pip install fastapi uvicorn python-multipart pandas pyarrow openpyxl
python -m axiom.app --port 8765   # then open http://127.0.0.1:8765
```

It starts empty. Add a provider key (or set its environment variable, e.g. `FRED_API_KEY`) or upload a CSV/Parquet/Excel file. See [docs/APP_DATA_POLICY.md](docs/APP_DATA_POLICY.md).

## Design rules (enforced by tests where possible)

1. **No fabricated data.** Simulator output is flagged `synthetic=True` in the run record and in every figure footer.
2. **No hand-typed results.** Figures and `docs/RESULTS.md` are generated from `benchmarks/results/*.json`.
3. **Validate against a known answer** (closed form, convergence order, independent implementation) before benchmarking.
4. **Report failures.** Where a method does not win, the benchmark says so.

## Layout

```
axiom/
  core/        provenance, run registry, seeded RNG
  data/        hash-pinned real-data layer (FRED, ALFRED, Fama-French)
  pricing/     Black-Scholes, Asian references
  forecasting/ TimesFM wrapper, baselines, evaluation, conformal
  econometrics/ Kalman, GARCH, regime switching, unit roots, VAR/BVAR/SVAR, local projections
  bayes/ macro/ HMC/NUTS, DSGE, scenario generator
  backtest/ risk/ backtest engine, validation, EVT, VaR/ES, copulas
  geometry/ tda/ signatures/ optimal transport, Fisher information, persistent homology, path signatures
  stochastic/  Heston, rough Bergomi, Hawkes, stylized-facts checklist
  pde/         Crank-Nicolson, Fokker-Planck, Schrodinger mapping
  statphys/    Ising and Potts samplers and analysis
  mc/          QMC (Sobol + scrambling + Brownian bridge), Greeks
  rmt/         random matrix theory
  decide/ execution/ portfolio/ decision pipeline (RHEN + Arlo head), execution, portfolio construction
  lob/ formal/ Python reference order book, Z3 specification (Rust engine is in engine/)
  quantum/ games/ gauge/ QAE, QUBO/QAOA, tensor networks; game theory; gauge and Feynman analogies
  paper/       number-bound paper builder (papers/ holds templates, specs and generated output)
  app/         dashboard server, uploads, analyses, Simulation Lab, static frontend
  viz/         figures from recorded results only
benchmarks/    run_all.py, phase2_*.py and recorded results (JSON)
scripts/       build_report.py
tests/         pytest suite
docs/          PLAN.md (full roadmap), CONTRIBUTING.md (module contract), RESULTS.md, figures
```

## License

MIT (see [LICENSE](LICENSE)).
