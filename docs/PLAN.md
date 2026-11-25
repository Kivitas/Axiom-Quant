# AXIOM — A Physics-Informed Quantitative Research & Decision Platform

> **One-line pitch:** An open-source, reproducible research platform where stochastic calculus, statistical physics, random matrix theory, game theory and quantum-inspired algorithms generate synthetic markets and stress scenarios, a foundation forecaster (Google TimesFM) and econometric models predict, and a custom JEV-type decision engine built from **RHEN + ARLO** (typed, non-autoregressive, calibrated, abstaining) turns those forecasts into *calibrated, abstaining, risk-gated* decisions, with a paper generator that writes up every experiment from the logged results.

> **Name is a placeholder.** AXIOM = *Applied eXperimental Interdisciplinary Optimization & Markets*. Alternatives: `HamiltonQ`, `Feynman-Kac Lab`, `Noether`, `Ito`.

---

## 0. Read this first (honest framing)

1. **What impresses Jane Street / Citadel is not breadth, it is rigor.** A list of 60 fancy words reads as a red flag. A repo where *every* module has (a) a derivation, (b) a unit test against a closed-form or published result, (c) a benchmark with a reported error/convergence rate, and (d) one real finding, reads as "this person does research." So the plan is **wide in scope but built as vertical slices, each one finished to that standard.**
2. **What impresses Stockholm School of Economics (SSE):** economic *question-driven* work. Every physics/maths tool must answer an economic question ("When does liquidity evaporate, and does macro uncertainty cause it?", "Do rates shocks bifurcate return distributions?", "Do decision-makers that abstain beat those that don't?"). Include a short, well-written paper and a clear README. SSE cares about economic reasoning, causal identification and clarity, not only code.
3. **Hard truths to put in the repo's `LIMITATIONS.md`** (this itself impresses reviewers):
   - No claim of "beating the market." Backtests report **Deflated Sharpe Ratio, Probability of Backtest Overfitting, transaction costs and capacity**.
   - Quantum modules are **classical simulations** of quantum algorithms; speedups are *query-complexity* demonstrations, not wall-clock claims.
   - Quantum game theory / quantum cognition / gauge-theory-of-arbitrage are **modelling frameworks with mixed empirical support**; we present them as hypotheses, test them, and report null results honestly.
   - TDA crash-prediction is tested out-of-sample with proper lead-time statistics, not cherry-picked episodes.
4. **TimesFM 3.0 (verified 2026-11-19, see Appendix C):** TimesFM 3.0 is the current release (`google/timesfm-3.0-pytorch`; PyPI `timesfm` 3.0.0 on Aug 28 2026, 3.0.2 on Sep 9 2026). **Licence caveat that matters for a public repo:** the code is Apache-2.0 but the 3.0 *weights* are under a separate non-commercial, non-production licence. So AXIOM is a research/education project; we never redistribute the weights (users download them from Hugging Face) and the README says so.
5. **Decision maker = RHEN + ARLO (both read on 2026-11-19; §4.11, Appendix C).** *RHEN* (`github.com/Kivitas/RHEN`, MIT) is a non-autoregressive "joint evaluation" engine with seven typed primitives, conformal/OOD/abstention safety, signed action cards, a Merkle audit ledger and a forecast-aware decision pipeline with a TimesFM 3.0 adapter. *ARLO* is the decision module inside `github.com/Kivitas/inky` (`inky/arlo.py`): a slimmed port of Rhen's Choice and Noul primitives that sits on a **frozen backbone's hidden states**, using K latent "decision slots" that read the states, a gated refinement, a query steered by the slots, option-set attention and a multi-head bilinear pointer (~0.40 M parameters at Inky's default width), trained with a head-only loop. We combine them: Arlo's cheap trainable head and option-scoring design, plus RHEN's typed primitives, calibration, abstention, audit and forecast pipeline. **Both are honest about being untrained and unmeasured: neither ships trained weights, and neither has a measured accuracy or calibration result.** AXIOM's contribution is domain data with ground truth, training, calibration, validation and benchmarking. TypeSafe's hosted JEV remains an optional external baseline only.
5b. **Licensing (resolved by the owner's statement, 2026-11-19).** RHEN is MIT. Inky's `LICENSE` is "All rights reserved" with copyright held under a personal name (the owner states it is theirs; the repository owner is now recorded as `kivitas`); you told me you own both repos and the GitHub account, so the copyright holder can reuse their own code. I cannot verify account ownership myself, so this rests on your statement. **Required actions (so the public repo is legally clean and unambiguous):** (a) put an explicit MIT header and `LICENSE`/`NOTICE` on every Inky-derived file inside AXIOM, naming you as author and the origin (`Kivitas/inky@8b43285`); (b) leave Inky's own repo licence as you choose (reusing files in AXIOM does not relicense Inky); (c) make sure the reused files contain no third-party code (Arlo cites ideas from EOS/Rhen, which you also own; check any copied snippets); (d) decide Inky's visibility: its README says private, but it was publicly readable from this session. See D0.
6. **Scope control:** this is a 12–18 month research-engineering programme if done fully. The plan is staged (§12) so a **credible v0.1 ships in ~4–6 weeks** and every later release adds a complete layer. Post v0.1 early; commit history is itself part of the portfolio.

---

## 0b. Integrity Contract — everything wired, nothing fake (non-negotiable)

These rules are enforced by CI, not by good intentions. A PR that breaks one cannot merge.

| # | Rule | How it is enforced |
|---|---|---|
| R1 | **No fabricated data.** Every empirical series comes from a real source with provenance. Simulator output is allowed *only* when labelled `synthetic=true` in its metadata **and** in the footer of every plot/table made from it. Synthetic results are never presented as market evidence. | `data/MANIFEST.yaml` (source URL, retrieval timestamp, SHA-256, licence, ToS note); plotting layer refuses to render an unlabelled synthetic series |
| R2 | **No mocks or placeholders in production paths.** Missing data or a failed service raises a typed error (`DataUnavailableError`, `ServiceUnavailableError`). Nothing silently substitutes made-up numbers. | lint rule banning hard-coded numeric arrays outside `tests/` and `simulators/`; tests that force failures and assert the error is raised |
| R3 | **Explicit, labelled fallbacks only.** If no trained, calibration-passing RHEN checkpoint is available we may fall back to a classical baseline (e.g. gradient boosting), but the output carries `source="baseline_fallback"`, the registry records it, and reports print it. | fallback path returns a `Provenance` object; report builder fails if provenance is missing |
| R4 | **Claims ledger.** Every number in the README, docs, paper and dashboard resolves to a registered run (`run_id:metric`). Unresolvable number = build failure. | `claims.yaml` + `axiom claims check` in CI |
| R5 | **Wiring / traceability test.** One end-to-end test runs *real data → simulator → forecast → RHEN decision → policy → risk gate → report* and checks that every stage emitted an artifact whose hash is recorded and consumed by the next stage. | `tests/e2e/test_traceability.py`; nightly |
| R6 | **No orphan modules.** Each module is used by at least one registered experiment, or it is explicitly tagged `experimental` and excluded from the README's claims. | CI script walks imports vs. experiment configs |
| R7 | **Dashboard reads only the registry/DB.** No demo arrays in UI code. | grep-based lint + a test that empties the registry and asserts the UI shows "no data", not placeholder charts |
| R8 | **External facts are dated.** Any statement about third-party things (versions, licences, API fields, prices) carries "verified YYYY-MM-DD, <URL>" or is tagged `UNVERIFIED`. | doc linter; Appendix C is the master list |
| R9 | **Live vs. recorded tests.** `@live` tests hit real services (TimesFM download, FRED, exchange feeds, and the optional TypeSafe JEV baseline) in a nightly job with secrets. PR CI replays *recorded real responses* (cassettes stamped with date, model/version and request hash), never hand-written ones. | `pytest -m live`; cassette metadata check |
| R10 | **Reproducibility.** `axiom verify` recomputes golden results from configs and compares hashes/tolerances. | CI nightly |
| R11 | **Quantum modules say "simulated".** Output labels and docs state that circuits are classically simulated. | label required by the result schema |
| R12 | **Failures are published.** Null results and failure analyses are first-class registry entries and appear in the paper's limitations. | report template section is mandatory |
| R13 | **Secrets stay out of git.** `TYPESAFE_API_KEY` and other keys come from the environment; request/response logs strip headers. | `gitleaks` in pre-commit and CI |

**Data-provenance ledger fields:** `id, source_name, source_url, retrieved_at_utc, sha256, licence, redistribution_allowed, transformation_code_ref, vintage (for macro, via ALFRED real-time vintages), known_issues`.

---

## 1. Vision, research questions, and "the story"

### 1.1 The unifying idea
> *Markets are non-equilibrium, many-body, partially-observed stochastic systems with strategic agents. Physics gives us the generative models; econometrics gives us identification; ML (TimesFM) gives us predictive power; decision theory + game theory tell us what to **do** with predictions; and reproducible automation turns it all into papers.*

### 1.2 Flagship research questions (each becomes a paper section + notebook)
| # | Question | Tools | Economic angle |
|---|---|---|---|
| RQ1 | Does macro uncertainty drive a *phase transition* in liquidity (flash-crash as symmetry breaking)? | Ising/Potts order book, critical exponents, FIM | Macro uncertainty → market fragility |
| RQ2 | Does rough volatility (H≈0.1) + Hawkes order flow explain volatility clustering better than classical SV? | rBergomi, Hawkes, QFT-style perturbation | Micro-structure of volatility |
| RQ3 | Can synthetic "black-swan" data from physics simulators improve tail-risk calibration of a foundation forecaster (TimesFM) and of the RHEN decision engine? | Simulation → fine-tune/stress → calibration | Tail risk, regulation (stress testing) |
| RQ4 | Does an *abstaining* decision model (Fisher-information triggered) improve risk-adjusted utility vs. always-act? | Information geometry, decision theory | Value of information / option to wait |
| RQ5 | Do eigen-structure and topological signals lead VIX at systemic stress events? | RMT, TDA, free probability | Systemic risk, diversification collapse |
| RQ6 | When do strategic HFT equilibria (Mean Field Games / quantum-EWL) improve or worsen liquidity? | MFG, game theory | Market-maker competition, regulation |
| RQ7 | How does monetary-policy uncertainty propagate through an estimated DSGE/SVAR into asset-price distributions? | DSGE/SVAR via HMC/NUTS, Fokker–Planck | Macro-finance transmission (very SSE) |

---

## 2. System architecture

```
                   ┌──────────────────────────────────────────────────────────┐
                   │                     DATA LAYER                           │
                   │ FRED / ECB / Riksbank / SCB / Eurostat / yfinance /      │
                   │ LOBSTER-style LOB samples / Crypto L2 / Synthetic sims   │
                   │ → DuckDB + Parquet + versioned (DVC) + data-contracts    │
                   └───────────────┬──────────────────────────────────────────┘
                                   │
   ┌───────────────────────────────▼──────────────────────────────────────────┐
   │ SIMULATION CORE (physics & stochastic calculus)                          │
   │ rBergomi · Heston · Dupire · Fokker-Planck(CN) · Ising/Potts LOB ·      │
   │ Hawkes · Vasicek/CIR/Schrödinger · OU · Jump-diffusion · MFG             │
   └───────────────┬─────────────────────────────────────────┬────────────────┘
                   │ synthetic paths / scenarios             │ pricing & Greeks
   ┌───────────────▼────────────────┐     ┌──────────────────▼────────────────┐
   │ ECONOMETRICS & MACRO           │     │ MONTE CARLO / QMC / QUANTUM       │
   │ VAR/SVAR/BVAR/FAVAR/DSGE/      │     │ Sobol+Owen · Malliavin Greeks ·   │
   │ state-space/Kalman/GARCH/MS    │     │ CV/AV/IS · HMC/NUTS · QAE · MPS   │
   └───────────────┬────────────────┘     └──────────────────┬────────────────┘
                   │ features / priors                       │
   ┌───────────────▼─────────────────────────────────────────▼────────────────┐
   │ FEATURE & GEOMETRY LAYER                                                 │
   │ RMT denoise · eigenmodes · TDA persistence · path signatures ·           │
   │ Wasserstein/Sinkhorn · Fisher information · regime detectors             │
   └───────────────┬──────────────────────────────────────────────────────────┘
                   │
   ┌───────────────▼──────────────────────────────────────────────────────────┐
   │ FORECASTING LAYER                                                        │
   │ TimesFM (zero-shot + fine-tuned + covariates) · ARIMA/ETS/Prophet ·      │
   │ N-BEATS/TFT/PatchTST baselines · Conformal & quantile calibration ·      │
   │ Bayesian model averaging / stacking                                      │
   └───────────────┬──────────────────────────────────────────────────────────┘
                   │ predictive distributions (not point forecasts)
   ┌───────────────▼──────────────────────────────────────────────────────────┐
   │ DECISION STACK (RHEN + ARLO engine, our own gates)                       │
   │ Evidence → frozen encoder → ARLO-style slot head → RHEN safety           │
   │ + classical baselines (GBM/logit) it must be benchmarked against         │
   │ System-2 (Bayesian decision theory, CVaR/utility, HJB control)           │
   │ Abstain gate (Fisher-info spike · Wasserstein drift · conformal width)   │
   │ Risk gate (VaR/ES/exposure invariants — formally verified)               │
   └───────────────┬──────────────────────────────────────────────────────────┘
                   │
   ┌───────────────▼──────────────────────────────────────────────────────────┐
   │ EXECUTION & PORTFOLIO                                                    │
   │ Almgren-Chriss · HJB execution · MFG · Black-Litterman · HRP ·           │
   │ QUBO/QAOA/SQA portfolio · Kelly · CVaR optim. · Rust LOB matching engine │
   └───────────────┬──────────────────────────────────────────────────────────┘
                   │
   ┌───────────────▼──────────────────────────────────────────────────────────┐
   │ RESEARCH AUTOMATION                                                      │
   │ Experiment registry (config → run → artifacts) · MLflow/W&B-lite ·       │
   │ auto-figures · LaTeX paper generator (results → .tex → .pdf) ·           │
   │ reproducibility manifests (git hash, seeds, env, data hashes)            │
   └───────────────┬──────────────────────────────────────────────────────────┘
                   │
   ┌───────────────▼──────────────────────────────────────────────────────────┐
   │ DASHBOARD & CLI  (Streamlit/Dash or Next.js + FastAPI)                   │
   │ 3D PDE surfaces · phase diagrams · Bloch sphere · gauge heatmap · etc.   │
   └──────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Repository structure

```
axiom/
├── README.md                 # hero GIF/plots, 60-second pitch, install, quickstart
├── PAPER.pdf                 # flagship paper (auto-built)
├── LIMITATIONS.md
├── LICENSE (MIT or Apache-2.0)
├── CITATION.cff
├── pyproject.toml / uv.lock / Makefile / justfile
├── docs/                     # MkDocs-Material site: theory pages w/ derivations
├── axiom/                    # Python package
│   ├── core/                 # RNG, config, units, typing, logging, registries
│   ├── data/                 # loaders, contracts, caching, DVC
│   ├── stochastic/           # BM, fBm, rBergomi, Heston, Dupire, jumps, Hawkes, OU/CIR
│   ├── pde/                  # Crank–Nicolson, ADI, Fokker–Planck, HJB, Feynman–Kac, tensor-train solvers
│   ├── mc/                   # Sobol/Halton/Owen, AV/CV/IS, Malliavin, HMC/NUTS, MLMC
│   ├── statphys/             # Ising/Potts LOB, Metropolis/Wolff, critical exponents, finite-size scaling
│   ├── quantum/              # QAE, QAOA, SQA, QUBO, EWL games, quantum probability, gauge theory, Schrödinger
│   ├── rmt/                  # Marchenko–Pastur, Ledoit–Wolf, eigenmodes, IPR, free probability
│   ├── geometry/             # Wasserstein/Sinkhorn, Fisher info, natural gradient, info-geometry
│   ├── tda/                  # Vietoris–Rips, persistence, landscapes, Betti curves
│   ├── signatures/           # iterated integrals, log-signatures, signature kernels
│   ├── econometrics/         # VAR/SVAR/BVAR/FAVAR, local projections, DSGE, Kalman, GARCH, MS, cointegration
│   ├── macro/                # DSGE (NK), taylor rule, yield-curve (Nelson–Siegel/Svensson), scenario gen, nowcasting
│   ├── micro/                # auctions, mechanism design, IO (Cournot/Bertrand/Stackelberg), consumer theory
│   ├── gametheory/           # Nash/correlated/evolutionary/Bayesian games, MFG, Kyle/Glosten–Milgrom, replicator dynamics
│   ├── forecasting/          # TimesFM wrapper, baselines, conformal, backtest harness, scoring rules
│   ├── decide/               # RHEN + ARLO decision engine: finance task suites, slot head, training, calibration, policy, gates
│   │   (third_party/rhen = pinned git submodule of Kivitas/RHEN, import only the `rhen` package; the Arlo-style head is our own reimplementation unless Inky is relicensed)
│   ├── execution/            # Almgren–Chriss, HJB, TWAP/VWAP, impact models (square-root law)
│   ├── portfolio/            # MVO, BL, HRP, CVaR, risk parity, Kelly, QUBO, regime allocation
│   ├── risk/                 # VaR/ES, EVT (POT/GPD), stress testing, copulas, CoVaR/SRISK
│   ├── backtest/             # event-driven engine, DSR, PBO, CPCV, walk-forward, cost model
│   ├── research/             # experiment registry, auto-report, LaTeX templates, figure pipeline
│   └── viz/                  # plotting theme, 3D surfaces, phase diagrams, dashboards
├── engine/                   # Rust (or C++20) LOB matching engine
│   ├── src/ (lockfree SPSC/MPMC, SIMD, cache-aligned) · benches/ · proptest/ · z3/
├── notebooks/                # one per RQ, executable, with outputs stripped in CI & rebuilt
├── experiments/              # YAML configs → one command reproduces each paper figure
├── paper/                    # LaTeX sources + templates + bib + generated tables/figures
├── dashboard/                # app
├── benchmarks/               # convergence, latency, scaling; results committed as JSON
├── tests/                    # unit, property-based (Hypothesis), regression, golden-master
└── .github/workflows/        # CI: lint, types, tests, benchmarks, docs, paper build
```

**Tooling standards (signals engineering maturity):** `uv`, `ruff`, `mypy --strict`, `pytest` + `hypothesis`, `pre-commit`, `nox`, GitHub Actions matrix, coverage ≥ 85%, `numba`/`JAX`/`PyTorch` where needed, Docker + devcontainer, `DVC` for data, deterministic seeding everywhere (`numpy.random.SeedSequence` spawn trees).

---

## 4. Module specifications (detailed)

Format per module: **Math → Implementation → Validation → Deliverable (plot/finding)**.

### 4.1 Stochastic calculus & PDE engine (`stochastic/`, `pde/`)
- **Feynman–Kac bridge.** Solve Black–Scholes–Merton and Dupire local-vol PDEs *both* by PDE (Crank–Nicolson, with Rannacher start-up for non-smooth payoffs) and by path expectation; prove numerically they agree. Show convergence orders (2nd order in space/time).
  - *Validation:* closed-form BS, Heston characteristic-function (Carr–Madan/Lewis) benchmark.
- **Dupire calibration** from an arbitrage-free (SVI/SSVI) implied-vol surface; check Durrleman condition/butterfly & calendar no-arbitrage.
- **Fokker–Planck solver (CN, finite-difference + finite-volume, conservative form)** with positivity and mass conservation checks; absorbing/reflecting boundaries; non-uniform grids; 1D and 2D (ADI). Apply to: asset returns under rate shock (regime-switching drift), trader wealth distributions (Pareto tails from multiplicative noise — Bouchaud–Mézard model).
- **Master equations:** birth–death for order-book queue lengths (Cont–Stoikov–Talreja), continuous-time Markov chain solvers via matrix exponentials (uniformization/Krylov).
- **Rough Bergomi.** fBm via Cholesky, circulant embedding (Davies–Harte), and **hybrid scheme** (Bennedsen–Lunde–Pakkanen); H≈0.1; calibrate to SPX smile; reproduce power-law ATM skew `~ T^{H-1/2}`; **estimate H from realized variance** (log-log scaling of increments).
- **Other models:** Heston, SABR, Merton/Kou jumps, Bates, CIR/Vasicek, Hawkes (exp/power-law kernels; nearly-unstable → critical Hawkes ↔ rough vol link of El Euch–Rosenbaum).
- **Feynman path integrals:** discretized path-integral propagator for option pricing; transition densities for OU/CIR; **instanton/saddle-point** approximation for tail probabilities (large deviations) compared against Monte Carlo.
- **Deliverable:** 3D probability-density evolution surface during a rate shock showing spreading & bifurcation; convergence tables.

### 4.2 Statistical mechanics of order books (`statphys/`)
- **Model:** 2D lattice (price × time or agent network); spins = {liquidity provider, aggressive taker} (Ising) or {LP, buyer-taker, seller-taker} (3-state Potts). Hamiltonian
  `H = -J Σ_<ij> s_i s_j - h(t) Σ s_i - μ·M²` with `h` = macro news field, **temperature T = f(macro uncertainty)** (map from VIX/MOVE/EPU/policy-uncertainty index or from model-implied uncertainty).
- **Algorithms:** Metropolis, heat-bath, **Wolff/Swendsen–Wang cluster updates** (kill critical slowing down), parallel tempering.
- **Analysis:** order parameter (net liquidity), susceptibility, specific heat, **Binder cumulant**, **finite-size scaling collapse** to extract critical exponents (β, γ, ν) and compare to 2D-Ising universality (β=1/8, γ=7/4, ν=1); hysteresis loop (flash-crash + slow recovery).
- **Link to data:** calibrate T(t) from empirical spread/depth/volatility; test whether estimated "temperature" crosses T_c before liquidity events (Flash Crash 2010, Mar-2020, Aug-2024 vol spike, SVB week).
- **Deliverable:** **Phase-transition/bifurcation diagram** (liquidity vs T), with critical exponent fits and error bars; animated lattice GIF.

### 4.3 High-performance Monte Carlo & variance reduction (`mc/`)
- **QMC:** Sobol (Joe–Kuo direction numbers, up to high dimension), Halton, **Owen nested scrambling**, **Brownian-bridge & PCA path construction** (essential for effective-dimension reduction), randomized QMC error estimates (independent random shifts).
- **MLMC** (multilevel Monte Carlo, Giles) for SDE/Heston — optimal complexity O(ε⁻²).
- **Variance reduction stack:** antithetic, control variates (closed-form geometric Asian, Heston/BS European, **learned control variates**), stratification, importance sampling via **Girsanov / exponential tilting**, **cross-entropy method** to auto-tune IS drift, splitting for rare events.
- **Malliavin Greeks:** derive & implement weights for Delta/Gamma/Vega under BS and local-vol; apply to **digital, barrier, and Asian** payoffs; compare against bump-and-revalue, pathwise, and likelihood-ratio. Also **algorithmic differentiation (AAD)** via JAX as extra comparison.
- **HMC/NUTS:** from-scratch leapfrog HMC & NUTS (+ validate vs. Stan/NumPyro); mass-matrix adaptation, dual-averaging step size; diagnostics (R-hat, ESS, divergences); applied to SVAR/DSGE posteriors (§4.6). Also **Riemannian-manifold HMC** using Fisher metric (ties to §4.9).
- **Benchmarks:** log-log error vs N for {PRNG MC, AV, CV, QMC-Sobol, QMC+CV, MLMC} with fitted slopes (−0.5 vs ≈ −1). Variance-ratio table ("100× fewer simulations" must be *measured and reported honestly* for each payoff; deep-OTM tails via IS).
- **Deliverables:** convergence benchmark plot; Malliavin vs finite-difference plot (smooth curves across discontinuous strikes).

### 4.4 Random Matrix Theory & free probability (`rmt/`)
- Marchenko–Pastur fit & edge test (λ± = σ²(1±√q)²); **Tracy–Widom** test for largest-eigenvalue significance; **clipping, shrinkage (Ledoit–Wolf linear + analytical non-linear shrinkage, Oracle Approximating Shrinkage)**, Bouchaud–Potters RIE (rotationally-invariant estimator).
- **Eigenmode analysis:** market mode λ₁(t), inverse participation ratio (IPR), absorption ratio (Kritzman), eigen-entropy; rolling windows with proper finite-q handling.
- **Free probability:** R/S-transforms, free deconvolution to recover "true" spectrum; free-convolution view of aggregating factor + noise.
- **Application:** minimum-variance portfolios using denoised Σ vs sample vs LW — **out-of-sample realized volatility test** (Diebold–Mariano on risk). Diversification-collapse visualization during Mar-2020 / 2008 / 2022.
- **Deliverable:** eigenvalue spectrum vs MP overlay; rolling λ₁ & IPR with crisis shading.

### 4.5 Optimal transport & information geometry (`geometry/`)
- **Wasserstein:** exact 1D (quantile coupling), **entropic OT with Sinkhorn–Knopp** (log-domain stabilized), **sliced Wasserstein** for high-D, Wasserstein barycenters (regime centroids), **Wasserstein GAN-free regime change detector** with bootstrap null + CUSUM on W₁ time series. TimesFM predictive quantiles ↔ realized/LOB distributions.
- **Fisher information:** analytic & autodiff FIM for GARCH/SV/Hawkes/OU/regime models; eigen-spectrum of FIM; **sloppiness/condition number** as an *instability signal*; **Cramér–Rao** bounds; natural gradient for fitting; **geodesic distance** between fitted parameter points (Fisher–Rao) to measure regime change on the statistical manifold.
- **Abstain trigger:** `abstain = 1[ ‖FIM‖ spike (robust z>τ) OR W₁(forecast, realized) > bootstrap quantile OR conformal width > κ ]` — thresholds learned by *utility-aware calibration*, not eyeballed.
- **Deliverable:** manifold visualization (2D embedding of parameter trajectories), W₁ regime-detector chart.

### 4.6 Econometrics & macroeconomics (`econometrics/`, `macro/`)
- **Time-series core:** ARIMA/SARIMAX, ETS, state-space + **Kalman filter/smoother** (own implementation + `statsmodels` check), GARCH family (GARCH, EGARCH, GJR, realized-GARCH, HAR-RV), Markov-switching, TVP-VAR with stochastic volatility, **cointegration (Johansen, VECM)**, structural breaks (Bai–Perron), unit-root suite.
- **Multivariate macro:** VAR/BVAR (Minnesota prior), **SVAR** identification (Cholesky, long-run Blanchard–Quah, **sign restrictions**, **proxy-SVAR / external instruments** — e.g. high-frequency monetary-policy surprises à la Gertler–Karadi), **local projections (Jordà)**, FAVAR, factor models/nowcasting (dynamic factor model, mixed-frequency MIDAS), GVAR optional.
- **DSGE:** small-scale New-Keynesian (IS curve, NKPC, Taylor rule) → solve via **Blanchard–Kahn / Sims gensys / QZ**; likelihood via Kalman; **Bayesian estimation via your own HMC/NUTS**; impulse responses, historical decompositions, variance decomposition; optional **Smets–Wouters-lite**, and a **Sweden/ECB/Riksbank calibration** for the SSE angle (repo rate transmission, krona exchange-rate channel; small-open-economy NK).
- **Term structure:** Nelson–Siegel–Svensson, dynamic NS (Diebold–Li), affine models (Vasicek/CIR/Hull–White), **Schrödinger-eigenmode view** of mean-reversion (§4.10); yield-curve forecasting & recession probit.
- **Causal/policy evaluation:** DiD, synthetic control, regression discontinuity, event-study around central-bank announcements; Granger & **transfer entropy** causality; instrumental variables; **double/debiased ML** for treatment effects.
- **Economic scenario generator (ESG):** joint macro-financial scenarios (rates, inflation, GDP, equity, credit spreads, FX) from estimated BVAR/DSGE + copula tails; **fan charts**, probability-of-recession, **stress scenarios aligned with EBA/Fed supervisory scenarios**; macro → asset return mapping feeding temperature T (§4.2) and JEV.
- **Diagnostics:** residual tests, forecast evaluation (Diebold–Mariano, Giacomini–White, Model Confidence Set), real-time vintage data (ALFRED) to avoid look-ahead.

### 4.7 Micro-economics & game theory (`micro/`, `gametheory/`)
- **Classical GT toolkit:** normal-form solvers (Lemke–Howson, support enumeration, fictitious play), **correlated equilibrium (LP)**, **evolutionary stable strategies & replicator dynamics**, **Bayesian games**, extensive-form & **subgame-perfect equilibrium**, repeated games & folk theorem, **mechanism design** (VCG, optimal auctions — Myerson; Vickrey; combinatorial), **matching markets** (Gale–Shapley), bargaining (Nash, Rubinstein).
- **Market-microstructure GT:** **Kyle (1985)** (continuous auction; solve λ), **Glosten–Milgrom** (adverse selection spread), **Grossman–Stiglitz**, **Avellaneda–Stoikov** market-making HJB, **Cournot/Bertrand/Stackelberg** among market makers, **El Farol / Minority Game** (physics ∩ economics).
- **Mean Field Games:** coupled HJB (backward) – FP (forward) system solved via fixed-point/fictitious-play iteration with finite-difference (Achdou–Capuzzo-Dolcetta) schemes; **Cartea–Jaimungal–Ricci** style trading MFG; show crowding of execution & price-impact feedback.
- **Behavioral micro:** prospect theory, hyperbolic discounting, herding (Banerjee, Bikhchandani), **agent-based market** (heterogeneous Brock–Hommes switching; LeBaron-style), calibrated to stylized facts (fat tails, vol clustering, leverage effect, long-memory).
- **Stylized-facts test-suite:** every simulator must reproduce ≥ N empirical stylized facts (Cont 2001) — automated pass/fail table. (Very rare in student repos → huge credibility.)
- **Consumer/producer theory & general equilibrium module:** Walrasian equilibrium solver, Arrow–Debreu pricing ↔ state-price densities ↔ risk-neutral measure (explicit conceptual bridge between micro & asset pricing).

### 4.8 Quantum & quantum-inspired (`quantum/`)
Implement with **PennyLane/Qiskit** *and* a from-scratch state-vector simulator (to show understanding).
- **QAE for options:** state preparation (log-normal loading), payoff oracle (piecewise-linear via controlled rotations), **iterative/maximum-likelihood/Canonical QAE** (avoid deep QPE); European & barrier. **Resource-scaling study:** error vs oracle calls (slope −1) vs MC (−½) vs QMC; include **shot noise + simple depolarizing noise** and discuss why it matters for real hardware (be honest).
- **QUBO portfolio/index tracking/trade scheduling:** cardinality, round-lot, transaction-cost, and minimum-lot constraints → QUBO; solvers: exact (small), **Simulated Annealing, Simulated Quantum Annealing (path-integral MC with Trotter slices)**, **QAOA** (p=1..5) simulated; compare vs MIQP (SCIP/HiGHS) & greedy on non-convex cost landscapes; report optimality gap and runtime.
- **Tensor networks:** **MPS / Tensor-Train** representation of high-D densities; TT-cross approximation, TT-based Fokker–Planck/HJB in d = 10–30; verify vs full-grid at d ≤ 4; show rank vs accuracy and the escape from the curse of dimensionality (state limits honestly: needs low entanglement/low rank).
- **Quantum game theory:** EWL protocol (entangling gate J(γ)), quantum Prisoner's Dilemma between two market makers (quote tightening vs quote stuffing); show strategy-space expansion, Pareto-optimal entangled equilibrium; **Bloch-sphere viz**; discuss critiques (Enk & Pike: quantum games ≈ classical games with extended strategy sets) — *include this critique; it shows depth.*
- **Quantum probability/cognition:** Hilbert-space projectors, order effects (non-commuting questions), interference term in Law of Total Probability, Ellsberg/Linda/disjunction effect fits (Busemeyer–Bruza); **apply to retail order flow around macro announcements** (e.g. Robinhood-style/retail proxies) and test vs. classical Bayesian model with **out-of-sample likelihood/AIC/BIC**.
- **Financial gauge theory (Ilinski):** exchange rates as gauge connection; **holonomy around closed currency loops** = triangular arbitrage; discrete lattice gauge: curvature F = log-rate loop sums; real FX data (tick-sync; account for bid/ask so that "arbitrage" disappears after costs — report the **fraction surviving costs**).
- **QFT perturbation for order flow:** nonlinear Hawkes ↔ Wiener-chaos / **Feynman-diagram expansion** of impact (propagator models: Bouchaud's transient impact `G(τ)`; "propagator vs Hawkes" duality), 1-loop corrections to impact & vol clustering; diagram generator (graphviz/TikZ).
- **Schrödinger mapping:** Vasicek/OU ↔ quantum harmonic oscillator (Hermite eigenfunctions, ground state = stationary density); CIR ↔ radial oscillator / Laguerre; **central-bank target zone** (Krugman) ↔ particle-in-a-box/finite well; solve spectrum numerically (finite-difference Hamiltonian, `eigh`), relate gap to mean-reversion half-life.
- **Dashboard widgets:** Bloch sphere/entanglement visualizer; gauge-curvature heatmap on a currency graph; **quantum-vs-classical convergence chart** (PRNG, Sobol QMC, MPS, QAE).

### 4.9 TDA, rough paths, signatures (`tda/`, `signatures/`)
- **TDA:** sliding-window (Takens) embedding of multi-asset returns → Vietoris–Rips (via `ripser`/`gudhi`) → persistence diagrams, **Betti curves, persistence landscapes, L^p norm of landscapes** (Gidea & Katz 2018 approach), bottleneck/Wasserstein distance between diagrams. Honest evaluation: lead time vs VIX/λ₁ at events, ROC/AUC with block bootstrap.
- **Signatures:** truncated signature & log-signature (own implementation + `iisignature`/`signatory` check); time-augmentation & lead-lag transform for tick data; **signature kernel** & **expected signature**; use as features in the RHEN evidence state and for **signature-based option pricing / Deep hedging control variate** (Lyons et al.); Chen identity unit tests.
- **Rough-path link:** signature of fBm paths with H≈0.1 (why plain Itô fails); rBergomi calibrated through signature features.

### 4.10 Forecasting layer (`forecasting/`) — TimesFM + baselines
- **TimesFM 3.0 wrapper (facts verified 2026-11-19, Appendix C):**
  - Install `pip install timesfm[torch]` (Python ≥ 3.10); weights `google/timesfm-3.0-pytorch`; pin the PyPI version and the Hugging Face commit hash and record both in every run.
  - Native **multivariate + past-only and past-and-future covariates**; target shape `(num_variates, context_len)`, forecast `(num_variates, horizon)`, quantiles `(num_variates, horizon, 9)` = deciles 0.1…0.9 with the median as the point forecast. Context is truncated to the most recent **15,360** points. Horizon beyond 64 is produced by stitching output patches (no stated 3.0 maximum; we measure degradation vs. horizon ourselves).
  - **Interface caveat:** the docs show `TimesFM3Evaluator` (PyTorch) and `TimesFM3Forecaster` (MLX) and describe them inconsistently. A `@live` smoke test resolves the real class names at install time; the wrapper adapts and fails loudly if neither exists.
  - **Fine-tuning:** the official repo ships only an *example* (HF Transformers + PEFT/LoRA under `timesfm-forecasting/examples/finetuning/`); I have not read it, and whether it targets 3.0 is unverified. Plan: read it first; if it supports 3.0 use it, otherwise do **zero-shot + covariates + conformal recalibration** as the main path and treat fine-tuning as a stretch goal. We do not claim fine-tuned results unless a run exists.
  - Because only **nine quantiles** are output, tail quantiles beyond 10%/90% are not directly available. Tail risk (VaR 1%/ES) therefore uses **EVT/conformal extrapolation on top of the deciles**, and the physics-simulated stress tests measure how badly the raw deciles under-cover the tails.
  - Device: CPU works for small batches (our measured speed is reported, not assumed); GPU via Colab/Kaggle for heavy sweeps.
  - **Integration with RHEN:** RHEN already ships a `Forecaster` protocol, a `Forecast` object (median + nine quantiles) and a `TimesFMForecaster` adapter that uses the same `timesfm3` `TimesFM3Evaluator` interface described above (it refuses to construct without `license_acknowledged=True`). Our econometric and physics-based forecasters implement the same protocol, so every forecaster plugs into the same decision pipeline and is scored by the same metrics (pinball loss, interval coverage, MASE, Brier).
- **Baselines:** naive/seasonal-naive, ARIMA, ETS, Theta, GARCH (vol), N-BEATS, PatchTST, TFT, Chronos/Moirai/Lag-Llama (foundation-model comparison), LightGBM with lag features, Bayesian structural TS.
- **Evaluation (the part reviewers read first):** rolling-origin/expanding-window, **CRPS, pinball/quantile loss, Winkler score, log score, PIT histograms & calibration curves**, MASE/sMAPE for points, **Diebold–Mariano, Model Confidence Set**, **conformal prediction (split, CQR, ACI adaptive for non-stationarity)**; **coverage at tails** (this is where physics-simulated stress data should help).
- **Ensembling:** stacking & Bayesian model averaging with regime-dependent weights from RMT/Wasserstein states.
- **Key experiment (RQ3):** train/fine-tune on {real only} vs {real + physics-synthetic tails}; measure tail calibration (VaR/ES coverage, Kupiec/Christoffersen tests) on held-out crises. Pre-register hypotheses in `experiments/` to avoid p-hacking.
- **Failure analysis:** where does TimesFM fail (regime breaks, heteroskedasticity, returns being ~unpredictable)? Report that; *returns are near-unpredictable*, so emphasize forecasting of **volatility, spreads, macro series, and distributions**, not "predict next-day price."

### 4.11 Decision engine (`decide/`) — RHEN + ARLO

**Lineage (from the sources):** both come from the same idea. `inky/arlo.py` says it is "ported from EOS's Rhen (model.py: RhenLatentDecisionEngine, MultiHeadRhenPointerHead)", and the RHEN repository exports classes of those names. Arlo is the slimmed, language-model-attached port; RHEN is the fuller standalone engine.

#### A. What each contributes (read from the code; Appendix C)
| | **RHEN** (`Kivitas/RHEN`, MIT, commit `db66a9d`) | **ARLO** (`Kivitas/inky` `inky/arlo.py`, yours; proprietary licence today, commit `8b43285`) |
|---|---|---|
| Core idea | one forward pass answers several typed questions over a packed state, with block-causal masking so questions don't contaminate each other | **latent decision slots** read a *frozen* model's hidden states; the slots refine each other, then steer the question vector before scoring |
| Primitives | Noul, Choice, Score, MultiChoice, Range, Extract, Cascade | **Choice and Noul only** (stated in its docstring) |
| Scoring | multi-head factorised bilinear pointer, adaptive temperature | multi-head bilinear pointer (4 heads, rank 64); the query first attends over the *set of options*, so an option's score depends on the others (order-invariant); options are **masked mean-pooled over their own tokens**; empty options rejected |
| Trainable part | whole model (presets tiny/small/base) via `rhen-train` | **head only**: K=8 slots of width 128, 2 refinement steps, gated update (~0.40 M parameters at Inky's width 384); backbone frozen and run under `no_grad` (`train_arlo`) |
| Calibration / abstention | temperature, split-conformal, adaptive conformal, free-energy OOD, geometric convex-hull gate | **not ported** (its docstring lists calibration, conformal, abstention as not ported) |
| Safety / audit | HMAC action cards, dual custody, BFT quorum, Merkle ledger, out-of-band audit | none |
| Forecast pipeline | `Forecast`, `TimesFMForecaster`, `DecisionPolicy`, `ForecastAwareDecider`, `FeedbackLedger` | none |
| Hygiene worth copying | order-consistency loss, permutation test, ID vs shifted OOD synthetic benchmark generator | **`trained` flag + warning** while untrained; train/eval mode restored after decisions; **hardened metrics** (below) |

**Arlo's metric conventions we adopt as requirements** (its own critique, `docs/critique/arlo_metrics.md`, lists these as fixed bugs): a class with gold support counts as 0 (not dropped) in macro precision/recall/F1; F-beta is 0, not "n/a", when precision and recall are both 0; binary confidence is computed for the decision actually made (`p` if predicted yes else `1-p`); balanced accuracy is undefined unless both recall and specificity are defined; gold labels out of range or empty option sets raise errors; top-1 and ranks use the same tie order. We implement and test these ourselves.

**Design improvements over both (our hypotheses to test, not claims):**
- Encode the shared state **once** and score all options in one batch. Arlo's own critique lists "prefix recomputed per option, no cache" as **still OPEN** (ARLO-02), and RHEN's measured 248–352 s per 77-option call shows cost matters.
- Save a **`validated` status with the checkpoint** (calibration and coverage checks passed or not). Arlo's trained flag is *not* saved with weights (its docstring says a reloaded model reports untrained until re-marked).
- Give the head both Arlo's option-set attention and RHEN's calibration/abstention layers, and test whether each part earns its keep.

#### B. Known gaps (so nothing is oversold)
| Gap | Evidence |
|---|---|
| **No trained weights in either** | RHEN README: "No trained RHEN decision head is committed" (its Banking77 check: untrained, 3 examples, 0 correct). Inky README: "Status: untrained… no measured quality"; Arlo outputs are "an untrained prior" until `train_arlo` runs |
| Calibration and conformal coverage unmeasured (RHEN); absent (Arlo) | RHEN "Known limitations"; Arlo docstring |
| RHEN latency targets unbenchmarked; measured 248–352 s per 77-option `choice()` on a 4-core CPU (default config) | RHEN `benchmarks/banking77/README.md` (its figure, not reproduced by me) |
| Arlo open issues | ARLO-02 (prefix recomputed per option) and ARLO-03 (query comes only from the prefix; option-set attention is a partial mitigation), per its critique file |
| Packaging/checkpoint hazards in RHEN | installs top-level modules named `config`, `model`, `tokenizer`, `cli`, `optim`; loads RNG state with `torch.load(weights_only=False)`; 128-parameter config |
| Doc drift in both | RHEN README cites a `benchmark_decisions.jsonl` that doesn't exist; Inky's critique line numbers are from an older commit |
| Test claims | Inky reports 834 tests passing (its `STATUS.md`); I re-ran only the Arlo/metrics subset (below), not the full suite |

**What I ran** (clean virtualenv: Python 3.13.18, torch 2.15.0+cpu, numpy 2.5.5, transformers 5.23.0; imports and unit tests only, which say nothing about decision accuracy):
- **RHEN:** `test_forecast_integration.py`, `test_rhen_system_one.py`, `test_benchmark_banking77.py` → **79 passed, 1 skipped, 5 deselected in 13.7 s**.
- **Inky/Arlo** (after you confirmed ownership): `test_decision.py`, `test_arlo_training.py`, `test_arlo_fixes.py`, `test_metrics.py`, `test_metrics_fixes.py` → **59 passed, 19 warnings in 6.9 s**. The warnings are Arlo's own "decision engine has not been trained in this process; outputs are an untrained prior" notices, which confirms the untrained-flag behaviour described above.
- **Not run:** Inky's other ~770 tests, RHEN's examples/training/benchmarks, any training of either head. So **no accuracy, calibration or latency number for either engine exists from me.**

#### C. Combined architecture
```
structured evidence (numbers computed by our pipelines, serialised; never free text)
        │
        ▼
frozen backbone encoder  ── B1: TimesFM 3.0 internal states  (access UNVERIFIED: not in the docs I read)
                         ── B2: a Hugging Face encoder via RHEN's HuggingFaceEncoderAdapter
                         ── B3: a small encoder of our own, pretrained on simulator data
        │ hidden states [S, d]
        ▼
ARLO-style head:  K latent slots ──cross-attend──► gated refinement ──► slots weighted by match with the question
        │                                              │ steer the question vector
        ├── Choice:  question attends over the option set → multi-head bilinear pointer → logits
        └── Noul:    steered question → linear head → logit
        │
        ▼
RHEN layers:  temperature scaling → conformal set (split + adaptive) → free-energy OOD → geometric gate
              → verdict ANSWER / ABSTAIN / NEED_CLARIFICATION
        ▼
RHEN DecisionPolicy (constraints, utility × probability, confidence/uncertainty gates, risk tier)
        ▼
our formally verified risk gate (never overridable) → ActionCard + Merkle ledger entry → report
```
Score / MultiChoice / Range heads come from RHEN's heads or from our own simple ports (ordinal, sigmoid-set, Beta); which one is decided after reading RHEN's head code (not read in full yet).

#### D. Work packages
| ID | Package | Output |
|---|---|---|
| **D0** | **Vendor and license hygiene.** Pin RHEN as a submodule (MIT). Extract Arlo into a standalone module: `inky/arlo.py` imports `InkyConfig` and `RMSNorm` from inside Inky and `decision.py` is a mixin on `InkyModel`, so we replace those with our own small config and norm and make the head take hidden states from *any* frozen encoder. Add MIT headers + `NOTICE` with provenance to every file derived from Inky (`arlo.py` pointer/slot head, `metrics.py` conventions). Wrap RHEN's 128-parameter config. CI runs RHEN's and Arlo's own tests at the pinned commits | `LICENSE`, `NOTICE`, `third_party/`, `axiom/decide/arlo_head.py` |
| **D1** | **Finance decision task suite with ground truth**, built like RHEN's `tasks.py` (ID `train/val/test` + shifted `test_ood`, options shuffled per example): `choice` *regime* ∈ {calm, transition, stressed, crisis}; `noul` *liquidity_fragile*; `score` *tail_risk_level*; `multichoice` *hedges to activate*. Training labels from simulators (flagged `synthetic=true`); a separate **real-data evaluation set** labelled only from citable public sources, each label with its source | JSONL + manifest |
| **D2** | **Evidence builder**: λ₁/IPR, Fisher-information condition number, Wasserstein drift, TimesFM decile widths, realised vol, spread/depth, macro nowcast → structured state | schema + tests |
| **D3** | **Backbone and numeric-encoding study**: B1 vs B2 vs B3; numbers as raw digits vs rounded vs quantile-rank tokens vs bucket labels (a text-style encoder reading numbers is a suspected weak point; our hypothesis to test) | table + plot |
| **D4** | **Train the variants**: **E0** baselines (majority, logistic regression, gradient boosting, kNN); **E1** RHEN standalone (tiny preset on CPU, small on GPU); **E2** ARLO-style head on a frozen backbone; **E3** hybrid (Arlo head + RHEN calibration/abstention); **E4** optional TypeSafe JEV (needs an API key; skipped otherwise). Every run in the registry with seed, config, data hash | checkpoints we produced |
| **D5** | **Calibrate and validate** E1–E3: accuracy, log loss, Brier, ECE, risk–coverage/AURC; **empirical conformal coverage vs nominal α** (block bootstrap for time dependence; adaptive conformal under drift); **OOD AUROC** of free-energy and geometric gates vs max-softmax; **option-permutation sensitivity**; ID vs `test_ood` degradation; our own latency histograms | calibration report |
| **D6** | **Pre-registered hypotheses** (report which fail): **H1** engines are competitive on *selective risk*, not raw accuracy, versus E0 gradient boosting (which will likely win raw accuracy on numeric features); **H2** abstention detects OOD better than max-softmax; **H3** conformal sets reach nominal coverage; **H4** adding physics-simulated tail regimes raises tail-regime recall; **H5** typed joint evaluation is more self-consistent than separate single-question models; **H6** the Arlo-style head on a frozen encoder matches RHEN-standalone quality at a much lower measured cost; **H7** option-set attention beats independent option scoring; **H8** K=8 slots beat K=1 (an ablation Arlo's own critique proposes) | results table |
| **D7** | **Forecast-aware pipeline**: `ForecastAwareDecider` with (a) the naive baseline, (b) `TimesFMForecaster` (`license_acknowledged=True`, research only), (c) our econometric/physics forecasters via the same protocol; replace RHEN's union-bound breach risk (joint path distribution unmodelled, tails extrapolated beyond the 10%/90% quantiles) with **QMC path-simulation breach probabilities and EVT tails**, and compare | pipeline + comparison |
| **D8** | **Optional external baseline**: TypeSafe hosted JEV on the same D1 test sets, only with an API key (facts in Appendix C) | optional table |
| **D9** | **Audit and safety wiring**: each decision becomes an `ActionCard` + Merkle ledger entry (out-of-band sink in experiments); **our formally verified risk gate runs after `DecisionPolicy` and can never be overridden** | audit trail + proofs |
| **D10** | **Metrics module** implementing the hardened conventions above, with unit tests that reproduce each failure case the Arlo critique describes (e.g. gold `[0,2]`, predictions `[0,1]` must not yield macro-F1 1.0) | `axiom/decide/metrics.py` + tests |

**Where this is *not* used:** the nanosecond order-book engine (§4.13) never calls it. It is a **slow-path** layer (minutes to daily): regime assessment, allocation, risk state.

**Scope statement (README):** research and education only; no live trading; no financial advice; decisions run in backtests and paper-trading simulation.

### 4.12 Execution & portfolio (`execution/`, `portfolio/`)
- **Almgren–Chriss** closed-form & numerical (efficient frontier of implementation shortfall vs variance; risk aversion λ sweeps; nonlinear impact `|v|^{β}` with β≈0.5 square-root law); **Obizhaeva–Wang** resilience; calibration to simulated LOB resilience (§4.2) and to public LOB data; **multi-venue** routing as convex program.
- **Portfolio:** MVO (+ denoised Σ), Black–Litterman (RHEN regime/stance outputs as calibrated views with uncertainty), **HRP/HERC**, risk parity, CVaR/Expected-Shortfall optimisation (Rockafellar–Uryasev LP), **Kelly**, Michaud resampling, **regime-switching allocation**, transaction-cost aware (Garleanu–Pedersen), QUBO variants (§4.8).
- **Backtest engine:** event-driven, realistic costs (spread + impact + fees + borrow), look-ahead/survivorship safeguards, **purged & embargoed CV, CPCV, walk-forward**, **Deflated Sharpe, PBO, Minimum Track-Record Length, bootstrap CIs**, capacity analysis.

### 4.13 Systems engineering & formal verification (`engine/`)
- **Rust (preferred; memory-safe, great for lock-free) or C++20 LOB engine:** price-time priority; limit/market/IOC/FOK/cancel/replace; **SPSC & MPMC lock-free ring buffers** (Lamport/Vyukov), `#[repr(align(64))]` / `alignas(64)` to prevent false sharing, **SIMD** for batch operations (price-level scan, VWAP), arena allocation/no heap on hot path, `rdtsc` timing, CPU pinning.
- **Benchmarks:** nanosecond **latency histograms** (HdrHistogram), p50/p99/p99.99/max, throughput (msgs/s), tail-latency under contention; compare naive mutex queue vs lock-free; perf/flamegraphs committed; honest about hardware.
- **Python bindings (PyO3/maturin)** so simulators feed the engine and replay LOB data.
- **Verification:**
  - **Property-based testing** (`proptest`/Hypothesis): invariants — book never crossed, FIFO within price level, conservation of quantity, no negative cash/positions, fills ≤ order qty, deterministic replay.
  - **Z3 SMT** model of the risk gate: prove "for all inputs, post-trade VaR ≤ limit and cash ≥ 0" (bounded model checking on a small abstract model); **differential testing** engine vs. a slow Python reference oracle; **fuzzing** (`cargo-fuzz`/AFL).
  - Optional: **TLA+/Kani** model-check the SPSC queue.

### 4.14 Extra modules you didn't list (high-signal additions)
1. **Extreme Value Theory & tail risk:** POT/GPD, Hill estimator, tail index of simulated vs real returns; copulas (t, Clayton, vine) with tail dependence; CoVaR/SRISK systemic risk.
2. **Deep hedging & neural SDEs:** RL/deep hedging under transaction costs vs. BS delta; neural SDE calibration; deep BSDE solvers for high-D PDE.
3. **Optimal stopping / American options:** Longstaff–Schwartz, PDE obstacle problem, **free-boundary** visualization.
4. **Stochastic control & reinforcement learning:** inventory control via HJB vs RL (PPO/SAC) in the simulated LOB; show RL rediscovers analytic Avellaneda–Stoikov.
5. **Information theory:** transfer entropy, mutual information, entropy-based market efficiency measures, **Kelly = information rate** link; Fano/Bayes-risk limits on predictability (a rigorous bound on *how much* forecastability exists — beautiful economics link to the Efficient Market Hypothesis).
6. **Causal inference for finance/macro:** DAG discovery (PCMCI), Granger vs structural, DML; **event studies** on ECB/Riksbank/Fed announcements.
7. **Long memory & multifractality:** Hurst estimation (R/S, DFA, wavelet), MF-DFA spectrum, **multifractal random walk**; link to rBergomi H.
8. **Wavelets / spectral / Hilbert–Huang:** multi-scale vol, spectral density forecasting.
9. **Systemic risk / networks:** interbank contagion (Eisenberg–Noe), DebtRank, Granger networks, **spectral radius of exposure network** (RMT ∩ networks).
10. **Energy/commodity physics:** convenience-yield models, **Schwartz-Smith**, jump-reversion for electricity; (relevant to Nordics — hydro & power prices).
11. **Climate-macro / carbon pricing mini-DSGE** (very SSE/Sweden-relevant: carbon tax, green transition) as the macro showcase.
12. **Behavioral & experimental economics lab:** simulate auctions/public goods games with agent types; compare to lab-literature stylized results.
13. **Optimization toolbox:** convex (CVXPY), interior-point from scratch, ADMM, proximal methods, **semidefinite relaxations** for portfolio; **sparse regression (LASSO, SCAD)**, **elastic net for macro nowcasting**.
14. **Scenario / "LLM-as-research-assistant" agent:** retrieval-augmented analyst that reads the experiment registry and drafts commentary, with **hard guardrails: every number in the text must come from a registry key** (auto-checked) — prevents hallucinated results.
15. **Numerical analysis proofs-in-code:** convergence-order tests, stability analysis (von Neumann for the CN scheme), Lax equivalence demos, floating-point error studies, condition numbers.

### 4.15 More modules (second-round additions)
**Volatility & microstructure measurement (all on real data):**
1. Realized-variance estimators robust to microstructure noise (two-scale, realized kernels, pre-averaging), jump tests (Barndorff-Nielsen–Shephard), bipower variation; HAR-RV and realized-GARCH.
2. Empirical liquidity/impact measures: Roll spread, Amihud, **Kyle's λ**, VPIN, order-flow imbalance, queue-reactive and Cont–Kukanov–Stoikov OFI models; **square-root impact law** fit.
3. Real LOB collection: a recorder for public exchange order-book feeds (our own captured data, hashed and timestamped), plus the public LOBSTER sample files and the FI-2010 benchmark where licences allow.

**Pricing & risk depth:**
4. Fourier pricing: Carr–Madan FFT, COS method, characteristic-function calibration for Heston/Bates/Lévy (VG, CGMY, NIG).
5. Implied-density extraction (Breeden–Litzenberger), SVI/SSVI arbitrage-free fitting, model-free variance (VIX replication).
6. Rates: HJM, LIBOR/SOFR market model, Hull–White calibration, swaption pricing; XVA (CVA/DVA/FVA) via nested MC with QMC.
7. Credit: Merton structural, reduced-form hazard models, CDS curve bootstrapping, copula portfolio credit (with tail-dependence caveats).
8. Filtering: particle filters/SMC for stochastic-volatility likelihood, unscented Kalman, EM for state-space, Gaussian-process regression for yield curves and vol surfaces, Bayesian optimisation for calibration.
9. Stat-arb: Ornstein–Uhlenbeck pairs (optimal entry/exit boundaries via free-boundary PDE), cointegration baskets, Kalman hedge ratios; with costs and decay analysis.
10. Hidden Markov / Markov-switching regime inference with ground-truth recovery tests on simulators.

**Macro/economics depth:**
11. Nowcasting GDP/inflation with mixed-frequency dynamic factor models on real-time vintages; forecast-combination and density-forecast evaluation.
12. Phillips-curve and Taylor-rule estimation (Sweden/euro area/US), natural-rate (r*) state-space estimation (Laubach–Williams-style), term-premium decomposition.
13. Heterogeneous-agent mini-model (Aiyagari/Krusell–Smith style) solved with PDE/finite-difference methods (Achdou et al.) → ties wealth-distribution Fokker–Planck to household economics.
14. Auction-data structural estimation and market-design simulators (Treasury/auction formats), Gale–Shapley and school-choice simulations.

**Research-engineering depth:**
15. Simulation-based inference (neural posterior estimation) for models with intractable likelihoods (rough vol, agent-based).
16. Uncertainty quantification everywhere: bootstrap/subsampling for dependent data (block, stationary), conformal for time series (ACI), SBC for Bayesian code.
17. Sensitivity/Sobol global sensitivity analysis of the whole pipeline (which input drives decision changes most?).
18. Autodiff Greeks (JAX) vs Malliavin vs pathwise vs finite differences benchmark across payoffs.

---

---

## 5. Automated research & paper writing (`research/`, `paper/`)

**Goal:** `axiom run experiments/rq4_abstain.yaml && axiom paper build rq4` → registry → figures → LaTeX → PDF.

1. **Experiment registry:** every run = YAML config + git SHA + env lock + seed tree + data hashes + metrics JSON + figure PNG/PDF/SVG; stored under `runs/<hash>/`. SQLite/DuckDB index. Re-run = identical numbers (CI checks "golden" results within tolerance).
2. **Auto-report:** Jinja2-templated LaTeX; sections: Abstract (templated), Introduction/Motivation, Theory (static, hand-written), Methods (auto from config), Results (auto tables with `booktabs`, figures), Robustness, Limitations (auto-filled from diagnostics: failed tests, low ESS, miscoverage), Reproducibility appendix (hashes, commands).
3. **Number-binding rule:** every number in prose uses `\expnum{run_id:metric}`; compile fails if a number can't be resolved → zero transcription errors.
4. **Statistical hygiene baked in:** automatic multiple-testing flags (Holm/BH), effect sizes with CIs, DM tests, pre-registration file diff (hypothesis vs final).
5. **LLM drafting (optional):** drafts prose from registry JSON; outputs marked `% DRAFT` until human-approved; numeric-claim verifier.
6. **Output formats:** PDF (arXiv-style), Markdown, HTML, slide deck (Beamer) for interviews.
7. **Papers to ship (target):**
   - **P1 (flagship):** *"Macro-uncertainty-driven liquidity phase transitions: a statistical-mechanics order book with calibrated temperature"* (RQ1+RQ4 core).
   - **P2:** *"Physics-generated tail scenarios improve calibration of foundation forecasters"* (RQ3).
   - **P3 (SSE-flavoured):** *"Monetary-policy uncertainty and asset-return distributions in a small open economy: SVAR/DSGE with Fokker–Planck propagation"* (RQ7).
   - **P4:** *"Variance reduction & Malliavin Greeks for discontinuous payoffs: a benchmark"* (technical note).
   - Post as arXiv preprints (q-fin.CP / q-fin.ST / econ.EM / physics.soc-ph) — the **arXiv endorsement** step: plan ahead (ask a professor/mentor).

---

## 6. Dashboard & visuals (the "wow" layer)

Stack: **FastAPI + React/Next.js + Plotly/Three.js/D3**, or **Streamlit/Dash** for speed in v0.x. Dark "terminal" theme, consistent palette/typography, exports to SVG/PDF in paper style.

| Page | Visual |
|---|---|
| **Physics Lab** | 3D Fokker–Planck density surface evolving through a rate shock (scrubber); Ising lattice live animation; **phase diagram** with T slider + critical exponent overlay |
| **Monte Carlo Arena** | Log-log convergence (PRNG vs Sobol vs +CV vs MLMC vs QAE vs MPS); live error bars; Malliavin-vs-FD Greeks panel across barrier strikes |
| **Vol Surface Studio** | rBergomi vs Heston vs Dupire smile fitting, ATM-skew power law fit, H estimator |
| **RMT Observatory** | Eigenvalue spectrum vs MP, rolling λ₁/IPR with crisis shading, denoised vs raw correlation heatmaps |
| **Geometry Room** | Wasserstein regime detector; Fisher-info spectrum; manifold trajectory; Sinkhorn transport plan animation |
| **TDA Crash Radar** | Persistence diagrams/landscapes over time, Betti-1 norm vs VIX |
| **Quantum Corner** | Bloch sphere & EWL entanglement slider (J(γ)); QAE circuit + error scaling; QAOA/SQA landscape; gauge-curvature FX heatmap; Schrödinger potential wells with eigenstates |
| **Macro Studio** | SVAR/DSGE IRFs with credible bands, fan charts from ESG, recession-probability, nowcast |
| **Forecast Arena** | TimesFM vs baselines, quantile fans, PIT/calibration, CRPS leaderboard |
| **Decision Cockpit (RHEN)** | Regime probabilities, abstain/trade state, risk-coverage curve, explanations, HJB value-function surface |
| **Execution Desk** | Almgren–Chriss frontier, schedule vs realized IS, MFG crowding |
| **Engine Telemetry** | Latency histogram (log scale), throughput, lock-free vs mutex |
| **Paper Builder** | Select experiments → preview LaTeX/PDF → export |

---

## 7. Data strategy (all free / reproducible)

- **Macro:** FRED/ALFRED (vintages), ECB SDW, Riksbank API, SCB (Statistics Sweden), Eurostat, BIS, IMF, OECD; EPU index; high-frequency monetary-surprise datasets (public replication files).
- **Markets:** `yfinance` (convenience; flag quality), Stooq, Kenneth French library, Tiingo/Alpha Vantage (free tiers), Binance/Coinbase public L2 (crypto LOB for microstructure), LOBSTER sample files, FI-2010 LOB benchmark dataset.
- **Options:** CBOE delayed samples / OptionMetrics is paywalled → use **synthetic surfaces + public SPX snapshots**; state limits.
- **Synthetic (always labelled `synthetic=true`, see Integrity Contract R1):** simulators with *known ground truth* (regimes, H, T_c, Nash) — enables exact validation; never presented as market evidence. Where real options data is unavailable, that experiment is *skipped and reported as skipped*, not filled with invented surfaces.
- **Rules:** data contracts (schema + range checks), checksums, caching, no leaking API keys, **license/ToS compliance**, raw data not redistributed when disallowed (scripts download instead).

---

## 8. Validation & testing strategy ("trust" layer)

| Layer | Test |
|---|---|
| Math identities | Chen identity; Feynman–Kac equality of PDE vs MC; MP law fit on pure noise; Itô isometry; FP mass conservation |
| Closed forms | BS/Heston/GBM Asian geometric/Kyle λ/Almgren–Chriss/OU spectrum |
| Convergence orders | slopes within tolerance (CN: 2, MC: −0.5, QMC: ≈ −1, QAE: −1) as pytest assertions |
| Cross-implementation | vs Stan/NumPyro (HMC), `statsmodels` (VAR/Kalman), `arch` (GARCH), `QuantLib` (pricing), `iisignature` (signatures), `POT` (OT), `ripser` |
| Property-based | Hypothesis: symmetry, monotonicity, no-arbitrage constraints, invariance under scaling |
| Statistical | Calibration of CIs by simulation (coverage of CIs ≈ nominal); SBC (simulation-based calibration) for Bayesian code |
| Numerical | Float32/64 sensitivity, determinism across platforms, seed reproducibility |
| Performance | Benchmarks in CI with regression thresholds |
| End-to-end | Re-generate paper figures from scratch in CI (nightly) |

---

## 9. Differentiators (why this makes a quant *and* an SSE reader go "how?")

1. **Ground-truth synthetic laboratory:** because simulators have known regimes and parameters, you can *measure* detector/forecaster/decision accuracy exactly, then show the same pipeline on real data. Most projects can't.
2. **Macro → microstructure coupling:** estimated DSGE/SVAR uncertainty feeds the Ising temperature T — a genuine, falsifiable macro-finance link.
3. **Abstention as a first-class economic concept:** value of waiting (real options) + selective prediction + geometry-based triggers; shown to improve *utility*, not just accuracy.
4. **Honest quantum:** you implement QAE/QAOA/SQA/MPS yourself, show real scaling, and **state the caveats** (loading cost, noise, Enk–Pike critique) — rare maturity.
5. **Formal verification on the hot path:** SMT-proved risk gate + fuzzed lock-free engine + nanosecond latency histograms — signals systems depth Jane Street/Citadel prize.
6. **Paper-from-code pipeline with number-binding:** reproducibility as a feature.
7. **Stylized-facts scorecard & failure reports:** reporting where TimesFM/RHEN *fail* is a strong credibility signal.
8. **Nordic/SSE angle:** Riksbank/ECB calibration, small-open-economy DSGE, SEK channel, carbon-tax mini-model, Nordic power markets.

---

## 10. Presentation / portfolio plan

- **README hero:** 4–6 striking figures (3D FP density, phase diagram, convergence log-log, Malliavin Greeks, persistence landscape, latency histogram) + 60-second "what & why" + one-command demo (`make demo`).
- **Docs site (MkDocs-Material, GitHub Pages):** each module has *Theory → Derivation → Code → Validation → Results*. Include LaTeX math.
- **Paper PDF + arXiv link**, `CITATION.cff`, Zenodo DOI per release, **Binder/Colab** badges for notebooks.
- **Short video/GIF demos** (dashboard 60 s).
- **Blog-style write-ups** (3–5): "Why Malliavin Greeks beat bumping", "Does the market have a critical temperature?", "Quantum amplitude estimation: honest speedups", "Foundation models & tails".
- **CV / application framing:** one-page "Project summary" with 3 headline results and numbers (e.g., "Sobol+CV reduces variance 40–400× on X; Malliavin Delta variance Y× lower; TimesFM+physics tails improves 99% VaR coverage from A% to B%; engine p99 tick-to-trade N ns"). **Only use numbers you measured.**
- **SSE application:** emphasize econometrics/macro papers (P3), clear writing, economic motivation; mention reproducibility & open-source; link a short (≤2 page) project statement.
- **Community signals:** issues/roadmap, CONTRIBUTING.md, good-first-issue labels, GitHub Discussions, tagged releases, CI badges, code-of-conduct.

---

## 11. Risks & mitigations

| Risk | Mitigation |
|---|---|
| Scope explosion | Strict vertical-slice milestones (§12); "definition of done" per module (derivation+tests+benchmark+figure) |
| Looks like buzzword soup | Every module answers an RQ; `LIMITATIONS.md`; null results reported |
| Overfitting/false alpha claims | DSR, PBO, CPCV, pre-registration, transaction costs; no "profits" marketing |
| TimesFM 3.0 weights are non-commercial/non-production (verified) | Research-only repo; never redistribute weights; document in README/LICENSE notes; CPU inference + small contexts, GPU via Colab/Kaggle; cache forecasts |
| RHEN is unvalidated alpha research code (its own README says so); ships no trained weights | We train and validate it ourselves (D4–D6); every RHEN claim treated as unverified until our run; baselines reported side by side; negative results published |
| RHEN may lose to simple baselines on raw accuracy | Pre-registered H1 targets *selective risk*, calibration and abstention rather than accuracy; honest reporting either way |
| RHEN CPU latency is very large in its own benchmark (248–352 s per 77-option call) | Slow-path use only; tiny/small configs; GPU for sweeps; measured latency histograms |
| Upstream packaging/checkpoint hazards (top-level module names, `weights_only=False` RNG loading) | Pinned submodule, isolated venv, import only `rhen`, load only our own checkpoints |
| Upstream changes break us | Pin commit hash; CI runs upstream tests at the pin; update deliberately |
| Licence ambiguity when Inky-derived code is published (Inky stays "all rights reserved" in its own repo) | Owner-confirmed; explicit MIT header + `NOTICE` with provenance on every derived file; no relicensing of the rest of Inky implied; check for third-party snippets in reused files; owner decides Inky visibility |
| Arlo's open issues (ARLO-02/03) and untested claims carry over | We implement shared-prefix batching, test option-set attention (H7), and treat Inky's "834 tests pass" as unverified |
| Arlo has no calibration/abstention | Provided by RHEN's layers and validated in D5 |
| Data licensing | Download scripts, not redistribution; public sources only |
| Quantum hype | Label as simulation; show caveats; compare to strong classical baselines |
| Perf claims unverifiable | Commit raw benchmark JSON + hardware spec + scripts |
| Burnout | Ship v0.1 early; module checklists; weekly changelog |
| Solo-dev bus factor | Docs-first, tests-first, small PRs, tagged releases |

---

## 12. Roadmap (phased, each phase ships a tagged release)

**Phase 0 — Foundations (Week 1–2) → `v0.0.1`**
Repo skeleton, tooling/CI, seed/config/registry core, docs site, plotting theme, `plan.md`/`LIMITATIONS.md`.

**Phase 1 — Quant core (Week 2–6) → `v0.1.0` ← *first public "wow"***
- BM/GBM/Heston/rBergomi sims; BS/Heston pricing validation
- Crank–Nicolson PDE + Feynman–Kac equality demo
- Sobol/Owen QMC, AV/CV/IS; **convergence benchmark plot**
- Malliavin Greeks vs finite-difference plot
- RMT (MP + LW) module + λ₁/IPR plots
- README with hero plots; first notebook

**Phase 2 — Physics (Week 6–10) → `v0.2.0`**
Fokker–Planck solver + 3D evolution; Ising/Potts order book + cluster updates + finite-size scaling + **phase diagram**; Hawkes; Schrödinger/OU mapping; stylized-facts scorecard.

**Phase 3 — Forecasting & econometrics (Week 10–16) → `v0.3.0`**
TimesFM wrapper + baselines + evaluation suite (CRPS/PIT/conformal); VAR/BVAR/SVAR/Kalman/GARCH; DSGE + HMC/NUTS; ESG fan charts; backtest harness with DSR/PBO.

**Phase 4 — Geometry & topology (Week 16–20) → `v0.4.0`**
Wasserstein/Sinkhorn detector; Fisher information + abstain trigger; TDA crash radar; path signatures; real-data crisis studies (2008, 2020, SVB).

**Phase 5 — Decision stack + execution (Week 20–26) → `v0.5.0`**
RHEN + ARLO integration (D0–D10): finance task suites with ground truth, evidence builder, training, calibration/conformal validation, baselines, forecast-aware pipeline, verified risk gate; HJB control; Almgren–Chriss; MFG; portfolio suite; **RQ3 & RQ4 experiments**.

**Phase 6 — Systems & verification (Week 26–32) → `v0.6.0`**
Rust LOB engine, lock-free queues, SIMD, latency benchmarks, PyO3 bindings, proptest + Z3 + fuzz.

**Phase 7 — Quantum & game theory (Week 32–40) → `v0.7.0`**
QAE, QUBO/QAOA/SQA, MPS/TT solver, EWL quantum game, quantum-probability retail model, gauge-theory FX holonomy, QFT diagrams; quantum-vs-classical convergence plot.

**Phase 8 — Automation & dashboard (Week 40–46) → `v0.8.0`**
Paper builder with number-binding, full dashboard, Bloch sphere & gauge heatmap, one-command reproducibility.

**Phase 9 — Papers & polish (Week 46–52+) → `v1.0.0`**
Write P1–P4, arXiv, Zenodo DOI, docs polish, video demo, blog posts, external review (ask a professor/practitioner to critique).

> **If time is short:** prioritize **P1 flagship slice** = {rBergomi/Heston sims, PDE/Feynman–Kac, QMC+CV benchmark, Malliavin Greeks, Ising phase transition, RMT, TimesFM evaluation with calibration, RHEN-based decision engine with abstention, paper pipeline, dashboard core}. That alone is a very strong v1.

---

## 13. Immediate next steps (what I'd do right after you approve)

1. Confirm: project name, Inky's visibility (public vs private) and that the Inky-derived files get MIT headers in AXIOM (D0); both repos confirmed yours, languages (Python + Rust OK?), and preferred dashboard stack.
2. Scaffold repo (§3) with CI, lint, types, docs, and the experiment registry.
3. Implement **Phase 1 vertical slice** in this order: GBM/Heston sims → BS/Heston closed-form validators → Crank–Nicolson + Feynman–Kac test → Sobol/Owen + CV/AV → convergence benchmark figure → Malliavin Greeks figure → RMT module → README hero.
4. Open `v0.1.0` release and iterate.

---

## 14. Key references to study/cite (starting reading list)

- **Stochastic/rough vol:** Gatheral–Jaisson–Rosenbaum *Volatility is rough*; Bayer–Friz–Gatheral *Pricing under rough volatility*; Bennedsen–Lunde–Pakkanen *Hybrid scheme for BSS processes*; El Euch–Rosenbaum (Hawkes→rough Heston).
- **MC/QMC:** Glasserman *Monte Carlo Methods in Financial Engineering*; Owen (scrambled nets); Giles (MLMC); Fournié–Lasry–Lebuchoux–Lions–Touzi (Malliavin Greeks).
- **HMC:** Neal *MCMC using Hamiltonian dynamics*; Hoffman–Gelman (NUTS); Betancourt *Conceptual intro to HMC*; Girolami–Calderhead (RMHMC).
- **Stat-phys finance:** Bouchaud–Potters; Sornette *Why stock markets crash*; Cont–Bouchaud (herding percolation); Challet–Marsili–Zhang (Minority Game); Cont (2001) *Empirical properties of asset returns*.
- **RMT:** Laloux et al.; Bun–Bouchaud–Potters *Cleaning large correlation matrices*; Ledoit–Wolf.
- **OT/Info geometry:** Peyré–Cuturi *Computational Optimal Transport*; Amari *Information Geometry*; Cuturi (Sinkhorn).
- **Game theory/MFG:** Kyle (1985); Glosten–Milgrom; Lasry–Lions; Cardaliaguet–Lehalle; Cartea–Jaimungal–Penalva *Algorithmic and High-Frequency Trading*.
- **Execution:** Almgren–Chriss (2000); Obizhaeva–Wang; Bouchaud et al. *Trades, Quotes and Prices*.
- **TDA/Signatures:** Gidea–Katz (2018); Lyons (rough paths); Chevyrev–Kormilitzin *Primer on signature method*; Kidger *signatory*.
- **Quantum:** Rebentrost–Gupt–Bromley (QAE pricing); Stamatopoulos et al. *Option pricing using quantum computers*; Eisert–Wilkens–Lewenstein; Enk–Pike; Busemeyer–Bruza; Ilinski *Physics of Finance*; Farhi et al. (QAOA); Orús (tensor networks); Oseledets (TT).
- **Econometrics/macro:** Hamilton; Lütkepohl; Kilian–Lütkepohl *Structural VARs*; Herbst–Schorfheide *Bayesian Estimation of DSGE*; Smets–Wouters; Gertler–Karadi; Jordà; Stock–Watson.
- **Forecast evaluation:** Gneiting–Raftery (scoring rules); Diebold–Mariano; Hansen–Lunde–Nason (MCS); Angelopoulos–Bates (conformal).
- **Backtest hygiene:** López de Prado *Advances in Financial ML*; Bailey–López de Prado (DSR, PBO).
- **TimesFM:** Das et al. (ICML 2024) *A decoder-only foundation model for time-series forecasting* + official `google-research/timesfm` repo (verify latest version).

---

## 15. Definition of "done" for every module (checklist template)

- [ ] Derivation page in docs (LaTeX)
- [ ] Clean, typed implementation with docstrings
- [ ] Unit tests (closed form / identity) + property tests
- [ ] Cross-check vs independent library or known paper numbers
- [ ] Benchmark (accuracy and speed) committed as JSON
- [ ] One publication-quality figure
- [ ] One "finding" paragraph (including limitations)
- [ ] Config + experiment registered; one-command reproducibility
- [ ] Notebook + dashboard hook

---

# APPENDIX A — Original request (verbatim)

> gime idea to make a project that i can post on github. it should be related to heavy quant, economics, econometrics, macro, micro economics, maths (super heavy), physics, probability ,statistics, time series forecasting, heavy simulations, algorithms ,game theory, (and other related things to game theory),vectors, matrices ,predictions, heavy and niche financial tools and financial prediction tools, charts, graphs and other, ability to get predictions and able to write papers thru it. and also should be able to include the google times FM (preidction model) into it. JEV like custom made decision model.
> Something that combines:
>
> * Quantitative finance and mathematical modelling.
> * Advanced econometrics and macroeconomic research.
> * Statistical learning and probabilistic forecasting.
> * Physics-inspired simulations and computational mathematics.
> * Algorithmic trading and portfolio construction.
> * Economic scenario generation and decision theory.
> * Automated research, paper writing and reproducibility.
>
> Advanced Physics & Stochastic Calculus Engine
>
> * Quantum & Path-Integral Finance (Feynman-Kac Formulation): Model option pricing and transition densities using Feynman path integrals and the Feynman-Kac theorem, linking partial differential equations (Black-Scholes-Merton / Dupire local volatility) directly to expectations over stochastic paths.
> * Statistical Mechanics of Order Books (Ising & Potts Models): Treat liquidity providers and aggressive takers as interacting spins on a lattice. Introduce a "market temperature" parameter (T) tied to macroeconomic uncertainty; when T crosses a critical threshold (\(T_{c}\)), your simulation demonstrates spontaneous symmetry breaking—manifesting as a flash crash or liquidity evaporation.
> * Fokker-Planck & Master Equations: Solve the Fokker-Planck partial differential equation numerically (using finite-difference Crank-Nicolson schemes) to track the exact time-evolution of the probability density function of asset returns and trader wealth distributions.
> * Fractional Brownian Motion & Rough Volatility: Replace standard Brownian motion with fractional Brownian motion (fBm) (H < 0.5, Hurst exponent around 0.1) to build a Rough Bergomi model. This captures the physical "roughness" of real-world volatility paths that classical models miss.
>
> 2. High-Performance Monte Carlo & Variance Reduction Suite
> Standard Monte Carlo converges slowly at \(\mathcal{O}(N^{-1/2})\). Impress quant interviewers by implementing mathematically sophisticated acceleration and variance reduction techniques:
>
> * Quasi-Monte Carlo (QMC) with Sobol Sequences: Replace pseudo-random numbers with low-discrepancy Sobol and Halton sequences scrambled via Owen scrambling, improving convergence rates toward \(\mathcal{O}(N^{-1})\).
> * Malliavin Calculus for "Greeks" Estimation: Implement Malliavin integration by parts inside your Monte Carlo engine to compute smooth sensitivities (Delta, Gamma, Vega) for discontinuous payoffs (like digital or barrier options) without noisy finite-difference bumping.
> * Variance Reduction Stack: Combine Antithetic Variates, Control Variates (using closed-form geometric Asian or Heston prices as controls), and Importance Sampling (via Girsanov's theorem measure changes) to price deep out-of-the-money tail events with 100x fewer simulations.
> * Hamiltonian Monte Carlo (HMC) & No-U-Turn Sampler (NUTS): Use physics-inspired Hamiltonian dynamics (simulating potential and kinetic energy trajectories via leapfrog integrators) for Bayesian parameter estimation of your SVAR and DSGE macroeconomic models.
>
> 3. How Physics Connects to TimesFM & Your Jev Decision Model
> Show Code
> Download diagram SVG
>
> * Physics-Informed Training Data: Use your Ising phase-transition and Rough Bergomi Monte Carlo engine to simulate millions of rare "black swan" trajectories that do not exist in historical datasets, using them to stress-test TimesFM 3.0 and train your Jev-style decision classifier on extreme tail risks.
> * Hamilton-Jacobi-Bellman (HJB) Optimal Control: Frame your Jev decision model's downstream execution as solving a continuous-time HJB stochastic control equation, balancing inventory risk penalties against expected alpha.
>
> 4. Visual Physics & Quant Plots to Include in Your Repo & Paper
>
> * 3D Probability Density Evolution: Surface plots showing the Fokker-Planck probability density spreading and bifurcating during a simulated macro rate shock.
> * Phase Transition Diagram: A bifurcation plot of order book liquidity vs. market temperature (T), pinpointing the exact critical exponent where market-making breaks down.
> * Monte Carlo Convergence Benchmark: A log-log plot comparing standard Pseudo-Random MC vs. Sobol QMC + Control Variates error decay.
> * Malliavin vs. Finite-Difference Greeks: Side-by-side variance comparison plots showing smooth Malliavin Delta/Gamma curves across discontinuous barrier strikes.
>
> Information Geometry, Optimal Transport, Random Matrix Theory, and Game-Theoretic Microstructure.Random Matrix Theory (RMT) & Free Probability
>
> * Marchenko-Pastur Denoising: Large financial covariance matrices suffer from severe estimation noise. Apply Random Matrix Theory to separate genuine economic correlation modes from pure Wishart random noise using the Marchenko-Pastur eigenvalue distribution and Ledoit-Wolf shrinkage.
> * Eigenmode Phase Transitions: Track the largest eigenvalue (the "market mode") and inverse participation ratios across time. Show visually how portfolio diversification collapses during macro liquidity crunches as all correlations converge toward one.
>
> 2. Optimal Transport & Information Geometry
>
> * Wasserstein Distance Regime Detection: Measure structural shifts between TimesFM 3.0's predicted return distributions and empirical order-book distributions using 1D and 2D Wasserstein (Earth Mover's) distances (solved via Sinkhorn-Knopp algorithms).
> * Fisher Information Metric (FIM): Treat your parametric econometric and volatility models as a statistical manifold. Compute the Fisher Information Matrix to measure the local curvature (sensitivity) of market regimes, triggering an automatic Abstain signal in your Jev decision model when parameter sensitivity spikes.
>
> 3. Mean Field Games (MFG) & Algorithmic Microstructure
>
> * Coupled HJB–Fokker-Planck System: Model thousands of competing high-frequency traders as a Mean Field Game, coupling a backward Hamilton-Jacobi-Bellman (HJB) equation (individual optimal execution) with a forward Fokker-Planck equation (collective order-flow density).
> * Almgren-Chriss Optimal Execution: Build an execution engine that splits large institutional parent orders across time and venues by minimizing expected implementation shortfall plus variance, calibrated to your simulated order-book resilience.
>
> 4. Topological Data Analysis (TDA) & Rough Path Theory
>
> * Persistent Homology of Market Crashes: Use Topological Data Analysis (Vietoris-Rips filtrations and persistence diagrams) on multi-asset point clouds to detect rising topological loops (H₁ homology features) that historically precede systemic crashes before traditional volatility indices (like the VIX) react.
> * Path Signatures (Rough Path Theory): Extract Chen-Fliess iterated-integral path signatures from high-frequency tick trajectories and feed them as compact, scale-invariant feature vectors directly into your Jev System-1 classifier.
>
> 5. Hardware-Level Systems Engineering & Formal Verification
>
> * Lock-Free Ring Buffers & SIMD: Write the core Limit Order Book matching engine in Rust or C++20 using lock-free SPSC/MPMC queues, cache-line alignment (alignas(64)), and SIMD intrinsics, benchmarking nanosecond-level tick-to-trade latency distributions.
> * Formal Property-Based & Symbolic Verification: Use Z3 SMT solvers or property-based fuzzing (proptest / Hypothesis) to mathematically prove that your matching engine and risk gate never violate invariants (e.g., crossed books, negative cash balances, or exceeded Value-at-Risk limits) under any adversarial input.
>
> 1. Quantum Computing & Quantum-Inspired Algorithms
>
> * Quantum Amplitude Estimation (QAE) for Option Pricing: Implement a quantum circuit simulator (using Qiskit or PennyLane) that prices European and barrier options via Quantum Amplitude Estimation, demonstrating the theoretical quadratic speedup—\(\mathcal{O}(1/\epsilon)\) vs. classical Monte Carlo's \(\mathcal{O}(1/\epsilon^2)\)—and comparing simulated quantum shot noise against your Sobol QMC engine.
> * Quantum Annealing / QUBO Portfolio Optimization: Formulate discrete portfolio selection, index tracking, and optimal trade scheduling as a Quadratic Unconstrained Binary Optimization (QUBO) problem. Solve it using Simulated Quantum Annealing (Path-Integral Monte Carlo) and QAOA (Quantum Approximate Optimization Algorithm) to find global optima across non-convex transaction cost landscapes.
> * Tensor Networks (MPS & PEPS) for High-Dimensional PDEs: Borrow Matrix Product States (MPS) from quantum many-body physics to compress and solve high-dimensional Fokker-Planck and HJB equations across dozens of correlated assets without suffering from the "curse of dimensionality."
>
> 2. Quantum Economics & Quantum Game Theory
>
> * Quantum Prisoner's Dilemma in Market Making: Model competing high-frequency market makers using Eisert-Wilkens-Lewenstein (EWL) quantum game theory. Show how entangled quoting strategies resolve classical liquidity gridlocks and prevent predatory "quote stuffing" Nash equilibria.
> * Quantum Probability & Cognitive Biases (Behavioral Micro-Economics): Classical probability obeys the Law of Total Probability, which real human traders violate (e.g., the Ellsberg Paradox and order effects). Model boundedly rational retail order flow using Hilbert-space quantum probability amplitudes and interference terms, explaining sudden unexplained surges in retail volume around macro announcements.
>
> 3. Quantum Field Theory (QFT) & Gauge Theory in Finance
>
> * Financial Gauge Theory (Ilinski's Arbitrage Geometry): Treat currency exchange rates, asset prices, and discount factors as a fiber bundle with a gauge connection, where gauge curvature equals pure statistical arbitrage opportunities. Compute parallel transport loops across multi-currency order books to detect triangular arbitrage as non-zero holonomy.
> * Propagators & Feynman Diagrams for Order Flow: Expand non-linear Hawkes process interactions and price-impact cascades using perturbative Quantum Field Theory, drawing explicit Feynman diagrams to compute higher-order loop corrections to market impact and volatility clustering.
> * Quantum Harmonic Oscillator & Schrödinger Potential Wells: Map mean-reverting interest rates (Vasicek/CIR models) and currency target zones (like central bank exchange-rate bands) onto the time-independent Schrödinger equation, solving for quantized energy eigenvalues that correspond to stationary probability modes.
>
> 4. Visual & Interactive Quantum Additions for Your Dashboard
>
> * Bloch Sphere & Entanglement Visualizer: An interactive widget showing how market-maker strategies move from classical Nash equilibria to entangled Pareto-optimal liquidity provision.
> * Gauge Curvature Arbitrage Heatmap: A live geometric network graph highlighting non-zero curvature loops across simulated FX and bond pairs.
> * Quantum vs. Classical Convergence Plot: A benchmark chart comparing error scaling across Pseudo-Random MC, Sobol QMC, Tensor Network MPS, and Quantum Amplitude Estimation (QAE).
>
> add much more that i dint tell but related and give a very indetailed plan.
> Companies like JANE STREET and CITADEL should be like WOW OMG HOW DID THIS GUY DO IT ITS AMAZING AF. and (im applying to stockholm school of economics bachelors) they alos hould be like OMG WOW HOWWWW????
>
>
> first make a indetail plan. in a plan.md also include this full request in it

---

# APPENDIX B — Assumptions & open questions

1. **Decision maker** = RHEN + ARLO; you stated you own both repos and the GitHub account (I cannot verify that independently). Remaining choice: should Inky itself stay proprietary/private while AXIOM carries MIT copies of the reused files, and should Inky's visibility be changed (it was publicly readable)? TypeSafe's hosted JEV is an optional external baseline only.
2. **TimesFM 3.0** is the current release; pin PyPI version + HF commit at build. Re-check for newer releases at build time.
3. **Languages**: Python (research) + Rust (engine). C++20 acceptable if preferred.
4. **Compute**: laptop-CPU-first; GPU (Colab/Kaggle) only for heavy TimesFM sweeps/neural PDE.
5. **Licensing**: our code MIT/Apache-2.0; paper CC-BY; data per source ToS; TimesFM weights under Google's non-commercial licence (not redistributed).
6. **Timeline**: v0.1 in ~4–6 weeks; v1.0 in ~12 months part-time; cut scope per §12 "If time is short".

---

# APPENDIX C — External facts verified for this plan (retrieved 2026-11-19)

Read from the sources below by fetching the pages. Anything not listed here is **UNVERIFIED** and must be checked before it appears in the repo (rule R8).

**TimesFM 3.0** — sources: github.com/google-research/timesfm (README), huggingface.co/google/timesfm-3.0-pytorch (model card), pypi.org/project/timesfm/
- Repo id `google/timesfm-3.0-pytorch`; PyPI `timesfm` 3.0.0 (Aug 28 2026), 3.0.1 (Sep 2), 3.0.2 (Sep 9); Python ≥ 3.10; install `pip install timesfm[torch]` (or `[mlx]`).
- ~0.3B parameters (model card; the MLX text says 330M); context patch 32, output patch 64; 20 layers, model dim 1280, 16 heads; architecture "Stacked Mixing Transformer with Variate Attention and CPM Iterative RevIN".
- Outputs point forecast (median) + 9 quantiles (0.1–0.9). Global context cap 15,360. Native multivariate and past-only / past-future covariates.
- Licence: code Apache-2.0; **3.0 weights under `timesfm-non-commercial-license-v1.0`, non-commercial, non-production only**; commercial use only via authorised Google Cloud services (e.g. BigQuery ML). Repo states it is not an officially supported Google product.
- Fine-tuning: README references a LoRA/PEFT *example* directory; contents **not read**, applicability to 3.0 **UNVERIFIED**.
- **UNVERIFIED / inconsistent in docs:** exact PyTorch class name (`TimesFM3Evaluator` vs `TimesFM3Forecaster`), maximum horizon, minimum context, GPU memory needs, CPU speed.
- Pretraining data per card: GiftEvalPretrain (fev-bench overlaps excluded), Wikipedia Pageviews (cutoff Nov 2023), Google Trends top queries (cutoff end 2022), synthetic/augmented data. *Implication: evaluate on data after those cutoffs or on series outside those sets, and report possible leakage.*

**RHEN (`github.com/Kivitas/RHEN`)** — source: the repository itself, cloned 2026-11-19; HEAD commit `db66a9d30a80bdf1a9f5823908bca66d30d2432f` (2026-11-09, "fix: refuse legacy RNG layout unless allow_unsafe_legacy_rng=True").
- Read: `README.md`, `pyproject.toml`, `LICENSE` (MIT, "RHEN Contributors"), `CHANGELOG.md` (head), `benchmarks/banking77/README.md`, `rhen/forecasting.py` (TimesFM adapter and metrics), `rhen/research/tasks.py` and `rhen/research/data.py` (head), `configs/*.json`, `cli/train.py` (head), `examples/08_forecast_aware_decisions.py` (head). Listed but **not read in full**: `rhen/rhen.py`, `rhen/model.py`, `rhen/decision_pipeline.py` (method names only), `rhen/rhen_verify.py`, `rhen/agent_tools.py`, the other examples and test files.
- `pyproject.toml`: version 1.0.0, Python ≥ 3.10, deps `torch>=2.0`, `transformers>=4.40,<6`, `numpy>=1.24`; optional extra `forecast` = `timesfm[torch]>=3.0.2,<4`; classifier says "Development Status :: 4 - Beta" while the README says "alpha-quality research code" (inconsistent; we treat it as alpha).
- Trainable primitives in the JSONL data path: `noul`, `choice`, `score`, `multichoice` (per `rhen/research/data.py`); whether `range`/`extract`/`cascade` are trainable through that path is **UNVERIFIED**.
- Ran (clean venv, Python 3.13.18, torch 2.15.0+cpu, numpy 2.5.5, transformers 5.23.0): `pytest tests/test_forecast_integration.py tests/test_rhen_system_one.py tests/test_benchmark_banking77.py` → **79 passed, 1 skipped, 5 deselected, 13.7 s**. The real-TimesFM test is gated behind `RHEN_TIMESFM_RUN_REAL=1` and was not run.
- **Not run by me / UNVERIFIED:** training, any accuracy, calibration or conformal coverage, any latency, examples 01–08, the Banking77 benchmark reproduction, GPU behaviour, whether the TimesFM adapter works end-to-end with real weights.
- Statements about RHEN performance in its README (<15 ms GPU, <50 ms CPU, <0.1 ms Merkle proofs, hierarchical-router savings) are its own design targets and are **UNVERIFIED**.

**ARLO / Inky (`github.com/Kivitas/inky`)** — source: the repository itself, cloned 2026-11-19; HEAD `8b43285a6b4409ed2360ddf49b7a1b5638ccd8f5` (2026-11-18, "Add changes.md summarizing all architecture, reasoning, style, JEPA, PKM, GRPO, and audit upgrades").
- Read: `inky/arlo.py` (full), `inky/decision.py` (full), `README.md` (first 260 lines), `docs/critique/arlo_metrics.md` (full), `LICENSE`, `pyproject.toml`, `inky/config.py` (Arlo fields only), `docs/critique/STATUS.md` (head), grep hits in `changes.md`/`PLAN.md`. **Not read:** `inky/modeling.py` (where `decide_*` and the hidden-state hook live), `jepa.py`, `grpo.py`, `memory_bank.py`, `train.py`, the rest of the README and the tests.
- **Licence (owner confirmed by the user in chat; not independently verifiable):** "Copyright (c) 2026 <personal name of the owner>. All rights reserved… No licence or right is granted… to use, copy, modify, merge, publish, distribute, sublicense, sell, host, or create derivative works… without the prior written permission of the copyright holder." `pyproject.toml`: "License :: Other/Proprietary License", "Private :: Do Not Upload". README: "This is a private repository". Yet `add_repo` reported it public and it cloned anonymously.
- Arlo facts: defaults `enable_arlo=False`, `arlo_slots=8`, `arlo_dim=128`, `arlo_heads=4`, `arlo_pointer_rank=64`, `arlo_refine_steps=2`; Choice and Noul only; trains only Arlo parameters with the rest frozen (`train_arlo`, AdamW, cross-entropy / BCE); "Decision engine… 0.40 M" parameters in Inky's parameter table (width 384).
- Critique status for Arlo (`arlo_metrics.md`, checked by its author against an older commit `f7299ea`): 10 FIXED, 2 OPEN (ARLO-02, ARLO-03).
- **Run by me after the owner confirmed ownership:** 59 tests (Arlo decision, training, fixes, metrics) passed in 6.9 s. A first attempt, before ownership was stated, was blocked and not retried until then. Inky's full claim of "834 collected and 834 passed" remains **UNVERIFIED by me** (other test files not run). Inky README: "no training corpus, no trained weights, no baseline comparison, and no measured quality".
- Whether Arlo's head can read TimesFM 3.0 internal states is **UNVERIFIED** (the TimesFM docs I read don't mention exposing hidden states); B1 is a research question, B2/B3 are the dependable paths.

**TypeSafe JEV — optional external baseline only (not a dependency)** — sources: docs.typesafe.ai (introduction, quickstart, primitives/choice, score, noul, confidence, api/system-one, api/errors, model-jaggedness, models)
- Endpoint `POST https://api.typesafe.ai/v1/systemone`; models list `GET https://api.typesafe.ai/v1/models`; OpenAPI at `https://api.typesafe.ai/openapi.json`; Bearer auth; console keys.
- Request/response fields, question types, probability semantics, limits, error codes (400, 401, 413, 415, 422, 429, 529), retry guidance, price and aliases as stated in §4.11.
- Jev 1.14 "available from October 14, 2026"; `jev-latest` → `jev-1.14.0`; not trained on customer requests per the models page.
- **UNVERIFIED / not read:** numeric rate limits (console only), latency numbers (not published), data-retention terms and DPA (Legal page not read), SDK signatures and retry defaults (SDK pages not read), and the docs show two inconsistent Python call styles (keyword `system_one(state=..., questions=...)` vs positional); Score level count (schema max 10 vs "at least two").
- Third-party commentary (launch coverage, GitHub community repos, arXiv 2609.26758) was seen only as search-result snippets and is **not** relied on.

*Recheck all of the above on the day the integration is written; vendors change details quickly.*


---

# ADDENDUM (2026-11-24): app data policy

The dashboard/app must show **no phantom or made-up data**. Data enters only from (a) a provider API with the user's own key, or
(b) a file the user uploads for analysis. Empty state by default; no bundled samples, placeholders, fallbacks or simulated series
presented as data. Simulations (if kept) are an explicit opt-in, watermarked lab, never mixed with real data. See
`docs/APP_DATA_POLICY.md` for the rules and the tests that enforce them. This supersedes any plan text that implies demo or
pre-loaded data in the app.
