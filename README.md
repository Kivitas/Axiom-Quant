# AXIOM

**A reproducible, physics-informed quantitative research platform.** Stochastic calculus, PDEs, quasi-Monte Carlo, Malliavin/likelihood-ratio Greeks, random matrix theory and rough volatility, each validated against a known answer and benchmarked with its failures reported.

> **Status: v0.1 (Phase 1 of a staged plan).** Everything in this release runs on **simulated data**. Nothing here is a statement about real markets, and nothing here is financial advice. See [LIMITATIONS.md](LIMITATIONS.md) and the full [roadmap](docs/PLAN.md).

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
| Provenance | run registry, `synthetic` flag, code version in every record and figure | tests; figures are built only from recorded JSON |

**Results** (figures and tables, generated from recorded runs): [docs/RESULTS.md](docs/RESULTS.md)

![MC convergence](docs/figures/mc_convergence.png)

## Not implemented yet (see the roadmap)

Ising/Potts order-book phase transitions, Fokker-Planck solver, HMC/NUTS, DSGE/SVAR, TimesFM forecasting, the RHEN + Arlo decision engine, Wasserstein/Fisher-information regime detection, TDA, path signatures, the Rust matching engine, quantum algorithms (QAE/QAOA), game theory, and the automated paper builder. These are planned, not claimed. Halton sequences and Dupire local-vol calibration are also not in this release.

## Quickstart

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
make test         # unit and statistical tests
make reproduce    # re-run all benchmarks, rebuild figures and docs/RESULTS.md
```

## Design rules (enforced by tests where possible)

1. **No fabricated data.** Simulator output is flagged `synthetic=True` in the run record and in every figure footer.
2. **No hand-typed results.** Figures and `docs/RESULTS.md` are generated from `benchmarks/results/*.json`.
3. **Validate against a known answer** (closed form, convergence order, independent implementation) before benchmarking.
4. **Report failures.** Where a method does not win, the benchmark says so.

## Layout

```
axiom/
  core/        provenance, run registry, seeded RNG
  pricing/     Black-Scholes, Asian references
  stochastic/  Heston, rough Bergomi
  pde/         Crank-Nicolson solver
  mc/          QMC (Sobol + scrambling + Brownian bridge), Greeks
  rmt/         random matrix theory
  viz/         figures from recorded results only
benchmarks/    run_all.py and recorded results (JSON)
scripts/       build_report.py
tests/         pytest suite
docs/          PLAN.md (full roadmap), RESULTS.md, figures
```

## License

MIT (see [LICENSE](LICENSE)).
