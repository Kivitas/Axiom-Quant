# Limitations (read before citing anything)

1. **Synthetic data only.** Every result in v0.1 comes from simulators. No empirical claims about markets are made. Real-data studies (crisis eigenmodes, real order books, macro series) are planned and not implemented.
2. **Malliavin Greeks.** In single-asset Black-Scholes the Malliavin integration-by-parts weights coincide with likelihood-ratio weights. Weights for local-volatility or stochastic-volatility models are **not** implemented. The benchmark shows the estimators win for digital delta and gamma but **not for vega at large bumps** and **not for a barrier option as the number of monitoring dates grows** (variance of the first-step weight grows roughly like the number of dates).
3. **Scrambling.** The QMC scrambler is Burley's hash-based approximation to Owen scrambling, not a table of independent random permutations. Its net structure and unbiasedness are tested, but it is not proven equivalent to Owen scrambling. Halton sequences are not implemented.
4. **Variance ratios are at equal sample count, not equal CPU time.** QMC and bridge construction cost more per sample.
5. **Control-variate coefficient** is fitted on the same sample, adding an O(1/N) bias (negligible at the sizes used).
6. **PDE.** Constant or local-volatility Black-Scholes only; no Dupire calibration; Dirichlet boundaries from call asymptotics.
7. **Heston Monte Carlo** uses full-truncation Euler, which has O(dt) bias. Agreement with the characteristic-function price is checked within statistical error plus an explicit allowance.
8. **Rough Bergomi.** The Volterra process is sampled exactly on the grid by Cholesky (O(n^3), practical up to a few hundred steps); the spot uses a left-point Euler step. No calibration to market smiles is implemented.
9. **RMT portfolio test** uses a one-factor synthetic world with known covariance; improvements shown there do not transfer automatically to real returns.
10. **Not financial advice.** This is research and education code.
