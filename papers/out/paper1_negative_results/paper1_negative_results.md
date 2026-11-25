# Negative results in market prediction: early-warning signals, decision engines and portfolio construction versus simple baselines

*AXIOM project (generated; number-bound to recorded runs)*

## Abstract

We test several families of ideas against simple baselines on public US equity data from 1926-07-01 to
2026-09-30: (i) crash early-warning statistics built from random-matrix, topological,
optimal-transport and Fisher-information ideas; (ii) a calibrated, abstaining decision-engine pipeline paper-traded
against buy-and-hold and trailing-volatility targeting; and (iii) covariance-based portfolio optimisers against equal
weighting. Of 6 eigenvalue/diversification statistics, 0 had a bootstrap interval lying wholly above chance (0.5); the best of them (ar_250) reached AUC 0.497 against 0.568 for the best trailing-volatility baseline. Of 10 engine and policy variants, 0 had a paired Sharpe-difference interval above zero against buy-and-hold and 0 against trailing-volatility targeting. Of 23 optimisers compared with equal weighting, 10 had a paired bootstrap interval for the Sharpe difference above zero, 6 of them also after Holm correction, and 0 kept an active-return deflated Sharpe above 0.95 once the number of candidates tried was charged.
No paired AUC comparison of an early-warning statistic with trailing volatility had an interval excluding zero.
The paper reports what did and did not clear its bar, with the numbers that show it; it is not a recommendation of any
strategy.

## Scope and honesty rules

Every number in this paper is read from a recorded run of the AXIOM code base; the build fails if prose contains a
hand-typed number, if a record is missing, stale or a smoke run, or if a placeholder does not resolve. Prose that rests on
literature rather than on a computation carries an UNVERIFIED marker and no citation, because no literature claim could be
verified in the environment that produced this paper. The data are public daily return series of US stock portfolios
(pinned by hash in the repository); nothing here is simulated in this paper, but the study is one market, one sample, and
a small number of independent crises. See the Limitations section before citing anything.

## Early-warning signals versus trailing volatility

The idea under test is that statistics of the cross-section of returns (eigenvalue concentration, absorption ratio),
of persistent-homology landscapes, of Wasserstein distances between return distributions, or of Fisher-information spikes
rise before large drawdowns, earlier or better than realised volatility does. That such signals work is
a common claim in the early-warning literature **[UNVERIFIED]** and is the hypothesis, not a finding here.

**Design.**  Scores use data through the evaluation day only; labels look at the next
60 trading days; ranks and fits use the past only. The random-matrix study
covers 26338 trading days with 31 drawdown
episodes of at least the first threshold; the number of statistic and window specifications scored was
106 for that record and 48 for the topological one, and no
multiplicity correction is applied, so a nominally positive cell must be read as suggestive at most.


**Table 1.** Out-of-sample AUC for the label first -10% breach of the cumulative market return (Mkt-RF+RF) in (t, t+60] (higher score means higher risk, fixed a priori). Intervals are moving-block bootstrap intervals from the records.

| statistic | family | AUC | interval low | interval high |
|---|---|---|---|---|
| rv21: trailing volatility, short window | random-matrix panel | 0.568 | 0.494 | 0.643 |
| rv63: trailing volatility, medium window | random-matrix panel | 0.531 | 0.442 | 0.625 |
| rv250: trailing volatility, long window | random-matrix panel | 0.539 | 0.460 | 0.645 |
| mean_corr_63: mean pairwise correlation | random-matrix panel | 0.459 | 0.364 | 0.551 |
| share1_63: first-eigenvalue share | random-matrix panel | 0.459 | 0.367 | 0.551 |
| ar_63: absorption ratio | random-matrix panel | 0.481 | 0.397 | 0.574 |
| W1: Wasserstein statistic | optimal transport | 0.580 | 0.505 | 0.655 |
| rv21 on the Wasserstein sample | baseline | 0.556 | 0.460 | 0.638 |

*Samples differ between the random-matrix rows (from 1950-01-04) and the Wasserstein rows; compare within a sample only.*


Of 6 eigenvalue/diversification statistics, 0 had a bootstrap interval lying wholly above chance (0.5); the best of them (ar_250) reached AUC 0.497 against 0.568 for the best trailing-volatility baseline.


![Figure 1](../../../docs/figures/rmtr_roc.png)

**Figure 1.** ROC curves of the eigenvalue statistics and volatility baselines for the drawdown label over the next 60 trading days (sample 1926-07-01 to 2026-09-30). *Source: record rmtr_real_crisis_25, run 4b867598c221, code 1f864fc2f3; real pinned public data; figure file rmtr_roc.png carries its own provenance footer.*


**Optimal transport.**  The Wasserstein statistic W1 had AUC 0.580
against 0.556 for short-window volatility on the same sample; the paired
difference was 0.024 with a bootstrap interval from
-0.030 to
0.082.
The interval includes zero, so this study cannot distinguish the statistic from trailing volatility.


![Figure 2](../../../docs/figures/wass_event_study_auc.png)

**Figure 2.** Wasserstein-distance statistic versus volatility baselines, event study and AUC. *Source: record wass_real_market, run 41c9099cd8ad, code 1f864fc2f3; real pinned public data; figure file wass_event_study_auc.png carries its own provenance footer.*


**Topology.**  Table 2 asks whether adding a persistent-homology feature improves out-of-sample AUC over a
volatility baseline, against a permutation null.
For the first specification the gain was not distinguishable from the permutation null.


**Table 2.** Does a persistent-homology feature add out-of-sample AUC over a volatility baseline? Permutation test of the gain.

| specification | baseline AUC | AUC with topology | gain | permutation p |
|---|---|---|---|---|
| landscape L1 norm, volatility baseline | 0.591 | 0.589 | -0.002 | 0.21 |
| landscape L1 norm, volatility plus eigenvalue baseline | 0.578 | 0.577 | -0.001 | 0.28 |


**Fisher information.**  The Fisher-based trigger was compared with volatility through partial correlations of
its score with forward drawdown, controlling for trailing volatility. For the first trigger variant the partial
correlation was 0.055 (interval
0.018 to
0.106) and for the second it was
-0.059 (interval
-0.104 to
-0.008).
Both variants have partial correlations of opposite sign with intervals excluding zero, which is not a consistent
early-warning signal: one variant points the wrong way.
The trigger fired on about 11.0% of days
(first variant), far from a rare-event alarm.

**Reading the early-warning evidence.**
No statistic beats trailing volatility on a paired AUC comparison with an interval excluding zero. One Fisher-trigger
variant does show a small positive partial correlation with forward drawdown given volatility
while the other variant's is negative; with this many specifications tried, that is at most suggestive.

## A decision-engine pipeline versus simple baselines

A typed-task decision engine produces calibrated probabilities, conformal sets and an abstain option; a policy turns them
into an exposure between cash and fully invested, which is paper-traded daily over 2430
days (2026-09-02 is the last day) with decisions every
3 days. 12 strategy variants were tried and
the count is reported; the probability of backtest overfitting over those variants was
0.45.


**Table 3.** Paper-trading comparison of decision-engine strategies with buy-and-hold and trailing-volatility targeting (net of the primary cost assumption).

| strategy | Sharpe | interval low | interval high | max drawdown | mean exposure |
|---|---|---|---|---|---|
| buy and hold | 0.71 | 0.15 | 1.36 | 34.2% | 100% |
| trailing-volatility targeting | 0.73 | 0.13 | 1.36 | 22.3% | 91% |
| engine, task r1 | 0.54 | -0.08 | 1.15 | 13.6% | 64% |
| engine, task r4 | 0.53 | -0.05 | 1.06 | 12.3% | 40% |
| engine r1 with abstention and fallback exposure | 0.78 | 0.18 | 1.41 | 14.9% | 65% |
| combined with abstention and fallback exposure | 0.48 | -0.11 | 1.10 | 10.5% | 41% |

*Intervals are bootstrap intervals; every paired interval against the baselines is in the text.*



**Table 4.** Paired Sharpe-difference intervals of selected strategies against both baselines.

| strategy | versus | Sharpe difference | interval low | interval high |
|---|---|---|---|---|
| engine, task r1 | buy and hold | -0.17 | -0.68 | 0.33 |
| engine, task r4 | buy and hold | -0.18 | -0.72 | 0.29 |
| engine r1 with abstention and fallback exposure | buy and hold | 0.07 | -0.31 | 0.45 |
| engine, task r1 | trailing-volatility targeting | -0.19 | -0.62 | 0.24 |
| engine, task r4 | trailing-volatility targeting | -0.20 | -0.68 | 0.26 |
| engine r1 with abstention and fallback exposure | trailing-volatility targeting | 0.05 | -0.25 | 0.35 |


Of 10 engine and policy variants, 0 had a paired Sharpe-difference interval above zero against buy-and-hold and 0 against trailing-volatility targeting.
The engine strategies run at lower average exposure than trailing-volatility targeting (for example
64% against
91%), so smaller drawdowns may mostly reflect lower exposure rather than timing.
The primary engine strategy had a lower Sharpe ratio than trailing-volatility targeting.


![Figure 3](../../../docs/figures/dpipe_sharpe.png)

**Figure 3.** Sharpe ratios of the decision-engine strategies and the baselines in the paper-trading window. *Source: record decision_pipeline_backtest, run 27d91d42a601, code 6c0c7b01e9; real pinned public data; figure file dpipe_sharpe.png carries its own provenance footer.*


## Portfolio construction versus equal weighting

Optimisers (minimum variance, risk parity, hierarchical risk parity, maximum Sharpe and others, with shrunk or sample
covariances) were compared out of sample on monthly rebalances (1183 rebalance dates) of
25 value-weighted portfolios, with proportional costs and no market impact. 23
candidate optimisers were tried; the selected best by net Sharpe was minvar_ls_lw, and
the probability of backtest overfitting across candidates was 0.14.


**Table 5.** Out-of-sample Sharpe ratios (annualised, net of the primary cost assumption) of selected optimisers against equal weighting, with paired tests and the selection-adjusted deflated Sharpe ratio on active returns.

| portfolio | Sharpe | interval low | interval high | paired diff interval low | Holm p | active DSR |
|---|---|---|---|---|---|---|
| equal weighting | 0.50 | 0.25 | 0.75 | - | - | - |
| hierarchical risk parity | 0.53 | 0.28 | 0.78 | 0.011 | 0.021 | 0.00029 |
| risk parity | 0.52 | 0.27 | 0.77 | 0.010 | 0.00054 | 0.0018 |
| minimum variance, long-only | 0.61 | 0.34 | 0.88 | 0.026 | 0.089 | 6.7e-5 |
| minimum variance, long-short | 0.81 | 0.50 | 1.14 | 0.098 | 0.025 | 4.2e-10 |
| maximum Sharpe, long-only | 0.53 | 0.30 | 0.77 | -0.085 | 1.0 | 0.020 |
| volatility-targeted equal weight | 0.54 | 0.26 | 0.81 | -0.079 | 1.0 | 7.4e-12 |


Of 23 optimisers compared with equal weighting, 10 had a paired bootstrap interval for the Sharpe difference above zero, 6 of them also after Holm correction, and 0 kept an active-return deflated Sharpe above 0.95 once the number of candidates tried was charged.
The best candidate beats equal weighting in the paired test, but its active-return deflated Sharpe, which charges the number
of candidates tried, is 4.2e-10: the pairwise win is
not evidence that a selected optimiser would have beaten equal weighting in advance.
The plain deflated Sharpe tests only whether Sharpe exceeds zero; over a century of data every strategy including equal
weighting passes it (equal-weight Sharpe 0.50), which is why the active-return version is reported.


![Figure 4](../../../docs/figures/p5pf_sharpe_dsr_25.png)

**Figure 4.** Sharpe ratios and deflated Sharpe ratios of the portfolio optimisers (25 size/value portfolios). *Source: record p5pf_real_oos_25, run ab6f00e2b278, code 05b0d41d3e; real pinned public data; figure file p5pf_sharpe_dsr_25.png carries its own provenance footer.*


## Limitations

- One market and a few clusters of crises: the drawdown episodes concentrate in a handful of periods, so effective
sample size is far below the day count. Intervals that exclude or include zero are statements about this sample.

- Specification counts are large (see above) and no multiplicity correction is applied to the early-warning tables.

- The decision-engine study covers a short paper-trading window with few independent crises and
12 variants tried; positions are applied at the decision day's close.

- Portfolio costs exclude market impact and short-selling fees, and survivorship in the French portfolios is
not established here **[UNVERIFIED]**.

- Public series are the latest pinned vintages; revisions can change results. Nothing here is investment advice.

- Negative results are conditional on the definitions tested; other definitions, markets or higher-frequency data are untested.

## Conclusion

No early-warning statistic cleared a paired AUC comparison against trailing volatility.
No engine variant had a positive paired Sharpe difference with an interval excluding zero against either simple baseline.
Several optimisers beat equal weighting in a paired test, but none keeps a deflated Sharpe on active returns above the bar
once the number of candidates tried is charged, so the apparent edge is not evidence of an edge known in advance.

## Record provenance


| record | run id | code version | data | seed |
|---|---|---|---|---|
| decision_pipeline_backtest | 27d91d42a601 | 6c0c7b01e9 | real | - |
| fisher_real_trigger | 183121ab0537 | 1f864fc2f3 | real | - |
| p5pf_real_oos_25 | ab6f00e2b278 | 05b0d41d3e | real | - |
| rmtr_real_crisis_25 | 4b867598c221 | 1f864fc2f3 | real | - |
| tda_real_regime | 674d7bb8276d | 1f864fc2f3 | real | - |
| wass_real_market | 41c9099cd8ad | 1f864fc2f3 | real | - |


## References


- **LIMITATIONS**: AXIOM LIMITATIONS.md, items on early-warning claims, specification counts, decision tasks, portfolios and the decision pipeline (internal document).
- **CONTRIBUTING**: AXIOM docs/CONTRIBUTING.md, integrity rules (internal document).

