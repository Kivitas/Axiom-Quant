# Final quantitative validation report (2026-12-24)

"Validated" means compared with a closed form, identity, simulation with known truth or another library. It is evidence about the
code, not about any market. Model summaries: `../METHODOLOGY.md`.

## Corrected during the review

* First audit: QNT-01 to QNT-23 (`QUANT_RESEARCH_AUDIT.md`), among them Kelly sizing on the wrong return type, a mislabelled
  drawdown probability, pairs hedge sizing, off-grid bond schedules, silent series truncation and substituted values.
* First critique: CM-01 to CM-10 (`FINAL_CRITIQUE/MATHEMATICS_CRITIQUE.md`), among them a badly biased HAR-RV forecast, silent
  nonsense from Sun-Abraham without controls, McCrary, unit-root edge cases and Johansen test size.
* Second review: Johansen run time (now sometimes the Reinsel-Ahn correction; measured false-positive rate 5.0% and 5.7% for 5
  variables and 10 lags, against 11.7% and 32.7% uncorrected), McCrary on discrete data, one unclear error.

## Not validated

* Ledoit-Wolf (2020) with more assets than observations (CM-11): the reference code could not be retrieved.
* Literature references were not re-read against the original publications.
* McCrary over-rejects under strong skew; GRS assumes excess returns that the user must supply (CM-12).
* No corporate-action, calendar or survivorship handling.
* **Recorded numbers in `docs/RESULTS.md`, `benchmarks/results/` and the papers were not regenerated after these fixes.** Treat
  any of them that depends on a corrected routine as unverified. A clean clone cannot regenerate the real-data ones because
  upstream series have been revised.
