# Second-cycle independent review (product and mathematics), HEAD 85297b1

Scratch scripts, screenshots and test files: `/tmp/claude-0/s/001564373689/scratchpad/rev2_prod/` (not durable). Server on port 8842 with its own `AXIOM_HOME`; stopped afterwards. No source file changed.

## 1. First-cycle high and medium items

| Item | Result | Evidence |
|---|---|---|
| CM-01 HAR-RV | fixed | iid N(0, 0.01^2), n=5000: forecast/true variance 0.98, 0.99 (log, h=1), 1.02, 1.00 (log, h=22), 0.88, 1.00 (linear, now the app default) |
| CM-02 sun_abraham | fixed | all-treated refused; with never-treated units, pre ~0.0-0.08, post ~2.0 (true 2.0) |
| CM-03 Callaway-Sant'Anna | fixed | the critique's case gives pre-period ATT 1.0 under both control groups |
| CM-04 McCrary | partly (see SR-04) | nominal 5% rejection 3-7% for normal, uniform, t2; power 97-100% on a 40% sorting design |
| CM-05 Johansen | size fixed; new cost defect (SR-01) | n=2, T=100, 200 draws: rejection 6.0% (1 lag), 4.5% (4 lags); repeated runs give identical p-values (fixed seed) |
| CU-01 date order | fixed (but see SR-03, SR-05) | real browser, 1440x900 and 390x844: day-first file refused, Day first + Retry loads 2024-04-01..08 |
| CU-02 junk uploads | fixed | column types and warnings shown; "no numeric column" badge |
| CU-03, 06, 14 | fixed | no stray "null"; adj_close notice at upload; Compare has Save |
| CU-04 README install line | **not fixed** (high) | `README.md:145` still offers the pip list without scipy, matplotlib, httpx; `axiom/app/analyses.py:23` imports scipy at load. The Resolution says "not changed here" |
| CU-16 README run block | not fixed (medium) | same section, unchanged |
| CU-05, 07-13, 15 | not re-reproduced by hand | `tests/test_overhaul_critique_ux.py` and `..._math.py` pass; CU-05 column selector and CU-11 focus also seen in the journey |

## 2. New findings

**SR-01 HIGH (regression from the CM-05 fix). The Johansen Monte Carlo test can run for many minutes and holds a compute slot.**
`analyses_quant_v2._run_johansen_vecm` now calls `analyses_pairs.johansen(..., lagged_null=True)`: up to five null distributions of 1000 simulations at the exact sample size, with QR on every batch when lags > 0. `limits.py` caps rows (50 000; panel cells 1 000 000), not rows x lags.
Measured (one call, this machine): 2x500 lag 1 0.2 s; 2x5000 2 s; 5x5000 lag 1 9 s; 5x2000 lag 4 15 s; 8x2000 lag 1 12 s; 5x50000 lag 1 127 s; **5x5000 lag 10 and 5x20000 lag 10 did not finish within 400 s**. Peak RSS 0.4-0.75 GB per call. All are within the app's accepted inputs (5 columns, `k_ar_diff` up to 10). No time budget or cancel was found. Three such requests occupy all three slots.
Repro: `rng.standard_normal((5000,5)).cumsum(0)`, run `johansen_vecm` with `k_ar_diff=10`.
Fix: cap (rows x columns^2 x (lags+1)) for the Monte Carlo path, or bucket the sample size (asymptotic above ~2000) and print that it was done.

**SR-02 HIGH (pre-existing, missed). Research reports contain no results for tearsheets.**
Repro: run Full Stock Analysis, Save, tick it in Saved, Build report. The tearsheet section has parameters and provenance, then an empty "Results" heading: none of the 14 sections, in the on-screen report and the Markdown export (HTML uses the same input). The single-item export of the same save has all 14 sections.
Cause: `extras.py` `_safe_report`/`report_md`/`report_html` (and `_section`) read only `result`; bundle output is in `response.sections` (`saves.safe_doc` handles it). The loss is silent.
Fix: carry `sections` into report sections and render them as `saves.export_md/html` do; add a test with a bundle save.

**SR-03 HIGH (pre-existing, missed). Newest-first files are a dead end in the UI.**
Repro: upload a `date,close` CSV in descending date order. Upload succeeds with no warning. Chart draws it with time running backwards (axis 2024-04-29 to 2024-01-01). Every analysis fails: "dates are not in ascending order; re-upload with sort_by_date or sort the file". The UI has no `sort_by_date` control (no JS refers to it). TradingView exports are sorted automatically; plain files are not.
Fix: sort by default and state it, or warn at upload and offer the control.

**SR-04 MEDIUM. McCrary still rejects almost always on two ordinary smooth or discrete inputs** (library only; old code was similar).
No manipulation in either: lognormal(0,1), cutoff 1: rejection 51% at n=500 (138/300 runs refused), 100% at n=5000 (theta -0.36, bandwidth 1.89 on a skewed support). Integer scores round(N(50,10)), cutoff 50: 67% and 100% (cutoff 49.5: 3-4%). Exponential: 8-9%. The Resolution measured N(0,1) only. Fix: warn or refuse when the cutoff is a mass point of discrete data; document the failure under strong skew or bound the bandwidth.

**SR-05 MEDIUM (pre-existing). Some date columns are silently not treated as dates, or misread.**
(a) Numeric epoch seconds in a column named `date` load as 1970-01-01T00:00:01.704 with no warning. (b) Columns named `timestamp` or `Datetime` are left as text; only a "no date column" warning, so rows are used in file order and the date-order check never applies. Fix: detect epoch units (as the TradingView path does) or refuse; accept common date column names or offer a selector.

**SR-06 LOW.** `sun_abraham` with a cohort dated after the panel ends (plus never-treated units) fails as "collinear design" instead of treating it as a control or saying why.

**SR-07 LOW.** A semicolon-separated, decimal-comma CSV is refused as "row 1 has more fields than the header", which does not name the cause.

## 3. Journey (upload, chart, analysis, tearsheet, simulator, strategy tester, save, report)

Completed at 1440x900 and 390x844. No horizontal overflow on the pages measured; no page errors (only the expected 422 from the ambiguous file). Breaks in coherence: SR-02 (the report loses the tearsheet) and SR-03 (a common file shape works at upload and nowhere else). Datasets are lost on restart while saves and reports persist, so a saved result can only be re-run after re-uploading.

## 4. Requirements still incomplete for a production-grade research platform

Observed or following directly from the above; not an exhaustive audit.
- Persistent, versioned datasets, and one-click re-run of a saved result against the same data hash.
- Import mapping: date column and format, sort order, delimiter/decimal, time zone, epoch units, price column (adjusted).
- Job control: progress, cancel, per-job time and memory budget (SR-01).
- Reports that are complete for every saved kind, with charts, and a test per kind.
- Corporate actions and trading-calendar handling; risk-free input for GRS (CM-12).
- Statistical validation: size/power tests across several data-generating processes; CM-11 (LW p>n) still unverified.
- Multi-user concerns (accounts, authorisation, audit log, backup): the app is a single-user local tool.
- Verified live-provider paths (not exercised here: no keys).

Not covered here: security, performance and architecture findings from the first cycle, live providers, TradingView webhook, Excel/Parquet, most of the 57 analyses, screen readers, clean-machine install.

## Resolution (integrator)

Regression tests: `tests/test_overhaul_product_review.py`.

| Id | Outcome |
|---|---|
| SR-01 | Fixed. The lagged null is simulated only within a cost budget; otherwise the lag-free null is used with the Reinsel-Ahn correction, and the output says so. Measured rejection under the null (300 draws): 5.7% (n=300, k=5, p=10) and 5.0% (n=1000), against 32.7% and 11.7% uncorrected; 1.3% (conservative) at n=250, k=2, p=4. The 5x5000 lag-10 case takes about 4.5 s. No general job time budget or cancel exists. |
| SR-02 | Fixed. Reports render bundle sections with the same code as single exports. Reports saved earlier are not rebuilt. |
| SR-03 | Fixed. Newest-first files are sorted and the sort is stated; shuffled files get a warning and are left as they are (no sort control in the UI). |
| SR-04 | Partly. Discrete running variables are refused. Over-rejection under strong skew is documented in the docstring, not fixed. |
| SR-05 | Fixed. Unix seconds and milliseconds are read as such; other plain numbers are refused; `datetime` and `timestamp` columns are parsed when they hold dates. |
| SR-06 | Fixed (error names the cause). |
| SR-07 | Fixed (error names the cause); semicolon files are still not read. |
| CU-04, CU-16 | Fixed in the documentation pass. |

## Targeted third check and its resolution

A separate reviewer tried to break the fixes above. Found: newest-first Parquet/Excel files were still not sorted (high);
reports with bundle sections could exceed the 30 MB limit (high, introduced by SR-02); McCrary refused cent-rounded continuous
data, microsecond and nanosecond epochs were refused, a clock-time `timestamp` column was turned into dates (all introduced
here); rows sharing a date stayed reversed; inconsistent day/month under `datetime` was accepted as text; the TradingView path
hid the `date_order` hint. All are fixed, with tests in `tests/test_overhaul_product_review.py`. A report that would be too
large now keeps tables and text and drops the bundle sections' charts, with a notice. Johansen held up (slowest call 12 s,
peak memory about 1.5 GB at 3 099 x 2 with 10 lags). This last round of fixes was checked by tests, not by another reviewer.
