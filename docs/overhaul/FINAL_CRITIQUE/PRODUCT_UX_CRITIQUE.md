# Product / UX critique (independent pass)

Method: server started with `.venv/bin/python -m axiom.app --port 8823`, driven by Playwright/Chromium at 1440x900 and 390x844, dark and light. All data was seeded random OHLCV (`alpha_rng`, `beta_rng`, `adj_rng` = OHLCV plus `adj_close = close/2`) and deliberately broken files (`bad.csv`, `odd.csv`). Team audit docs were not read. The working tree was being edited by others during the run; findings describe the server as started.

Screenshots are in `S = /tmp/claude-0/s/001564373689/scratchpad/crit_ux/` (session scratch, not durable).

Not covered: live providers (no keys), TradingView webhook, Excel/Parquet, most of the 57 analyses, drawing tools, watchlists, export files other than the Markdown report, a screen reader, and a real clean-machine install.

## Defects

### High

**CU-01. Ambiguous dates are read month-first without saying so.**
Repro: upload `date,price` with `03/04/2021, 05/04/2021, 06/04/2021` (daily, day-first). The table and chart show 2021-03-04, 05-04, 06-04, which is monthly spacing. The log says only "parsed column 'date' as dates". Every time-based result on such a file is wrong.
Shot: `S/25_raw_odd.png`. Fix: detect ambiguity, ask for (or state) the date order in the upload result, and offer an override.

**CU-02. Unusable files are accepted as successful uploads; non-numeric columns are never flagged.**
Repro: upload `foo,bar / x,y`: success banner, Chart and Tearsheet offered, chart is an empty frame labelled "value NA" at "0". Upload a `price` column containing `1,234.5`, `abc`, `1,240`: banner says "missing cells left missing: 0", chart is blank, and later steps say `numeric columns: []`.
Shot: `S/03_chart_bad.csv.png`, `S/03_chart_odd.csv.png`. Fix: at upload, list each column's detected type, warn when there is no numeric column or no time column, name the offending cells, handle or offer thousands separators, and give the empty chart a reason.

**CU-03. Every saved result with no notes shows a stray "null".**
Repro: run any analysis, Save with a title only, open it from Saved. "null" appears under the id line.
Shot: `S/10_saved_item.png`, `S/30_saved_null.png`. Cause: `axiom/app/static/js/saved.js` `openSave` passes `sv.notes ? ... : null` to native `view.append`, which renders `null` as text. Fix: filter out nulls, or append conditionally.

**CU-04. The documented non-Makefile install line cannot start the app.**
README "Running the dashboard" offers `pip install fastapi uvicorn python-multipart pandas pyarrow openpyxl`. It omits `scipy` (imported at module load by `axiom/app/analyses.py`), `matplotlib` (a core dependency) and `httpx` (used by the providers). Verified by blocking `scipy`: `import axiom.app` fails with `ModuleNotFoundError`.
Fix: delete the alternative line; keep `pip install -e '.[app]'`.

**CU-05. The Strategy tester has no column choice, and its error asks you to choose one.**
Repro: Simulation Lab > Strategy tester > dataset `odd.csv` > Run: "InvalidInput: choose a column (price); numeric columns: []". There is no column control. With `adj_rng.csv` it always uses `close` and `adj_close` cannot be selected (the column is named only in the result text).
Shot: `S/16_tester.png`. Fix: add the same Column selector that Analyses and "Simulation on real data" have.

**CU-06. `adj_close` is silently passed over.**
Repro: upload a file with both `close` and `adj_close`. Analyses, Compare and simulation forms default to `close`; chart draws `close`. Nothing says an adjusted column exists or that returns across splits/dividends would be wrong on `close`.
Shot: `S/05_desc_adj.png`. Fix: say so next to the Column control and in the upload summary; consider a per-dataset "price column" setting.

### Medium

**CU-07. Compare opens with a dead button.** With `bad.csv` among the datasets, Compare preselected it ("No numeric column") plus the current dataset; "Compare" is disabled with no reason given. Ticking two good files does not help until the bad one is unticked. Shot: `S/11_compare.png`. Fix: never preselect unusable datasets, disable their checkboxes, and state why the button is disabled. Layout likewise defaults pane 1 to the first dataset even when it is unusable.

**CU-08. Option payoff simulator labels a time in years as "Horizon (bars)".** The help under it reads "years from now...". Shot: `S/15_sim_option_payoff.png`. Cause: `meta.js` maps every parameter key `horizon` to "Horizon (bars)" (also hits reverse stress, described as "periods"). Fix: per-parameter labels.

**CU-09. Replay counts bars two ways.** Start at bar 100: the panel says "Bar 100 of 799" (800-bar file) while the status bar says "Bars 101". Shot: `S/19_replay.png`. Fix: show 1-based "101 of 800", and say what "Start at bar #" counts from.

**CU-10. Leaving the Chart page discards a replay session without warning.** Repro: start replay, place an order, open Data, return to Chart: replay, position and order log are gone. Fix: resume it, or confirm before leaving.

**CU-11. Keyboard focus is lost to `<body>`** after uploading from the drop zone and after pressing Run on an analysis, so the next Tab starts from the top of the page. Fix: move focus to the result heading or success banner (route changes already do this well).

**CU-12. Upload gets further away with every dataset.** With 8 datasets the drop zone took 53 Tabs, below the table. Fix: keep upload above the table or add an "Upload a file" link/skip target at the top.

**CU-13. Re-uploading creates indistinguishable duplicates.** Identical file and SHA give a second "bad.csv"/"adj_rng.csv"; selectors differ only by random id. Fix: warn on matching hash, allow renaming, show rows and date range in selectors.

**CU-14. Compare results cannot be saved or put in a report.** No Save button, unlike analyses, simulations and replay scores. Shot: `S/12_compare_result.png`.

**CU-15. The status bar can name a different dataset from the result on screen.** A saved result from `alpha_rng.csv` shows "Dataset adj_rng.csv" with its Chart/Analyses/Tearsheet links. Shot: `S/10_saved_item.png`. Fix: hide it on Saved/About/Compare or label it "last used".

**CU-16. README: how to run the dashboard is hard to find and incomplete.** It comes after about 40 screenshots; Quickstart never mentions it. `make install-all` builds `.venv`, but the run command is bare `python` with no activation step, and `make app` is not mentioned. `pip install -e '.[app]'` with no venv fails on externally managed Pythons. Fix: a 3-line block at the top (`python3 -m venv .venv`, `.venv/bin/pip install -e '.[app]'`, `.venv/bin/python -m axiom.app`). Counts also disagree (57/21 in the feature table, 49/17 under Layout).

### Low

- **CU-17.** Resample offers 5m to 4h for daily data; each only returns an error (`S/27_chart_ind.png`). Offer only coarser sizes.
- **CU-18.** Pure GBM simulation shows "Column holds" and "Periods per year" ("dataset mode: price column") although no dataset is used (`S/15_sim_gbm.png`).
- **CU-19.** "Simulation on real data" shows raw ids (`buy_hold`, `sma_cross`) and every rule's parameters at once; the tester shows "Buy hold", "Sma cross" and uses other defaults (slippage 2 vs 5 bps, slow 100 vs 50) (`S/28_onreal.png`).
- **CU-20.** Errors carry exception class names (`ValidationError:`, `MissingApiKeyError:`). The missing-key message points to env vars and the OS keyring, not the key field on the same card (`S/32_fetch_nokey.png`).
- **CU-21.** Unknown routes (`#/nonsense`) silently show Data.
- **CU-22.** Light theme: the "Analysis" badge on Saved is 4.09:1, below 4.5:1 (measured).

## Taste and missing capability (not defects)

- **CU-23 (medium).** Uploaded datasets live in memory only; the UI says so clearly only in the delete dialog. State it on the Data page, or offer opt-in local persistence.
- **CU-24 (low).** Save and report titles start empty and are rejected if left so. Prefill "analysis - dataset - date".
- **CU-25 (low).** Timestamps with microseconds and `+00:00` fill provenance pills and Saved tables; on 390 px the pill becomes a large oval (`S/m_md_data.png`). Shorten, keeping the full value in Details.
- **CU-26 (low).** At 390 px the dataset list scrolls inside a short box within the page (`S/grid_md.png`).
- **CU-27 (low).** The tearsheet and saved views are very long unbroken tables; a section index would help.

## What held up

No console errors beyond expected 4xx; no horizontal overflow at 390 px on the eight main pages; visible focus rings; no unlabeled inputs found by the automated check. The delete confirmation, the disabled-Run reasons on Analyses, the upsample refusal, the replay rejection note, and the simulation gate and watermarks are clear. All 18 pure simulators ran with default values; the full tearsheet reported 14 ok, 0 errors.

## Resolution of CU-01 and CU-02 (2026-12-23, server side)

- CU-01 fixed in the server: day/month order is never guessed; ambiguous columns are refused naming `date_order`, which is accepted as a form field (contract in CONSOLIDATED_FINDINGS). The UI control is another engineer's. Columns are auto-parsed only when named `date` (any case) or in a TradingView export.
- CU-02 fixed in the server: the upload returns `column_types` and `warnings` (no numeric column, no date column, offending cells), also written into the provenance; unambiguous thousands separators are converted and stated. Such files are still accepted, with warnings. The empty-chart reason and any dedicated display of the warnings are UI work.

## Resolution of CU-03 to CU-27 and the CU-01/02 UI (2026-12-23)

Browser checks: `tests/test_overhaul_critique_ux.py`.

- CU-01: upload card has "Date order: Auto / Day first / Month first"; a 422 naming `date_order` is shown verbatim with a hint and a Retry button.
- CU-02: upload result lists numeric/other columns and the server's warnings; datasets with no numeric column are badged; Chart and Layout show why instead of a blank frame; they are not preselected.
- CU-03, 05, 08, 11, 12, 14, 15 (hidden on Saved and About; Compare keeps it because `#/compare?ds=` sets it), 18, 21, 22: fixed.
- CU-06: fixed by saying so (upload result, dataset list, every column control, chart note). The default stays `close`; no per-dataset price-column setting.
- CU-07: fixed. CU-09: "Bar N of total" matches the status bar; the start field now reads "History bars before the first step".
- CU-10: leaving the page with unsaved replay orders asks for confirmation (also on reload). The session is not resumed.
- CU-13: identical-file warning; selectors show rows and date range. Renaming is not done (needs a server endpoint).
- CU-17: only coarser resample sizes are enabled.
- CU-19: rule names are readable and only the chosen rule's parameters show. The differing defaults (slippage 2 vs 5 bps, slow 100 vs 50) are unchanged: two separate engines, a numeric change left to the owner of `analyses.py`.
- CU-20: partly. A missing key now points to the key field. Error type names stay: typed errors are shown verbatim by design and tests pin it.
- CU-23: memory-only is stated on the Data page; no local persistence (taste). CU-24, 25, 26, 27: done (27: jump buttons on tearsheets and saved bundles).
- CU-04 and CU-16 (README): not changed here.
