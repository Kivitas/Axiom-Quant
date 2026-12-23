# Frontend and product experience audit

Audit date: 2026-12-23. Scope: `axiom/app/static` driven against a live local server (`python -m axiom.app`).

## Method and limits

- Playwright/Chromium at 1440x900 and 390x844, light and dark (OS colour scheme).
- Uploaded seeded random CSVs (test data, **not market data**): two 1,500-bar OHLCV files, a 5-column price panel and a small option chain.
- All 57 analyses and 21 simulators run through the API. All 57 analyses run from the UI with default form state, plus 19 simulators, the strategy tester and the three tearsheet presets (presets via API).
- Contrast computed from the CSS tokens in `app.css`.
- Not tested: real provider fetches (no keys), webhook delivery, real touch gestures, screen readers, Firefox/Safari. Replay was opened but not stepped. Watchlist CRUD and batch fetch were reviewed by code only.
- Screenshots and scripts: `$S = /tmp/claude-0/s/001564373689/scratchpad/ux/` (session scratchpad, may be cleared).

Severity: **P0** core workflow broken or output silently wrong. **P1** major usability, correctness-of-reading or accessibility defect. **P2** notable friction or inconsistency. **P3** polish.
**VERIFIED** = reproduced in the browser or API, or read directly in code (stated). **HYPOTHESIS** = inferred, not reproduced.

## Run matrix

| Surface | Via API with correct inputs | Via UI with defaults |
|---|---|---|
| Analyses (57) | 47 pass; 10 rejected: `rolling_beta`, `pf_factor`, `st_scenario` (need a typed parameter), `rb_trade_mc` (incompatible defaults), `macro_recession_rules` (needs a binary column), 5 `chain_*` (when text columns are passed explicitly) | **21 pass, 36 fail** |
| Simulators (21) | 21 pass | 19 run, all pass (`manual_replay` is on Chart and `strategy_tester` passed separately); `paper_trading` used the wrong column (UX-02) |
| Tearsheets (`full_stock`, `quick`, `risk_focus`) | all sections ok | not driven |

The five `chain_*` analyses succeed when `columns` is omitted or numeric-only.

No horizontal page overflow was found on any page at either width. No uncaught page errors. The only unexpected console error was a 404 on first load, most likely `/favicon.ico` (HYPOTHESIS).

## Findings

### P0

**UX-01. 35 panel analyses fail when run with the form as presented.** VERIFIED.
The column multi-select preselects only the first column (`js/analyses.js:177`, `selected: panel ? i === 0`), while the server requires at least two. Every panel analysis answers `InvalidInput: columns must be a list of at least two column names`. This covers all portfolio, stress, pairs, `rv_*` and `chain_*` tools. Repro: Analyses, pick "Efficient frontier", press Run.
Fix: preselect by analysis contract (all numeric columns for portfolio; O/H/L/C/V by name for `rv_*` and microstructure; none plus "omit" for chains). Replace the native multi-select with a checkbox list showing a selected count, and disable Run with an inline reason until valid. Offer numeric columns only.

**UX-02. "Simulation on real data" silently uses the first column, which is `open` for OHLCV files.** VERIFIED.
`js/lab.js:158` fills the column select with no preferred value and `lab.js:176` sends it. `paper_trading` backtested `open` while the user would reasonably assume `close`. `pairs_tester` similarly takes `A`. Analyses already has `pickPreferredCol` (`analyses.js:19`).
Fix: share that helper, default to `close`/`adj_close`, and state the column used in the result header. Also block Run until columns have loaded.

### P1

**UX-03. Chain analyses cannot accept the columns the UI offers.** VERIFIED (API).
The select lists text columns `expiry` and `type`; selecting them returns `column 'expiry' is not numeric`. The analyses work when `columns` is omitted. Fix: for chain analyses show no column picker; show the required-column mapping found in the file instead.

**UX-04. No progress or cancel for long runs.** VERIFIED.
`pairs_tester` with defaults took 64 s via API and 104 s in the UI. Simulation Lab only disables the button (`lab.js:174`); no "Running" text. Analyses shows static "Running..." (`analyses.js:196`). Fix: elapsed timer, `aria-busy`, Cancel (AbortController), and a cost hint for slow tools. Lower `spurious_paths` or make that check opt-in.

**UX-05. `?ds=` deep links are ignored globally; bad ids are silently swapped.** VERIFIED.
`js/app.js:48` guards on `typeof setActiveDataset === "function"`, but it is not imported (`app.js:1`), so the branch is dead. `#/compare?ds=<B>` leaves the status bar on A, and its Chart/Analyses/Tearsheet links point to A. `#/chart?ds=ds_doesnotexist` shows another dataset with no message. Fix: import it; show "dataset not found (ids reset on server restart)".

**UX-06. Empty-state buttons do nothing on the Data page.** VERIFIED.
"Connect a provider" and "Upload a file" both link to `#/data` (`ui.js:56-57`), the current page. No scroll or focus change; the dropzone is at y≈2818 px of a 900 px viewport. `$S/empty-data.png`. Fix: scroll to and focus the dropzone or provider form.

**UX-07. Data page information architecture buries the main task.** VERIFIED.
Order is watchlists, batch fetch, TradingView webhooks, about ten provider cards, upload, then loaded datasets (`data.js:512-541`). Page height 3,763 px desktop, 8,746 px mobile. `$S/d-light-data.png`, `$S/m-light-data.png`.
Fix: top = loaded datasets table plus upload/fetch bar; providers as a compact table with one expandable config; webhooks and watchlists on secondary tabs.

**UX-08. Parameter forms show raw identifiers and discard server help.** VERIFIED (code and screenshots).
Labels such as `input_kind`, `lam`, `p`, `se_r` (`forms.js:32`). The API sends `description` (`app/analyses.py:52`) and the UI never renders it. JSON-valued parameters are bare text boxes with no example until the request fails.
Fix: human label, unit, range, description under the field, placeholder examples for JSON parameters, client-side validation next to the field.

**UX-09. Strategy tester shows every rule's parameters at once.** VERIFIED.
`strategy.js:118` filters on `p.rules`, which the server does not send, so `sma_cross` shows EMA, MACD, RSI, Bollinger, Donchian and volatility-target fields. `$S/strategy.png`. Fix: add `rules` to the parameter spec on the server.

**UX-10. Charts have no axis titles or units; non-date x axes are unreadable.** VERIFIED.
`drawLineChart` draws tick numbers only. `results.js:59` reads `x_label` into `xLabel`, and `chart.js` never uses it (and the `{dates, columns}` branch drops it). Numeric x ticks print raw floats such as `0.16666666666666666` (`chart.js:156`). `$S/sim-gbm.png`, `$S/sim-option_payoff.png`. The index is also used as x position for non-date values (`chart.js`, `xs = dates.map((_, i) => i)`), so uneven numeric grids such as option strikes would be spaced evenly (code read; visual effect HYPOTHESIS).
Fix: x/y titles with units in the series contract; format numeric ticks; use real numeric x values.

**UX-11. Line-chart type choice and legends break down for common results.** VERIFIED.
The P&L histogram is a line, not bars (`$S/sim-option_payoff.png`). 20 GBM paths get a 20-entry, two-row legend that collides with the brand stamp, with 6 colours repeating (`$S/sim-gbm.png`).
Fix: bar/histogram and fan-chart types; suppress per-path legends; keep the brand out of the legend row.

**UX-12. Numbers are unformatted and unitless.** VERIFIED.
Returns, drawdown, CAGR and win rate print as 7-significant-figure fractions (`-0.3587165`); shares as `105.7369`. `ui.js:35` has one formatter. Two-column "name / value" tables stretch across 1,100 px, so eyes travel far; numeric column headers are left-aligned over right-aligned values (`app.css:176-177`). `$S/res-describe.png`, `$S/strategy.png`.
Fix: per-column format/unit metadata (percent, bps, currency, count), right-aligned numeric headers, compact multi-column stat grid, sticky table headers.

**UX-13. Analyses page: two dataset pickers and a 57-item native select.** VERIFIED.
Tearsheet card and analysis form each have "Dataset" (`analyses.js:210` and above it). Category buttons have no `aria-pressed` (`analyses.js:77`). Categories overlap. `$S/d-light-analyses.png`.
Fix: one global dataset context; left-hand searchable catalogue grouped by family with data requirements; parameters and results in the main pane; collapse provenance by default (it is often longer than the result).

**UX-14. Destructive actions without confirmation or undo.** VERIFIED for dataset delete; code read for the rest.
Dataset Delete removes immediately (`data.js:495-499`), and datasets live in server memory. Same for Delete list (`watchlists.js:75`), Remove key (`data.js:99`), Disable webhook and Clear inbox (`data.js:344-347`). Saved items, reports and drawings do confirm. Fix: use `openDialog` consistently.

**UX-15. Mobile navigation hides 8 of 11 controls.** VERIFIED.
At 390 px the nav is 1,059 px wide and only Data, Chart, Compare are visible; no scroll cue, and the current page is not scrolled into view (About sits at x 713-869). Search, Keys and Theme are off screen. `$S/m-about-nav.png`. The sticky nav (54 px) plus two-line status bar (49 px) also take 12% of the height and cover content. `$S/m-dark-chart-full.png`.
Fix: menu button or bottom tab bar; hide the status bar or reduce it to one line on small screens.

**UX-16. Route changes are poorly conveyed to keyboard and screen-reader users.** VERIFIED (DOM and code).
`document.title` never changes; focus stays on the nav link; `<main aria-live="polite">` (`index.html:27`) makes the whole page a live region (likely very noisy, HYPOTHESIS). No skip link. After acknowledging the Lab notice, focus falls to `body`.
Fix: remove `aria-live` from `main`, set title and focus `h1` per route, add a skip link, use a dedicated status region for run completion.

**UX-17. Indicator overlays can flatten the price series.** VERIFIED.
Autoscale includes every overlay (`pchart.js:150`). Anchored VWAP (≈72 versus price ≈36) squeezed candles into the lower half. `$S/chart-allind.png`. The readout also becomes a four-line run of values.
Fix: scale to price with an off-scale marker, or a toggle; offer rolling/session VWAP; group the readout per indicator with its colour swatch (overlays currently have no colour legend).

### P2

**UX-18. Duplicate "Seed" field in pure simulations; the second is ignored.** VERIFIED (screenshot and code).
Top "Seed" plus parameter `seed`; `app/simlab.py:451-452` overwrites the parameter with the top value. `$S/sim-gbm.png`. Fix: drop the parameter field in the UI.

**UX-19. `rb_trade_mc` fails with its own defaults.** VERIFIED. `rule=none` with `source=rule_trades`. Fix: compatible defaults. Likewise show required-input hints for `rolling_beta`, `pf_factor`, `st_scenario`.

**UX-20. Resample does not add the new dataset to the Chart selector.** VERIFIED. `chartpage.js:342-355` refreshes the store but not the options. Fix: append and select it.

**UX-21. Non-date or text datasets chart as an empty frame.** VERIFIED. The option chain in Layout shows "value NA", with `expiry` preselected in Compare. `$S/multi22.png`, `$S/d-dark-compare.png`. Fix: pick the first numeric column; show an explicit "nothing plottable" state.

**UX-22. Results go stale without indication.** VERIFIED. Switching analysis leaves the previous result under the new form. Fix: clear, or label with analysis, dataset, column and time and mark "inputs changed".

**UX-23. Strategy price chart opens on the last 250 bars, hiding most trade markers.** VERIFIED. `pchart.js:87`. `$S/strategy.png`. Fix: show the full test range by default when markers exist.

**UX-24. Low contrast in places.** VERIFIED (computed).
Light theme: `--c3` (up-change text, upload/ok badges, Buy) 3.41:1 on panel and 3.01:1 on panel-2, below 4.5:1. Disabled button text ≈2.65:1 (exempt under WCAG, but hard to read). `--line` borders, including input boundaries, 1.27-1.38 (light) and 1.38-1.51 (dark), below 3:1 for UI components.
Fix: darken light `--c3` (about `#1c7a53`; re-check), add a stronger `--line-input` token.

**UX-25. Theme control has no state.** VERIFIED. Label stays "Theme", no `aria-pressed`, no "system" option (`index.html:24`).

**UX-26. Visual language reads as a generic web app rather than a terminal.** VERIFIED observation, design judgement.
14 px body, 16 px card padding, large rounded cards, full-width inputs for 2-digit numbers, explanatory prose under each heading. Chart controls occupy the first ~400 px before the plot (`$S/d-dark-chart-full.png`).
Fix: 12-13 px tabular figures, 4/8 px spacing, 4 px radius, fixed-width numeric inputs, one toolbar row above the chart, split panes (catalogue / inputs / results), persistent dataset context bar at the top.

**UX-27. Sticky layers cover content.** VERIFIED (status bar over tables, charts and Run button). The `.sim-banner` is also sticky (`app.css:195`) and is reused for long result disclaimers, which can stack at the same offset (HYPOTHESIS). Fix: single thin persistent watermark strip; non-sticky result notices.

**UX-28. Errors expose internal type names and are not placed at the field.** VERIFIED. e.g. `InvalidInput: columns must be...`. Verbatim errors are a deliberate policy; keep the message but add plain-language action and highlight the control.

### P3

- **UX-29.** Adding the same indicator twice creates duplicates (VERIFIED). Disable or de-duplicate as presets already do (`chartpage.js`, `applyPreset`).
- **UX-30.** Indicator, preset and chart-type names are raw ids (`rolling_vol`, `full_stock`) (VERIFIED).
- **UX-31.** The hidden file input has no accessible name (VERIFIED); it is visually hidden but still in the tab order (HYPOTHESIS).
- **UX-32.** Command palette truncates to 14 results with no count (`palette.js`, `slice(0, 14)`; code read).
- **UX-33.** Status bar shows "Last bar n/a" for undated data and offers Tearsheet for datasets it cannot analyse meaningfully (VERIFIED for the first).

## What works and should be kept

Provenance on every result; watermarks on simulation charts and exports; verbatim errors with no fallback data; DOM built with `textContent` only; dialog focus trap and inert shell; keyboard-operable price chart and command palette; candle direction encoded by fill as well as colour; replay disables look-ahead controls; no horizontal page overflow.

## Suggested order

1. UX-01, 02, 03, 05, 06, 19, 20 (small, high impact). Add a browser test that runs every analysis and simulator from default form state.
2. UX-04, 08, 09, 12, 10, 11 (result and form contracts: labels, units, formats, chart types).
3. UX-15, 16, 14, 24 (mobile and accessibility).
4. UX-07, 13, 26 (layout and information architecture redesign).

## Resolution (2026-12-23)

Frontend only (`axiom/app/static`). Regression tests: `tests/test_overhaul_frontend.py` (12, real server, CSP not bypassed, any console error fails).

| ID | Status | Notes |
|---|---|---|
| UX-01 | Fixed | Numeric-only checklist; preselection by analysis meaning; Run disabled with a reason. OHLCV bars are never preselected as a portfolio. |
| UX-02 | Fixed | close / adj close / value / price / only numeric column; otherwise the user chooses. Pairs tester asks for Y and X. Column shown with results. |
| UX-03 | Fixed | No column picker for chains; the recognised column mapping is shown. |
| UX-04 | Fixed (client) | Elapsed time, `aria-busy`, Cancel (stops waiting; the server still finishes), slow-tool hints. `spurious_paths` default unchanged (server). |
| UX-05 | Fixed | `?ds=` honoured; unknown ids are announced. |
| UX-06 | Fixed | Buttons focus the dropzone or the provider form. |
| UX-07 | Partly | Datasets and upload are first. Providers are still full cards; watchlists and webhooks are lower on the same page, not tabs. |
| UX-08 | Fixed | Labels, help text, range, JSON examples and field-level validation. |
| UX-09 | Fixed (client) | Rule-to-parameter mapping by name prefix; the server should send `rules` in each parameter spec. |
| UX-10 | Fixed (client) | Axis titles, numeric x positions, scatter for unordered x. Y titles are derived from the series title or name; the server should send `y_label` and unit. |
| UX-11 | Fixed | Bars for histograms and categories; no legend for more than 10 series. No fan chart. |
| UX-12 | Partly | Compact formatting, right-aligned headers, sticky headers. Percent only for an explicit list of server labels known to be fractions; per-column units need server metadata. |
| UX-13 | Fixed | One dataset picker; grouped, filterable catalogue. Provenance stays open in a bounded scroll box. |
| UX-14 | Partly | Confirmation for dataset, watchlist, webhook disable and inbox clear. "Remove key" (memory only, can be typed again) and single watchlist symbols are not confirmed. |
| UX-15 | Fixed | Menu button on small screens; status bar not sticky there. |
| UX-16 | Fixed | Title, heading focus, skip link, no live `main`, one announcement region. |
| UX-17 | Fixed | Price sets the scale; distant overlays are marked "(off scale)"; readout has colour swatches. No rolling VWAP (server). |
| UX-18 | Fixed | One Seed field. |
| UX-19 | Fixed | `rb_trade_mc` defaults to `returns_as_trades` without a rule; required typed inputs are stated. |
| UX-20 | Fixed | Resampled dataset is added to the selector (not auto-selected). |
| UX-21 | Fixed | First price-like numeric column, named; "nothing plottable" otherwise. |
| UX-22 | Fixed | Results cleared on analysis or dataset change, flagged stale on input change. |
| UX-23 | Fixed | Full range when trade markers exist. |
| UX-24 | Fixed | Darker light `--c3`, `--line-input` token (3:1 or better), more legible disabled state. |
| UX-25 | Fixed | System / Light / Dark with visible state. |
| UX-26 | Partly | Denser type and spacing, split analysis workspace. Chart controls are still above the plot. |
| UX-27 | Partly | Result banners are not sticky; the status bar is still sticky on desktop. |
| UX-28 | Partly | Verbatim errors kept, plain-language hints added; server errors do not highlight a specific field. |
| UX-29 | Fixed | Duplicate indicator refused with a notice. |
| UX-30 | Fixed | Indicator, preset, rule and parameter names. Enum values (e.g. `lw_constant_corr`) remain ids. |
| UX-31 | Fixed | Named and removed from tab order. |
| UX-32 | Fixed | Palette shows the hidden-result count. |
| UX-33 | Partly | Undated data is labelled; the Tearsheet link is still offered. |

Run matrix after the changes (seeded test files, UI, default state, only Run): 51 analyses pass; 6 ask for input and say which
(`rolling_beta`, `pf_factor`, `st_scenario`, `factor_grs_fmb`, `iv_gmm_reg`, `macro_recession_rules`), and all 6 pass once given it.
All simulators, the strategy tester and the 3 tearsheets pass (`pairs_tester` needs two legs chosen on OHLCV data). No page-level
horizontal overflow at 1440x900 or 390x844; no console errors.

Older tests that assumed the previous behaviour (not edited here): `test_app_frontend.py` (6) and `test_app_frontend_v2.py` (1)
click Run on a file with columns `alpha`, `beta`, relying on the silent first-column choice; `test_errors_shown_verbatim` also
relies on the upload card being last in the page. `test_app_e2e_v3.py` (2) uses string `wait_for_function`, which the new CSP
blocks; it passes with `bypass_csp=True`.
