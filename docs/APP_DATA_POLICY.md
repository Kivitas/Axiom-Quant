# App data policy (owner requirement, stated 2026-11-24)

**The app shows no phantom, placeholder or made-up data. Data enters the app only from (a) a data provider's API using the
user's own API key, or (b) a file the user uploads for analysis.**

## Rules (binding for every Phase 8 / app worker)
1. **No bundled data of any kind in the app**: no demo datasets, sample files, fixtures, seed rows, cached "last known" values
   used as stand-ins, hard-coded numeric arrays in UI code, or example charts with invented points.
2. **Empty state by default.** With no provider connected and nothing uploaded, every page shows an explicit empty state
   ("connect a provider" / "upload a file") and **no numbers**. It must never render a placeholder chart.
3. **Provider adapters** (`axiom/data/providers/`):
   - The user supplies their own API key. Keys live only in the user's environment or OS keyring: never in git, logs, URLs
     that are logged, error messages or any request to a party other than that provider.
   - A call without a key, or a failed call, raises a typed error that the UI shows verbatim. **No silent fallback** to
     another source, cached stand-in or simulated value.
   - Each fetched dataset records provenance: provider, endpoint, request parameters, retrieved-at (UTC), response SHA-256.
   - Provider terms of service and rate limits are respected (the adapter documents them). The provider list is chosen by the user.
4. **Uploads**: parsed locally (CSV / Parquet / Excel); schema and dtype validation with clear errors; missing values stay
   missing (never filled silently); provenance = filename, SHA-256, upload time, row/column counts; the raw table is always
   viewable. The user is told about every transformation applied.
5. **Model outputs** (forecasts, regimes, decisions, risk numbers) are computed only from provider or uploaded data. Each output
   shows the dataset ids and hashes it came from. Outputs are results, never data.
6. **Simulations** are *not data*. Default policy: **off**. If kept at all, a clearly separate, opt-in "Simulation Lab" runs
   the project's simulators only on parameters the user types, every chart is watermarked "SIMULATION - not market data", and
   its output is never mixed with, or offered as, provider or uploaded data. (The owner may choose to remove it entirely.)
7. **Research results are not app data.** The research pipeline (`benchmarks/`, `docs/RESULTS.md`) uses pinned public datasets
   for reproducibility. The app does not embed or display them as sample content.

## Enforcement (tests that must exist before the app ships)
- A test that scans the app package for data files, fixtures and literal numeric arrays and fails if any exist.
- A test that renders every page with no provider and no upload and asserts the empty state and the absence of any numeric series.
- A test that every provider adapter raises (not returns data) when the key is missing or the request fails.
- A test that uploaded-file provenance (SHA-256, name, time) is attached to every derived output.
- A CI check that no API key or token pattern appears anywhere in git history or logs.

## Owner decisions (2026-11-25)
- **Providers:** all of them (FRED, Alpha Vantage, Tiingo, Polygon, and others added as adapters); each needs the user's own key.
- **Simulation Lab: YES, permanently marked.** It is a separate area; opening it first shows a blocking notice that its output is **not real
  market data**. Every chart carries a "SIMULATION - not market data" watermark. Two modes only: (a) pure simulation on parameters the user types;
  (b) **simulation on real data** (provider/uploaded series replayed through a simulator, e.g. paper trading), where the data panel shows its
  provider provenance and the result is labelled "simulated trading on real data - no real orders". Output of either mode is never exported
  or displayed as provider or uploaded data.
