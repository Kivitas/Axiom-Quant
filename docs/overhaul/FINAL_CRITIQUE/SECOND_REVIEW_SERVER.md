# Second-cycle review: server side (HEAD 85297b1)

Own probes: `parse_upload`, `TestClient`, one local uvicorn. No code changed. Probe scripts: session scratchpad `rev2_srv/`.
The test suite, a browser and CI were not run.

## Open findings

### R2-01 high (regression): a non-unique index silently overwrites day/month/year dates
`uploads._parse_dates` collects matches in a dict keyed by index label, then assigns with `iso[i] = ...`.
Rows that share a label all get the last date, with no warning.

    parse_upload("a.csv", b"date,close\nA,13/01/2024,5\nA,14/01/2024,6\nA,15/01/2024,7\n", auto_date=True)
    -> all three dates are 2024-01-15

The same happens with a Parquet file: a frame with index `AAA,BBB,AAA,BBB` and text dates 13..16/01/2024 loads as 15, 16, 15, 16.
A repeated index is normal in Parquet (for example, a symbol index). Fix: assign by position, or reset the index first.

Related, same cause (low): `_check_text_columns` does `df.index.get_loc(i) + 1`, which fails on a repeated label.
`date,close\nA,13/01/2024,5\nA,14/01/2024,abc\n` uploaded to `/api/uploads` returns **500** (`TypeError ... 'slice' and 'int'`).

### R2-02 medium: the ambiguous-date refusal is easy to miss; dates are then read month-first
The guard applies only when a value matches `_DMY`. These were accepted with no warning, and `01/02/2024` became 2 January:
`"01/02/2024, 10:00"` (a common export form), `Mon 01/02/2024`, `01/02/2024-10:00`, `1 / 2 / 2024`.
Fix: if text dates are not ISO and contain `\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}` anywhere, refuse unless they were parsed by the explicit path.

### R2-03 medium (CS-01/CS-02 partly open): Parquet `string_view` columns skip the 50 MB text cap
`_read_parquet` counts text only for `string`/`binary` and their large forms. With pyarrow 27, a
`pa.array(["x"*20000]*16384, type=pa.string_view())` table written with `ParquetWriter` is a **4.6 KB** file.
`POST /api/uploads` returned 200 and stored about 328 MB of text; peak RSS was 1.45 GB in 10 s. 20,000 rows peaked at 2.2 GB.
It is bounded by the 500 MB `total` check (100,000 rows were refused), but two upload slots can double it.
Fix: count `string_view`/`binary_view` as text, or refuse or cast them from the footer schema.

### R2-04 medium (CR-04 partly open): raw-data stripping still has a lists x data path
When a list's first 5 values are common in the raw data (more than 64 places), `_RawIndex.contains` falls back to
`bytes.find` over all columns. With one all-zero column of 1,000,000 rows, 2,000 lists `[0,0,0,0,0,1]` took **35 s**.
At the 50,000-list limit that is about 15 minutes (extrapolated; about 10 times more at 10M cells), holding a compute slot.
It needs a crafted save and a zero-heavy dataset. Fix: give the fallback a total byte-scan budget, or hash the whole window length.

### Low
- CS-04: only the listed headers trigger 403. `X-Forwarded-Proto` alone or `Via` alone returned 200 with a loopback Host.
- Now refused, by design but worth a changelog line: replay, compare and dataset simulators above 100,000 rows; indicators
  above 2,000,000 values. Not mentioned in the user docs (CA-06 is still open).
- Predates these fixes: a CSV with a trailing comma on data rows (`13/01/2024,5,`) shifts columns into the index, and the
  `date` column is read from the prices (1970-01-01, nanoseconds) with no refusal.

## Fixes that held in my probes
- CS-01 xlsx shared-string bomb: refused, peak 197 MB.
- CS-03 / CR-02: a full compute pool gives 503; uploads use a separate pool. Slot and waiter counts returned to 3 and 0 after
  12 cancelled and 10 raising jobs. No starvation at twice capacity (excess got 503 at once, queued jobs ran within 1.3 s).
  `run_bounded` is not nested, so I found no deadlock path.
- CS-05 (three forms redacted), CS-09 (real server: 408 at the configured timeout).
- CR-01: 20 indicators on 200,000 rows and replay at n-2 refused. CR-03: 267 refits refused; runs at the cap took 9.0 and 11.6 s.
- CA-01: paper_trading, strategy_tester, manual_replay, pairs_tester and gbm refuse 200,000 rows.
- CA-02: outside a checkout `code_version` is version + source hash. CA-03: packaged pins merge, the user's entry is kept.

Not independently probed: CS-06, CS-08, CS-10, CR-05 to CR-08, CA-04, CA-05, CA-07, and compare's row cap (code read only).

## Resolution (integrator, `1c3ca26`)

Regression tests: `tests/test_overhaul_second_review.py`. Upload date overwrite with repeated row labels, unchecked day/month
spellings, surplus trailing fields, `string_view` / `binary_view` size counting, the save-scan budget (`MAX_SCAN_BYTES`) and the
missing forwarded headers are fixed. The later product review is in `SECOND_REVIEW_PRODUCT.md`.
