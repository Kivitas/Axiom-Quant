# Consolidated findings: first critique cycle

Five independent critics reviewed the tree after the first implementation wave. No critical findings.
Evidence is in the individual reports beside this file.

| Priority | Findings | Theme | Assigned to |
|---|---|---|---|
| High | CM-01, CM-02 | HAR-RV forecast far too low; Sun-Abraham silent garbage | math (done, `35a9437`) |
| High | CS-01, CS-02 | small xlsx / Parquet files use ~500 MB before refusal | server |
| High | CR-01, CR-02, CR-03, CA-01 | indicators and simulators bypass caps; queued jobs starve the server; GARCH-VaR at 100k | server |
| High | CU-01, CU-02 | day-first dates read month-first; junk uploads accepted | server (+ UI control) |
| High | CU-03..06 | "null" printed; incomplete README pip line; missing column control; `adj_close` ignored | UI / docs |
| Medium | CM-03..05 | causal and rank-test statistics | math (done) |
| Medium | CS-03, CS-04, CR-04, CR-05, CA-02, CA-03 | missing slots, tunnel Host forging, save cost, CI gaps, provenance, data pins | server |
| Medium | CA-06, remaining CU medium | stale documentation; UX defects | docs / UI |
| Low | CS-05..10, CR-06..08, CM-06..12, CA-04, CA-05, CA-07, CU low | see reports | with their owner |

## Upload date contract (shared between server and UI)

`POST /api/uploads` accepts an optional form field `date_order` = `dmy` or `mdy`. Without it, ISO dates and
columns that can only be read one way are parsed automatically; a genuinely ambiguous column is refused with a
422 `UploadError` whose message names `date_order`.
