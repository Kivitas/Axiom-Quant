# Remaining issues (2026-12-24)

No finding rated critical was reported in any review round. Ordered by what to do first.

## Needs an owner decision
1. Authentication for the app (SEC-07).
2. May uploads persist on disk? Without that, datasets are lost on restart and saved results cannot be re-run (CU-23).
3. Who is the primary user, and is the library a product of its own?
4. Differing defaults between tools: slippage 2 vs 5 bps, slow window 100 vs 50 (CU-19).

## Correctness and evidence
5. Recorded results not regenerated; `make data` and `make reproduce` fail from a clean clone.
6. No market-data provider has been called live; `nasdaqdata`'s key test reports success without a request (BE-20).
7. CM-11 unverified; CM-12 caveat only; McCrary under strong skew.
8. Provider-row stripping in saves is heuristic (BE-06).

## Reliability and operations
9. No time limit or cancel for running computations (BE-03, CR-03).
10. No time or memory regression guard (CR-05); CI actions not SHA-pinned, no constraints file, Rust not audited.
11. Pillow CVE-2026-137940 exception: remove when a fixed release exists.
12. Cause of one early browser-test failure unconfirmed.

## Product and code
13. Semicolon / decimal-comma files are refused; no column-mapping or sort control for shuffled files.
14. Partial UX items: provider layout, confirmations, per-column units and y-axis labels from the server, field-level server
    errors (UX-07, 12, 14, 26, 27, 28, 33; CU-06, 10, 13, 20).
15. Architecture findings ARCH-10, 14 and 15 not fixed; 09, 12 and 17 partly (`ARCHITECTURE_AUDIT.md`).
16. A Johansen call can use about 1.5 GB of memory, so three at once about 4.5 GB.
17. `var_es` with GARCH at 100 000 rows and large SVI chains remain slow.
18. Parts of the second server review's probes were not repeated (CS-06, 08, 10; CR-05 to 08; CA-04, 05, 07).
