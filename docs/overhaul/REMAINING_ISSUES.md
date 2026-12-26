# Remaining issues (2026-12-26, release 0.3.0)

No finding rated critical was reported in any review round. Ordered by what to do first.

## Needs an owner decision
1. Authentication for the app (SEC-07).
2. May uploads persist on disk? Without that, datasets are lost on restart and "Run again" needs the data loaded again (CU-23).
3. Who is the primary user, and is the library a product of its own? Which modules, if any, to delete.
4. Differing defaults between tools: slippage 2 vs 5 bps, slow window 100 vs 50 (CU-19).
5. Live provider checks (needs keys).
6. Pin CI actions by SHA.

## Correctness and evidence
7. 33 recorded real-data results still predate the 0.3.0 corrections because six of their input files are no longer published in the
   pinned form (`docs/BENCHMARK_REGENERATION.md`). Owner decision: pin the current versions and replace those results, or keep them.
   `make data` and `make reproduce` fail from a clean clone for the same reason.
8. No market-data provider has been called live; `nasdaqdata`'s key test reports success without a request (BE-20).
9. CM-11 unverified; CM-12 caveat only; McCrary under strong skew.
10. Provider-row stripping in saves is heuristic (BE-06).
11. `calibrate_heston` / `calibrate_bates` keep N=128 without the fourth cumulant (errors up to about 0.30 at T=10, LIMITATIONS 59).
12. The Taylor rule with instruments returns a `nan`
    first-stage F; iterated `linear_gmm` has no convergence flag.
13. NUTS on the banana target at `delta=0.8` (LIMITATIONS 19).
14. QIS was not compared with the authors' output.

## Reliability and operations
15. No constraints file for Python dependencies.
16. Pillow CVE-2026-137940 exception: remove when a fixed release exists.
17. Cause of one early browser-test failure unconfirmed.
18. Not tested: macOS 12 to 14 and desktop Windows themselves (CI uses macOS 15 and Windows Server 2025), Firefox, Safari, screen
    readers. Browser tests run on Linux only.
19. `engine/Cargo.toml` is still at 0.2.0; the Python package is 0.3.0.

## Product and code
20. No column-mapping control for uploads.
21. Partial UX items: provider layout, confirmations, per-column units and y-axis labels from the server, field-level server
    errors (UX-07, 12, 14, 26, 27, 28, 33; CU-06, 10, 13, 20).
22. Architecture findings ARCH-10, 14 and 15 not fixed; 09, 12 and 17 partly (`ARCHITECTURE_AUDIT.md`).
23. A Johansen call can use about 1.5 GB of memory, so three at once about 4.5 GB.
24. `var_es` with GARCH at 100 000 rows and large SVI chains remain slow.
25. Parts of the second server review's probes were not repeated (CS-06, 08, 10; CR-05 to 08; CA-04, 05, 07).
26. The `app_current_*` and `app_v030_*` screenshots in `docs/figures/` show the 0.3.0 front end. The other app screenshots (`app_v2_*`, `app_v3_*` including
    `app_v3_realserver_testfile_*`, and the `*_mock_fixture_*` set) predate it.
27. Display: the "Per column" table of the data-snooping analysis is wider than the page on desktop and scrolls sideways (the survivors
    are listed again below it); the axis of a nearly constant series is stretched, so a flat GARCH forecast can look like a steep line;
    the strategy tester's text names the option `compare_rules` instead of its label.
28. A user column named exactly `preview_rows` is dropped from saves, so "Run again" reports it as a difference.
