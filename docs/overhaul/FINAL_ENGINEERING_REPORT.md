# Final engineering report (2026-12-24)

Branch `claude/determined-edison-68qm7c`, from `1ea729a`. Nothing was merged, deployed or published.

## How the work was done

Eight specialist agents audited the repository; implementation agents fixed findings in disjoint files; five fresh critics
reviewed the result; their findings were fixed; two further reviewers checked the fixes, and a narrower third pass checked the
last changes. The orchestrating session reviewed, integrated and tested. All reviewers are AI agents, not independent humans.

## What changed

* **Correctness:** pricing, risk, portfolio and econometrics defects fixed with regression tests.
* **Security and limits:** request checks, size and concurrency limits, safer logs and exports.
* **Data handling:** dates are never guessed; newest-first and epoch dates handled and stated.
* **Interface:** broken default runs, silent column choices, navigation, accessibility and report contents.
* **Architecture:** app split into kernel, routes and errors (`../ARCHITECTURE.md`).
* **Performance:** the measured hotspots (`FINAL_PERFORMANCE_REPORT.md`).
* **Delivery:** wheel includes the front end; CI covers browser, slow, ML, Rust, wheel and audit jobs.
* **Documentation:** operations and methodology guides, configuration example, changelog and limitations.

Some defects were introduced by this work and caught by its reviews, including a date overwrite on upload (fixed in `1c3ca26`)
and a Johansen test that could run for many minutes (fixed in `b63bdfb`). The third check found further defects of this kind, fixed afterwards and verified by tests only. That is a reason to review
the diff before merging.

## Not done

See `REMAINING_ISSUES.md`. No new product features (persistence, job control, live providers) were built.
