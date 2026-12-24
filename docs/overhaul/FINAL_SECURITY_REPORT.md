# Final security report (2026-12-24)

This is an internal review by AI agents. It is not a certification or an independent penetration test.

## Threat model

A single-user app bound to `127.0.0.1`, reached by the user's own browser. **There is no authentication.**

## Fixed

Host allow-list (DNS rebinding); cross-origin write refusal; dependency floors that close cross-site JSON posts and known
advisories; request, upload, expanded-size, row and concurrency limits; Content-Security-Policy and related headers; refusal of
proxy-forwarded requests on loopback names; redacted error logs; escaped exports; validated request shapes; CI with read-only
permissions, timeouts and a `pip-audit` job. Details: `SECURITY_AUDIT.md` and the critique reports.

## Open

| Item | Effect |
|---|---|
| No authentication (SEC-07) | any local user or process reaching the port can read data and use keys. Needs a product decision |
| Raw TCP forwarding adds no headers | the proxy safeguard cannot see it |
| CVE-2026-137940 (Pillow `ImageMath`) | no fixed release; not called here; ignored by name in CI |
| Actions pinned to tags; no lock or constraints file | supply-chain drift |
| Rust dependencies not audited | unknown |
| Redaction is pattern based | review logs before sharing |
| Stripping raw provider rows from saves is heuristic (BE-06) | subsampled, reordered or rescaled values can remain |
| No time limit or cancel for a running computation | a local client can hold all compute slots |
| TimesFM weights not revision-pinned (SEC-14) | research use only |

During the first audit, fuzz requests carrying dummy keys reached the public FRED service. No real key was involved. A pattern
scan of the branch diff found no secrets; it does not prove there are none.
