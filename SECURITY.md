# Security Policy

## Scope

AXIOM is a local quantitative research platform and dashboard. It is **not** production trading infrastructure and is not designed to be exposed directly to the public internet.

## API Keys & Dashboard Security

- Provider API keys are supplied by the user at runtime, held in server memory only, and redacted by the provider logging filter. Never commit keys to git or save them in files.
- The local FastAPI server binds to `127.0.0.1` over plain HTTP by default. Do **not** bind it to `0.0.0.0` or expose it behind an unauthenticated public proxy.
- Binding to loopback does not by itself protect against web pages: the server also allow-lists `Host` names (DNS rebinding), refuses cross-origin writes, sends a strict Content-Security-Policy and bounds request, upload and compute sizes (docs/APP_API.md, addendum 2026-12-23).
- There is **no authentication**: any local user or process that can reach the port can read loaded data and use your keys. Do not run it on a shared host or forward the port.
- A request that carries forwarding headers (`X-Forwarded-For`, `Forwarded`, ...) under a loopback `Host` name is refused except on the webhook path, so a tunnel that rewrites `Host` does not expose the API. This is a safeguard, not authentication: a raw TCP forward adds no headers. `AXIOM_ALLOW_FORWARDED=1` turns it off (only behind a private proxy).
- `python -m axiom.app` runs computations in worker processes. A worker gets the request and the datasets it names, not the provider keys, and deletes environment variables whose names look like secrets. This is not a sandbox: a worker runs as your user.
- Uploads, saves and computations are bounded in size and concurrency; request bodies must arrive within 60 s.
- To receive TradingView alerts through a tunnel use `--webhook-host NAME` (never `--allowed-host`), keep the public `Host` header, and forward only the webhook path.
- Server logs contain tracebacks with key-like values redacted; redaction is pattern based, so review logs before sharing them.
- Saved research files are written locally under `AXIOM_HOME` with mode `0600` and strip raw provider rows by design.
- Do not load untrusted PyTorch checkpoints; `axiom.decide.hybrid` uses `weights_only=True`.

## Reporting a Vulnerability

Please report security issues privately via GitHub Security Advisories on [Kivitas/Axiom-Quant](https://github.com/Kivitas/Axiom-Quant/security/advisories) rather than opening a public issue. Include a minimal reproduction and affected file paths.

## Known dependency exception

CVE-2026-137940 (integer overflow in Pillow's `ImageMath`) has no fixed release as of 2026-12-23. Pillow arrives through
matplotlib; neither AXIOM nor matplotlib calls `ImageMath`. CI's `audit` job ignores only this identifier; remove the
exception when a fixed version is published.
