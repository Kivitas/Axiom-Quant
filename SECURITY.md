# Security Policy

## Scope

AXIOM is a local quantitative research platform and dashboard. It is **not** production trading infrastructure and is not designed to be exposed directly to the public internet.

## API Keys & Dashboard Security

- Provider API keys are supplied by the user at runtime, held in server memory only, and redacted by the provider logging filter. Never commit keys to git or save them in files.
- The local FastAPI server binds to `127.0.0.1` over plain HTTP by default. Do **not** bind it to `0.0.0.0` or expose it behind an unauthenticated public proxy.
- Saved research files are written locally under `AXIOM_HOME` with mode `0600` and strip raw provider rows by design.
- Do not load untrusted PyTorch checkpoints; `axiom.decide.hybrid` uses `weights_only=True`.

## Reporting a Vulnerability

Please report security issues privately via GitHub Security Advisories on [Kivitas/Axiom-Quant](https://github.com/Kivitas/Axiom-Quant/security/advisories) rather than opening a public issue. Include a minimal reproduction and affected file paths.
