## Summary

<!-- Briefly describe what this PR fixes, adds, or improves. -->

## Type of Change

- [ ] Bug fix / numerical hardening
- [ ] New quant, econometrics, finance, or macro module
- [ ] Dashboard / provider / data layer
- [ ] Rust engine / formal verification
- [ ] Documentation / CI / packaging

## Validation Checklist

- [ ] `make lint` (`ruff check .`) passes with zero errors
- [ ] Relevant `pytest` tests pass (and new behavior is validated against a known answer or edge case)
- [ ] `cargo test` passes if `engine/` was modified
- [ ] No secrets, API keys, raw market data, or fabricated results committed
- [ ] `README.md` / `LIMITATIONS.md` updated if scope or caveats changed
