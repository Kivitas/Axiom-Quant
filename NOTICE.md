# Third-party and derived-work notices

## `axiom/decide/arlo_head.py`

A standalone port (own config and RMSNorm, cached-state training loop, set-attention ablation switch, masks) of the Arlo decision head.

- Provenance: `Kivitas/inky@8b43285a6b4409ed2360ddf49b7a1b5638ccd8f5` (`inky/arlo.py`), relicensed MIT by the copyright holder (copyright assertion unverified independently within this repository).
- Copyright: (c) 2026 kivitas, owner of `Kivitas/inky`.
- Licence of this file: MIT (full text in the file header).
- No other file from Inky was copied into this repository.

## `third_party/rhen`

RHEN is pinned as a git submodule and used unmodified through `axiom.decide.rhen_import.load_rhen` (see `third_party/rhen/LICENSE`).

## Hugging Face model (not committed; downloaded to `~/.cache/axiom_models`)

`google/bert_uncased_L-2_H-128_A-2` at revision `30b0a37ccaaa32f332884b96992754e246e48c5f`. Its licence terms are those of the upstream model repository; no weights are stored in this repository.
