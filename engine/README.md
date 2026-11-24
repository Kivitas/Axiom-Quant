# AXIOM engine (Rust): limit-order-book matching, lock-free queues, AVX2 kernels

Research/simulation code. No exchange protocol, no network, one instrument, integer ticks. All benchmark data are
simulated (`axiom/lob/flow.py`).

## Build and run

```bash
cd engine
cargo build --release --bins            # target/release/axiom_engine (CLI), target/release/axiom_bench
cargo test --release                    # unit, proptest, fuzzer, allocation, semantics, SIMD-vs-scalar tests
cargo clippy --release --all-targets    # clean
# loom model checking of the queues (separate target dir because of --cfg loom; ~1 min):
RUSTFLAGS="--cfg loom" cargo test --release --test loom_queues --target-dir target/loom
# mutation check: each deliberate bug must make the property tests fail
cargo test --release --features mutant_fifo --test properties    # also mutant_lock, mutant_ioc, mutant_prio, mutant_price
# benchmark binary (prints one JSON document; the Python benchmark runs it several times)
./target/release/axiom_bench [--quick] [--pin 0|1] [--seed N]
```

CLI: `axiom_engine [--capacity N] [--ticks N] [--scalar] < events.jsonl > out.jsonl`. Python wrappers:
`axiom/lob/replay.py` (builds with cargo on demand; raises `EngineUnavailable` if cargo is missing) and the oracle
`axiom/lob/reference.py`.

## Event protocol (JSONL)

Input (flat objects; unknown keys ignored; anything unparseable gives `reject ... BAD_INPUT`):
`{"op":"limit","id":1,"side":"B","price":100,"qty":5,"tif":"GTC|IOC|FOK","post_only":false}`,
`{"op":"market","id":2,"side":"S","qty":3}`, `{"op":"cancel","id":1}`, `{"op":"replace","id":1,"price":101,"qty":4}`, `{"op":"snapshot"}`.
Output lines carry a global sequence number `seq`: `ack`, `fill` (taker, maker, maker price, qty, maker_left), `cancel` (reason
`user|ioc|fok|mkt|replace`), `reduce`, `reject` (codes `BAD_QTY BAD_PRICE DUP_ID UNKNOWN_ID POST_ONLY_CROSS POOL_FULL BAD_INPUT`), `snap`.

## Semantics

* Price-time priority, fills at the maker's price. Quantities 1..=2^30, prices `1..ticks-1`.
* Limit: validated in the order BAD_QTY, BAD_PRICE, DUP_ID, POST_ONLY_CROSS, POOL_FULL; acked; matched; GTC rests the remainder, IOC cancels it,
  FOK is all-or-nothing (a failed FOK acks and cancels the whole quantity). Market = IOC without a price limit.
* Replace(id, price, qty), `qty` = new total open quantity: same price and qty <= open qty reduces in place and KEEPS priority;
  otherwise cancel/replace: old quantity cancelled, re-acked, re-enters at the BACK of its level, may match immediately.
* No self-trade prevention (no participant identity in the protocol). Ids are unique among live orders and reusable afterwards.

## Design

* Fast path: fixed array-indexed ladder (one level per tick per side) + occupancy bitmap; O(1) insert/cancel/best-price with no allocation,
  memory proportional to the tick range. (A BTreeMap variant was not implemented: the bounded range makes the array strictly cheaper.)
* Slab arena for orders with intrusive doubly linked FIFO queues; open-addressing id table with backward-shift deletion. After
  construction `Engine::process` does not touch the heap (`tests/alloc.rs` counts allocations). Events go to a caller-supplied `Sink`.
* Queues (`spsc.rs`, `mpmc.rs`, `mutexq.rs`): memory-ordering arguments are in the module comments and checked by loom; `Spsc<T, true>` and
  `Mpmc<T, true>` are deliberately broken (Relaxed publish) variants that loom must reject. 64-byte padding is proved in layout tests.
* SIMD (`simd.rs`): AVX2 behind `is_x86_feature_detected!`, scalar fallback, equality verified by proptest; whether it helps is measured, not assumed.

## Limitations

Shared-VM timings (no core isolation), simulated flow, loom covers small models only, the fuzzer is custom (no libFuzzer, no coverage
feedback), `mutant_*` features exist only for the mutation check and must never be enabled otherwise.
