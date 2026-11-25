# A formally verified limit-order-book matching specification and a lock-free Rust engine

*AXIOM project (generated; number-bound to recorded runs)*

## Abstract

We specify price-time-priority matching for a limit order book as an executable model, state
8 invariants, and ask the Z3 solver to prove them by bounded model checking.
8 of 8 invariants were proved at the headline bound; Z3 produced a counterexample for 8 of 8 mutants, 8 counterexamples replayed concretely, and a derandomised random-testing run caught the mutant in every one of its seeds for 8 of 8 mutants.
A Rust matching engine is then tested for conformance against the same specification by differential testing on
simulated order flow, and its lock-free queues are model-checked with loom on small models.
Every differential run produced output identical to the reference, and every engine mutant was caught.
All order flow is simulated; the latency figures come from a shared virtual machine and are not statements about
dedicated hardware or real markets.

## Scope and what is claimed

The claim is narrow. The matching *specification* satisfies the listed invariants *within the bounds that were
checked*; the Rust *engine* agrees with the specification on the *random* event streams that were tried; and the
lock-free queues pass an exhaustive schedule search on *small* models. None of these is a proof about the engine, about
unbounded sizes, or about real exchange behaviour. Claims about what formal methods are generally good for are
widely repeated in the engineering literature **[UNVERIFIED]** and are not evidenced here.

## The specification and its invariants

The model keeps both sides of the book as price levels holding first-in first-out queues of resting orders. An incoming order
may be a limit order (good-till-cancel or immediate-or-cancel), a market order or a cancel. The invariants are listed in
Table 1. The headline check unrolls the specification for 3 events
on a book with 4 price levels and quantities up to 3; the solver
used was Z3 version 5.4.1, and the whole headline check took
3.7 seconds over 809 term-graph nodes.


**Table 1.** Invariants checked by Z3 at the headline bound (bounded model checking, unrolling the specification).

| id | statement | Z3 verdict | seconds |
|---|---|---|---|
| I0 | well-formed: distinct sequence numbers, seq < nxt, prices/quantities in bounds | proved | 0.50 |
| I1 | book not crossed (best bid < best ask) | proved | 0.32 |
| I2 | quantity conservation (incoming = fills + rested + cancelled; book total moves by exactly fills/rested/cancelled) | proved | 1.1 |
| I3 | every fill is at the resting order's price and within the incoming limit | proved | 0.31 |
| I4 | price priority (no fill at a worse price while a better resting price had quantity left) | proved | 0.40 |
| I5 | time priority (no fill while an older order at the same price had quantity left) | proved | 0.37 |
| I6 | no negative quantities; fills > 0 and <= both orders' remaining quantity | proved | 0.42 |
| I7 | IOC / market orders never rest | proved | 0.35 |

*Verdicts are read from the record; a verdict other than proved would appear here unchanged.*



![Figure 1](../../../docs/figures/lob_formal_proved_table.png)

**Figure 1.** Z3 verdict per invariant and bound, as plotted from the proof record. *Source: record p6lob_proofs, run 1a0f238dc53c, code aa697eba2f; simulated data; figure file lob_formal_proved_table.png carries its own provenance footer.*


**Arithmetic encodings.**  Quantity conservation was also checked with machine integers because overflow is a
classical source of matching bugs. Table 2 reports the outcome; entries with a precondition are conditional
on it, and an entry reading `unknown` means the solver gave up, not that the property holds.


**Table 2.** Quantity-conservation checks in alternative arithmetic encodings.

| property | encoding | precondition | verdict | seconds |
|---|---|---|---|---|
| U32_CONS | integer, quantities in [0,2^32-1] (exact; no-underflow argument) | False | proved | 0.63 |
| U32_DEPTH | integer, quantities in [0,2^32-1] with mod 2^32 | False | counterexample | 3.6 |
| U32_DEPTH | integer, quantities in [0,2^32-1] with mod 2^32 | True | proved | 3.7 |
| BV_DEPTH | bit-vector, 32-bit quantities, free (non-deterministic) maker selection | False | counterexample | 2.5 |
| BV_CONS | bit-vector, 2-bit quantities, free (non-deterministic) maker selection | False | proved | 1.1 |
| BV_CONS | bit-vector, 3-bit quantities, free (non-deterministic) maker selection | False | proved | 17 |
| BV_DEPTH | bit-vector, 8-bit quantities, free (non-deterministic) maker selection | True | proved | 13 |
| BV_CONS | bit-vector, 8-bit quantities, free (non-deterministic) maker selection | False | unknown | 45 |


## Do the checks bite? Mutation testing

A verifier that never fails proves nothing, so the specification was mutated on purpose
(8 mutants, listed in Table 3). The unmutated specification was checked
by the same random-testing procedure as a control: it was flagged as buggy in
0 of 5 seeds.


**Table 3.** Mutants of the specification. Each is a deliberate bug; a verifier that cannot see it proves nothing.

| mutation | Z3 | violated | replay confirmed | random testing caught (seeds) |
|---|---|---|---|---|
| fill_at_incoming_price | counterexample | ['I3', 'I4'] | True | 5 of 5 |
| lifo_in_level | counterexample | ['I5'] | True | 5 of 5 |
| locked_book_allowed | counterexample | ['I1'] | True | 5 of 5 |
| ioc_remainder_rests | counterexample | ['I7'] | True | 5 of 5 |
| double_count_fill | counterexample | ['I2'] | True | 5 of 5 |
| skip_price_priority | counterexample | ['I4'] | True | 5 of 5 |
| partial_off_by_one | counterexample | ['I2', 'I6'] | True | 5 of 5 |
| ignore_limit | counterexample | ['I3'] | True | 5 of 5 |


Z3 returned a counterexample for every mutant, and the counterexample was replayed concretely in
8 of 8 cases.
Random testing with the same fixed budget also caught every mutant in every seed, so on this small set it was not weaker than
the solver; the solver's advantage is a guarantee at the bound rather than extra bug-finding power here.
The set of mutants was chosen by the implementer and is small; it is a sanity check, not a coverage measure.


![Figure 2](../../../docs/figures/lob_formal_mutation_results.png)

**Figure 2.** Specification mutants: Z3 counterexamples versus a derandomised random-testing baseline. *Source: record p6lob_mutants, run fdaa730edafb, code 3002343b54+dirty; simulated data; figure file lob_formal_mutation_results.png carries its own provenance footer.*


## Conformance of the Rust engine

The engine's own test suite ran 21 passing tests with
0 failures and 0
linter warnings. A differential harness fed the same simulated event streams to the engine and to the reference model and
compared every output line: 8 streams, in total
35520 input events and
50391 output lines. Separately,
5 of 5
deliberate engine bugs were caught by the differential harness and
5 of 5 by the unit tests.
Differential testing is random, not exhaustive, and the simulated flow is not exchange data.

## Lock-free queues

The single-producer and multi-producer queues were model-checked with loom, which explores thread interleavings
exhaustively *for small models*. The record holds 8 models, of which
8 behaved as required; the required outcome includes failing on the
deliberately broken variants, which is what shows that loom can see the ordering bugs in question. The longest model took
28.7 seconds.

## Latency, honestly

Measurements ran on 4 shared virtual CPUs
(Intel(R) Xeon(R) Processor @ 2.10GHz); the record notes: “shared 4-vCPU cloud VM, no core isolation, other jobs running; NOT production/colocated numbers”. The timer
itself costs a median of 45 ns per call, so the fastest
operations are close to the measurement floor. Table 4 shows the per-operation latencies and, in the last columns,
how far the p99 latency moved between 10 repeats of the same workload.


**Table 4.** Engine latency in nanoseconds per operation (first repeat; the final columns give the spread of p99 over all repeats).

| operation | p50 | p99 | p99.99 | p99 min over repeats | p99 max over repeats |
|---|---|---|---|---|---|
| limit insert | 103 | 392 | 23743 | 333 | 392 |
| marketable limit | 102 | 364 | 24879 | 234 | 385 |
| cancel | 198 | 504 | 29679 | 317 | 504 |
| replace | 133 | 437 | 25599 | 207 | 444 |



![Figure 3](../../../docs/figures/lob_latency.png)

**Figure 3.** Per-operation engine latency on simulated order flow (shared 4-vCPU cloud VM without core isolation; tails include VM scheduling noise; SIMULATED order flow). *Source: record lob_engine_perf, run 25e087b03fe0, code aa697eba2f; simulated data; figure file lob_latency.png carries its own provenance footer.*


Table 5 compares the lock-free queues with a mutex-protected queue.
Averaged over all repeats, the lock-free multi-producer queue had the lower p99 queue latency
(868255 ns versus
6468238 ns for the mutex).
Saturated throughput was higher for the lock-free queue on average.
Scheduler noise on a shared machine dominates the far tail, so these are statements about this machine and this synthetic
workload only.


**Table 5.** Queue comparison (first repeat), paced at a fixed inter-arrival gap, and saturated throughput.

| queue | latency p50 (ns) | p99 (ns) | p99.9 (ns) | saturated msgs/s |
|---|---|---|---|---|
| lock-free SPSC | 340 | 16991 | 164223 | 5812838 |
| lock-free MPMC | 352 | 84927 | 334079 | 4649066 |
| mutex-protected | 473 | 105151 | 1131519 | 1929919 |



![Figure 4](../../../docs/figures/lob_queues.png)

**Figure 4.** Queue latency, lock-free versus mutex-protected, paced and saturated. *Source: record lob_engine_perf, run 25e087b03fe0, code aa697eba2f; simulated data; figure file lob_queues.png carries its own provenance footer.*


## Limitations

- The solver proves the *specification*, at bounded size (up to 5 resting slots per
side in the scaling study, small price and quantity ranges), not the Rust engine and not concurrency.

- Engine conformance rests on random differential testing and a small set of mutants chosen by the implementer; absence of
a counterexample is not a proof.

- The loom models are small (few threads, few operations); the broken-variant checks show sensitivity but not coverage.

- Fuzzing was property-test based; a coverage-guided fuzzer was not available in the build environment.

- All order flow is synthetic. Nothing here is calibrated to, or says anything about, a real exchange, and the latency
tails reflect a shared virtual machine.

- One record (code version 3002343b54+dirty) was produced from a working tree with uncommitted
changes; it should be regenerated from a clean commit before this paper is cited.

- The bounded unrolling depth for the headline result was 3 events; behaviour
beyond that depth is untested by the solver.

## Conclusion

Within the stated bounds, the specification satisfies all of its invariants, the checks detect the deliberate bugs, and the
engine agrees with the specification on the simulated flow that was tried. That is a modest, bounded assurance, and the
limitations above say exactly how modest.

## Record provenance


| record | run id | code version | data | seed |
|---|---|---|---|---|
| lob_engine_loom | 33bd83bb6341 | aa697eba2f | synthetic | 12345 |
| lob_engine_mutants | 3f352c2df7f8 | aa697eba2f | synthetic | 12345 |
| lob_engine_perf | 25e087b03fe0 | aa697eba2f | synthetic | 12345 |
| lob_engine_verification | f93086e35be2 | aa697eba2f | synthetic | 12345 |
| p6lob_mutants | fdaa730edafb | 3002343b54+dirty | synthetic | 0 |
| p6lob_proofs | 1a0f238dc53c | aa697eba2f | synthetic | 0 |


## References


- **LIMITATIONS**: AXIOM LIMITATIONS.md, items on the LOB engine and the formal specification (internal document).
- **CONTRIBUTING**: AXIOM docs/CONTRIBUTING.md, integrity rules (internal document).

