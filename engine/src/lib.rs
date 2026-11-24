//! AXIOM engine: a price-time-priority limit-order-book matching engine, bounded lock-free queues
//! (SPSC and MPMC) verified with the loom model checker, and AVX2 kernels with scalar fallbacks.
//!
//! Everything here is research/simulation code. There is no exchange protocol, no network, and
//! one instrument. See `engine/README.md` for semantics and limitations.

pub mod book;
pub mod gen;
pub mod json;
pub mod mpmc;
pub mod mutexq;
pub mod queue;
pub mod simd;
pub mod spsc;
pub mod sync;
pub mod types;

pub use book::Engine;
pub use types::*;
