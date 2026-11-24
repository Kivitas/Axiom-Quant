//! Property tests (proptest) on random event streams. Each property checks one invariant family after
//! EVERY event; see tests/common/mod.rs. With a `mutant_*` feature these are expected to FAIL.
mod common;
use axiom_engine::*;
use common::*;
use proptest::prelude::*;

const TICKS: usize = 256;
const MID: i64 = 128;

fn price() -> impl Strategy<Value = i64> {
    prop_oneof![
        20 => (MID - 8)..=(MID + 8),
        1 => Just(0i64), 1 => Just(-3i64), 1 => Just(TICKS as i64), 1 => Just(TICKS as i64 - 1), 1 => Just(1i64),
        1 => Just(i64::MAX), 1 => Just(1i64 << 40),
    ]
}
fn qty() -> impl Strategy<Value = i64> {
    prop_oneof![
        20 => 1i64..=25,
        1 => Just(0i64), 1 => Just(-1i64), 1 => Just(MAX_QTY), 1 => Just(MAX_QTY + 1), 1 => Just(i64::MIN),
    ]
}
fn side() -> impl Strategy<Value = Side> {
    prop_oneof![Just(Side::Buy), Just(Side::Sell)]
}
fn tif() -> impl Strategy<Value = Tif> {
    prop_oneof![6 => Just(Tif::Gtc), 2 => Just(Tif::Ioc), 2 => Just(Tif::Fok)]
}
fn cmd() -> impl Strategy<Value = Cmd> {
    let id = 1u64..40;
    prop_oneof![
        45 => (id.clone(), side(), price(), qty(), tif(), prop::bool::weighted(0.1))
            .prop_map(|(id, side, price, qty, tif, post_only)| Cmd::Limit { id, side, price, qty, tif, post_only }),
        12 => (id.clone(), side(), qty()).prop_map(|(id, side, qty)| Cmd::Market { id, side, qty }),
        25 => id.clone().prop_map(|id| Cmd::Cancel { id }),
        18 => (id, price(), qty()).prop_map(|(id, price, qty)| Cmd::Replace { id, price, qty }),
    ]
}
fn stream() -> impl Strategy<Value = Vec<Cmd>> {
    prop::collection::vec(cmd(), 1..250)
}

fn cfg() -> ProptestConfig {
    ProptestConfig { cases: 200, ..ProptestConfig::default() }
}

macro_rules! prop_family {
    ($name:ident, $cap:expr, $tags:expr) => {
        proptest! {
            #![proptest_config(cfg())]
            #[test]
            fn $name(cmds in stream()) {
                let (errs, _) = run_checked(&cmds, $cap, TICKS);
                let bad = tagged(&errs, $tags);
                prop_assert!(bad.is_empty(), "{:?}", bad);
            }
        }
    };
}

// book never crossed/locked, structure consistent, FIFO within a level (arrival order along each queue)
prop_family!(never_crossed_fifo_structure, 64, &["cross", "fifo", "invariant", "seq"]);
// submitted = filled + resting + cancelled + rejected; fills never exceed order quantity
prop_family!(quantity_conservation_and_fill_bounds, 64, &["conserve", "fills"]);
// price-time priority: makers are the front of the opposite book, in order, at maker prices
prop_family!(price_time_priority, 64, &["priority"]);
// IOC / FOK / market / post-only semantics
prop_family!(ioc_fok_semantics, 64, &["ioc_fok", "cancel"]);
// replace: reduce keeps priority; price change or increase goes to the back
prop_family!(replace_priority_rule, 64, &["replace"]);
// rejects leave the book untouched and carry the right code
prop_family!(rejects_are_clean, 64, &["reject"]);
// tiny pool: POOL_FULL path keeps everything consistent
prop_family!(small_pool_exhaustion, 6, &["cross", "fifo", "invariant", "conserve", "fills", "priority", "reject", "replace", "ioc_fok", "cancel"]);

proptest! {
    #![proptest_config(cfg())]
    #[test]
    fn deterministic_replay(cmds in stream()) {
        let (_, a) = run_checked(&cmds, 64, TICKS);
        let (_, b) = run_checked(&cmds, 64, TICKS);
        prop_assert_eq!(&a, &b);
        // and with the scalar scan path forced: identical output
        let mut e = Engine::new(64, TICKS);
        e.set_avx2(false);
        let mut s = VecSink::default();
        for c in &cmds { e.process(*c, &mut s); }
        prop_assert_eq!(&a, &s.0);
    }
}
