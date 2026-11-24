//! Hand-checked scenarios (expected values derived by hand, not by the engine).
use axiom_engine::*;

fn run(e: &mut Engine, c: Cmd) -> Vec<Event> {
    let mut s = VecSink::default();
    e.process(c, &mut s);
    s.0.into_iter().map(|x| x.1).collect()
}
fn lim(id: u64, side: Side, price: i64, qty: i64) -> Cmd {
    Cmd::Limit { id, side, price, qty, tif: Tif::Gtc, post_only: false }
}

#[test]
fn fifo_and_partial_fill_at_maker_price() {
    let mut e = Engine::new(16, 256);
    run(&mut e, lim(1, Side::Sell, 101, 5));
    run(&mut e, lim(2, Side::Sell, 101, 5));
    run(&mut e, lim(3, Side::Sell, 102, 5));
    let ev = run(&mut e, lim(9, Side::Buy, 103, 8));
    assert_eq!(ev[0], Event::Ack { id: 9, side: Side::Buy, price: 103, qty: 8 });
    assert_eq!(ev[1], Event::Fill { taker: 9, maker: 1, side: Side::Buy, price: 101, qty: 5, maker_left: 0 });
    assert_eq!(ev[2], Event::Fill { taker: 9, maker: 2, side: Side::Buy, price: 101, qty: 3, maker_left: 2 });
    assert_eq!(ev.len(), 3);
    assert_eq!(e.levels(Side::Sell), vec![(101, vec![(2, 2)]), (102, vec![(3, 5)])]);
}

#[test]
fn replace_rules() {
    let mut e = Engine::new(16, 256);
    run(&mut e, lim(1, Side::Buy, 100, 10));
    run(&mut e, lim(2, Side::Buy, 100, 10));
    // reduce keeps priority
    assert_eq!(run(&mut e, Cmd::Replace { id: 1, price: 100, qty: 4 }), vec![Event::Reduce { id: 1, delta: 6, leaves: 4 }]);
    assert_eq!(e.levels(Side::Buy), vec![(100, vec![(1, 4), (2, 10)])]);
    // increase loses priority
    run(&mut e, Cmd::Replace { id: 1, price: 100, qty: 5 });
    assert_eq!(e.levels(Side::Buy), vec![(100, vec![(2, 10), (1, 5)])]);
    // price change to a crossing price trades
    run(&mut e, lim(3, Side::Sell, 105, 2));
    let ev = run(&mut e, Cmd::Replace { id: 2, price: 105, qty: 10 });
    assert!(matches!(ev[2], Event::Fill { taker: 2, maker: 3, side: Side::Buy, price: 105, qty: 2, maker_left: 0 }));
    assert_eq!(e.lookup(2), Some((Side::Buy, 105, 8)));
}

#[test]
fn fok_post_only_market_and_errors() {
    let mut e = Engine::new(2, 256);
    run(&mut e, lim(1, Side::Sell, 101, 5));
    let fok = Cmd::Limit { id: 2, side: Side::Buy, price: 101, qty: 6, tif: Tif::Fok, post_only: false };
    assert_eq!(run(&mut e, fok)[1], Event::Cancel { id: 2, qty: 6, reason: CancelReason::Fok });
    let po = Cmd::Limit { id: 3, side: Side::Buy, price: 101, qty: 1, tif: Tif::Gtc, post_only: true };
    assert_eq!(run(&mut e, po), vec![Event::Reject { id: 3, code: Reject::PostOnlyCross }]);
    assert_eq!(run(&mut e, lim(1, Side::Buy, 50, 1)), vec![Event::Reject { id: 1, code: Reject::DupId }]);
    assert_eq!(run(&mut e, Cmd::Cancel { id: 77 }), vec![Event::Reject { id: 77, code: Reject::UnknownId }]);
    assert_eq!(run(&mut e, lim(4, Side::Buy, 0, 1)), vec![Event::Reject { id: 4, code: Reject::BadPrice }]);
    assert_eq!(run(&mut e, lim(4, Side::Buy, 5, 0)), vec![Event::Reject { id: 4, code: Reject::BadQty }]);
    run(&mut e, lim(5, Side::Buy, 50, 1)); // pool now full (2 live)
    assert_eq!(run(&mut e, lim(6, Side::Buy, 49, 1)), vec![Event::Reject { id: 6, code: Reject::PoolFull }]);
    let ev = run(&mut e, Cmd::Market { id: 7, side: Side::Buy, qty: 9 });
    assert_eq!(ev.last(), Some(&Event::Cancel { id: 7, qty: 4, reason: CancelReason::Market }));
}
