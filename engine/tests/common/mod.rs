//! Shared checker: runs a command stream through the engine and verifies every property after every event.
//! Returns (tag, message) pairs; an empty list means all properties held.
#![allow(dead_code)]
use axiom_engine::*;

pub type Errs = Vec<(&'static str, String)>;

fn flat(l: &[(u32, Vec<(u64, u32)>)]) -> Vec<(u32, u64, u32)> {
    l.iter().flat_map(|(p, q)| q.iter().map(move |(id, qty)| (*p, *id, *qty))).collect()
}

#[allow(clippy::too_many_arguments)]
fn check_fills(
    errs: &mut Errs,
    n: usize,
    taker: u64,
    side: Side,
    limit: Option<u32>,
    qty: u32,
    fills: &[Event],
    opp_pre: &[(u32, u64, u32)],
) -> u32 {
    let mut total = 0u32;
    for (k, f) in fills.iter().enumerate() {
        let Event::Fill { taker: t, maker, side: sd, price, qty: fq, maker_left } = *f else { unreachable!() };
        if t != taker || sd != side {
            errs.push(("fills", format!("cmd {n}: fill taker/side mismatch")));
        }
        // price-time priority: makers must be exactly the front of the flattened opposite book, in order
        match opp_pre.get(k) {
            Some(&(p, id, q)) => {
                if id != maker || p != price {
                    errs.push(("priority", format!("cmd {n}: fill {k} maker {maker}@{price}, expected {id}@{p}")));
                }
                if fq == 0 || fq > q || maker_left != q - fq {
                    errs.push(("fills", format!("cmd {n}: bad fill qty {fq} (maker had {q}, left {maker_left})")));
                }
            }
            None => errs.push(("priority", format!("cmd {n}: fill beyond available liquidity"))),
        }
        if k + 1 < fills.len() && maker_left != 0 {
            errs.push(("priority", format!("cmd {n}: moved to next maker before exhausting the first")));
        }
        if let Some(l) = limit {
            let bad = if side == Side::Buy { price > l } else { price < l };
            if bad {
                errs.push(("fills", format!("cmd {n}: fill at {price} violates limit {l}")));
            }
        }
        total += fq;
    }
    if total > qty {
        errs.push(("fills", format!("cmd {n}: overfill {total} > {qty}")));
    }
    total
}

pub fn run_checked(cmds: &[Cmd], cap: usize, ticks: usize) -> (Errs, Vec<(u64, Event)>) {
    let mut e = Engine::new(cap, ticks);
    let mut errs: Errs = vec![];
    let mut all: Vec<(u64, Event)> = vec![];
    let (mut acked, mut fillq, mut canc, mut subm, mut acked_new, mut rej_valid) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    let mut last_seq = 0u64;
    for (n, &cmd) in cmds.iter().enumerate() {
        let pre_b = e.levels(Side::Buy);
        let pre_a = e.levels(Side::Sell);
        let id_of = match cmd {
            Cmd::Limit { id, .. } | Cmd::Market { id, .. } | Cmd::Cancel { id } | Cmd::Replace { id, .. } => id,
        };
        let pre_look = e.lookup(id_of);
        let mut sink = VecSink::default();
        e.process(cmd, &mut sink);
        let evs: Vec<Event> = sink.0.iter().map(|x| x.1).collect();
        if let Err(m) = e.check_invariants() {
            let tag = if m.contains("CROSSED") {
                "cross"
            } else if m.contains("FIFO") {
                "fifo"
            } else {
                "invariant"
            };
            errs.push((tag, format!("cmd {n} {cmd:?}: {m}")));
        }
        for (s, _) in &sink.0 {
            if *s != last_seq + 1 {
                errs.push(("seq", format!("cmd {n}: seq {s} after {last_seq}")));
            }
            last_seq = *s;
        }
        all.extend(sink.0.iter().cloned());
        for ev in &evs {
            match *ev {
                Event::Ack { qty, .. } => acked += qty as u64,
                Event::Fill { qty, .. } => fillq += qty as u64,
                Event::Cancel { qty, .. } => {
                    canc += qty as u64;
                    if qty == 0 {
                        errs.push(("fills", format!("cmd {n}: zero-qty cancel")));
                    }
                }
                Event::Reduce { delta, .. } => canc += delta as u64,
                Event::Reject { .. } => {}
            }
        }
        let post_b = e.levels(Side::Buy);
        let post_a = e.levels(Side::Sell);
        let rejected = evs.iter().find_map(|x| if let Event::Reject { code, .. } = x { Some(*code) } else { None });
        // value-validity (independent of book state) -> expected rejection codes
        let qv = |q: i64| (1..=MAX_QTY).contains(&q);
        let pv = |p: i64| p >= 1 && p < ticks as i64;
        if let Some(code) = rejected {
            if evs.len() != 1 {
                errs.push(("reject", format!("cmd {n}: reject with extra events")));
            }
            if pre_b != post_b || pre_a != post_a {
                errs.push(("reject", format!("cmd {n}: rejected command changed the book")));
            }
            if let Cmd::Limit { qty, .. } | Cmd::Market { qty, .. } = cmd {
                if qv(qty) {
                    rej_valid += qty as u64;
                }
                subm += if qv(qty) { qty as u64 } else { 0 };
            }
            let exp_bad = match cmd {
                Cmd::Limit { qty, price, .. } => (!qv(qty), qv(qty) && !pv(price)),
                Cmd::Market { qty, .. } => (!qv(qty), false),
                Cmd::Replace { qty, price, .. } => (!qv(qty) && pre_look.is_some(), !pv(price) && qv(qty) && pre_look.is_some()),
                Cmd::Cancel { .. } => (false, false),
            };
            if exp_bad.0 && code != Reject::BadQty || (exp_bad.1 && code != Reject::BadPrice) {
                errs.push(("reject", format!("cmd {n} {cmd:?}: code {code:?}")));
            }
            if let Cmd::Cancel { .. } = cmd {
                if pre_look.is_some() || code != Reject::UnknownId {
                    errs.push(("reject", format!("cmd {n}: bad cancel reject")));
                }
            }
            if matches!(cmd, Cmd::Replace { .. }) && pre_look.is_none() && code != Reject::UnknownId {
                errs.push(("reject", format!("cmd {n}: replace of unknown id gave {code:?}")));
            }
            continue;
        }
        let fills: Vec<Event> = evs.iter().filter(|x| matches!(x, Event::Fill { .. })).cloned().collect();
        let cancels: Vec<Event> = evs.iter().filter(|x| matches!(x, Event::Cancel { .. })).cloned().collect();
        let live_after = e.lookup(id_of);
        match cmd {
            Cmd::Limit { id, side, price, qty, tif, post_only } => {
                subm += qty as u64;
                acked_new += qty as u64;
                let (p, q) = (price as u32, qty as u32);
                if evs[0] != (Event::Ack { id, side, price: p, qty: q }) {
                    errs.push(("fills", format!("cmd {n}: first event not the ack")));
                }
                let opp = flat(if side == Side::Buy { &pre_a } else { &pre_b });
                let tot = check_fills(&mut errs, n, id, side, Some(p), q, &fills, &opp);
                if post_only && tot > 0 {
                    errs.push(("ioc_fok", format!("cmd {n}: post-only order traded")));
                }
                match tif {
                    Tif::Fok => {
                        let ok = (tot == q && cancels.is_empty())
                            || (tot == 0 && cancels == [Event::Cancel { id, qty: q, reason: CancelReason::Fok }]);
                        if !ok || live_after.is_some() {
                            errs.push(("ioc_fok", format!("cmd {n}: FOK not all-or-nothing (filled {tot}/{q})")));
                        }
                        // FOK must fill iff enough crossing liquidity existed
                        let avail: u64 = opp
                            .iter()
                            .filter(|(pp, _, _)| if side == Side::Buy { *pp <= p } else { *pp >= p })
                            .map(|x| x.2 as u64)
                            .sum();
                        if (avail >= q as u64) != (tot == q) {
                            errs.push(("ioc_fok", format!("cmd {n}: FOK decision wrong (avail {avail}, qty {q})")));
                        }
                    }
                    Tif::Ioc => {
                        let want: Vec<Event> = if tot < q {
                            vec![Event::Cancel { id, qty: q - tot, reason: CancelReason::Ioc }]
                        } else {
                            vec![]
                        };
                        if cancels != want || live_after.is_some() {
                            errs.push(("ioc_fok", format!("cmd {n}: IOC remainder handling wrong")));
                        }
                    }
                    Tif::Gtc => {
                        let want = (tot < q).then_some((side, p, q - tot));
                        if live_after != want || !cancels.is_empty() {
                            errs.push(("fills", format!("cmd {n}: GTC remainder {live_after:?} != {want:?}")));
                        }
                    }
                }
            }
            Cmd::Market { id, side, qty } => {
                subm += qty as u64;
                acked_new += qty as u64;
                let q = qty as u32;
                let opp = flat(if side == Side::Buy { &pre_a } else { &pre_b });
                let tot = check_fills(&mut errs, n, id, side, None, q, &fills, &opp);
                let want: Vec<Event> =
                    if tot < q { vec![Event::Cancel { id, qty: q - tot, reason: CancelReason::Market }] } else { vec![] };
                if cancels != want || live_after.is_some() {
                    errs.push(("ioc_fok", format!("cmd {n}: market remainder handling wrong")));
                }
                // a market order trades until it is filled or the book side is empty
                if tot < q && !opp.is_empty() && fills.len() != opp.len() {
                    errs.push(("priority", format!("cmd {n}: market stopped early")));
                }
            }
            Cmd::Cancel { id } => {
                let (_, _, q) = pre_look.unwrap();
                if evs != [Event::Cancel { id, qty: q, reason: CancelReason::User }] || live_after.is_some() {
                    errs.push(("cancel", format!("cmd {n}: bad cancel result")));
                }
            }
            Cmd::Replace { id, price, qty } => {
                let (sd, pp, pq) = pre_look.unwrap();
                let (p, q) = (price as u32, qty as u32);
                if p == pp && q <= pq {
                    if evs != [Event::Reduce { id, delta: pq - q, leaves: q }] || live_after != Some((sd, p, q)) {
                        errs.push(("replace", format!("cmd {n}: in-place reduce wrong: {evs:?}")));
                    }
                    // time priority kept: queue order at that level unchanged
                    let (b, a) = (if sd == Side::Buy { &pre_b } else { &pre_a }, if sd == Side::Buy { &post_b } else { &post_a });
                    let ids = |l: &Vec<(u32, Vec<(u64, u32)>)>| {
                        l.iter().find(|x| x.0 == p).map(|x| x.1.iter().map(|y| y.0).collect::<Vec<_>>())
                    };
                    if ids(b) != ids(a) {
                        errs.push(("replace", format!("cmd {n}: reduce changed queue order")));
                    }
                } else {
                    acked_new += 0;
                    if evs[0] != (Event::Cancel { id, qty: pq, reason: CancelReason::Replace })
                        || evs[1] != (Event::Ack { id, side: sd, price: p, qty: q })
                    {
                        errs.push(("replace", format!("cmd {n}: cancel/replace preamble wrong: {evs:?}")));
                    }
                    let opp = flat(if sd == Side::Buy { &pre_a } else { &pre_b });
                    let tot = check_fills(&mut errs, n, id, sd, Some(p), q, &fills, &opp);
                    if tot < q {
                        if live_after != Some((sd, p, q - tot)) {
                            errs.push(("replace", format!("cmd {n}: replaced remainder wrong")));
                        }
                        let l = if sd == Side::Buy { &post_b } else { &post_a };
                        let last = l.iter().find(|x| x.0 == p).and_then(|x| x.1.last().map(|y| y.0));
                        if last != Some(id) {
                            errs.push(("replace", format!("cmd {n}: cancel/replace kept time priority")));
                        }
                    } else if live_after.is_some() {
                        errs.push(("replace", format!("cmd {n}: fully filled replace still live")));
                    }
                }
            }
        }
    }
    // global conservation: every acked unit is taker-filled, maker-filled, cancelled/reduced, or resting
    let resting: u64 = [Side::Buy, Side::Sell]
        .iter()
        .flat_map(|s| e.levels(*s))
        .flat_map(|(_, q)| q.into_iter().map(|x| x.1 as u64))
        .sum();
    if acked != 2 * fillq + canc + resting {
        errs.push(("conserve", format!("acked {acked} != 2*filled {} + cancelled {canc} + resting {resting}", 2 * fillq)));
    }
    if subm != acked_new + rej_valid {
        errs.push(("conserve", format!("submitted {subm} != acked {acked_new} + rejected {rej_valid}")));
    }
    (errs, all)
}

pub fn tagged(errs: &Errs, tags: &[&str]) -> Vec<String> {
    errs.iter().filter(|(t, _)| tags.contains(t)).map(|(t, m)| format!("[{t}] {m}")).take(5).collect()
}
