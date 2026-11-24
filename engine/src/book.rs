//! Limit-order-book matching engine.
//!
//! SEMANTICS (the Python reference `axiom/lob/reference.py` implements exactly the same rules)
//!  * Price-time priority: best price first; within a price, earliest arrival first (FIFO).
//!    Fills execute at the RESTING (maker) order's price.
//!  * Limit order: validated (qty in 1..=MAX_QTY else BAD_QTY; price in 1..ticks-1 else BAD_PRICE; live
//!    id else DUP_ID; post-only that would cross else POST_ONLY_CROSS; pool exhausted else POOL_FULL, in
//!    that order), acked, matched against the opposite side while the prices cross, then:
//!    GTC rests the remainder; IOC cancels it (reason "ioc"); FOK is all-or-nothing: if the crossing
//!    liquidity within the limit is < qty nothing trades and the full qty is cancelled (reason "fok").
//!  * Market order: IOC with no price limit; never rests; unfilled remainder cancelled (reason "mkt").
//!    Checks: BAD_QTY, DUP_ID. Empty opposite side => ack then full cancel.
//!  * Cancel: removes a live order (event cancel/"user" with the remaining qty) or UNKNOWN_ID.
//!  * Replace(id, price, qty): `qty` is the NEW TOTAL OPEN quantity. If the price is unchanged and
//!    qty <= current open qty the order is reduced IN PLACE and KEEPS time priority (event `reduce`).
//!    Any price change or size increase is cancel/replace: event cancel/"replace" for the old open qty,
//!    a fresh ack, and the order re-enters as a GTC limit at the BACK of its (new) level, and may match
//!    immediately if it now crosses. Checks: UNKNOWN_ID, BAD_QTY, BAD_PRICE.
//!  * Self-trade policy: the protocol carries no participant identity, so there is NO self-trade
//!    prevention; two orders of one (unknown) participant can trade. Documented limitation.
//!  * Ids are unique among LIVE orders; an id may be reused after its order is gone.
//!  * Every output line has a monotonically increasing sequence number.
//!
//! DESIGN: fixed-size array-indexed ladder (one `Level` per tick, per side) + occupancy bitmap.
//! Chosen over a BTreeMap because the tick range is bounded: insert/cancel/best-price are O(1) array
//! accesses with no allocation, and the bitmap makes "next occupied level" a word scan (SIMD-able).
//! The price is memory proportional to the tick range, and prices outside [1, ticks-1] are rejected.
//! Orders live in a pre-allocated slab (arena) with intrusive doubly linked FIFO queues per level, and
//! an open-addressing id table (backward-shift deletion). After construction `process` performs no heap
//! allocation (verified by a counting-allocator test); events go to a caller-supplied `Sink`.
use crate::simd;
use crate::types::*;

const NIL: u32 = u32::MAX;
const NONE_ASK: u32 = u32::MAX;

#[derive(Clone, Copy)]
struct Order {
    id: u64,
    arrival: u64,
    qty: u32,
    price: u32,
    prev: u32,
    next: u32,
    side: u8,
}
#[derive(Clone, Copy)]
struct Level {
    head: u32,
    tail: u32,
    qty: u64,
}
#[derive(Clone, Copy)]
struct TSlot {
    id: u64,
    slot: u32,
}
struct SideBook {
    levels: Box<[Level]>,
    bits: Box<[u64]>,
}

pub struct Engine {
    orders: Box<[Order]>,
    free_head: u32,
    live: u32,
    cap: u32,
    table: Box<[TSlot]>,
    tmask: usize,
    tshift: u32,
    sides: [SideBook; 2],
    best_bid: u32, // 0 = none
    best_ask: u32, // NONE_ASK = none
    seq: u64,
    arrival: u64,
    ticks: u32,
    avx2: bool,
}

fn side_of(b: u8) -> Side {
    if b == 0 {
        Side::Buy
    } else {
        Side::Sell
    }
}

impl Engine {
    /// `capacity` = max simultaneously resting orders; `ticks` = ladder size (valid prices 1..ticks-1).
    /// Panics only on nonsensical construction arguments (not on event input).
    pub fn new(capacity: usize, ticks: usize) -> Engine {
        assert!(capacity >= 1 && capacity < u32::MAX as usize - 1, "bad capacity");
        assert!(ticks >= 4 && ticks < u32::MAX as usize, "bad ticks");
        let mut orders = vec![Order { id: 0, arrival: 0, qty: 0, price: 0, prev: NIL, next: NIL, side: 0 }; capacity];
        for (i, o) in orders.iter_mut().enumerate() {
            o.next = if i + 1 < capacity { (i + 1) as u32 } else { NIL };
        }
        let tsize = (2 * capacity).next_power_of_two().max(16);
        let mk = || SideBook {
            levels: vec![Level { head: NIL, tail: NIL, qty: 0 }; ticks].into_boxed_slice(),
            bits: vec![0u64; ticks.div_ceil(64)].into_boxed_slice(),
        };
        Engine {
            orders: orders.into_boxed_slice(),
            free_head: 0,
            live: 0,
            cap: capacity as u32,
            table: vec![TSlot { id: 0, slot: NIL }; tsize].into_boxed_slice(),
            tmask: tsize - 1,
            tshift: 64 - tsize.trailing_zeros(),
            sides: [mk(), mk()],
            best_bid: 0,
            best_ask: NONE_ASK,
            seq: 0,
            arrival: 0,
            ticks: ticks as u32,
            avx2: simd::avx2_available(),
        }
    }

    /// Force the scalar (false) or AVX2 (true, only if the CPU has it) bitmap scans.
    pub fn set_avx2(&mut self, on: bool) {
        self.avx2 = on && simd::avx2_available();
    }
    pub fn uses_avx2(&self) -> bool {
        self.avx2
    }
    pub fn best_bid(&self) -> Option<u32> {
        (self.best_bid != 0).then_some(self.best_bid)
    }
    pub fn best_ask(&self) -> Option<u32> {
        (self.best_ask != NONE_ASK).then_some(self.best_ask)
    }
    pub fn live(&self) -> usize {
        self.live as usize
    }
    pub fn capacity(&self) -> usize {
        self.cap as usize
    }
    pub fn ticks(&self) -> usize {
        self.ticks as usize
    }
    /// Reserve and return the next output sequence number (used for non-engine lines, e.g. snapshots).
    pub fn next_seq(&mut self) -> u64 {
        self.seq += 1;
        self.seq
    }
    /// (side, price, open qty) of a live order.
    pub fn lookup(&self, id: u64) -> Option<(Side, u32, u32)> {
        self.find(id).map(|s| {
            let o = &self.orders[s as usize];
            (side_of(o.side), o.price, o.qty)
        })
    }

    // ---------------------------------------------------------------- id table
    #[inline(always)]
    fn hash(&self, id: u64) -> usize {
        (id.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> self.tshift) as usize
    }
    #[inline]
    fn find(&self, id: u64) -> Option<u32> {
        let mut i = self.hash(id);
        loop {
            let s = self.table[i];
            if s.slot == NIL {
                return None;
            }
            if s.id == id {
                return Some(s.slot);
            }
            i = (i + 1) & self.tmask;
        }
    }
    fn tbl_insert(&mut self, id: u64, slot: u32) {
        let mut i = self.hash(id);
        while self.table[i].slot != NIL {
            i = (i + 1) & self.tmask;
        }
        self.table[i] = TSlot { id, slot };
    }
    fn tbl_remove(&mut self, id: u64) {
        let mut i = self.hash(id);
        loop {
            if self.table[i].slot == NIL {
                return;
            }
            if self.table[i].id == id {
                break;
            }
            i = (i + 1) & self.tmask;
        }
        // backward-shift deletion (keeps probe sequences intact without tombstones)
        let mut j = i;
        loop {
            j = (j + 1) & self.tmask;
            if self.table[j].slot == NIL {
                self.table[i].slot = NIL;
                return;
            }
            let k = self.hash(self.table[j].id);
            let in_range = if i <= j { i < k && k <= j } else { i < k || k <= j };
            if in_range {
                continue;
            }
            self.table[i] = self.table[j];
            i = j;
        }
    }

    // ---------------------------------------------------------------- helpers
    #[inline(always)]
    fn emit<S: Sink>(&mut self, s: &mut S, ev: Event) {
        self.seq += 1;
        s.event(self.seq, &ev);
    }
    pub fn reject<S: Sink>(&mut self, id: u64, code: Reject, s: &mut S) {
        self.emit(s, Event::Reject { id, code });
    }
    fn price_ok(&self, p: i64) -> bool {
        p >= 1 && p < self.ticks as i64
    }
    fn qty_ok(q: i64) -> bool {
        (1..=MAX_QTY).contains(&q)
    }

    /// Link a new resting order into its level (back of the FIFO queue) and update the best price.
    fn rest(&mut self, id: u64, side: Side, price: u32, qty: u32) {
        let slot = self.free_head;
        debug_assert!(slot != NIL);
        self.free_head = self.orders[slot as usize].next;
        self.arrival += 1;
        let si = side.idx();
        let lv = &mut self.sides[si].levels[price as usize];
        let was_empty = lv.head == NIL;
        let (prev, next);
        if was_empty {
            lv.head = slot;
            lv.tail = slot;
            prev = NIL;
            next = NIL;
        } else if cfg!(feature = "mutant_fifo") {
            // MUTANT: join the front of the queue
            let h = lv.head;
            lv.head = slot;
            prev = NIL;
            next = h;
            self.orders[h as usize].prev = slot;
        } else {
            let t = lv.tail;
            lv.tail = slot;
            prev = t;
            next = NIL;
            self.orders[t as usize].next = slot;
        }
        lv.qty += qty as u64;
        self.orders[slot as usize] =
            Order { id, arrival: self.arrival, qty, price, prev, next, side: si as u8 };
        if was_empty {
            self.sides[si].bits[(price / 64) as usize] |= 1u64 << (price % 64);
            if side == Side::Buy {
                if price > self.best_bid {
                    self.best_bid = price;
                }
            } else if price < self.best_ask {
                self.best_ask = price;
            }
        }
        self.tbl_insert(id, slot);
        self.live += 1;
    }

    /// Unlink slot from its level, clear the level bit and refresh the best price if the level emptied.
    /// Does not touch the id table or free list.
    fn unlink(&mut self, slot: u32) {
        let o = self.orders[slot as usize];
        let si = o.side as usize;
        let lv = &mut self.sides[si].levels[o.price as usize];
        if o.prev != NIL {
            self.orders[o.prev as usize].next = o.next;
        } else {
            lv.head = o.next;
        }
        if o.next != NIL {
            self.orders[o.next as usize].prev = o.prev;
        } else {
            lv.tail = o.prev;
        }
        lv.qty -= o.qty as u64;
        if lv.head == NIL {
            self.sides[si].bits[(o.price / 64) as usize] &= !(1u64 << (o.price % 64));
            if si == 0 {
                if o.price == self.best_bid {
                    self.best_bid =
                        simd::last_set(self.avx2, &self.sides[0].bits, (o.price - 1) as usize).unwrap_or(0) as u32;
                }
            } else if o.price == self.best_ask {
                self.best_ask = simd::first_set(self.avx2, &self.sides[1].bits, (o.price + 1) as usize)
                    .map_or(NONE_ASK, |x| x as u32);
            }
        }
    }

    fn release(&mut self, slot: u32) {
        let id = self.orders[slot as usize].id;
        self.tbl_remove(id);
        self.orders[slot as usize].next = self.free_head;
        self.free_head = slot;
        self.live -= 1;
    }

    /// Would an order on `side` at `p` cross the opposite best? (post-only check)
    fn crosses(&self, side: Side, p: u32) -> bool {
        match side {
            Side::Buy => self.best_ask != NONE_ASK && self.best_ask <= p,
            Side::Sell => self.best_bid != 0 && self.best_bid >= p,
        }
    }

    /// FOK pre-check: is there at least `need` quantity at prices crossing `limit`?
    fn can_fill(&self, side: Side, limit: u32, need: u32) -> bool {
        let opp = side.opposite().idx();
        let mut acc = 0u64;
        match side {
            Side::Buy => {
                let mut p = self.best_ask;
                while p != NONE_ASK && p <= limit {
                    acc += self.sides[opp].levels[p as usize].qty;
                    if acc >= need as u64 {
                        return true;
                    }
                    p = simd::first_set(self.avx2, &self.sides[opp].bits, p as usize + 1).map_or(NONE_ASK, |x| x as u32);
                }
            }
            Side::Sell => {
                let mut p = self.best_bid;
                while p != 0 && p >= limit {
                    acc += self.sides[opp].levels[p as usize].qty;
                    if acc >= need as u64 {
                        return true;
                    }
                    p = simd::last_set(self.avx2, &self.sides[opp].bits, p as usize - 1).unwrap_or(0) as u32;
                }
            }
        }
        false
    }

    /// Match `rem` against the opposite side while prices cross `limit`; returns the unfilled remainder.
    /// Market orders pass limit = u32::MAX (buy) / 0 (sell).
    fn match_orders<S: Sink>(&mut self, taker: u64, side: Side, limit: u32, mut rem: u32, s: &mut S) -> u32 {
        let opp = side.opposite().idx();
        while rem > 0 {
            let best = if side == Side::Buy { self.best_ask } else { self.best_bid };
            let ok = match side {
                Side::Buy => {
                    best != NONE_ASK && if cfg!(feature = "mutant_lock") { best < limit } else { best <= limit }
                }
                Side::Sell => best != 0 && if cfg!(feature = "mutant_lock") { best > limit } else { best >= limit },
            };
            if !ok {
                break;
            }
            let slot = self.sides[opp].levels[best as usize].head;
            let m = self.orders[slot as usize];
            let fill = rem.min(m.qty);
            let px = if cfg!(feature = "mutant_price") && limit != u32::MAX && limit != 0 { limit } else { best };
            self.orders[slot as usize].qty = m.qty - fill;
            self.sides[opp].levels[best as usize].qty -= fill as u64;
            rem -= fill;
            self.emit(s, Event::Fill { taker, maker: m.id, side, price: px, qty: fill, maker_left: m.qty - fill });
            if m.qty == fill {
                self.unlink(slot);
                self.release(slot);
            }
        }
        rem
    }

    /// After a limit order is validated and acked.
    fn limit_core<S: Sink>(&mut self, id: u64, side: Side, price: u32, qty: u32, tif: Tif, s: &mut S) {
        if tif == Tif::Fok && !self.can_fill(side, price, qty) {
            self.emit(s, Event::Cancel { id, qty, reason: CancelReason::Fok });
            return;
        }
        let rem = self.match_orders(id, side, price, qty, s);
        if rem == 0 {
            return;
        }
        match tif {
            Tif::Gtc => self.rest(id, side, price, rem),
            Tif::Ioc => {
                if cfg!(feature = "mutant_ioc") {
                    self.rest(id, side, price, rem); // MUTANT: IOC remainder rests
                } else {
                    self.emit(s, Event::Cancel { id, qty: rem, reason: CancelReason::Ioc });
                }
            }
            Tif::Fok => self.emit(s, Event::Cancel { id, qty: rem, reason: CancelReason::Fok }),
        }
    }

    // ---------------------------------------------------------------- public API
    pub fn process<S: Sink>(&mut self, cmd: Cmd, s: &mut S) {
        match cmd {
            Cmd::Limit { id, side, price, qty, tif, post_only } => {
                if !Self::qty_ok(qty) {
                    return self.reject(id, Reject::BadQty, s);
                }
                if !self.price_ok(price) {
                    return self.reject(id, Reject::BadPrice, s);
                }
                if self.find(id).is_some() {
                    return self.reject(id, Reject::DupId, s);
                }
                let (p, q) = (price as u32, qty as u32);
                if post_only && self.crosses(side, p) {
                    return self.reject(id, Reject::PostOnlyCross, s);
                }
                if self.live == self.cap {
                    return self.reject(id, Reject::PoolFull, s);
                }
                self.emit(s, Event::Ack { id, side, price: p, qty: q });
                self.limit_core(id, side, p, q, tif, s);
            }
            Cmd::Market { id, side, qty } => {
                if !Self::qty_ok(qty) {
                    return self.reject(id, Reject::BadQty, s);
                }
                if self.find(id).is_some() {
                    return self.reject(id, Reject::DupId, s);
                }
                let q = qty as u32;
                self.emit(s, Event::Ack { id, side, price: 0, qty: q });
                let limit = if side == Side::Buy { u32::MAX } else { 0 };
                let rem = self.match_orders(id, side, limit, q, s);
                if rem > 0 {
                    self.emit(s, Event::Cancel { id, qty: rem, reason: CancelReason::Market });
                }
            }
            Cmd::Cancel { id } => match self.find(id) {
                None => self.reject(id, Reject::UnknownId, s),
                Some(slot) => {
                    let q = self.orders[slot as usize].qty;
                    self.unlink(slot);
                    self.release(slot);
                    self.emit(s, Event::Cancel { id, qty: q, reason: CancelReason::User });
                }
            },
            Cmd::Replace { id, price, qty } => {
                let Some(slot) = self.find(id) else {
                    return self.reject(id, Reject::UnknownId, s);
                };
                if !Self::qty_ok(qty) {
                    return self.reject(id, Reject::BadQty, s);
                }
                if !self.price_ok(price) {
                    return self.reject(id, Reject::BadPrice, s);
                }
                let (p, q) = (price as u32, qty as u32);
                let o = self.orders[slot as usize];
                if p == o.price && (q <= o.qty || cfg!(feature = "mutant_prio")) {
                    // in-place size change: keeps time priority
                    let lv = &mut self.sides[o.side as usize].levels[o.price as usize];
                    lv.qty = lv.qty + q as u64 - o.qty as u64;
                    self.orders[slot as usize].qty = q;
                    self.emit(s, Event::Reduce { id, delta: o.qty.saturating_sub(q), leaves: q });
                } else {
                    self.unlink(slot);
                    self.release(slot);
                    self.emit(s, Event::Cancel { id, qty: o.qty, reason: CancelReason::Replace });
                    let side = side_of(o.side);
                    self.emit(s, Event::Ack { id, side, price: p, qty: q });
                    self.limit_core(id, side, p, q, Tif::Gtc, s);
                }
            }
        }
    }

    /// Book levels, best first: bids descending, asks ascending; each level lists (id, open qty) in FIFO order.
    pub fn levels(&self, side: Side) -> Vec<(u32, Vec<(u64, u32)>)> {
        let si = side.idx();
        let mut out = vec![];
        let mut p = match side {
            Side::Buy => (self.best_bid != 0).then_some(self.best_bid),
            Side::Sell => (self.best_ask != NONE_ASK).then_some(self.best_ask),
        };
        while let Some(px) = p {
            let mut q = vec![];
            let mut cur = self.sides[si].levels[px as usize].head;
            while cur != NIL {
                let o = &self.orders[cur as usize];
                q.push((o.id, o.qty));
                cur = o.next;
            }
            out.push((px, q));
            p = match side {
                Side::Buy => {
                    if px > 0 {
                        simd::last_set_scalar(&self.sides[si].bits, px as usize - 1).map(|x| x as u32)
                    } else {
                        None
                    }
                }
                Side::Sell => simd::first_set_scalar(&self.sides[si].bits, px as usize + 1).map(|x| x as u32),
            };
        }
        out
    }

    /// Exhaustive structural check (O(ticks + capacity)); for tests.
    pub fn check_invariants(&self) -> Result<(), String> {
        let mut seen = 0usize;
        for si in 0..2 {
            let sb = &self.sides[si];
            for p in 0..self.ticks as usize {
                let lv = &sb.levels[p];
                let bit = (sb.bits[p / 64] >> (p % 64)) & 1 == 1;
                if bit != (lv.head != NIL) {
                    return Err(format!("side {si} price {p}: bit {bit} but head {}", lv.head));
                }
                if lv.head == NIL {
                    if lv.tail != NIL || lv.qty != 0 {
                        return Err(format!("side {si} price {p}: empty level with tail/qty"));
                    }
                    continue;
                }
                if p == 0 {
                    return Err("level at price 0".into());
                }
                let (mut cur, mut prev, mut sum, mut last_arr) = (lv.head, NIL, 0u64, 0u64);
                while cur != NIL {
                    let o = &self.orders[cur as usize];
                    if o.prev != prev {
                        return Err(format!("bad prev link at id {}", o.id));
                    }
                    if o.price as usize != p || o.side as usize != si {
                        return Err(format!("order {} in wrong level", o.id));
                    }
                    if o.qty == 0 {
                        return Err(format!("zero-qty resting order {}", o.id));
                    }
                    if o.arrival <= last_arr {
                        return Err(format!("FIFO violated at price {p} (arrival {} after {})", o.arrival, last_arr));
                    }
                    if self.find(o.id) != Some(cur) {
                        return Err(format!("id table does not map {} to its slot", o.id));
                    }
                    last_arr = o.arrival;
                    sum += o.qty as u64;
                    seen += 1;
                    prev = cur;
                    cur = o.next;
                }
                if lv.tail != prev {
                    return Err(format!("tail mismatch at side {si} price {p}"));
                }
                if sum != lv.qty {
                    return Err(format!("level qty {} != sum {} at side {si} price {p}", lv.qty, sum));
                }
            }
        }
        if seen != self.live as usize {
            return Err(format!("live {} != orders in levels {}", self.live, seen));
        }
        let tcount = self.table.iter().filter(|t| t.slot != NIL).count();
        if tcount != seen {
            return Err(format!("id table has {tcount} entries, book has {seen}"));
        }
        let mut fcount = 0usize;
        let mut f = self.free_head;
        while f != NIL {
            fcount += 1;
            f = self.orders[f as usize].next;
            if fcount > self.cap as usize {
                return Err("free list cycle".into());
            }
        }
        if fcount + seen != self.cap as usize {
            return Err(format!("free {fcount} + live {seen} != cap {}", self.cap));
        }
        let bb = simd::last_set_scalar(&self.sides[0].bits, self.ticks as usize - 1).unwrap_or(0) as u32;
        let ba = simd::first_set_scalar(&self.sides[1].bits, 0).map_or(NONE_ASK, |x| x as u32);
        if bb != self.best_bid || ba != self.best_ask {
            return Err(format!("cached best ({},{}) != scanned ({bb},{ba})", self.best_bid, self.best_ask));
        }
        if self.best_bid != 0 && self.best_ask != NONE_ASK && self.best_bid >= self.best_ask {
            return Err(format!("CROSSED/LOCKED book: bid {} >= ask {}", self.best_bid, self.best_ask));
        }
        Ok(())
    }
}
