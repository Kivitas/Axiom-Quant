//! Wire/domain types. Prices are integer ticks, quantities integer lots.

/// Largest accepted order quantity (keeps price*qty sums inside u64 for realistic batches).
pub const MAX_QTY: i64 = 1 << 30;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Buy,
    Sell,
}
impl Side {
    pub fn as_str(self) -> &'static str {
        match self {
            Side::Buy => "B",
            Side::Sell => "S",
        }
    }
    pub fn idx(self) -> usize {
        match self {
            Side::Buy => 0,
            Side::Sell => 1,
        }
    }
    pub fn opposite(self) -> Side {
        match self {
            Side::Buy => Side::Sell,
            Side::Sell => Side::Buy,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tif {
    Gtc,
    Ioc,
    Fok,
}

/// Input command. Numeric fields are raw i64 so that bad values are representable and get
/// rejected with a code instead of being unrepresentable (or panicking).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cmd {
    Limit { id: u64, side: Side, price: i64, qty: i64, tif: Tif, post_only: bool },
    Market { id: u64, side: Side, qty: i64 },
    Cancel { id: u64 },
    /// `qty` is the new total remaining (open) quantity.
    Replace { id: u64, price: i64, qty: i64 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Reject {
    BadQty = 1,
    BadPrice = 2,
    DupId = 3,
    UnknownId = 4,
    PostOnlyCross = 5,
    PoolFull = 6,
    BadInput = 7,
}
impl Reject {
    pub fn as_str(self) -> &'static str {
        match self {
            Reject::BadQty => "BAD_QTY",
            Reject::BadPrice => "BAD_PRICE",
            Reject::DupId => "DUP_ID",
            Reject::UnknownId => "UNKNOWN_ID",
            Reject::PostOnlyCross => "POST_ONLY_CROSS",
            Reject::PoolFull => "POOL_FULL",
            Reject::BadInput => "BAD_INPUT",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CancelReason {
    User,
    Ioc,
    Fok,
    Market,
    Replace,
}
impl CancelReason {
    pub fn as_str(self) -> &'static str {
        match self {
            CancelReason::User => "user",
            CancelReason::Ioc => "ioc",
            CancelReason::Fok => "fok",
            CancelReason::Market => "mkt",
            CancelReason::Replace => "replace",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    Ack { id: u64, side: Side, price: u32, qty: u32 },
    Fill { taker: u64, maker: u64, side: Side, price: u32, qty: u32, maker_left: u32 },
    Cancel { id: u64, qty: u32, reason: CancelReason },
    Reduce { id: u64, delta: u32, leaves: u32 },
    Reject { id: u64, code: Reject },
}

/// Output sink. The engine never allocates; the sink decides what to do with events.
pub trait Sink {
    fn event(&mut self, seq: u64, ev: &Event);
}

/// Discards events (benchmarks / allocation test).
pub struct NullSink;
impl Sink for NullSink {
    #[inline(always)]
    fn event(&mut self, _seq: u64, _ev: &Event) {}
}

/// Collects events (tests, CLI).
#[derive(Default)]
pub struct VecSink(pub Vec<(u64, Event)>);
impl Sink for VecSink {
    fn event(&mut self, seq: u64, ev: &Event) {
        self.0.push((seq, *ev));
    }
}
