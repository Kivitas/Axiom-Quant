//! Deterministic pseudo-random command streams (xorshift64*), shared by tests and benchmarks.
use crate::types::*;

#[derive(Clone)]
pub struct Rng(pub u64);
impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    #[inline]
    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    /// uniform in [0, n)
    #[inline]
    pub fn below(&mut self, n: u64) -> u64 {
        (((self.next() >> 11) as u128 * n as u128) >> 53) as u64
    }
    pub fn range(&mut self, lo: i64, hi: i64) -> i64 {
        lo + self.below((hi - lo + 1) as u64) as i64
    }
}

/// Random mix of valid-looking commands around `mid`, including some bad values and unknown ids.
/// ~45% limit (some IOC/FOK/post-only), 12% market, 28% cancel, 15% replace.
pub fn random_stream(seed: u64, n: usize, mid: i64, width: i64, id_space: u64) -> Vec<Cmd> {
    let mut r = Rng::new(seed);
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        let id = 1 + r.below(id_space);
        let side = if r.below(2) == 0 { Side::Buy } else { Side::Sell };
        let k = r.below(100);
        let price = mid + r.range(-width, width);
        let qty = r.range(1, 20);
        v.push(if k < 45 {
            let tif = match r.below(10) {
                0 | 1 => Tif::Ioc,
                2 => Tif::Fok,
                _ => Tif::Gtc,
            };
            Cmd::Limit { id, side, price, qty, tif, post_only: r.below(12) == 0 }
        } else if k < 57 {
            Cmd::Market { id, side, qty }
        } else if k < 85 {
            Cmd::Cancel { id }
        } else {
            Cmd::Replace { id, price, qty }
        });
    }
    v
}
