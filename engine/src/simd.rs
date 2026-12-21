//! Batch kernels with AVX2 (runtime feature detection) and scalar fallbacks.
//!
//! 1. Bitmap scans over the ladder occupancy words (`first_set`, `last_set`): used to find the next
//!    best bid/ask after a level empties.
//! 2. `notional_sum`: sum of price*qty and sum of qty over a batch of fills (VWAP numerator and
//!    denominator). Uses wrapping u64 arithmetic in BOTH implementations, so results are bit-for-bit
//!    identical for every input (prices and quantities are u32; products fit u64; the running sum wraps
//!    only past 2^64, identically in both paths).
//!
//! Whether AVX2 actually helps is measured in the benchmark, not assumed.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

pub fn avx2_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Lowest set bit index >= `from` (bit i lives in words[i/64] bit i%64).
pub fn first_set_scalar(words: &[u64], from: usize) -> Option<usize> {
    let n = words.len();
    let mut w = from / 64;
    if w >= n {
        return None;
    }
    let m = words[w] & (!0u64 << (from % 64));
    if m != 0 {
        return Some(w * 64 + m.trailing_zeros() as usize);
    }
    w += 1;
    while w < n {
        if words[w] != 0 {
            return Some(w * 64 + words[w].trailing_zeros() as usize);
        }
        w += 1;
    }
    None
}

/// Highest set bit index <= `upto` (clamped to the bitmap size).
pub fn last_set_scalar(words: &[u64], upto: usize) -> Option<usize> {
    let n = words.len();
    if n == 0 {
        return None;
    }
    let upto = upto.min(n * 64 - 1);
    let mut w = upto / 64;
    let m = words[w] & (!0u64 >> (63 - upto % 64));
    if m != 0 {
        return Some(w * 64 + 63 - m.leading_zeros() as usize);
    }
    while w > 0 {
        w -= 1;
        if words[w] != 0 {
            return Some(w * 64 + 63 - words[w].leading_zeros() as usize);
        }
    }
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn first_set_avx2(words: &[u64], from: usize) -> Option<usize> {
    let n = words.len();
    let mut w = from / 64;
    if w >= n {
        return None;
    }
    let m = words[w] & (!0u64 << (from % 64));
    if m != 0 {
        return Some(w * 64 + m.trailing_zeros() as usize);
    }
    w += 1;
    let p = words.as_ptr();
    while w + 4 <= n {
        let v = _mm256_loadu_si256(p.add(w) as *const __m256i);
        if _mm256_testz_si256(v, v) == 0 {
            break; // some word in this block is nonzero; finish scalar
        }
        w += 4;
    }
    while w < n {
        if words[w] != 0 {
            return Some(w * 64 + words[w].trailing_zeros() as usize);
        }
        w += 1;
    }
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn last_set_avx2(words: &[u64], upto: usize) -> Option<usize> {
    let n = words.len();
    if n == 0 {
        return None;
    }
    let upto = upto.min(n * 64 - 1);
    let mut w = upto / 64;
    let m = words[w] & (!0u64 >> (63 - upto % 64));
    if m != 0 {
        return Some(w * 64 + 63 - m.leading_zeros() as usize);
    }
    let p = words.as_ptr();
    // words[..w] remain to be examined (highest first)
    while w >= 4 {
        let v = _mm256_loadu_si256(p.add(w - 4) as *const __m256i);
        if _mm256_testz_si256(v, v) == 0 {
            break;
        }
        w -= 4;
    }
    while w > 0 {
        w -= 1;
        if words[w] != 0 {
            return Some(w * 64 + 63 - words[w].leading_zeros() as usize);
        }
    }
    None
}

#[inline]
pub fn first_set(avx2: bool, words: &[u64], from: usize) -> Option<usize> {
    #[cfg(target_arch = "x86_64")]
    if avx2 && avx2_available() {
        // SAFETY: `avx2_available()` just confirmed AVX2 support on this CPU.
        return unsafe { first_set_avx2(words, from) };
    }
    let _ = avx2;
    first_set_scalar(words, from)
}

#[inline]
pub fn last_set(avx2: bool, words: &[u64], upto: usize) -> Option<usize> {
    #[cfg(target_arch = "x86_64")]
    if avx2 && avx2_available() {
        // SAFETY: see `first_set`.
        return unsafe { last_set_avx2(words, upto) };
    }
    let _ = avx2;
    last_set_scalar(words, upto)
}

/// (sum px[i]*qty[i], sum qty[i]) with wrapping u64 arithmetic. Slices must have equal length
/// (the shorter length is used otherwise).
pub fn notional_sum_scalar(px: &[u32], qty: &[u32]) -> (u64, u64) {
    let n = px.len().min(qty.len());
    let (mut a, mut b) = (0u64, 0u64);
    for i in 0..n {
        a = a.wrapping_add(px[i] as u64 * qty[i] as u64);
        b = b.wrapping_add(qty[i] as u64);
    }
    (a, b)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn notional_sum_avx2(px: &[u32], qty: &[u32]) -> (u64, u64) {
    let n = px.len().min(qty.len());
    let mut acc_n = _mm256_setzero_si256();
    let mut acc_q = _mm256_setzero_si256();
    let mut i = 0;
    while i + 4 <= n {
        let p = _mm256_cvtepu32_epi64(_mm_loadu_si128(px.as_ptr().add(i) as *const __m128i));
        let q = _mm256_cvtepu32_epi64(_mm_loadu_si128(qty.as_ptr().add(i) as *const __m128i));
        acc_n = _mm256_add_epi64(acc_n, _mm256_mul_epu32(p, q)); // 32x32 -> 64 per lane
        acc_q = _mm256_add_epi64(acc_q, q);
        i += 4;
    }
    let mut ln = [0u64; 4];
    let mut lq = [0u64; 4];
    _mm256_storeu_si256(ln.as_mut_ptr() as *mut __m256i, acc_n);
    _mm256_storeu_si256(lq.as_mut_ptr() as *mut __m256i, acc_q);
    let mut a = ln[0].wrapping_add(ln[1]).wrapping_add(ln[2]).wrapping_add(ln[3]);
    let mut b = lq[0].wrapping_add(lq[1]).wrapping_add(lq[2]).wrapping_add(lq[3]);
    while i < n {
        a = a.wrapping_add(px[i] as u64 * qty[i] as u64);
        b = b.wrapping_add(qty[i] as u64);
        i += 1;
    }
    (a, b)
}

pub fn notional_sum(avx2: bool, px: &[u32], qty: &[u32]) -> (u64, u64) {
    #[cfg(target_arch = "x86_64")]
    if avx2 && avx2_available() {
        // SAFETY: see `first_set`.
        return unsafe { notional_sum_avx2(px, qty) };
    }
    let _ = avx2;
    notional_sum_scalar(px, qty)
}
