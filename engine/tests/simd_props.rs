//! AVX2 kernels must equal the scalar kernels bit-for-bit on every input (skipped, loudly, without AVX2).
use axiom_engine::simd::*;
use proptest::prelude::*;

fn bitmap() -> impl Strategy<Value = Vec<u64>> {
    // sparse and dense words, lengths not multiples of 4 to exercise the tail path
    prop::collection::vec(prop_oneof![8 => Just(0u64), 1 => any::<u64>(), 1 => (0u32..64).prop_map(|b| 1u64 << b)], 0..70)
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 2000, ..ProptestConfig::default() })]
    #[test]
    fn bitmap_scans_match_scalar(words in bitmap(), from in 0usize..5000, upto in 0usize..5000) {
        if !avx2_available() { eprintln!("SKIP: no AVX2"); return Ok(()); }
        prop_assert_eq!(first_set(true, &words, from), first_set_scalar(&words, from));
        prop_assert_eq!(last_set(true, &words, upto), last_set_scalar(&words, upto));
        // and the scalar kernels agree with a bit-by-bit definition
        let n = words.len() * 64;
        let bit = |i: usize| (words[i / 64] >> (i % 64)) & 1 == 1;
        prop_assert_eq!(first_set_scalar(&words, from), (from..n).find(|&i| bit(i)));
        if n > 0 { prop_assert_eq!(last_set_scalar(&words, upto), (0..=upto.min(n - 1)).rev().find(|&i| bit(i))); }
    }

    #[test]
    fn notional_sum_matches_scalar(v in prop::collection::vec((any::<u32>(), any::<u32>()), 0..600)) {
        if !avx2_available() { eprintln!("SKIP: no AVX2"); return Ok(()); }
        let px: Vec<u32> = v.iter().map(|x| x.0).collect();
        let q: Vec<u32> = v.iter().map(|x| x.1).collect();
        prop_assert_eq!(notional_sum(true, &px, &q), notional_sum_scalar(&px, &q));
        // independent definition with u128 then truncation (wrapping semantics)
        let n: u128 = px.iter().zip(&q).map(|(a, b)| *a as u128 * *b as u128).sum();
        prop_assert_eq!(notional_sum_scalar(&px, &q).0, n as u64);
    }
}
