//! Deterministic seeded mutational fuzzer (NOT libFuzzer / cargo-fuzz: no nightly toolchain and no
//! coverage feedback here). Strategy: seed corpus of random streams, then apply adversarial mutations
//! (dictionary of boundary values, duplicated/deleted/swapped commands, id collisions, unknown ids, tiny
//! pool). Every event is checked with the full property checker; the text parser is fuzzed with byte-level
//! mutations. Any panic, or any invariant violation, fails the test with the seed.
mod common;
use axiom_engine::gen::{random_stream, Rng};
use axiom_engine::json::{parse_line, Parsed};
use axiom_engine::*;
use common::*;

const DICT: [i64; 16] = [
    0, 1, -1, 2, 255, 256, 257, i64::MAX, i64::MIN, MAX_QTY, MAX_QTY + 1, 1 << 32, (1 << 32) + 1, -(1 << 31), 127, 129,
];
const IDS: [u64; 6] = [0, 1, 2, u64::MAX, 1 << 32, (1 << 32) + 1];

fn mutate(r: &mut Rng, cmds: &mut Vec<Cmd>) {
    for _ in 0..1 + r.below(6) {
        if cmds.is_empty() {
            return;
        }
        let i = r.below(cmds.len() as u64) as usize;
        match r.below(8) {
            0 => cmds.insert(i, cmds[i]),            // duplicate (duplicate ids)
            1 => {
                cmds.remove(i);
            }
            2 => {
                let j = r.below(cmds.len() as u64) as usize;
                cmds.swap(i, j);
            }
            3 => {
                let v = DICT[r.below(DICT.len() as u64) as usize];
                cmds[i] = match cmds[i] {
                    Cmd::Limit { id, side, tif, post_only, qty, .. } => Cmd::Limit { id, side, price: v, qty, tif, post_only },
                    Cmd::Replace { id, qty, .. } => Cmd::Replace { id, price: v, qty },
                    c => c,
                };
            }
            4 => {
                let v = DICT[r.below(DICT.len() as u64) as usize];
                cmds[i] = match cmds[i] {
                    Cmd::Limit { id, side, price, tif, post_only, .. } => Cmd::Limit { id, side, price, qty: v, tif, post_only },
                    Cmd::Market { id, side, .. } => Cmd::Market { id, side, qty: v },
                    Cmd::Replace { id, price, .. } => Cmd::Replace { id, price, qty: v },
                    c => c,
                };
            }
            5 => {
                let nid = IDS[r.below(IDS.len() as u64) as usize];
                cmds[i] = match cmds[i] {
                    Cmd::Limit { side, price, qty, tif, post_only, .. } => Cmd::Limit { id: nid, side, price, qty, tif, post_only },
                    Cmd::Market { side, qty, .. } => Cmd::Market { id: nid, side, qty },
                    Cmd::Cancel { .. } => Cmd::Cancel { id: nid },
                    Cmd::Replace { price, qty, .. } => Cmd::Replace { id: nid, price, qty },
                };
            }
            6 => {
                // cancel of an id taken from another command (often unknown, sometimes live)
                let j = r.below(cmds.len() as u64) as usize;
                let id = match cmds[j] {
                    Cmd::Limit { id, .. } | Cmd::Market { id, .. } | Cmd::Cancel { id } | Cmd::Replace { id, .. } => id,
                };
                cmds.insert(i, Cmd::Cancel { id });
            }
            _ => {
                // replay a tail chunk (stress dup ids after fills)
                let end = (i + 20).min(cmds.len());
                let chunk: Vec<Cmd> = cmds[i..end].to_vec();
                cmds.extend(chunk);
            }
        }
    }
}

#[test]
fn mutational_fuzz_engine_never_panics_and_keeps_invariants() {
    let (streams, mut checked) = (400u64, 0usize);
    for seed in 0..streams {
        let mut r = Rng::new(0xF00D + seed);
        let mut cmds = random_stream(seed, 150, 128, 6, 30);
        mutate(&mut r, &mut cmds);
        let cap = if seed % 4 == 0 { 5 } else { 64 };
        let (errs, _) = run_checked(&cmds, cap, 256);
        assert!(errs.is_empty(), "seed {seed} cap {cap}: {:?}", errs.iter().take(3).collect::<Vec<_>>());
        checked += cmds.len();
    }
    assert!(checked > 40_000);
}

#[test]
fn parser_fuzz_never_panics() {
    let mut r = Rng::new(7);
    let base = random_stream(3, 300, 128, 6, 30);
    let mut lines: Vec<String> = vec![];
    for c in &base {
        lines.push(match *c {
            Cmd::Limit { id, side, price, qty, .. } => {
                format!("{{\"op\":\"limit\",\"id\":{id},\"side\":\"{}\",\"price\":{price},\"qty\":{qty},\"tif\":\"IOC\",\"post_only\":false}}", side.as_str())
            }
            Cmd::Market { id, side, qty } => format!("{{\"op\":\"market\",\"id\":{id},\"side\":\"{}\",\"qty\":{qty}}}", side.as_str()),
            Cmd::Cancel { id } => format!("{{\"op\":\"cancel\",\"id\":{id}}}"),
            Cmd::Replace { id, price, qty } => format!("{{\"op\":\"replace\",\"id\":{id},\"price\":{price},\"qty\":{qty}}}"),
        });
    }
    let junk: [&str; 10] = ["99999999999999999999999", "-", "\\", "\"", "{", "}", ",", ":", "[1,2]", "\u{1F600}"];
    let mut e = Engine::new(32, 256);
    let mut sink = NullSink;
    let (mut ok, mut bad) = (0, 0);
    for k in 0..30_000 {
        let mut b = lines[k % lines.len()].clone().into_bytes();
        for _ in 0..r.below(4) {
            if b.is_empty() {
                break;
            }
            let i = r.below(b.len() as u64) as usize;
            match r.below(5) {
                0 => b[i] = (r.next() & 0x7f) as u8,
                1 => {
                    b.remove(i);
                }
                2 => b.truncate(i),
                3 => {
                    let j = junk[r.below(junk.len() as u64) as usize].as_bytes();
                    b.splice(i..i, j.iter().cloned());
                }
                _ => b.insert(i, b'0' + (r.below(10) as u8)),
            }
        }
        let s = String::from_utf8_lossy(&b).into_owned();
        match parse_line(&s) {
            Parsed::Cmd(c) => {
                e.process(c, &mut sink);
                ok += 1;
            }
            Parsed::Snapshot => {}
            Parsed::Bad(id) => {
                e.reject(id, Reject::BadInput, &mut sink);
                bad += 1;
            }
        }
        if k % 1000 == 0 {
            e.check_invariants().unwrap();
        }
    }
    e.check_invariants().unwrap();
    assert!(ok > 1000 && bad > 1000, "mutations should produce both valid and invalid lines ({ok}/{bad})");
}
