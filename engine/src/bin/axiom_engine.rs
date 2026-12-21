//! CLI: reads JSONL commands on stdin, writes JSONL events on stdout.
//! Usage: axiom_engine [--capacity N] [--ticks N] [--scalar]
use axiom_engine::json::{parse_line, write_snapshot, Parsed};
use axiom_engine::{Engine, Event, Reject, Sink};
use std::io::{BufRead, Write};

struct Out {
    buf: String,
}
impl Sink for Out {
    fn event(&mut self, seq: u64, ev: &Event) {
        axiom_engine::json::write_event(&mut self.buf, seq, ev);
    }
}

fn parse_pos_arg(flag: &str, args: &mut impl Iterator<Item = String>) -> usize {
    let Some(raw) = args.next() else {
        eprintln!("missing value for {flag}");
        std::process::exit(2);
    };
    match raw.parse::<usize>() {
        Ok(v) if v > 0 => v,
        _ => {
            eprintln!("invalid value for {flag}: {raw} (expected positive integer)");
            std::process::exit(2);
        }
    }
}

fn main() {
    let mut cap = 1usize << 18;
    let mut ticks = 1usize << 16;
    let mut scalar = false;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--capacity" => cap = parse_pos_arg("--capacity", &mut args),
            "--ticks" => ticks = parse_pos_arg("--ticks", &mut args),
            "--scalar" => scalar = true,
            _ => {
                eprintln!("usage: axiom_engine [--capacity N] [--ticks N] [--scalar]");
                std::process::exit(2);
            }
        }
    }
    let mut eng = Engine::new(cap, ticks);
    if scalar {
        eng.set_avx2(false);
    }
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut w = std::io::BufWriter::with_capacity(1 << 20, stdout.lock());
    let mut out = Out { buf: String::new() };
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        if line.trim().is_empty() {
            continue;
        }
        match parse_line(&line) {
            Parsed::Cmd(c) => eng.process(c, &mut out),
            Parsed::Snapshot => {
                let s = eng.next_seq();
                write_snapshot(&mut out.buf, s, &eng);
            }
            Parsed::Bad(id) => eng.reject(id, Reject::BadInput, &mut out),
        }
        if out.buf.len() > (1 << 16) {
            if let Err(e) = w.write_all(out.buf.as_bytes()) {
                eprintln!("write failed: {e}");
                std::process::exit(1);
            }
            out.buf.clear();
        }
    }
    if let Err(e) = w.write_all(out.buf.as_bytes()).and_then(|()| w.flush()) {
        eprintln!("write failed: {e}");
        std::process::exit(1);
    }
}
