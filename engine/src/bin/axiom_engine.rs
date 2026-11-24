//! CLI: reads JSONL commands on stdin, writes JSONL events on stdout.
//! Usage: axiom_engine [--capacity N] [--ticks N] [--scalar]
use axiom_engine::json::{parse_line, write_event, write_snapshot, Parsed};
use axiom_engine::{Engine, Reject, Sink, Event};
use std::io::{BufRead, Write};

struct Out {
    buf: String,
}
impl Sink for Out {
    fn event(&mut self, seq: u64, ev: &Event) {
        axiom_engine::json::write_event(&mut self.buf, seq, ev);
    }
}

fn main() {
    let mut cap = 1usize << 18;
    let mut ticks = 1usize << 16;
    let mut scalar = false;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--capacity" => cap = args.next().and_then(|v| v.parse().ok()).expect("--capacity N"),
            "--ticks" => ticks = args.next().and_then(|v| v.parse().ok()).expect("--ticks N"),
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
            let _ = w.write_all(out.buf.as_bytes());
            out.buf.clear();
        }
    }
    let _ = w.write_all(out.buf.as_bytes());
    let _ = w.flush();
    let _ = write_event; // keep import used in all cfgs
}
