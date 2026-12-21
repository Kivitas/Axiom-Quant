//! Minimal JSONL codec (std only). Input lines are flat objects; unknown keys are ignored; nested
//! values, escapes in strings, or out-of-range numbers yield `Parsed::Bad`, never a panic.
//!
//! Input:  {"op":"limit","id":1,"side":"B","price":100,"qty":5,"tif":"GTC","post_only":false}
//!         {"op":"market","id":2,"side":"S","qty":3} {"op":"cancel","id":1}
//!         {"op":"replace","id":1,"price":101,"qty":4} {"op":"snapshot"}
use crate::types::*;
use std::fmt::Write;

#[derive(Debug, PartialEq, Eq)]
pub enum Parsed {
    Cmd(Cmd),
    Snapshot,
    /// Unparseable / invalid input; carries the id if one could be read (else 0).
    Bad(u64),
}

#[derive(Default)]
struct Fields<'a> {
    op: Option<&'a str>,
    id: Option<&'a str>,
    side: Option<&'a str>,
    price: Option<&'a str>,
    qty: Option<&'a str>,
    tif: Option<&'a str>,
    post_only: Option<&'a str>,
}

fn skip_ws(b: &[u8], i: &mut usize) {
    while *i < b.len() && matches!(b[*i], b' ' | b'\t' | b'\r' | b'\n') {
        *i += 1;
    }
}

fn scan(line: &str) -> Option<Fields<'_>> {
    let b = line.as_bytes();
    let mut i = 0;
    let mut f = Fields::default();
    skip_ws(b, &mut i);
    if b.get(i) != Some(&b'{') {
        return None;
    }
    i += 1;
    let mut after_comma = false;
    loop {
        skip_ws(b, &mut i);
        match b.get(i)? {
            b'}' => {
                if after_comma {
                    return None;
                }
                i += 1;
                skip_ws(b, &mut i);
                return if i == b.len() { Some(f) } else { None };
            }
            b'"' => {}
            _ => return None,
        }
        after_comma = false;
        i += 1;
        let ks = i;
        while *b.get(i)? != b'"' {
            if b[i] == b'\\' {
                return None;
            }
            i += 1;
        }
        let key = &line[ks..i];
        i += 1;
        skip_ws(b, &mut i);
        if *b.get(i)? != b':' {
            return None;
        }
        i += 1;
        skip_ws(b, &mut i);
        let val: &str;
        if *b.get(i)? == b'"' {
            i += 1;
            let vs = i;
            while *b.get(i)? != b'"' {
                if b[i] == b'\\' {
                    return None;
                }
                i += 1;
            }
            val = &line[vs - 1..=i]; // keep the quotes so quoted numbers are not mistaken for numbers
            i += 1;
        } else {
            let vs = i;
            while i < b.len() && !matches!(b[i], b',' | b'}' | b' ' | b'\t' | b'\r' | b'\n') {
                if matches!(b[i], b'{' | b'[' | b'"') {
                    return None;
                }
                i += 1;
            }
            if i == vs {
                return None;
            }
            val = &line[vs..i];
        }
        match key {
            "op" => f.op = Some(val),
            "id" => f.id = Some(val),
            "side" => f.side = Some(val),
            "price" => f.price = Some(val),
            "qty" => f.qty = Some(val),
            "tif" => f.tif = Some(val),
            "post_only" => f.post_only = Some(val),
            _ => {}
        }
        skip_ws(b, &mut i);
        match b.get(i)? {
            b',' => {
                i += 1;
                after_comma = true;
            }
            b'}' => {}
            _ => return None,
        }
    }
}

fn int<T: std::str::FromStr>(s: Option<&str>) -> Option<T> {
    let s = s?;
    // strict JSON-ish integer: optional '-', digits only
    let digits = s.strip_prefix('-').unwrap_or(s);
    if digits.is_empty() || !digits.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    s.parse::<T>().ok()
}

/// Content of a quoted JSON string value, or None if the value was not a string.
fn unq(s: &str) -> Option<&str> {
    s.strip_prefix('"')?.strip_suffix('"')
}

fn side(s: Option<&str>) -> Option<Side> {
    match unq(s?)? {
        "B" => Some(Side::Buy),
        "S" => Some(Side::Sell),
        _ => None,
    }
}

pub fn parse_line(line: &str) -> Parsed {
    let Some(f) = scan(line) else { return Parsed::Bad(0) };
    let id_opt: Option<u64> = int(f.id);
    let bad = Parsed::Bad(id_opt.unwrap_or(0));
    let Some(op) = f.op.and_then(unq) else { return bad };
    if op == "snapshot" {
        return Parsed::Snapshot;
    }
    let Some(id) = id_opt else { return bad };
    match op {
        "limit" => {
            let (Some(sd), Some(price), Some(qty)) = (side(f.side), int::<i64>(f.price), int::<i64>(f.qty)) else {
                return bad;
            };
            let tif = match f.tif.map(unq) {
                None => Tif::Gtc,
                Some(Some("GTC")) => Tif::Gtc,
                Some(Some("IOC")) => Tif::Ioc,
                Some(Some("FOK")) => Tif::Fok,
                _ => return bad,
            };
            let post_only = match f.post_only {
                None | Some("false") => false,
                Some("true") => true,
                _ => return bad,
            };
            Parsed::Cmd(Cmd::Limit { id, side: sd, price, qty, tif, post_only })
        }
        "market" => {
            let (Some(sd), Some(qty)) = (side(f.side), int::<i64>(f.qty)) else { return bad };
            Parsed::Cmd(Cmd::Market { id, side: sd, qty })
        }
        "cancel" => Parsed::Cmd(Cmd::Cancel { id }),
        "replace" => {
            let (Some(price), Some(qty)) = (int::<i64>(f.price), int::<i64>(f.qty)) else { return bad };
            Parsed::Cmd(Cmd::Replace { id, price, qty })
        }
        _ => bad,
    }
}

pub fn write_event(out: &mut String, seq: u64, ev: &Event) {
    let _ = match ev {
        Event::Ack { id, side, price, qty } => writeln!(
            out,
            "{{\"seq\":{seq},\"ev\":\"ack\",\"id\":{id},\"side\":\"{}\",\"price\":{price},\"qty\":{qty}}}",
            side.as_str()
        ),
        Event::Fill { taker, maker, side, price, qty, maker_left } => writeln!(
            out,
            "{{\"seq\":{seq},\"ev\":\"fill\",\"taker\":{taker},\"maker\":{maker},\"side\":\"{}\",\"price\":{price},\"qty\":{qty},\"maker_left\":{maker_left}}}",
            side.as_str()
        ),
        Event::Cancel { id, qty, reason } => writeln!(
            out,
            "{{\"seq\":{seq},\"ev\":\"cancel\",\"id\":{id},\"qty\":{qty},\"reason\":\"{}\"}}",
            reason.as_str()
        ),
        Event::Reduce { id, delta, leaves } => {
            writeln!(out, "{{\"seq\":{seq},\"ev\":\"reduce\",\"id\":{id},\"delta\":{delta},\"leaves\":{leaves}}}")
        }
        Event::Reject { id, code } => {
            writeln!(out, "{{\"seq\":{seq},\"ev\":\"reject\",\"id\":{id},\"code\":\"{}\"}}", code.as_str())
        }
    };
}

pub fn write_snapshot(out: &mut String, seq: u64, e: &crate::book::Engine) {
    let _ = write!(out, "{{\"seq\":{seq},\"ev\":\"snap\"");
    for (name, side) in [("bids", Side::Buy), ("asks", Side::Sell)] {
        let _ = write!(out, ",\"{name}\":[");
        for (li, (px, q)) in e.levels(side).iter().enumerate() {
            if li > 0 {
                out.push(',');
            }
            let _ = write!(out, "[{px},[");
            for (oi, (id, qty)) in q.iter().enumerate() {
                if oi > 0 {
                    out.push(',');
                }
                let _ = write!(out, "[{id},{qty}]");
            }
            out.push_str("]]");
        }
        out.push(']');
    }
    out.push_str("}\n");
}
