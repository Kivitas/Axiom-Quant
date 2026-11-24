//! Benchmark harness: prints ONE JSON document on stdout. Simulated order flow only; shared-VM numbers.
//! Usage: axiom_bench [--quick] [--pin 0|1] [--seed N]
//! Timing source: std::time::Instant (CLOCK_MONOTONIC). Its overhead/resolution is calibrated and reported.
use axiom_engine::gen::{random_stream, Rng};
use axiom_engine::mpmc::Mpmc;
use axiom_engine::mutexq::MutexQ;
use axiom_engine::queue::{MpmcHandle, MutexHandle, Rx, Tx};
use axiom_engine::simd;
use axiom_engine::spsc::spsc;
use axiom_engine::*;
use hdrhistogram::Histogram;
use std::fmt::Write;
use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

// ------------------------------------------------------------------ small helpers
fn now_ns(base: &Instant) -> u64 {
    base.elapsed().as_nanos() as u64
}

fn read(path: &str) -> String {
    std::fs::read_to_string(path).unwrap_or_default().trim().to_string()
}

fn allowed_cpus() -> Vec<usize> {
    let mut v = vec![];
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        if libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) == 0 {
            for c in 0..libc::CPU_SETSIZE as usize {
                if libc::CPU_ISSET(c, &set) {
                    v.push(c);
                }
            }
        }
    }
    v
}

fn pin_to(cpu: usize) -> bool {
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_SET(cpu, &mut set);
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) == 0
    }
}

struct Plan {
    pin: bool,
    main: Option<usize>,
    prod: Option<usize>,
    cons: Option<usize>,
}
fn make_plan(pin: bool) -> Plan {
    let a = allowed_cpus();
    if !pin || a.len() < 2 {
        return Plan { pin: false, main: None, prod: None, cons: None };
    }
    if a.len() >= 3 {
        Plan { pin: true, main: Some(a[0]), prod: Some(a[1]), cons: Some(a[2]) }
    } else {
        Plan { pin: true, main: Some(a[0]), prod: Some(a[0]), cons: Some(a[1]) }
    }
}
fn apply(cpu: Option<usize>) -> bool {
    cpu.map(pin_to).unwrap_or(false)
}

fn new_hist() -> Histogram<u64> {
    Histogram::<u64>::new_with_bounds(1, 100_000_000_000, 3).unwrap()
}

fn hist_json(h: &Histogram<u64>, bins: bool) -> String {
    let mut s = String::new();
    let _ = write!(
        s,
        "{{\"count\":{},\"min\":{},\"mean\":{:.2},\"p50\":{},\"p90\":{},\"p99\":{},\"p999\":{},\"p9999\":{},\"max\":{}",
        h.len(),
        h.min(),
        h.mean(),
        h.value_at_quantile(0.5),
        h.value_at_quantile(0.9),
        h.value_at_quantile(0.99),
        h.value_at_quantile(0.999),
        h.value_at_quantile(0.9999),
        h.max()
    );
    if bins {
        s.push_str(",\"bins\":[");
        let mut first = true;
        for v in h.iter_log(8, 1.25) {
            if v.count_since_last_iteration() == 0 {
                continue;
            }
            if !first {
                s.push(',');
            }
            first = false;
            let _ = write!(s, "[{},{}]", v.value_iterated_to(), v.count_since_last_iteration());
        }
        s.push(']');
    }
    s.push('}');
    s
}

#[derive(Default, Clone, Copy)]
struct Counts {
    ack: u64,
    fill: u64,
    cancel: u64,
    reduce: u64,
    reject: u64,
    last_reject: bool,
}
impl Sink for Counts {
    #[inline(always)]
    fn event(&mut self, _s: u64, ev: &Event) {
        self.last_reject = false;
        match ev {
            Event::Ack { .. } => self.ack += 1,
            Event::Fill { .. } => self.fill += 1,
            Event::Cancel { .. } => self.cancel += 1,
            Event::Reduce { .. } => self.reduce += 1,
            Event::Reject { .. } => {
                self.reject += 1;
                self.last_reject = true;
            }
        }
    }
}

// ------------------------------------------------------------------ clock calibration
fn clock_calibration(base: &Instant) -> String {
    let n = 200_000;
    let mut h = new_hist();
    let mut min_nonzero = u64::MAX;
    for _ in 0..n {
        let t0 = now_ns(base);
        let t1 = now_ns(base); // empty measurement: back-to-back reads
        let d = t1 - t0;
        if d > 0 && d < min_nonzero {
            min_nonzero = d;
        }
        h.record(d.max(1)).unwrap();
    }
    format!(
        "{{\"samples\":{n},\"empty_min_ns\":{},\"empty_median_ns\":{},\"empty_p99_ns\":{},\"empty_p9999_ns\":{},\"min_nonzero_delta_ns\":{},\"source\":\"Instant::now (CLOCK_MONOTONIC) as_nanos\",\"clocksource\":\"{}\"}}",
        h.min(),
        h.value_at_quantile(0.5),
        h.value_at_quantile(0.99),
        h.value_at_quantile(0.9999),
        min_nonzero,
        read("/sys/devices/system/clocksource/clocksource0/current_clocksource")
    )
}

// ------------------------------------------------------------------ per-path latency
const MID: i64 = 2048;
const TICKS: usize = 4096;

fn warm_book(e: &mut Engine, r: &mut Rng, next_id: &mut u64) {
    let mut s = NullSink;
    for lvl in 1..=30i64 {
        for _ in 0..8 {
            for (side, px) in [(Side::Buy, MID - lvl), (Side::Sell, MID + lvl)] {
                let q = r.range(5, 20);
                e.process(Cmd::Limit { id: *next_id, side, price: px, qty: q, tif: Tif::Gtc, post_only: false }, &mut s);
                *next_id += 1;
            }
        }
    }
}

fn latency_paths(base: &Instant, n: usize, seed: u64) -> String {
    let mut e = Engine::new(1 << 17, TICKS);
    let mut r = Rng::new(seed);
    let mut next_id = 1u64;
    warm_book(&mut e, &mut r, &mut next_id);
    let (mut hi, mut hm, mut hc, mut hr) = (new_hist(), new_hist(), new_hist(), new_hist());
    let mut c = Counts::default();
    let depth0 = e.live();
    // pre-warm the code paths and caches with the same mix (untimed)
    let total = n + n / 10;
    for it in 0..total {
        let measure = it >= n / 10;
        // 1. limit insert (non-crossing)
        let side = if r.below(2) == 0 { Side::Buy } else { Side::Sell };
        let off = 1 + r.below(30) as i64;
        let px = if side == Side::Buy { MID - off } else { MID + off };
        let id = next_id;
        next_id += 1;
        let cmd = Cmd::Limit { id, side, price: px, qty: r.range(1, 20), tif: Tif::Gtc, post_only: false };
        let t0 = now_ns(base);
        e.process(cmd, &mut c);
        let t1 = now_ns(base);
        if measure {
            hi.record((t1 - t0).max(1)).unwrap();
        }
        // 2. cancel a random (probably live) order
        for _ in 0..4 {
            let vid = 1 + r.below(next_id - 1);
            c.last_reject = false;
            let t0 = now_ns(base);
            e.process(Cmd::Cancel { id: vid }, &mut c);
            let t1 = now_ns(base);
            if !c.last_reject {
                if measure {
                    hc.record((t1 - t0).max(1)).unwrap();
                }
                break;
            }
        }
        // 3. replace (cancel/replace path: price change, loses priority; no crossing)
        for _ in 0..4 {
            let vid = 1 + r.below(next_id - 1);
            if let Some((sd, _p, q)) = e.lookup(vid) {
                let off = 1 + r.below(30) as i64;
                let np = if sd == Side::Buy { MID - off } else { MID + off };
                c.last_reject = false;
                let t0 = now_ns(base);
                e.process(Cmd::Replace { id: vid, price: np, qty: (q as i64 + 1).min(40) }, &mut c);
                let t1 = now_ns(base);
                if measure && !c.last_reject {
                    hr.record((t1 - t0).max(1)).unwrap();
                }
                break;
            }
        }
        // 4. marketable limit: crosses the best opposite level for 1 lot (alternating sides), then restore depth
        let (bs, px) = if it % 2 == 0 {
            (Side::Buy, e.best_ask().unwrap_or(MID as u32 + 1) as i64)
        } else {
            (Side::Sell, e.best_bid().unwrap_or(MID as u32 - 1) as i64)
        };
        let id = next_id;
        next_id += 1;
        let t0 = now_ns(base);
        e.process(Cmd::Limit { id, side: bs, price: px, qty: 1, tif: Tif::Gtc, post_only: false }, &mut c);
        let t1 = now_ns(base);
        if measure {
            hm.record((t1 - t0).max(1)).unwrap();
        }
        let rid = next_id;
        next_id += 1;
        let (rs, rp) = if bs == Side::Buy { (Side::Sell, px) } else { (Side::Buy, px) };
        e.process(Cmd::Limit { id: rid, side: rs, price: rp, qty: 10, tif: Tif::Gtc, post_only: false }, &mut NullSink);
    }
    format!(
        "{{\"samples_per_path\":{n},\"book_orders_initial\":{depth0},\"book_orders_final\":{},\"limit_insert\":{},\"marketable_limit\":{},\"cancel\":{},\"replace\":{}}}",
        e.live(),
        hist_json(&hi, true),
        hist_json(&hm, true),
        hist_json(&hc, true),
        hist_json(&hr, true)
    )
}

// ------------------------------------------------------------------ single-thread throughput
fn run_stream(cmds: &[Cmd], avx2: bool, cap: usize) -> (f64, Counts) {
    let mut e = Engine::new(cap, TICKS);
    e.set_avx2(avx2);
    let mut c = Counts::default();
    // warm: first quarter untimed
    let w = cmds.len() / 4;
    for cmd in &cmds[..w] {
        e.process(*cmd, &mut c);
    }
    let t = Instant::now();
    let mut c2 = Counts::default();
    for cmd in &cmds[w..] {
        e.process(*cmd, &mut c2);
    }
    black_box(&e);
    let secs = t.elapsed().as_secs_f64();
    ((cmds.len() - w) as f64 / secs, c2)
}

fn throughput(n: usize, seed: u64) -> String {
    let dense = random_stream(seed, n, MID, 30, 40_000);
    let sparse = random_stream(seed ^ 0xABCD, n, MID, 1900, 40_000);
    let (eps, c) = run_stream(&dense, true, 1 << 17);
    let (eps_s, _) = run_stream(&dense, false, 1 << 17);
    let (spa, cs) = run_stream(&sparse, true, 1 << 17);
    let (spa_s, _) = run_stream(&sparse, false, 1 << 17);
    let mix = |c: &Counts| {
        format!(
            "{{\"ack\":{},\"fill\":{},\"cancel\":{},\"reduce\":{},\"reject\":{}}}",
            c.ack, c.fill, c.cancel, c.reduce, c.reject
        )
    };
    format!(
        "{{\"events_measured\":{},\"dense_auto_events_per_s\":{eps:.0},\"dense_scalar_events_per_s\":{eps_s:.0},\"sparse_auto_events_per_s\":{spa:.0},\"sparse_scalar_events_per_s\":{spa_s:.0},\"dense_output_mix\":{},\"sparse_output_mix\":{},\"note\":\"dense: prices mid+-30 ticks; sparse: mid+-1900 ticks (long bitmap scans); random mix 45% limit/12% market/28% cancel/15% replace, ~half of cancels/replaces hit unknown ids\"}}",
        n - n / 4,
        mix(&c),
        mix(&cs)
    )
}

// ------------------------------------------------------------------ queues
#[derive(Clone, Copy)]
struct Msg {
    cmd: Cmd,
    t: u64,
}

struct QOut {
    q_lat: Histogram<u64>,
    t2t: Histogram<u64>,
    secs: f64,
    n: usize,
}

/// One producer thread, one consumer thread, one queue. `interval_ns == 0` => saturated (no pacing).
/// `with_engine`: consumer matches each message (tick-to-trade); otherwise it just counts them.
#[allow(clippy::too_many_arguments)]
fn run_pair<T: Tx<Msg> + 'static, R: Rx<Msg> + 'static>(
    mut tx: T,
    mut rx: R,
    cmds: &[Cmd],
    warm: &[Cmd],
    interval_ns: u64,
    with_engine: bool,
    plan: &Plan,
    base: &Instant,
) -> QOut {
    let n = cmds.len();
    let (pcpu, ccpu) = (plan.prod, plan.cons);
    std::thread::scope(|sc| {
        let cons = sc.spawn(move || {
            apply(ccpu);
            let mut e = Engine::new(1 << 17, TICKS);
            let mut s = NullSink;
            for c in warm {
                e.process(*c, &mut s);
            }
            let (mut ql, mut tt) = (new_hist(), new_hist());
            let mut got = 0usize;
            let mut t_first = 0u64;
            let mut t_last = 0u64;
            while got < n {
                if let Some(m) = rx.recv() {
                    let t_deq = now_ns(base);
                    if got == 0 {
                        t_first = m.t;
                    }
                    if with_engine {
                        e.process(m.cmd, &mut s);
                    }
                    let t_done = now_ns(base);
                    if interval_ns > 0 && got >= n / 10 {
                        ql.record(t_deq.saturating_sub(m.t).max(1)).unwrap();
                        tt.record(t_done.saturating_sub(m.t).max(1)).unwrap();
                    }
                    t_last = t_done;
                    got += 1;
                } else {
                    std::hint::spin_loop();
                }
            }
            black_box(&e);
            (ql, tt, t_last - t_first)
        });
        let prod = sc.spawn(move || {
            apply(pcpu);
            let start = now_ns(base) + 2_000_000; // let the consumer reach its loop
            for (i, c) in cmds.iter().enumerate() {
                if interval_ns > 0 {
                    let target = start + i as u64 * interval_ns;
                    while now_ns(base) < target {
                        std::hint::spin_loop();
                    }
                }
                let mut m = Msg { cmd: *c, t: now_ns(base) }; // stamp: just before enqueue
                while let Err(x) = tx.send(m) {
                    m = x;
                    std::hint::spin_loop();
                }
            }
        });
        prod.join().unwrap();
        let (q_lat, t2t, dt) = cons.join().unwrap();
        QOut { q_lat, t2t, secs: dt as f64 / 1e9, n }
    })
}

fn queue_section(base: &Instant, n_paced: usize, n_sat: usize, interval_ns: u64, plan: &Plan, seed: u64) -> String {
    let warm = random_stream(seed ^ 1, 20_000, MID, 30, 40_000);
    let paced_cmds = random_stream(seed ^ 2, n_paced, MID, 30, 40_000);
    let sat_cmds = random_stream(seed ^ 3, n_sat, MID, 30, 40_000);
    let cap = 1024;
    let mut out = String::from("{");
    let mut first = true;
    for name in ["spsc", "mpmc", "mutex"] {
        macro_rules! go {
            ($cmds:expr, $iv:expr, $eng:expr) => {
                match name {
                    "spsc" => {
                        let (p, c) = spsc::<Msg>(cap);
                        run_pair(p, c, $cmds, &warm, $iv, $eng, plan, base)
                    }
                    "mpmc" => {
                        let q = Arc::new(Mpmc::<Msg>::new(cap));
                        run_pair(MpmcHandle(q.clone()), MpmcHandle(q), $cmds, &warm, $iv, $eng, plan, base)
                    }
                    _ => {
                        let q = Arc::new(MutexQ::<Msg>::new(cap));
                        run_pair(MutexHandle(q.clone()), MutexHandle(q), $cmds, &warm, $iv, $eng, plan, base)
                    }
                }
            };
        }
        let paced = go!(&paced_cmds, interval_ns, true);
        let sat_eng = go!(&sat_cmds, 0, true);
        let sat_pure = go!(&sat_cmds, 0, false);
        if !first {
            out.push(',');
        }
        first = false;
        let _ = write!(
            out,
            "\"{name}\":{{\"capacity\":{cap},\"paced\":{{\"interval_ns\":{interval_ns},\"messages\":{},\"queue_latency_ns\":{},\"tick_to_trade_ns\":{}}},\"saturated_with_engine\":{{\"messages\":{},\"seconds\":{:.6},\"msgs_per_s\":{:.0}}},\"saturated_queue_only\":{{\"messages\":{},\"seconds\":{:.6},\"msgs_per_s\":{:.0}}}}}",
            paced.n,
            hist_json(&paced.q_lat, true),
            hist_json(&paced.t2t, true),
            sat_eng.n,
            sat_eng.secs,
            sat_eng.n as f64 / sat_eng.secs,
            sat_pure.n,
            sat_pure.secs,
            sat_pure.n as f64 / sat_pure.secs
        );
    }
    out.push('}');
    out
}

// ------------------------------------------------------------------ SIMD micro-benchmarks
fn time_ns_per<F: FnMut() -> u64>(reps: usize, mut f: F) -> f64 {
    let mut acc = 0u64;
    for _ in 0..(reps / 10).max(1) {
        acc = acc.wrapping_add(f());
    }
    let t = Instant::now();
    for _ in 0..reps {
        acc = acc.wrapping_add(f());
    }
    let d = t.elapsed().as_nanos() as f64 / reps as f64;
    black_box(acc);
    d
}

fn simd_section(quick: bool, seed: u64) -> String {
    let have = simd::avx2_available();
    let mut s = format!("{{\"avx2_available\":{have},\"bitmap_scan\":[");
    let words = 1024usize;
    let reps = if quick { 20_000 } else { 200_000 };
    let mut first = true;
    for gap in [0usize, 1, 4, 16, 64, 256, 1000] {
        let mut bm = vec![0u64; words];
        bm[gap] = 1u64 << 17;
        let target_first = gap * 64 + 17;
        let mut bm_hi = vec![0u64; words];
        bm_hi[words - 1 - gap] = 1u64 << 17;
        let top = words * 64 - 1;
        let sc_f = time_ns_per(reps, || simd::first_set(false, black_box(&bm), black_box(0)).unwrap() as u64);
        let sc_l = time_ns_per(reps, || simd::last_set(false, black_box(&bm_hi), black_box(top)).unwrap() as u64);
        let (av_f, av_l, eq) = if have {
            let a = time_ns_per(reps, || simd::first_set(true, black_box(&bm), black_box(0)).unwrap() as u64);
            let b = time_ns_per(reps, || simd::last_set(true, black_box(&bm_hi), black_box(top)).unwrap() as u64);
            let eq = simd::first_set(true, &bm, 0) == Some(target_first) && simd::first_set_scalar(&bm, 0) == Some(target_first);
            (a, b, eq)
        } else {
            (f64::NAN, f64::NAN, true)
        };
        if !first {
            s.push(',');
        }
        first = false;
        let _ = write!(
            s,
            "{{\"gap_words\":{gap},\"first_scalar_ns\":{sc_f:.2},\"first_avx2_ns\":{},\"last_scalar_ns\":{sc_l:.2},\"last_avx2_ns\":{},\"equal\":{eq}}}",
            jf(av_f),
            jf(av_l)
        );
    }
    s.push_str("],\"notional_sum\":[");
    let mut r = Rng::new(seed);
    first = true;
    for n in [16usize, 256, 4096, 65536] {
        let px: Vec<u32> = (0..n).map(|_| 1 + r.below(65535) as u32).collect();
        let q: Vec<u32> = (0..n).map(|_| 1 + r.below(1000) as u32).collect();
        let reps = ((if quick { 4_000_000usize } else { 40_000_000 }) / n).max(10);
        let sc = time_ns_per(reps, || simd::notional_sum(false, black_box(&px), black_box(&q)).0) / n as f64;
        let (av, eq) = if have {
            let a = time_ns_per(reps, || simd::notional_sum(true, black_box(&px), black_box(&q)).0) / n as f64;
            (a, simd::notional_sum(true, &px, &q) == simd::notional_sum_scalar(&px, &q))
        } else {
            (f64::NAN, true)
        };
        if !first {
            s.push(',');
        }
        first = false;
        let _ = write!(s, "{{\"n\":{n},\"scalar_ns_per_fill\":{sc:.4},\"avx2_ns_per_fill\":{},\"equal\":{eq}}}", jf(av));
    }
    s.push_str("]}");
    s
}

fn jf(x: f64) -> String {
    if x.is_finite() {
        format!("{x:.4}")
    } else {
        "null".into()
    }
}

// ------------------------------------------------------------------ main
fn hw_json() -> String {
    let cpuinfo = read("/proc/cpuinfo");
    let model = cpuinfo.lines().find(|l| l.starts_with("model name")).and_then(|l| l.split(':').nth(1)).unwrap_or("").trim().to_string();
    let flags_line = cpuinfo.lines().find(|l| l.starts_with("flags")).and_then(|l| l.split(':').nth(1)).unwrap_or("").to_string();
    let wanted = ["avx", "avx2", "avx512f", "avx512bw", "avx512vl", "bmi2", "constant_tsc", "nonstop_tsc", "tsc_reliable", "hypervisor", "sse4_2"];
    let flags: Vec<String> = flags_line.split_whitespace().filter(|f| wanted.contains(f)).map(|f| format!("\"{f}\"")).collect();
    let nflags = flags_line.split_whitespace().count();
    let ncpu = cpuinfo.lines().filter(|l| l.starts_with("processor")).count();
    format!(
        "{{\"cpu_model\":\"{model}\",\"logical_cpus\":{ncpu},\"allowed_cpus\":{:?},\"selected_flags\":[{}],\"n_flags_total\":{nflags},\"kernel\":\"{}\",\"runtime_avx2\":{},\"build_target\":\"x86_64 baseline (no target-cpu=native)\"}}",
        allowed_cpus(),
        flags.join(","),
        read("/proc/sys/kernel/osrelease"),
        simd::avx2_available()
    )
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let quick = args.iter().any(|a| a == "--quick");
    let mut pin = true;
    let mut seed = 12345u64;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--pin" => {
                pin = args.get(i + 1).map(|v| v != "0").unwrap_or(true);
                i += 1;
            }
            "--seed" => {
                seed = args.get(i + 1).and_then(|v| v.parse().ok()).unwrap_or(seed);
                i += 1;
            }
            _ => {}
        }
        i += 1;
    }
    let hw = hw_json(); // before pinning: available_parallelism/affinity reflect the full machine
    let load_before = read("/proc/loadavg");
    let plan = make_plan(pin);
    let main_pinned = apply(plan.main);
    let base = Instant::now();
    let clock = clock_calibration(&base);
    let lat = latency_paths(&base, if quick { 20_000 } else { 200_000 }, seed);
    let tp = throughput(if quick { 200_000 } else { 2_000_000 }, seed);
    let load_during = read("/proc/loadavg");
    let q = queue_section(
        &base,
        if quick { 20_000 } else { 100_000 },
        if quick { 100_000 } else { 500_000 },
        10_000,
        &plan,
        seed,
    );
    let sm = simd_section(quick, seed);
    let load_after = read("/proc/loadavg");
    println!(
        "{{\"meta\":{{\"quick\":{quick},\"seed\":{seed},\"pin_requested\":{pin},\"pinned\":{{\"applied\":{},\"main_cpu\":{},\"producer_cpu\":{},\"consumer_cpu\":{}}},\"note\":\"shared 4-vCPU cloud VM without core isolation; tails include VM scheduling noise; SIMULATED order flow\"}},\"hw\":{},\"load\":{{\"before\":\"{load_before}\",\"during\":\"{load_during}\",\"after\":\"{load_after}\"}},\"clock\":{clock},\"latency_ns\":{lat},\"throughput\":{tp},\"queues\":{q},\"simd\":{sm}}}",
        plan.pin && main_pinned,
        plan.main.map_or("null".to_string(), |c| c.to_string()),
        plan.prod.map_or("null".to_string(), |c| c.to_string()),
        plan.cons.map_or("null".to_string(), |c| c.to_string()),
        hw
    );
}
