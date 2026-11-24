//! loom model checking of the SPSC and MPMC queues.
//! Run:  RUSTFLAGS="--cfg loom" cargo test --release --test loom_queues --target-dir target/loom -- --nocapture
//! Models (all capacity 2): SPSC 2 items; SPSC 3 items (ring wraps); MPMC 2 producers x1 item ->
//! 1 consumer x2 (spinning); MPMC 1P x2 / 2C x1 and 2P x1 / 2C x1 try-once (the latter preemption-bounded to 2, NOT exhaustive) models (spin-free); MPMC 1P/1C x3 (wrap).
//! 'Exhaustive' = every interleaving and every C11-permitted load result loom explores, no preemption bound.
//! The `*_broken_*` models use Relaxed where Release is required and MUST be rejected by loom.
#![cfg(loom)]
use axiom_engine::mpmc::Mpmc;
use axiom_engine::spsc::channel;
use loom::sync::Arc;
use loom::thread;

/// SPSC: capacity 2, producer pushes `n` values (so the ring wraps and fills), consumer pops them in order.
fn spsc_model<const B: bool>(n: usize) {
    loom::model(move || {
        let (mut p, mut c) = channel::<usize, B>(2);
        let t = thread::spawn(move || {
            for i in 0..n {
                p.push_spin(i + 1);
            }
        });
        for i in 0..n {
            assert_eq!(c.pop_spin(), i + 1);
        }
        t.join().unwrap();
    });
}

/// MPMC: `np` producers x `pp` items each, `nc` consumers x `pc` items each (np*pp == nc*pc), capacity 2.
/// Every value must be delivered exactly once (checked via the sum of distinct values).
fn mpmc_model<const B: bool>(np: usize, pp: usize, nc: usize, pc: usize, bound: Option<usize>) {
    assert_eq!(np * pp, nc * pc);
    let mut b = loom::model::Builder::new();
    b.preemption_bound = bound; // None = exhaustive
    b.check(move || {
        let q = Arc::new(Mpmc::<usize, B>::new(2));
        let mut hs = vec![];
        for p in 0..np {
            let q = q.clone();
            hs.push(thread::spawn(move || {
                for k in 0..pp {
                    let mut v = p * pp + k + 1;
                    while let Err(x) = q.try_push(v) {
                        v = x;
                        thread::yield_now();
                    }
                }
                0usize
            }));
        }
        for _ in 0..nc {
            let q = q.clone();
            hs.push(thread::spawn(move || {
                let mut sum = 0;
                for _ in 0..pc {
                    loop {
                        if let Some(v) = q.try_pop() {
                            sum += v;
                            break;
                        }
                        thread::yield_now();
                    }
                }
                sum
            }));
        }
        let sum: usize = hs.into_iter().map(|h| h.join().unwrap()).sum();
        assert_eq!(sum, (1..=np * pp).sum::<usize>());
    });
}

/// Spin-free MPMC model: `np` producers each try_push `pp` values once (some fail when full), `nc` consumers
/// each try_pop `pc` times once (some find it empty); afterwards the main thread drains the rest.
/// Checks: every successfully pushed value is received exactly once (no loss, no duplicate) and no data race.
fn mpmc_try_once_model(np: usize, pp: usize, nc: usize, pc: usize, bound: Option<usize>) {
    let mut b = loom::model::Builder::new();
    b.preemption_bound = bound;
    b.check(move || {
        let q = Arc::new(Mpmc::<usize>::new(2));
        let mut ph = vec![];
        for p in 0..np {
            let q = q.clone();
            ph.push(thread::spawn(move || {
                let mut ok = vec![];
                for k in 0..pp {
                    let v = p * pp + k + 1;
                    if q.try_push(v).is_ok() {
                        ok.push(v);
                    }
                }
                ok
            }));
        }
        let mut ch = vec![];
        for _ in 0..nc {
            let q = q.clone();
            ch.push(thread::spawn(move || (0..pc).filter_map(|_| q.try_pop()).collect::<Vec<_>>()));
        }
        let mut pushed: Vec<usize> = ph.into_iter().flat_map(|h| h.join().unwrap()).collect();
        let mut got: Vec<usize> = ch.into_iter().flat_map(|h| h.join().unwrap()).collect();
        while let Some(v) = q.try_pop() {
            got.push(v);
        }
        pushed.sort();
        got.sort();
        assert_eq!(pushed, got);
    });
}

#[test]
fn loom_spsc_two_items() {
    spsc_model::<false>(2);
}
#[test]
fn loom_spsc_three_items_wraparound() {
    spsc_model::<false>(3);
}
#[test]
fn loom_mpmc_2_producers_1_consumer() {
    mpmc_model::<false>(2, 1, 1, 2, None);
}
#[test]
fn loom_mpmc_1_producer_2_consumers() {
    mpmc_try_once_model(1, 2, 2, 1, None);
}
#[test]
fn loom_mpmc_2_producers_2_consumers() {
    mpmc_try_once_model(2, 1, 2, 1, Some(2)); // 4 threads: preemption-bounded (<= 2 preemptions)
}
#[test]
fn loom_mpmc_wraparound_single_pair() {
    // one producer, one consumer pulling 3 items through a capacity-2 ring (second lap reuses cells)
    loom::model(|| {
        let q = Arc::new(Mpmc::<usize>::new(2));
        let qp = q.clone();
        let t = thread::spawn(move || {
            for i in 1..=3usize {
                let mut v = i;
                while let Err(x) = qp.try_push(v) {
                    v = x;
                    thread::yield_now();
                }
            }
        });
        for i in 1..=3usize {
            loop {
                if let Some(v) = q.try_pop() {
                    assert_eq!(v, i);
                    break;
                }
                thread::yield_now();
            }
        }
        t.join().unwrap();
    });
}

fn must_fail(f: impl FnOnce() + std::panic::UnwindSafe) {
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let r = std::panic::catch_unwind(f);
    std::panic::set_hook(prev);
    assert!(r.is_err(), "loom failed to detect the deliberately broken ordering");
}

#[test]
fn loom_catches_broken_spsc_relaxed_tail_store() {
    must_fail(|| spsc_model::<true>(2));
}
#[test]
fn loom_catches_broken_mpmc_relaxed_publish() {
    must_fail(|| mpmc_model::<true>(1, 2, 1, 2, None));
}
