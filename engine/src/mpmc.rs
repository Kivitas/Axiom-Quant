//! Bounded multi-producer multi-consumer queue (Vyukov's sequence-number design).
//!
//! Each cell carries a sequence number `seq`. For ring position `pos`:
//!
//! * cell is free for a producer at `pos` iff seq == pos
//! * cell holds data for a consumer at `pos` iff seq == pos + 1
//! * after consuming, the consumer sets seq = pos + capacity (free for the next lap).
//!
//! Producers (consumers) claim a position with a CAS on `enq` (`deq`); the CAS needs only Relaxed
//! because it publishes nothing: the data hand-over is carried by the per-cell `seq`.
//!
//! Memory-ordering argument (checked by loom in tests/loom_queues.rs):
//!  * producer: write data (plain) then `seq.store(pos+1, Release)`; consumer: `seq.load(Acquire)` sees
//!    pos+1 => happens-after the data write => the read is race-free.
//!  * consumer: read data (plain) then `seq.store(pos+cap, Release)`; the next-lap producer's
//!    `seq.load(Acquire)` sees it => happens-after the read => overwriting is race-free.
//!  * `Mpmc<T, true>` is the deliberately broken variant: the producer publishes with Relaxed.
use crate::sync::{spin, AtomicUsize, CachePadded, Ordering, UnsafeCell};
use std::mem::MaybeUninit;

struct Cell<T> {
    seq: AtomicUsize,
    data: UnsafeCell<MaybeUninit<T>>,
}

pub struct Mpmc<T, const BROKEN: bool = false> {
    enq: CachePadded<AtomicUsize>,
    deq: CachePadded<AtomicUsize>,
    mask: usize,
    buf: Box<[Cell<T>]>,
}

// SAFETY: cell data is transferred under the seq protocol above.
unsafe impl<T: Send, const B: bool> Send for Mpmc<T, B> {}
unsafe impl<T: Send, const B: bool> Sync for Mpmc<T, B> {}

impl<T, const B: bool> Mpmc<T, B> {
    /// Capacity rounded up to a power of two (minimum 2).
    pub fn new(cap: usize) -> Self {
        let cap = cap.max(2).checked_next_power_of_two().expect("mpmc capacity overflow");
        let buf: Vec<_> = (0..cap)
            .map(|i| Cell { seq: AtomicUsize::new(i), data: UnsafeCell::new(MaybeUninit::uninit()) })
            .collect();
        Self {
            enq: CachePadded(AtomicUsize::new(0)),
            deq: CachePadded(AtomicUsize::new(0)),
            mask: cap - 1,
            buf: buf.into_boxed_slice(),
        }
    }
    pub fn capacity(&self) -> usize {
        self.mask + 1
    }

    pub fn try_push(&self, v: T) -> Result<(), T> {
        let mut pos = self.enq.0.load(Ordering::Relaxed);
        loop {
            let cell = &self.buf[pos & self.mask];
            let seq = cell.seq.load(Ordering::Acquire);
            let dif = seq.wrapping_sub(pos) as isize;
            if dif == 0 {
                match self.enq.0.compare_exchange(pos, pos.wrapping_add(1), Ordering::Relaxed, Ordering::Relaxed) {
                    Ok(_) => {
                        cell.data.with_mut(|p| unsafe { (p as *mut T).write(v) });
                        let ord = if B { Ordering::Relaxed } else { Ordering::Release };
                        cell.seq.store(pos.wrapping_add(1), ord);
                        return Ok(());
                    }
                    Err(cur) => pos = cur,
                }
            } else if dif < 0 {
                return Err(v); // full: cell still holds data from the previous lap
            } else {
                pos = self.enq.0.load(Ordering::Relaxed); // another producer advanced
                spin();
            }
        }
    }

    pub fn try_pop(&self) -> Option<T> {
        let mut pos = self.deq.0.load(Ordering::Relaxed);
        loop {
            let cell = &self.buf[pos & self.mask];
            let seq = cell.seq.load(Ordering::Acquire);
            let dif = seq.wrapping_sub(pos.wrapping_add(1)) as isize;
            if dif == 0 {
                match self.deq.0.compare_exchange(pos, pos.wrapping_add(1), Ordering::Relaxed, Ordering::Relaxed) {
                    Ok(_) => {
                        let v = cell.data.with(|p| unsafe { (p as *const T).read() });
                        cell.seq.store(pos.wrapping_add(self.mask).wrapping_add(1), Ordering::Release);
                        return Some(v);
                    }
                    Err(cur) => pos = cur,
                }
            } else if dif < 0 {
                return None; // empty
            } else {
                pos = self.deq.0.load(Ordering::Relaxed);
                spin();
            }
        }
    }
}

impl<T, const B: bool> Drop for Mpmc<T, B> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            return;
        }
        while self.try_pop().is_some() {}
    }
}

#[cfg(all(test, not(loom)))]
mod tests {
    use super::*;
    use std::mem::{align_of, offset_of, size_of};
    use std::sync::Arc;

    #[test]
    fn layout_cache_line_padding() {
        assert_eq!(size_of::<CachePadded<AtomicUsize>>(), 64);
        let e = offset_of!(Mpmc<u64, false>, enq);
        let d = offset_of!(Mpmc<u64, false>, deq);
        assert_eq!(e % 64, 0);
        assert_eq!(d % 64, 0);
        assert!(e.abs_diff(d) >= 64);
        assert!(align_of::<Mpmc<u64, false>>() >= 64);
    }

    #[test]
    fn fifo_single_thread_and_full() {
        let q = Mpmc::<u32>::new(4);
        for i in 0..4 {
            q.try_push(i).unwrap();
        }
        assert_eq!(q.try_push(9), Err(9));
        for i in 0..4 {
            assert_eq!(q.try_pop(), Some(i));
        }
        assert_eq!(q.try_pop(), None);
        for i in 0..50u32 {
            q.try_push(i).unwrap();
            assert_eq!(q.try_pop(), Some(i));
        }
    }

    #[test]
    fn multi_thread_no_loss_no_dup() {
        let q = Arc::new(Mpmc::<u64>::new(64));
        let (np, nc, per) = (3u64, 2, 50_000u64);
        let mut hs = vec![];
        for p in 0..np {
            let q = q.clone();
            hs.push(std::thread::spawn(move || {
                for i in 0..per {
                    let mut v = p * per + i;
                    while let Err(x) = q.try_push(v) {
                        v = x;
                        std::hint::spin_loop();
                    }
                }
                0u64
            }));
        }
        let total = np * per;
        let taken = Arc::new(std::sync::atomic::AtomicU64::new(0));
        for _ in 0..nc {
            let q = q.clone();
            let taken = taken.clone();
            hs.push(std::thread::spawn(move || {
                let mut sum = 0u64;
                while taken.load(std::sync::atomic::Ordering::Relaxed) < total {
                    if let Some(v) = q.try_pop() {
                        sum += v;
                        taken.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                }
                sum
            }));
        }
        let sum: u64 = hs.into_iter().map(|h| h.join().unwrap()).sum();
        assert_eq!(sum, total * (total - 1) / 2);
    }
}
