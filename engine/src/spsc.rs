//! Bounded single-producer single-consumer ring buffer (Lamport), with cached opposite indices.
//!
//! Layout: `head` (written only by the consumer) and `tail` (written only by the producer) live on
//! separate 64-byte cache lines. Each side keeps a private copy of its own index and a cached copy of
//! the other side's index, so in the common case a push/pop touches no shared line except the slot and
//! the one store that publishes progress.
//!
//! Memory-ordering argument (the loom models in tests/loom_queues.rs check it):
//!  * push: write slot (plain), then `tail.store(t+1, Release)`. The consumer's `tail.load(Acquire)`
//!    that observes t+1 therefore happens-after the slot write, so reading the slot is race-free.
//!  * pop: read slot (plain), then `head.store(h+1, Release)`. The producer's `head.load(Acquire)`
//!    that observes h+1 happens-after the slot read, so overwriting the slot (capacity later) is
//!    race-free.
//!  * A side's loads of its OWN index need no atomics (private copy). Loads of the other side's index
//!    must be Acquire; stores of one's own index must be Release. Relaxed on either breaks the
//!    happens-before edge: `Spsc<T, true>` is the deliberately broken variant (Relaxed tail store).
use crate::sync::{spin, Arc, AtomicUsize, CachePadded, Ordering, UnsafeCell};
use std::mem::MaybeUninit;

pub struct Inner<T, const BROKEN: bool> {
    head: CachePadded<AtomicUsize>,
    tail: CachePadded<AtomicUsize>,
    mask: usize,
    buf: Box<[UnsafeCell<MaybeUninit<T>>]>,
}

// SAFETY: slots are handed over via the Release/Acquire protocol above; one producer, one consumer
// (enforced by the non-Clone Producer/Consumer halves).
unsafe impl<T: Send, const B: bool> Send for Inner<T, B> {}
unsafe impl<T: Send, const B: bool> Sync for Inner<T, B> {}

pub struct Producer<T, const BROKEN: bool = false> {
    inner: Arc<Inner<T, BROKEN>>,
    tail: usize,
    head_cache: usize,
}
pub struct Consumer<T, const BROKEN: bool = false> {
    inner: Arc<Inner<T, BROKEN>>,
    head: usize,
    tail_cache: usize,
}

/// Capacity is rounded up to a power of two (minimum 2).
pub fn channel<T, const B: bool>(cap: usize) -> (Producer<T, B>, Consumer<T, B>) {
    let cap = cap.max(2).checked_next_power_of_two().expect("spsc capacity overflow");
    let buf: Vec<_> = (0..cap).map(|_| UnsafeCell::new(MaybeUninit::uninit())).collect();
    let inner = Arc::new(Inner {
        head: CachePadded(AtomicUsize::new(0)),
        tail: CachePadded(AtomicUsize::new(0)),
        mask: cap - 1,
        buf: buf.into_boxed_slice(),
    });
    (
        Producer { inner: inner.clone(), tail: 0, head_cache: 0 },
        Consumer { inner, head: 0, tail_cache: 0 },
    )
}

pub fn spsc<T>(cap: usize) -> (Producer<T, false>, Consumer<T, false>) {
    channel::<T, false>(cap)
}

impl<T, const B: bool> Producer<T, B> {
    pub fn capacity(&self) -> usize {
        self.inner.mask + 1
    }
    #[inline]
    pub fn try_push(&mut self, v: T) -> Result<(), T> {
        let inner = &*self.inner;
        let t = self.tail;
        let cap = inner.mask + 1;
        if t.wrapping_sub(self.head_cache) >= cap {
            self.head_cache = inner.head.0.load(Ordering::Acquire);
            if t.wrapping_sub(self.head_cache) >= cap {
                return Err(v);
            }
        }
        inner.buf[t & inner.mask].with_mut(|p| unsafe { (p as *mut T).write(v) });
        let ord = if B { Ordering::Relaxed } else { Ordering::Release };
        inner.tail.0.store(t.wrapping_add(1), ord);
        self.tail = t.wrapping_add(1);
        Ok(())
    }
    /// Spin until pushed (test helper; yields under loom).
    pub fn push_spin(&mut self, mut v: T) {
        loop {
            match self.try_push(v) {
                Ok(()) => return,
                Err(x) => {
                    v = x;
                    spin();
                }
            }
        }
    }
}

impl<T, const B: bool> Consumer<T, B> {
    #[inline]
    pub fn try_pop(&mut self) -> Option<T> {
        let inner = &*self.inner;
        let h = self.head;
        if h == self.tail_cache {
            self.tail_cache = inner.tail.0.load(Ordering::Acquire);
            if h == self.tail_cache {
                return None;
            }
        }
        let v = inner.buf[h & inner.mask].with(|p| unsafe { (p as *const T).read() });
        inner.head.0.store(h.wrapping_add(1), Ordering::Release);
        self.head = h.wrapping_add(1);
        Some(v)
    }
    pub fn pop_spin(&mut self) -> T {
        loop {
            if let Some(v) = self.try_pop() {
                return v;
            }
            spin();
        }
    }
}

impl<T, const B: bool> Drop for Inner<T, B> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            return; // do not double-panic (loom reports violations by panicking); leaking is fine
        }
        // exclusive access: drop items still in the ring
        let h = self.head.0.load(Ordering::Relaxed);
        let t = self.tail.0.load(Ordering::Relaxed);
        let mut i = h;
        while i != t {
            self.buf[i & self.mask].with_mut(|p| unsafe { std::ptr::drop_in_place(p as *mut T) });
            i = i.wrapping_add(1);
        }
    }
}

#[cfg(all(test, not(loom)))]
mod tests {
    use super::*;
    use std::mem::{align_of, offset_of, size_of};

    #[test]
    fn layout_cache_line_padding() {
        assert_eq!(align_of::<CachePadded<AtomicUsize>>(), 64);
        assert_eq!(size_of::<CachePadded<AtomicUsize>>(), 64);
        let h = offset_of!(Inner<u64, false>, head);
        let t = offset_of!(Inner<u64, false>, tail);
        assert_eq!(h % 64, 0);
        assert_eq!(t % 64, 0);
        assert!(h.abs_diff(t) >= 64, "head and tail must not share a cache line");
        assert!(align_of::<Inner<u64, false>>() >= 64);
    }

    #[test]
    fn fifo_and_full() {
        let (mut p, mut c) = spsc::<u32>(4);
        assert_eq!(p.capacity(), 4);
        for i in 0..4 {
            p.try_push(i).unwrap();
        }
        assert_eq!(p.try_push(99), Err(99));
        for i in 0..4 {
            assert_eq!(c.try_pop(), Some(i));
        }
        assert_eq!(c.try_pop(), None);
        // wrap-around
        for i in 0..100u32 {
            p.try_push(i).unwrap();
            assert_eq!(c.try_pop(), Some(i));
        }
    }

    #[test]
    fn threaded_transfer_preserves_order() {
        let (mut p, mut c) = spsc::<u64>(64);
        let n = 200_000u64;
        let th = std::thread::spawn(move || {
            for i in 0..n {
                p.push_spin(i);
            }
        });
        let mut next = 0;
        while next < n {
            let v = c.pop_spin();
            assert_eq!(v, next);
            next += 1;
        }
        th.join().unwrap();
    }

    #[test]
    fn drops_remaining_items() {
        use std::sync::atomic::{AtomicUsize as A, Ordering::SeqCst};
        static D: A = A::new(0);
        struct X;
        impl Drop for X {
            fn drop(&mut self) {
                D.fetch_add(1, SeqCst);
            }
        }
        let (mut p, c) = spsc::<X>(8);
        for _ in 0..5 {
            assert!(p.try_push(X).is_ok());
        }
        drop(p);
        drop(c);
        assert_eq!(D.load(SeqCst), 5);
    }
}
