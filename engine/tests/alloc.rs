//! The engine hot path must not touch the heap: count allocations around `process` with a global allocator.
use axiom_engine::gen::random_stream;
use axiom_engine::*;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

struct Counting;
static ALLOCS: AtomicUsize = AtomicUsize::new(0);
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, SeqCst);
        System.alloc(l)
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        System.dealloc(p, l)
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, SeqCst);
        System.realloc(p, l, n)
    }
}
#[global_allocator]
static A: Counting = Counting;

#[test]
fn process_does_not_allocate() {
    let cmds = random_stream(11, 200_000, 2000, 30, 5_000);
    let mut e = Engine::new(1 << 14, 4096);
    let mut sink = NullSink;
    let before = ALLOCS.load(SeqCst);
    for c in &cmds {
        e.process(*c, &mut sink);
    }
    let after = ALLOCS.load(SeqCst);
    assert_eq!(after - before, 0, "hot path allocated {} times", after - before);
    assert!(e.live() > 0);
}
