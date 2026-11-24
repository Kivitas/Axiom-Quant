//! Switchable primitives: std in normal builds, `loom` under `RUSTFLAGS="--cfg loom"`.

#[cfg(loom)]
mod imp {
    pub use loom::cell::UnsafeCell;
    pub use loom::sync::atomic::{AtomicUsize, Ordering};
    pub use loom::sync::Arc;
    pub fn spin() {
        loom::thread::yield_now();
    }
}

#[cfg(not(loom))]
mod imp {
    pub use std::sync::atomic::{AtomicUsize, Ordering};
    pub use std::sync::Arc;
    /// Same closure-based API as `loom::cell::UnsafeCell` so queue code is identical in both builds.
    pub struct UnsafeCell<T>(std::cell::UnsafeCell<T>);
    impl<T> UnsafeCell<T> {
        pub fn new(v: T) -> Self {
            Self(std::cell::UnsafeCell::new(v))
        }
        #[inline(always)]
        pub fn with<R>(&self, f: impl FnOnce(*const T) -> R) -> R {
            f(self.0.get())
        }
        #[inline(always)]
        pub fn with_mut<R>(&self, f: impl FnOnce(*mut T) -> R) -> R {
            f(self.0.get())
        }
    }
    pub fn spin() {
        std::hint::spin_loop();
    }
}
pub use imp::*;

/// Pads and aligns `T` to a 64-byte cache line so two hot atomics never share a line (false sharing).
#[repr(align(64))]
pub struct CachePadded<T>(pub T);
