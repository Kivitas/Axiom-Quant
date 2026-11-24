//! Naive bounded queue: `Mutex<VecDeque>` (benchmark baseline).
use std::collections::VecDeque;
use std::sync::Mutex;

pub struct MutexQ<T> {
    cap: usize,
    q: Mutex<VecDeque<T>>,
}
impl<T> MutexQ<T> {
    pub fn new(cap: usize) -> Self {
        let cap = cap.max(2).next_power_of_two();
        Self { cap, q: Mutex::new(VecDeque::with_capacity(cap)) }
    }
    pub fn try_push(&self, v: T) -> Result<(), T> {
        let mut g = self.q.lock().unwrap();
        if g.len() >= self.cap {
            return Err(v);
        }
        g.push_back(v);
        Ok(())
    }
    pub fn try_pop(&self) -> Option<T> {
        self.q.lock().unwrap().pop_front()
    }
}
