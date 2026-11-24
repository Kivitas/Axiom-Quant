//! Uniform send/receive traits so the benchmark can drive all three queues identically.
use crate::mpmc::Mpmc;
use crate::mutexq::MutexQ;
use crate::spsc::{Consumer, Producer};
use std::sync::Arc;

pub trait Tx<T>: Send {
    fn send(&mut self, v: T) -> Result<(), T>;
}
pub trait Rx<T>: Send {
    fn recv(&mut self) -> Option<T>;
}

impl<T: Send> Tx<T> for Producer<T, false> {
    fn send(&mut self, v: T) -> Result<(), T> {
        self.try_push(v)
    }
}
impl<T: Send> Rx<T> for Consumer<T, false> {
    fn recv(&mut self) -> Option<T> {
        self.try_pop()
    }
}

pub struct MpmcHandle<T>(pub Arc<Mpmc<T, false>>);
impl<T: Send> Tx<T> for MpmcHandle<T> {
    fn send(&mut self, v: T) -> Result<(), T> {
        self.0.try_push(v)
    }
}
impl<T: Send> Rx<T> for MpmcHandle<T> {
    fn recv(&mut self) -> Option<T> {
        self.0.try_pop()
    }
}

pub struct MutexHandle<T>(pub Arc<MutexQ<T>>);
impl<T: Send> Tx<T> for MutexHandle<T> {
    fn send(&mut self, v: T) -> Result<(), T> {
        self.0.try_push(v)
    }
}
impl<T: Send> Rx<T> for MutexHandle<T> {
    fn recv(&mut self) -> Option<T> {
        self.0.try_pop()
    }
}
