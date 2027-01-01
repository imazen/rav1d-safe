#![forbid(unsafe_code)]

//! Non-poisoning thin wrappers over `std::sync::{Mutex, RwLock, Condvar}`.
//!
//! Matches the `parking_lot` call-site contract without pulling `parking_lot`
//! (or `libc` / `windows-link`). Poisoned locks are recovered via
//! [`PoisonError::into_inner`] so worker-thread panics never cascade into
//! secondary lock-poison panics while `WorkerPanicGuard` wakes waiters.

use std::fmt;
use std::sync::PoisonError;
use std::sync::TryLockError;

pub type MutexGuard<'a, T> = std::sync::MutexGuard<'a, T>;
pub type RwLockReadGuard<'a, T> = std::sync::RwLockReadGuard<'a, T>;
pub type RwLockWriteGuard<'a, T> = std::sync::RwLockWriteGuard<'a, T>;

#[repr(transparent)]
pub struct Mutex<T: ?Sized>(std::sync::Mutex<T>);

impl<T> Mutex<T> {
    #[inline]
    pub const fn new(val: T) -> Self {
        Self(std::sync::Mutex::new(val))
    }

    #[allow(dead_code)]
    #[inline]
    pub fn into_inner(self) -> T {
        self.0.into_inner().unwrap_or_else(PoisonError::into_inner)
    }
}

impl<T: ?Sized> Mutex<T> {
    #[inline]
    pub fn lock(&self) -> MutexGuard<'_, T> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    #[inline]
    pub fn try_lock(&self) -> Option<MutexGuard<'_, T>> {
        match self.0.try_lock() {
            Ok(guard) => Some(guard),
            Err(TryLockError::Poisoned(e)) => Some(e.into_inner()),
            Err(TryLockError::WouldBlock) => None,
        }
    }

    #[allow(dead_code)]
    #[inline]
    pub fn get_mut(&mut self) -> &mut T {
        self.0.get_mut().unwrap_or_else(PoisonError::into_inner)
    }
}

impl<T: Default> Default for Mutex<T> {
    #[inline]
    fn default() -> Self {
        Self::new(T::default())
    }
}

impl<T: ?Sized + fmt::Debug> fmt::Debug for Mutex<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

#[repr(transparent)]
pub struct RwLock<T: ?Sized>(std::sync::RwLock<T>);

impl<T> RwLock<T> {
    #[inline]
    pub const fn new(val: T) -> Self {
        Self(std::sync::RwLock::new(val))
    }

    #[allow(dead_code)]
    #[inline]
    pub fn into_inner(self) -> T {
        self.0.into_inner().unwrap_or_else(PoisonError::into_inner)
    }
}

impl<T: ?Sized> RwLock<T> {
    #[allow(dead_code)]
    #[inline]
    pub fn read(&self) -> RwLockReadGuard<'_, T> {
        self.0.read().unwrap_or_else(PoisonError::into_inner)
    }

    #[allow(dead_code)]
    #[inline]
    pub fn write(&self) -> RwLockWriteGuard<'_, T> {
        self.0.write().unwrap_or_else(PoisonError::into_inner)
    }

    #[inline]
    pub fn try_read(&self) -> Option<RwLockReadGuard<'_, T>> {
        match self.0.try_read() {
            Ok(guard) => Some(guard),
            Err(TryLockError::Poisoned(e)) => Some(e.into_inner()),
            Err(TryLockError::WouldBlock) => None,
        }
    }

    #[inline]
    pub fn try_write(&self) -> Option<RwLockWriteGuard<'_, T>> {
        match self.0.try_write() {
            Ok(guard) => Some(guard),
            Err(TryLockError::Poisoned(e)) => Some(e.into_inner()),
            Err(TryLockError::WouldBlock) => None,
        }
    }

    #[inline]
    pub fn get_mut(&mut self) -> &mut T {
        self.0.get_mut().unwrap_or_else(PoisonError::into_inner)
    }
}

impl<T: Default> Default for RwLock<T> {
    #[inline]
    fn default() -> Self {
        Self::new(T::default())
    }
}

impl<T: ?Sized + fmt::Debug> fmt::Debug for RwLock<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

#[derive(Default, Debug)]
#[repr(transparent)]
pub struct Condvar(std::sync::Condvar);

impl Condvar {
    #[inline]
    pub const fn new() -> Self {
        Self(std::sync::Condvar::new())
    }

    #[inline]
    pub fn notify_one(&self) {
        self.0.notify_one();
    }

    #[inline]
    pub fn notify_all(&self) {
        self.0.notify_all();
    }

    #[inline]
    pub fn wait<'a, T>(&self, guard: MutexGuard<'a, T>) -> MutexGuard<'a, T> {
        self.0.wait(guard).unwrap_or_else(PoisonError::into_inner)
    }

    #[allow(dead_code)]
    #[inline]
    pub fn wait_timeout<'a, T>(
        &self,
        guard: MutexGuard<'a, T>,
        dur: std::time::Duration,
    ) -> (MutexGuard<'a, T>, std::sync::WaitTimeoutResult) {
        self.0
            .wait_timeout(guard, dur)
            .unwrap_or_else(PoisonError::into_inner)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::thread;

    #[test]
    fn mutex_recovers_poison_and_try_lock() {
        let m = Arc::new(Mutex::new(10u32));
        let m2 = Arc::clone(&m);
        let _ = thread::spawn(move || {
            let mut g = m2.lock();
            *g = 42;
            panic!("intentional poison");
        })
        .join();
        assert_eq!(*m.lock(), 42);
        assert_eq!(*m.try_lock().expect("poisoned try_lock recovers"), 42);
        let _held = m.lock();
        assert!(m.try_lock().is_none());
    }

    #[test]
    fn rwlock_recovers_poison_and_try_locks() {
        let rw = Arc::new(RwLock::new(7u32));
        let rw2 = Arc::clone(&rw);
        let _ = thread::spawn(move || {
            let mut g = rw2.write();
            *g = 99;
            panic!("intentional poison");
        })
        .join();
        assert_eq!(*rw.read(), 99);
        assert_eq!(*rw.try_read().expect("poisoned try_read recovers"), 99);
        assert_eq!(*rw.try_write().expect("poisoned try_write recovers"), 99);
        let _r = rw.read();
        assert!(rw.try_write().is_none());
        assert_eq!(*rw.try_read().expect("shared reader allowed"), 99);
    }

    #[test]
    fn condvar_wait_and_notify_after_poison() {
        let pair = Arc::new((Mutex::new(false), Condvar::new()));
        let p2 = Arc::clone(&pair);
        let _ = thread::spawn(move || {
            let _g = p2.0.lock();
            panic!("poison before wait");
        })
        .join();

        let p3 = Arc::clone(&pair);
        let h = thread::spawn(move || {
            let mut ready = p3.0.lock();
            *ready = true;
            p3.1.notify_one();
        });

        let mut ready = pair.0.lock();
        while !*ready {
            ready = pair.1.wait(ready);
        }
        assert!(*ready);
        drop(ready);
        h.join().unwrap();
    }

    #[test]
    fn enum_repr_roundtrips_and_bounds() {
        use crate::include::dav1d::headers::Rav1dObuType;
        use crate::src::error::Rav1dError;
        use crate::src::levels::{BlockPartition, BlockSize, Filter2d, TxfmSize};

        assert_eq!(TxfmSize::COUNT, 19);
        for i in 0..TxfmSize::COUNT {
            assert_eq!(TxfmSize::from_repr(i).unwrap() as usize, i);
        }
        assert!(TxfmSize::from_repr(TxfmSize::COUNT).is_none());

        assert_eq!(BlockSize::COUNT, 22);
        for i in 0..BlockSize::COUNT as u8 {
            assert_eq!(BlockSize::from_repr(i).unwrap() as u8, i);
        }
        assert!(BlockSize::from_repr(22).is_none());

        assert_eq!(BlockPartition::from_repr(0), Some(BlockPartition::None));
        assert!(BlockPartition::from_repr(BlockPartition::COUNT).is_none());
        assert_eq!(Filter2d::COUNT, 10);

        // Sparse discriminants
        assert!(Rav1dObuType::from_repr(0).is_none());
        assert!(Rav1dObuType::from_repr(1) == Some(Rav1dObuType::SeqHdr));
        assert!(Rav1dObuType::from_repr(8).is_none());
        assert!(Rav1dObuType::from_repr(15) == Some(Rav1dObuType::Padding));
        assert!(Rav1dObuType::from_repr(16).is_none());

        assert!(Rav1dError::from_repr(0).is_none());
        assert_eq!(Rav1dError::from_repr(1), Some(Rav1dError::EGeneric));
        assert_eq!(Rav1dError::from_repr(125), Some(Rav1dError::ECANCELED));
        assert_eq!(Rav1dError::from_repr(254), Some(Rav1dError::EPICLIMIT));
        assert!(Rav1dError::from_repr(255).is_none());
    }
}
