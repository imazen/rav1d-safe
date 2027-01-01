//! Const construction without embedding the large tracker in every buffer.
//!
//! Each checked instance owns exactly one tracker. A lazy instance publishes it
//! on first use before any registration — through `std::sync::OnceLock` when
//! `std` is enabled, or through a private lock-free [`once_tracker::OnceTracker`]
//! on `no_std + alloc` (and under Loom). Its variant and allocation stay fixed
//! while shared references exist. Eager instances avoid the Once load on every
//! borrow; both variants run the same admission and retirement protocol.

use super::checked::BorrowTracker;
use alloc::boxed::Box;

#[cfg(any(not(feature = "std"), disjoint_mut_loom, test))]
pub(crate) mod once_tracker {
    use super::BorrowTracker;
    use alloc::boxed::Box;
    use core::ptr;
    use core::sync::atomic::Ordering;

    #[cfg(not(disjoint_mut_loom))]
    use core::sync::atomic::AtomicPtr;
    #[cfg(disjoint_mut_loom)]
    use loom::sync::atomic::AtomicPtr;

    // Compile-time proof that `BorrowTracker` satisfies the `Send + Sync`
    // requirements relied on by `unsafe impl Send/Sync for OnceTracker`.
    const _: fn() = || {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<BorrowTracker>();
    };

    /// Lock-free once-initialized boxed [`BorrowTracker`] for `no_std + alloc`
    /// and Loom model checking.
    ///
    /// # Soundness & ARMv8-A / weakly-ordered memory model proof
    ///
    /// 1. **Monotonic state transition (`null -> non-null`):**
    ///    `ptr` starts as `null_mut()` and transitions at most once to a
    ///    non-null `*mut BorrowTracker` produced by `Box::into_raw`. It never
    ///    mutates again while any `&OnceTracker` exists.
    /// 2. **Publication & visibility on weakly-ordered CPUs (AArch64, RISC-V):**
    ///    - `init_slow` finishes constructing `Box<BorrowTracker>` before
    ///      `Box::into_raw`, then attempts
    ///      `compare_exchange(null_mut(), raw, Ordering::Release, Ordering::Acquire)`.
    ///    - On AArch64, `Ordering::Release` emits release-semantics publication
    ///      (`stlxr` / `casl`), preventing hardware or compiler reordering of
    ///      any `BorrowTracker::new` field write after `raw` becomes visible.
    ///    - Every reader (`get`, `get_or_init` fast path, and CAS-failure path)
    ///      loads `ptr` with `Ordering::Acquire` (`ldar` on AArch64). Every
    ///      non-null `Acquire` load synchronizes-with the winning `Release`
    ///      store, establishing happens-before from every initialization write
    ///      to every subsequent dereference of `&*p` (forbidding speculative
    ///      loads of `BorrowTracker` fields before observing `p`).
    /// 3. **Loser cleanup & zero aliasing:**
    ///    On CAS failure, `raw` was never published to any other thread, so
    ///    `Box::from_raw(raw)` uniquely reclaims it without aliasing.
    /// 4. **Aliasing provenance (Stacked Borrows & Tree Borrows):**
    ///    `Box::into_raw` yields a raw pointer with full write provenance over
    ///    the allocation. Shared readers derive `&*p` (`BorrowTracker` confines
    ///    all interior mutation to `UnsafeCell` / atomics and never mutates
    ///    immutable metadata while shared). Exclusive methods (`get_mut`,
    ///    `Drop`) require `&mut self`, so borrowck guarantees zero live
    ///    `&BorrowTracker` references when `&mut *p` or `Box::from_raw(p)` runs.
    /// 5. **Cross-thread `Drop` visibility (e.g. `Arc<DisjointMut<T>>`):**
    ///    Obtaining `&mut OnceTracker` for `get_mut` or `Drop` requires prior
    ///    synchronization from every thread that held `&OnceTracker` (such as
    ///    `Arc::drop`'s Release/Acquire fence or `thread::join`). Therefore
    ///    `ptr_mut` sees the published pointer with all prior accesses
    ///    happening-before `Drop`.
    /// 6. **Unwind safety:**
    ///    If `len()` or `Box::new(BorrowTracker::new(...))` panics/OOMs before
    ///    `compare_exchange`, `ptr` stays null — no poison state, no spinloop
    ///    deadlock, and no leaked allocation.
    pub(crate) struct OnceTracker {
        ptr: AtomicPtr<BorrowTracker>,
    }

    // SAFETY: `OnceTracker` uniquely owns the `Box<BorrowTracker>` stored in
    // `ptr` (when non-null) and shares only `&BorrowTracker` across threads.
    // `BorrowTracker: Send + Sync` is statically asserted above.
    unsafe impl Send for OnceTracker {}
    unsafe impl Sync for OnceTracker {}

    impl OnceTracker {
        #[cfg(not(disjoint_mut_loom))]
        pub(crate) const fn new() -> Self {
            Self {
                ptr: AtomicPtr::new(ptr::null_mut()),
            }
        }

        #[cfg(disjoint_mut_loom)]
        pub(crate) fn new() -> Self {
            Self {
                ptr: AtomicPtr::new(ptr::null_mut()),
            }
        }

        #[inline]
        pub(crate) fn get(&self) -> Option<&BorrowTracker> {
            let p = self.ptr.load(Ordering::Acquire);
            if p.is_null() {
                None
            } else {
                // SAFETY: `p` was published by a `Release` store after full
                // initialization, this `Acquire` load synchronizes-with it,
                // and `p` stays valid at a fixed address until `Drop`.
                Some(unsafe { &*p })
            }
        }

        #[inline]
        pub(crate) fn get_or_init(&self, len: impl FnOnce() -> usize) -> &BorrowTracker {
            let p = self.ptr.load(Ordering::Acquire);
            if !p.is_null() {
                // SAFETY: Same publication and `Acquire`/`Release` invariant as `get()`.
                return unsafe { &*p };
            }
            self.init_slow(len)
        }

        #[cold]
        #[inline(never)]
        fn init_slow(&self, len: impl FnOnce() -> usize) -> &BorrowTracker {
            let raw = Box::into_raw(Box::new(BorrowTracker::new(len())));
            match self.ptr.compare_exchange(
                ptr::null_mut(),
                raw,
                Ordering::Release,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    // SAFETY: We just published `raw` and hold `&self`, keeping
                    // the allocation alive for at least `'_`.
                    unsafe { &*raw }
                }
                Err(existing) => {
                    // SAFETY: `raw` failed to publish, so no other thread ever
                    // observed it; reclaim it uniquely.
                    unsafe {
                        drop(Box::from_raw(raw));
                    }
                    debug_assert!(!existing.is_null());
                    // SAFETY: `existing` is the non-null winning pointer loaded
                    // with `Ordering::Acquire`, synchronizing-with its `Release`
                    // publication.
                    unsafe { &*existing }
                }
            }
        }

        #[inline]
        pub(crate) fn get_mut(&mut self) -> Option<&mut BorrowTracker> {
            let p = self.ptr_mut();
            if p.is_null() {
                None
            } else {
                // SAFETY: `&mut self` guarantees exclusive access with no live
                // shared `&BorrowTracker` references, and `p` carries full root
                // provenance from `Box::into_raw`.
                Some(unsafe { &mut *p })
            }
        }

        #[inline]
        fn ptr_mut(&mut self) -> *mut BorrowTracker {
            #[cfg(not(disjoint_mut_loom))]
            {
                *self.ptr.get_mut()
            }
            #[cfg(disjoint_mut_loom)]
            {
                self.ptr.with_mut(|p| *p)
            }
        }
    }

    impl Drop for OnceTracker {
        fn drop(&mut self) {
            let p = self.ptr_mut();
            if !p.is_null() {
                // SAFETY: `Drop` holds `&mut self`, so no `&BorrowTracker`
                // references survive, and `p` came directly from `Box::into_raw`.
                unsafe {
                    drop(Box::from_raw(p));
                }
            }
        }
    }
}

pub(super) enum TrackerStorage {
    Unchecked,
    Eager(Box<BorrowTracker>),
    #[cfg(all(feature = "std", not(disjoint_mut_loom)))]
    Lazy(std::sync::OnceLock<Box<BorrowTracker>>),
    #[cfg(any(not(feature = "std"), disjoint_mut_loom))]
    Lazy(once_tracker::OnceTracker),
}

#[cfg(all(
    test,
    not(disjoint_mut_loom),
    any(not(feature = "untracked"), feature = "forbid-untracked")
))]
mod tests {
    use super::once_tracker::OnceTracker;
    use super::*;
    use crate::Bounds;
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn concurrent_first_call_publishes_exactly_one_tracker() {
        let storage = TrackerStorage::new();
        assert!(storage.is_checked());
        assert!(storage.get().is_none());
        let start = Barrier::new(4);
        let initializers = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            let threads: alloc::vec::Vec<_> = (0..4)
                .map(|_| {
                    scope.spawn(|| {
                        start.wait();
                        storage
                            .get_or_init(|| {
                                initializers.fetch_add(1, Ordering::SeqCst);
                                std::thread::yield_now();
                                1024
                            })
                            .unwrap() as *const BorrowTracker as usize
                    })
                })
                .collect();
            let addresses: alloc::vec::Vec<_> =
                threads.into_iter().map(|t| t.join().unwrap()).collect();
            assert!(addresses.iter().all(|p| *p == addresses[0]));
        });
        #[cfg(feature = "std")]
        assert_eq!(initializers.load(Ordering::SeqCst), 1);
        #[cfg(not(feature = "std"))]
        {
            let n = initializers.load(Ordering::SeqCst);
            assert!((1..=4).contains(&n), "unexpected init count: {n}");
        }
    }

    #[test]
    fn eager_storage_never_calls_the_lazy_initializer() {
        let storage = TrackerStorage::eager(1024);
        assert!(core::ptr::eq(
            storage.get().unwrap(),
            storage
                .get_or_init(|| panic!("eager path initialized twice"))
                .unwrap(),
        ));
    }

    /// Pass `&BorrowTracker` by value into a call so Miri attaches a strong
    /// protector while other threads concurrently call `get()`, `get_or_init()`,
    /// and mutate shards via `add_mut()` / `remove()`.
    #[inline(never)]
    fn hold_protected_tracker_and_borrow(
        t: &BorrowTracker,
        barrier: &Barrier,
        slot_base: usize,
    ) -> usize {
        let id = t.add_mut(&Bounds {
            range: slot_base..slot_base + 4,
        });
        barrier.wait();
        t.remove(id);
        t as *const BorrowTracker as usize
    }

    #[test]
    fn once_tracker_concurrent_race_strong_protector_and_reclaim() {
        let mut cell = OnceTracker::new();
        assert!(cell.get().is_none());
        assert!(cell.get_mut().is_none());

        let start = Barrier::new(4);
        let held = Barrier::new(4);
        let inits = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            let handles: alloc::vec::Vec<_> = (0..4usize)
                .map(|tid| {
                    let cell = &cell;
                    let start = &start;
                    let held = &held;
                    let inits = &inits;
                    scope.spawn(move || {
                        start.wait();
                        let tracker = cell.get_or_init(|| {
                            inits.fetch_add(1, Ordering::SeqCst);
                            std::thread::yield_now();
                            4096
                        });
                        let addr = hold_protected_tracker_and_borrow(tracker, held, tid * 16);
                        // Fast path `get()` must observe the same address.
                        assert_eq!(cell.get().unwrap() as *const BorrowTracker as usize, addr);
                        addr
                    })
                })
                .collect();
            let addrs: alloc::vec::Vec<_> =
                handles.into_iter().map(|h| h.join().unwrap()).collect();
            assert!(addrs.iter().all(|&a| a == addrs[0]));
        });

        let init_count = inits.load(Ordering::SeqCst);
        assert!((1..=4).contains(&init_count));

        // Exclusive `&mut` access after all shared borrows end, followed by Drop.
        let t_mut = cell.get_mut().expect("published tracker");
        t_mut.set_row_stride(4096, 64);
        let id = cell.get().unwrap().add_mut(&Bounds { range: 0..64 });
        cell.get().unwrap().remove(id);
        drop(cell);
    }

    #[test]
    fn once_tracker_panic_in_initializer_leaves_uninitialized_and_recoverable() {
        let cell = OnceTracker::new();
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            cell.get_or_init(|| panic!("simulated len() failure"));
        }));
        assert!(res.is_err());
        assert!(cell.get().is_none());

        // Subsequent initialization succeeds cleanly (no poison, no deadlock).
        let t = cell.get_or_init(|| 2048);
        assert!(core::ptr::eq(t, cell.get().unwrap()));
        let id = t.add_mut(&Bounds { range: 0..8 });
        t.remove(id);
    }

    /// Multi-round cold first-touch contention stress test targeting weakly-
    /// ordered hardware (AArch64): threads race on fresh `OnceTracker` cells
    /// (`get_or_init` + fast-path `get`), immediately exercise the published
    /// `BorrowTracker`, and verify single-address identity and clean drop.
    #[test]
    fn once_tracker_weak_memory_contention_stress() {
        let rounds = if cfg!(miri) { 6usize } else { 1_000usize };
        let threads = if cfg!(miri) { 4usize } else { 8usize };
        let start = Barrier::new(threads);
        let done = Barrier::new(threads);
        let cells: alloc::vec::Vec<OnceTracker> = (0..rounds).map(|_| OnceTracker::new()).collect();
        std::thread::scope(|scope| {
            let handles: alloc::vec::Vec<_> = (0..threads)
                .map(|tid| {
                    let cells = &cells;
                    let start = &start;
                    let done = &done;
                    scope.spawn(move || {
                        let mut seen = alloc::vec::Vec::with_capacity(rounds);
                        start.wait();
                        for cell in cells {
                            // Half the threads probe `get()` before `get_or_init()`
                            // to stress the `Acquire` fast path against concurrent
                            // `Release` CAS publication on weakly-ordered CPUs.
                            let early = if tid & 1 == 1 {
                                cell.get().map(|t| t as *const BorrowTracker as usize)
                            } else {
                                None
                            };
                            let tracker = cell.get_or_init(|| 2048);
                            let addr = tracker as *const BorrowTracker as usize;
                            if let Some(e) = early {
                                assert_eq!(e, addr, "early Acquire load diverged from winner");
                            }
                            let id = tracker.add_mut(&Bounds {
                                range: tid * 16..tid * 16 + 8,
                            });
                            tracker.remove(id);
                            seen.push(addr);
                        }
                        done.wait();
                        seen
                    })
                })
                .collect();
            let all: alloc::vec::Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
            for r in 0..rounds {
                let first = all[0][r];
                assert_ne!(first, 0);
                assert!(
                    all.iter().all(|per_t| per_t[r] == first),
                    "round {r}: threads observed different BorrowTracker addresses"
                );
                assert_eq!(
                    cells[r].get().unwrap() as *const BorrowTracker as usize,
                    first
                );
            }
        });
    }
}

impl TrackerStorage {
    #[cfg(not(disjoint_mut_loom))]
    pub(super) const fn new() -> Self {
        if cfg!(all(
            feature = "untracked",
            not(feature = "forbid-untracked")
        )) {
            Self::Unchecked
        } else {
            #[cfg(feature = "std")]
            {
                Self::Lazy(std::sync::OnceLock::new())
            }
            #[cfg(not(feature = "std"))]
            {
                Self::Lazy(once_tracker::OnceTracker::new())
            }
        }
    }

    #[cfg(disjoint_mut_loom)]
    pub(super) fn new() -> Self {
        if cfg!(all(
            feature = "untracked",
            not(feature = "forbid-untracked")
        )) {
            Self::Unchecked
        } else {
            Self::Lazy(once_tracker::OnceTracker::new())
        }
    }

    pub(super) fn eager(len: usize) -> Self {
        if cfg!(all(
            feature = "untracked",
            not(feature = "forbid-untracked")
        )) {
            Self::Unchecked
        } else {
            Self::Eager(Box::new(BorrowTracker::new(len)))
        }
    }

    pub(super) const fn is_checked(&self) -> bool {
        // Under the measurement feature every constructor returns Unchecked;
        // folding `false` here lets callers elide the parent/cleanup work too.
        !cfg!(all(
            feature = "untracked",
            not(feature = "forbid-untracked")
        )) && !matches!(self, Self::Unchecked)
    }

    #[inline]
    pub(super) fn get_or_init(&self, len: impl FnOnce() -> usize) -> Option<&BorrowTracker> {
        if cfg!(all(
            feature = "untracked",
            not(feature = "forbid-untracked")
        )) {
            return None;
        }
        match self {
            Self::Unchecked => None,
            Self::Eager(tracker) => Some(tracker),
            #[cfg(all(feature = "std", not(disjoint_mut_loom)))]
            Self::Lazy(cell) => Some(cell.get_or_init(|| Box::new(BorrowTracker::new(len())))),
            #[cfg(any(not(feature = "std"), disjoint_mut_loom))]
            Self::Lazy(cell) => Some(cell.get_or_init(len)),
        }
    }

    /// Retirement and poisoning must only use an already-published tracker.
    #[inline]
    pub(super) fn get(&self) -> Option<&BorrowTracker> {
        if cfg!(all(
            feature = "untracked",
            not(feature = "forbid-untracked")
        )) {
            return None;
        }
        match self {
            Self::Unchecked => None,
            Self::Eager(tracker) => Some(tracker),
            #[cfg(all(feature = "std", not(disjoint_mut_loom)))]
            Self::Lazy(cell) => cell.get().map(Box::as_ref),
            #[cfg(any(not(feature = "std"), disjoint_mut_loom))]
            Self::Lazy(cell) => cell.get(),
        }
    }

    /// No usable guard can survive this exclusive borrow. Uninitialized lazy
    /// storage stays lazy; its eventual initializer will read the new length.
    #[inline]
    pub(super) fn get_mut(&mut self) -> Option<&mut BorrowTracker> {
        if cfg!(all(
            feature = "untracked",
            not(feature = "forbid-untracked")
        )) {
            return None;
        }
        match self {
            Self::Unchecked => None,
            Self::Eager(tracker) => Some(tracker),
            #[cfg(all(feature = "std", not(disjoint_mut_loom)))]
            Self::Lazy(cell) => cell.get_mut().map(Box::as_mut),
            #[cfg(any(not(feature = "std"), disjoint_mut_loom))]
            Self::Lazy(cell) => cell.get_mut(),
        }
    }
}
