//! Models the production algorithm, with both metadata and payload accesses
//! checked by Loom. Run via `scripts/review.sh loom`; never in a normal build.

#![cfg(all(test, disjoint_mut_loom))]

use super::*;
use loom::cell::UnsafeCell;
use loom::sync::Arc;
use loom::thread;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::string::String;

fn model(f: impl Fn() + Send + Sync + 'static) {
    // Expected admission refusals can occur on thousands of schedules. Keep
    // diagnostics for every other panic, including all Loom violations.
    static HOOK: std::sync::Once = std::sync::Once::new();
    HOOK.call_once(|| {
        let original = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            let msg = info
                .payload()
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| info.payload().downcast_ref::<&str>().copied())
                .unwrap_or("");
            if !msg.contains("overlapping DisjointMut")
                && !msg.contains("cannot freeze while a mutable borrow is active")
                && !msg.contains("cannot mutably borrow a frozen buffer")
                && !msg.contains("DisjointMut poisoned")
            {
                original(info);
            }
        }));
    });
    let mut builder = loom::model::Builder::new();
    assert!(
        builder.max_permutations.is_none() && builder.max_duration.is_none(),
        "release models must not silently stop at a permutation or time cap"
    );
    // Exhaust schedules up to this preemption bound; no permutation/time cap.
    // Increasing LOOM_MAX_PREEMPTIONS extends the same production models.
    if std::env::var_os("LOOM_MAX_PREEMPTIONS").is_none() {
        builder.preemption_bound = Some(2);
    }
    builder.max_branches = std::env::var("LOOM_MAX_BRANCHES")
        .ok()
        .map(|v| v.parse().unwrap())
        .unwrap_or(20_000);
    builder.check(f);
}

fn b(range: Range<usize>) -> Bounds {
    Bounds { range }
}

struct Lease<'a>(&'a BorrowTracker, BorrowId);

impl Drop for Lease<'_> {
    fn drop(&mut self) {
        self.0.remove(self.1);
    }
}

fn attempt(t: &BorrowTracker, range: Range<usize>, mutable: bool) -> Option<Lease<'_>> {
    // Catch only the specified rejection, not Loom failures or unrelated
    // panics. An unexpected panic must fail the model, never become a retry.
    match catch_unwind(AssertUnwindSafe(|| {
        if mutable {
            t.add_mut(&b(range))
        } else {
            t.add_immut(&b(range))
        }
    })) {
        Ok(id) => Some(Lease(t, id)),
        Err(e) => {
            let msg = e
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| e.downcast_ref::<&str>().copied())
                .unwrap_or("");
            assert!(
                msg.contains("overlapping DisjointMut"),
                "unexpected panic: {msg}"
            );
            None
        }
    }
}

struct Buffer {
    tracker: BorrowTracker,
    payload: UnsafeCell<usize>,
}

// SAFETY: payload access is confined to a production-tracker lease below.
// Loom checks this very claim on every explored execution.
unsafe impl Sync for Buffer {}

fn race_ranges(
    ranges: impl Fn(&BorrowTracker) -> (Range<usize>, Range<usize>) + Send + Sync + 'static,
) {
    model(move || {
        set_parallelism(2);
        let buffer = Arc::new(Buffer {
            tracker: BorrowTracker::new(1 << 24),
            payload: UnsafeCell::new(0),
        });
        let (left, right) = ranges(&buffer.tracker);
        let threads: Vec<_> = [left, right]
            .into_iter()
            .map(|range| {
                let buffer = buffer.clone();
                thread::spawn(move || {
                    // Reuse is essential: a single admission cannot check the
                    // Release/Acquire handoff of writes from a previous owner.
                    for _ in 0..2 {
                        if let Some(lease) = attempt(&buffer.tracker, range.clone(), true) {
                            let ptr = buffer.payload.get_mut();
                            unsafe {
                                *ptr.deref() += 1;
                            }
                            thread::yield_now();
                            drop(ptr); // end the reference before retiring its record
                            drop(lease);
                        }
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        assert!(unsafe { *buffer.payload.get().deref() } > 0);
    });
}

#[test]
fn narrow_exclusion_and_retirement_handoff() {
    race_ranges(|_| (0..1, 0..1));
}

#[test]
fn wide_narrow_exclusion_and_handoff() {
    // The entire allocation exceeds MAX_BLOCKS_SCAN at the derived shift.
    // Explicitly assert coverage rather than silently testing two narrows.
    model(|| {
        set_parallelism(2);
        let t = BorrowTracker::new(1 << 24);
        let id = t.add_mut(&b(0..1 << 24));
        assert_eq!(id.kind(), KIND_WIDE);
        t.remove(id);
    });
    race_ranges(|_| (0..1 << 24, 0..1));
}

#[test]
fn multi_shard_exclusion_and_handoff() {
    model(|| {
        set_parallelism(2);
        let t = BorrowTracker::new(1 << 20);
        let boundary = 1 << t.block_shift();
        let id = t.add_mut(&b(boundary - 1..boundary + 1));
        assert_eq!(id.kind(), KIND_NARROW);
        assert!(id.pairs() > 1);
        t.remove(id);
    });
    race_ranges(|t| {
        let boundary = 1 << t.block_shift();
        (boundary - 1..boundary + 1, boundary..boundary + 1)
    });
}

#[test]
fn last_reader_and_full_shard_fallback() {
    model(|| {
        let t = Arc::new(BorrowTracker::new(32));
        // Fill the real slot count and force the eighth reader to the wide
        // list. Dropping that wide record must not retire any narrow reader.
        let readers: Vec<_> = (0..SLOTS + 1)
            .map(|_| Lease(&t, t.add_immut(&b(0..1))))
            .collect();
        assert_eq!(readers.last().unwrap().1.kind(), KIND_WIDE);
        let mut readers = readers;
        let wide = readers.pop().unwrap();
        let last = readers.remove(0);
        drop(readers);
        // Refresh the conservative allocation bitmap before spawning. Racing
        // seven already-dead flags adds schedules, but no new protocol state.
        drop(Lease(&t, t.add_immut(&b(2..3))));
        let tc = t.clone();
        let writer = thread::spawn(move || {
            assert!(attempt(&tc, 0..1, true).is_none());
        });
        drop(wide);
        writer.join().unwrap();
        assert!(attempt(&t, 0..1, true).is_none());
        drop(last);
        assert!(attempt(&t, 0..1, true).is_some());
    });
}

#[test]
fn rectangle_rows_exclude_but_gaps_remain_available() {
    model(|| {
        let mut tracker = BorrowTracker::new(32);
        tracker.set_row_stride(32, 8);
        let t = Arc::new(tracker);
        let rect = Lease(&t, t.add_rect_mut(0, 2, 2, 8).expect("rectangle coverage"));
        let tc = t.clone();
        let other = thread::spawn(move || {
            assert!(attempt(&tc, 8..10, false).is_none());
            assert!(attempt(&tc, 2..8, true).is_some());
        });
        other.join().unwrap();
        drop(rect);
        assert!(attempt(&t, 8..10, true).is_some());
    });
}

#[test]
fn global_hints_cannot_remap_a_live_tracker() {
    model(|| {
        let t = Arc::new(BorrowTracker::new(1 << 20));
        let mapping = (t.mask, t.shift);
        let lease = Lease(&t, t.add_mut(&b(17..33)));
        let tc = t.clone();
        let update = thread::spawn(move || {
            set_parallelism(8);
            set_tile_concurrency(16);
            set_parallelism(1);
            set_tile_concurrency(1);
            let fresh = BorrowTracker::new(1 << 20);
            let own = Lease(&fresh, fresh.add_mut(&b(17..33)));
            assert!(attempt(&tc, 20..21, false).is_none());
            drop(own);
        });
        update.join().unwrap();
        assert_eq!((t.mask, t.shift), mapping);
        drop(lease);
        assert!(attempt(&t, 17..33, true).is_some());
    });
}

#[test]
fn local_policy_survives_concurrent_global_changes_and_retirement() {
    for threads in [1, 8] {
        model(move || {
            let mut tracker = BorrowTracker::new(1 << 20);
            tracker.configure_parallelism(1 << 20, threads, 4);
            let mapping = (tracker.mask, tracker.shift);
            let t = Arc::new(tracker);
            let lease = Lease(&t, t.add_mut(&b(17..33)));
            let tc = t.clone();
            let update = thread::spawn(move || {
                set_parallelism(24);
                set_tile_concurrency(32);
                assert!(attempt(&tc, 20..21, false).is_none());
            });
            update.join().unwrap();
            assert_eq!((t.mask, t.shift), mapping);
            drop(lease);
            let mut t = match Arc::try_unwrap(t) {
                Ok(t) => t,
                Err(_) => panic!("live owner"),
            };
            t.configure_parallelism(1 << 20, if threads == 1 { 8 } else { 1 }, 1);
            assert!(attempt(&t, 17..33, true).is_some());
        });
    }
}

#[test]
fn once_tracker_concurrent_init_publishes_one_address_and_frees_losers() {
    use crate::tracker_storage::once_tracker::OnceTracker;

    model(|| {
        let cell = Arc::new(OnceTracker::new());
        let c1 = cell.clone();
        let c2 = cell.clone();

        let t1 = thread::spawn(move || {
            let t = c1.get_or_init(|| 1024);
            let lease = Lease(t, t.add_mut(&b(0..4)));
            let addr = t as *const BorrowTracker as usize;
            drop(lease);
            addr
        });
        let t2 = thread::spawn(move || {
            let t = c2.get_or_init(|| 1024);
            let lease = Lease(t, t.add_mut(&b(8..12)));
            let addr = t as *const BorrowTracker as usize;
            drop(lease);
            addr
        });

        let a0 = {
            let t = cell.get_or_init(|| 1024);
            let lease = Lease(t, t.add_mut(&b(16..20)));
            let addr = t as *const BorrowTracker as usize;
            drop(lease);
            addr
        };
        let a1 = t1.join().unwrap();
        let a2 = t2.join().unwrap();
        assert_eq!(a0, a1);
        assert_eq!(a0, a2);
        assert_eq!(cell.get().unwrap() as *const BorrowTracker as usize, a0);

        let mut owned = match Arc::try_unwrap(cell) {
            Ok(c) => c,
            Err(_) => panic!("live owner"),
        };
        owned.get_mut().unwrap().set_row_stride(1024, 64);
        drop(owned);
    });
}

#[test]
fn once_tracker_get_observes_release_publication_and_enforces_overlap() {
    use crate::tracker_storage::once_tracker::OnceTracker;

    model(|| {
        let cell = Arc::new(OnceTracker::new());
        let c1 = cell.clone();

        let publisher = thread::spawn(move || {
            let t = c1.get_or_init(|| 1024);
            let lease = Lease(t, t.add_mut(&b(0..8)));
            drop(lease);
        });

        if let Some(t) = cell.get() {
            // If the fast-path `Acquire` load observed publication, every field
            // of `BorrowTracker` must already be visible and usable.
            let _ = attempt(t, 0..8, true);
        }

        publisher.join().unwrap();
        let t = cell.get().expect("published after publisher joined");
        assert!(attempt(t, 0..8, true).is_some());
    });
}

#[test]
fn once_tracker_cross_thread_arc_drop_reclaims_cleanly() {
    use crate::tracker_storage::once_tracker::OnceTracker;

    model(|| {
        let cell = Arc::new(OnceTracker::new());
        let c1 = cell.clone();
        let init_thread = thread::spawn(move || {
            let t = c1.get_or_init(|| 2048);
            let lease = Lease(t, t.add_mut(&b(4..12)));
            drop(lease);
        });
        // Drop the creator's handle either before or after `init_thread` drops
        // its handle; whichever thread drops last must reclaim the Box cleanly.
        drop(cell);
        init_thread.join().unwrap();
    });
}

fn attempt_freeze(t: &BorrowTracker) -> bool {
    match catch_unwind(AssertUnwindSafe(|| t.freeze())) {
        Ok(()) => true,
        Err(e) => {
            let msg = e
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| e.downcast_ref::<&str>().copied())
                .unwrap_or("");
            assert!(
                msg.contains("cannot freeze while a mutable borrow is active"),
                "unexpected freeze panic: {msg}"
            );
            false
        }
    }
}

fn attempt_mut_or_frozen(t: &BorrowTracker, range: Range<usize>) -> Option<Lease<'_>> {
    match catch_unwind(AssertUnwindSafe(|| t.add_mut(&b(range)))) {
        Ok(id) => Some(Lease(t, id)),
        Err(e) => {
            let msg = e
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| e.downcast_ref::<&str>().copied())
                .unwrap_or("");
            assert!(
                msg.contains("cannot mutably borrow a frozen buffer")
                    || msg.contains("overlapping DisjointMut"),
                "unexpected add_mut panic: {msg}"
            );
            None
        }
    }
}

#[test]
fn freeze_vs_concurrent_narrow_writer() {
    model(|| {
        let t = Arc::new(BorrowTracker::new(32 * 4096));
        let data = Arc::new(UnsafeCell::new(0u32));
        let (tc, dc) = (t.clone(), data.clone());
        let writer = thread::spawn(move || {
            if let Some(_g) = attempt_mut_or_frozen(&tc, 10..20) {
                dc.with_mut(|p| unsafe { *p = 1 });
            }
        });
        if attempt_freeze(&t) {
            assert!(t.is_frozen());
            // Frozen read bypasses all shard locks; Loom verifies happens-before
            // against any prior writer and mutual exclusion against any later writer.
            let v = data.with(|p| unsafe { *p });
            assert!(v == 0 || v == 1);
            let id = t.add_immut(&b(10..20));
            assert!(id.is_empty());
            t.remove(id);
        }
        writer.join().unwrap();
    });
}

#[test]
fn freeze_vs_concurrent_wide_writer() {
    model(|| {
        set_parallelism(2);
        let t = Arc::new(BorrowTracker::new(1 << 24));
        let data = Arc::new(UnsafeCell::new(0u32));
        let (tc, dc) = (t.clone(), data.clone());
        let writer = thread::spawn(move || {
            if let Some(g) = attempt_mut_or_frozen(&tc, 0..1 << 24) {
                assert_eq!(g.1.kind(), KIND_WIDE, "wide test must exercise KIND_WIDE");
                dc.with_mut(|p| unsafe { *p = 2 });
            }
        });
        if attempt_freeze(&t) {
            let v = data.with(|p| unsafe { *p });
            assert!(v == 0 || v == 2);
        }
        writer.join().unwrap();
    });
}

#[test]
fn freeze_vs_concurrent_multi_writer() {
    model(|| {
        let mut tracker = BorrowTracker::new(1 << 20);
        tracker.configure_parallelism(1 << 20, 4, 4);
        let boundary = 1usize << tracker.block_shift();
        let t = Arc::new(tracker);
        let data = Arc::new(UnsafeCell::new(0u32));
        let (tc, dc) = (t.clone(), data.clone());
        let writer = thread::spawn(move || {
            if let Some(g) = attempt_mut_or_frozen(&tc, boundary - 1..boundary + 1) {
                assert_eq!(g.1.kind(), KIND_NARROW);
                assert!(g.1.pairs() > 1, "multi test must exercise add_multi");
                dc.with_mut(|p| unsafe { *p = 3 });
            }
        });
        if attempt_freeze(&t) {
            let v = data.with(|p| unsafe { *p });
            assert!(v == 0 || v == 3);
        }
        writer.join().unwrap();
    });
}

#[test]
fn freeze_vs_concurrent_rect_mut() {
    model(|| {
        let mut tracker = BorrowTracker::new(32 * 4096);
        tracker.configure_parallelism(32 * 4096, 4, 4);
        tracker.set_row_stride(32 * 4096, 1024);
        let t = Arc::new(tracker);
        let data = Arc::new(UnsafeCell::new(0u32));
        let (tc, dc) = (t.clone(), data.clone());
        let writer = thread::spawn(move || {
            let res = catch_unwind(AssertUnwindSafe(|| tc.add_rect_mut(0, 64, 4, 1024)));
            match res {
                Ok(Some(id)) => {
                    let _g = Lease(&tc, id);
                    dc.with_mut(|p| unsafe { *p = 4 });
                }
                Ok(None) => panic!("rect_mut unexpectedly declined"),
                Err(e) => {
                    let msg = e
                        .downcast_ref::<String>()
                        .map(String::as_str)
                        .or_else(|| e.downcast_ref::<&str>().copied())
                        .unwrap_or("");
                    assert!(
                        msg.contains("cannot mutably borrow a frozen buffer"),
                        "unexpected rect_mut panic: {msg}"
                    );
                }
            }
        });
        if attempt_freeze(&t) {
            let v = data.with(|p| unsafe { *p });
            assert!(v == 0 || v == 4);
        }
        writer.join().unwrap();
    });
}

#[test]
fn freeze_vs_concurrent_poison_and_retire() {
    model(|| {
        let mut tracker = BorrowTracker::new(32 * 4096);
        tracker.configure_parallelism(32 * 4096, 4, 4);
        let t = Arc::new(tracker);
        // Acquire a mutable borrow before spawning, then simulate panicking Drop:
        // `poison()` (unlocked Release) followed by `remove()`.
        let mut_id = t.add_mut(&b(10..20));
        let tc = t.clone();
        let panicker = thread::spawn(move || {
            tc.poison();
            tc.remove(mut_id);
        });
        // `freeze()` MUST NOT succeed: either it observes the live mutable
        // borrow before retire, or it observes `POISON_BIT` via CAS.
        let res = catch_unwind(AssertUnwindSafe(|| t.freeze()));
        match res {
            Ok(()) => panic!("freeze succeeded despite concurrent poison + retire"),
            Err(e) => {
                let msg = e
                    .downcast_ref::<String>()
                    .map(String::as_str)
                    .or_else(|| e.downcast_ref::<&str>().copied())
                    .unwrap_or("");
                assert!(
                    msg.contains("cannot freeze while a mutable borrow is active")
                        || msg.contains("DisjointMut poisoned"),
                    "unexpected freeze panic: {msg}"
                );
            }
        }
        panicker.join().unwrap();
        // After poison, is_frozen() must panic with poisoned.
        assert!(catch_unwind(AssertUnwindSafe(|| t.is_frozen())).is_err());
    });
}

#[test]
fn live_wide_reader_retires_after_freeze() {
    model(|| {
        set_parallelism(2);
        let t = Arc::new(BorrowTracker::new(1 << 24));
        let data = Arc::new(UnsafeCell::new(9u32));
        let wide_id = t.add_immut(&b(0..1 << 24));
        assert_eq!(
            wide_id.kind(),
            KIND_WIDE,
            "pre-freeze reader must be KIND_WIDE"
        );
        let (tc, dc) = (t.clone(), data.clone());
        let reader = thread::spawn(move || {
            let v = dc.with(|p| unsafe { *p });
            assert_eq!(v, 9);
            tc.remove(wide_id);
        });
        t.freeze();
        assert!(t.is_frozen());
        let v = data.with(|p| unsafe { *p });
        assert_eq!(v, 9);
        let id = t.add_immut(&b(10..20));
        assert!(id.is_empty());
        t.remove(id);
        reader.join().unwrap();
        assert!(t.is_frozen());
    });
}

#[test]
fn freeze_vs_concurrent_reader() {
    model(|| {
        let t = Arc::new(BorrowTracker::new(32 * 4096));
        let data = Arc::new(UnsafeCell::new(7u32));
        let (tc, dc) = (t.clone(), data.clone());
        let reader = thread::spawn(move || {
            let g = Lease(&tc, tc.add_immut(&b(0..16)));
            let v = dc.with(|p| unsafe { *p });
            assert_eq!(v, 7);
            drop(g);
        });
        t.freeze();
        assert!(t.is_frozen());
        let v = data.with(|p| unsafe { *p });
        assert_eq!(v, 7);
        reader.join().unwrap();
        assert!(t.is_frozen());
    });
}

#[test]
fn freeze_publishes_to_concurrent_reader_without_join() {
    model(|| {
        let t = Arc::new(BorrowTracker::new(32 * 4096));
        let data = Arc::new(UnsafeCell::new(0u32));
        // Spawn the reader BEFORE publication so no thread-join barrier mediates
        // between `freeze()` and the reader's observation of `is_frozen()`.
        let (tr, dr) = (t.clone(), data.clone());
        let reader = thread::spawn(move || {
            if tr.is_frozen() {
                let v = dr.with(|p| unsafe { *p });
                assert_eq!(v, 42);
            }
        });
        let (tw, dw) = (t.clone(), data.clone());
        let writer = thread::spawn(move || {
            let g = Lease(&tw, tw.add_mut(&b(0..16)));
            dw.with_mut(|p| unsafe { *p = 42 });
            drop(g);
            tw.freeze();
        });
        writer.join().unwrap();
        reader.join().unwrap();
    });
}

#[test]
fn freeze_three_thread_writer_freezer_reader_handoff() {
    // Distinct writer, freezer, and pre-spawned reader threads. A Relaxed
    // admission flag BEFORE the payload write supplies no synchronization;
    // retirement -> Acquire scan -> AcqRel freeze -> Acquire is_frozen() is the
    // sole happens-before edge. Tracks observed 3-way writer handoffs outside
    // Loom so this test can never pass vacuously.
    let writer_handoffs = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let handoffs_ref = writer_handoffs.clone();

    model(move || {
        let t = Arc::new(BorrowTracker::new(32 * 4096));
        let data = Arc::new(UnsafeCell::new(0u32));
        let admitted = Arc::new(loom::sync::atomic::AtomicBool::new(false));

        let (tr, dr, ar) = (t.clone(), data.clone(), admitted.clone());
        let reader = thread::spawn(move || {
            if tr.is_frozen() {
                let v = dr.with(|p| unsafe { *p });
                let saw_admitted = ar.load(Ordering::Relaxed);
                Some((saw_admitted, v))
            } else {
                None
            }
        });

        let (tw, dw, aw) = (t.clone(), data.clone(), admitted.clone());
        let writer = thread::spawn(move || {
            if let Some(g) = attempt_mut_or_frozen(&tw, 0..16) {
                aw.store(true, Ordering::Relaxed);
                dw.with_mut(|p| unsafe { *p = 99 });
                drop(g);
                true
            } else {
                false
            }
        });

        let tf = t.clone();
        let freezer = thread::spawn(move || attempt_freeze(&tf));

        let writer_admitted = writer.join().unwrap();
        let freeze_ok = freezer.join().unwrap();
        let reader_obs = reader.join().unwrap();

        if let Some((saw_admitted, v)) = reader_obs {
            assert!(freeze_ok, "reader saw frozen without a successful freeze");
            if writer_admitted {
                assert_eq!((saw_admitted, v), (true, 99));
                handoffs_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            } else {
                assert_eq!((saw_admitted, v), (false, 0));
            }
        }
    });

    assert!(
        writer_handoffs.load(std::sync::atomic::Ordering::Relaxed) > 0,
        "three-thread writer -> freezer -> reader handoff was never exercised"
    );
}

#[test]
fn freeze_three_thread_preregistered_narrow_retire_handoff() {
    // Narrower 3-thread witness: the writer's single-shard slot is already live
    // before spawning, so retirement uses the lock-free `KIND_NARROW1` Release
    // store rather than taking a shard lock. Freezer polls once and publishes;
    // pre-spawned reader reads on `is_frozen()` without any thread join.
    let observed = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let observed_ref = observed.clone();

    model(move || {
        let t = Arc::new(BorrowTracker::new(32 * 4096));
        let data = Arc::new(UnsafeCell::new(0u32));
        let id = t.add_mut(&b(0..16));
        assert_eq!(id.0 & KIND_MASK, KIND_NARROW);
        assert_eq!((id.0 >> KIND_BITS) & N_MASK, 0);

        let (tw, dw) = (t.clone(), data.clone());
        let writer = thread::spawn(move || {
            dw.with_mut(|p| unsafe { *p = 77 });
            tw.remove(id);
        });

        let tf = t.clone();
        let freezer = thread::spawn(move || attempt_freeze(&tf));

        let (tr, dr) = (t.clone(), data.clone());
        let reader = thread::spawn(move || {
            if tr.is_frozen() {
                Some(dr.with(|p| unsafe { *p }))
            } else {
                None
            }
        });

        writer.join().unwrap();
        let freeze_ok = freezer.join().unwrap();
        let reader_obs = reader.join().unwrap();

        if let Some(v) = reader_obs {
            assert!(freeze_ok);
            assert_eq!(v, 77);
            observed_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    });

    assert!(
        observed.load(std::sync::atomic::Ordering::Relaxed) > 0,
        "preregistered narrow retire -> freeze -> read handoff was never observed"
    );
}

#[test]
fn freeze_rejected_while_wide_writer_retires() {
    model(|| {
        set_parallelism(2);
        let t = Arc::new(BorrowTracker::new(1 << 24));
        let wide_id = t.add_mut(&b(0..1 << 24));
        assert_eq!(
            wide_id.kind(),
            KIND_WIDE,
            "test must exercise KIND_WIDE retirement during freeze"
        );
        let tc = t.clone();
        let writer = thread::spawn(move || {
            tc.remove(wide_id);
        });
        let _ = attempt_freeze(&t);
        writer.join().unwrap();
    });
}
