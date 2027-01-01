//! Soundness tests for `DisjointMut::freeze`, `unfreeze`, `is_frozen`, and `frozen_slice`.
//!
//! Intended to run under standard `cargo test` (default, `untracked`,
//! `__probe_count`, `pic-buf`, and `--no-default-features`) AND under Miri with
//! both Stacked Borrows (default) and Tree Borrows (`-Zmiri-tree-borrows`).

#[cfg(feature = "pic-buf")]
use rav1d_disjoint_mut::PicBuf;
use rav1d_disjoint_mut::{DisjointMut, DisjointMutArcSlice};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

const IS_TRACKED: bool = cfg!(any(
    not(feature = "untracked"),
    feature = "forbid-untracked"
));

#[test]
fn freeze_read_unfreeze_write_cycle() {
    let mut buf = DisjointMut::new_eager(vec![0u8; 256]);
    buf.declare_row_stride(32);

    // Write before freeze.
    {
        let mut g = buf.index_mut(0..128);
        for (i, b) in g.iter_mut().enumerate() {
            *b = i as u8;
        }
    }
    assert!(!buf.is_frozen());
    assert!(buf.frozen_slice().is_none());

    // Freeze (and verify idempotency).
    buf.freeze();
    buf.freeze();

    if !IS_TRACKED {
        assert!(!buf.is_frozen());
        assert!(buf.frozen_slice().is_none());
        buf.unfreeze();
        buf.index_mut(10..20).fill(0xAA);
        assert_eq!(*buf.index(15), 0xAA);
        return;
    }

    assert!(buf.is_frozen());

    // Concurrent immutable accesses: frozen_slice, index, slice_as, index_rect.
    let s = buf.frozen_slice().expect("must be frozen");
    let g1 = buf.index(0..64);
    let g2 = buf.slice_as::<_, [u8; 2]>(0..32);
    let rect = buf.index_rect(0, 16, 4, 32).expect("frozen rect");
    assert_eq!(s[17], 17);
    assert_eq!(g1[17], 17);
    assert_eq!([s[0], s[1]], g2[0]);
    assert_eq!(rect.row(1)[3], 35);
    drop(rect);
    drop(g2);
    drop(g1);
    let _ = s[0];

    // Unfreeze with &mut self, mutate, re-freeze, read again.
    buf.unfreeze();
    assert!(!buf.is_frozen());
    assert!(buf.frozen_slice().is_none());
    {
        let mut g = buf.index_mut(10..20);
        g.fill(0xAA);
    }
    buf.freeze();
    let s2 = buf.frozen_slice().expect("re-frozen");
    assert_eq!(s2[15], 0xAA);
    assert_eq!(s2[5], 5);
}

#[test]
fn freeze_allows_live_immutable_guards_and_retires_cleanly() {
    let mut buf = DisjointMut::new_eager(vec![7u8; 64 * 1024]);
    buf.configure_parallelism(4, 4);
    buf.declare_row_stride(1024);

    // Hold narrow, multi-shard, rect, and wide immutable borrows across freeze().
    // Create `rect` BEFORE `wide` so the sharded tracker does not decline `rect`
    // due to an active wide borrow.
    let narrow = buf.index(0..16);
    let multi = buf.index(0..8192);
    let rect = buf.index_rect(1024, 64, 4, 1024);
    if IS_TRACKED && !cfg!(feature = "__probe_count") {
        assert!(rect.is_some(), "pre-freeze rect must be accepted");
    }
    let wide = buf.index(0..64 * 1024);

    buf.freeze();
    if !IS_TRACKED {
        assert!(!buf.is_frozen());
        drop(wide);
        drop(rect);
        drop(multi);
        drop(narrow);
        return;
    }
    assert!(buf.is_frozen());

    // New frozen reads coexist with pre-freeze guards (including frozen index_rect).
    let s = buf.frozen_slice().expect("frozen");
    let post = buf.index(100..200);
    let post_rect = buf.index_rect(2048, 64, 4, 1024).expect("frozen rect");
    assert_eq!(s[0], 7);
    assert_eq!(post[0], 7);
    assert_eq!(post_rect.row(2)[10], 7);
    assert_eq!(narrow[0], 7);
    assert_eq!(multi[4096], 7);
    assert_eq!(wide[60000], 7);
    if let Some(r) = &rect {
        assert_eq!(r.row(0)[0], 7);
    }

    // Retiring pre-freeze guards (including remove_wide) must not clear FROZEN_BIT.
    drop(post_rect);
    drop(wide);
    drop(rect);
    drop(multi);
    drop(narrow);
    drop(post);
    assert!(buf.is_frozen());
    assert_eq!(buf.frozen_slice().unwrap()[0], 7);
}

#[test]
fn freeze_rejects_active_mutable_borrows() {
    let mut buf = DisjointMut::new_eager(vec![0u8; 64 * 1024]);
    buf.configure_parallelism(4, 4);

    if !IS_TRACKED {
        buf.freeze();
        assert!(!buf.is_frozen());
        return;
    }

    // Narrow mutable borrow active -> freeze panics, buffer stays unfrozen.
    {
        let _m = buf.index_mut(0..16);
        assert!(catch_unwind(AssertUnwindSafe(|| buf.freeze())).is_err());
        assert!(!buf.is_frozen());
    }
    // Wide mutable borrow active -> freeze panics, buffer stays unfrozen.
    {
        let _w = buf.index_mut(0..64 * 1024);
        assert!(catch_unwind(AssertUnwindSafe(|| buf.freeze())).is_err());
        assert!(!buf.is_frozen());
    }
    // Once all mutable borrows drop, freeze succeeds.
    buf.freeze();
    assert!(buf.is_frozen());
}

#[test]
fn frozen_buffer_rejects_all_mutable_borrows() {
    let mut buf = DisjointMut::new_eager(vec![1u8; 64 * 1024]);
    buf.configure_parallelism(4, 4);
    buf.declare_row_stride(1024);
    buf.freeze();

    if !IS_TRACKED {
        assert!(!buf.is_frozen());
        buf.index_mut(0..8).fill(2);
        assert_eq!(*buf.index(0), 2);
        return;
    }

    // Narrow mut
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            let _ = buf.index_mut(0..8);
        }))
        .is_err()
    );
    // Empty mut
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            let _ = buf.index_mut(0..0);
        }))
        .is_err()
    );
    // Multi-shard / wide mut
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            let _ = buf.index_mut(0..64 * 1024);
        }))
        .is_err()
    );
    // Rect mut
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            let _ = buf.index_rect_mut(0, 16, 4, 1024);
        }))
        .is_err()
    );
    // Still frozen and readable (not poisoned by refused mut attempts).
    assert!(buf.is_frozen());
    assert_eq!(buf.frozen_slice().unwrap()[0], 1);
}

#[test]
fn frozen_rect_without_declared_stride_and_over_max_rows() {
    // Deliberately do NOT call `declare_row_stride`, and use `rows = 24 > 16`.
    let buf = DisjointMut::new_eager(vec![3u8; 32 * 256]);
    buf.freeze();

    if !IS_TRACKED {
        assert!(!buf.is_frozen());
        assert!(buf.index_rect(0, 16, 24, 256).is_some());
        return;
    }

    // Frozen immutable rect takes the lock-free fast path without declare_row_stride
    // and regardless of MAX_RECT_ROWS (identical on tracker_shard and tracker_count).
    let rect = buf
        .index_rect(0, 16, 24, 256)
        .expect("frozen index_rect must succeed without declare_row_stride and for rows > 16");
    assert_eq!(rect.row(23)[15], 3);
    drop(rect);

    // Valid-geometry mutable rect must panic even without declare_row_stride or rows > 16.
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            let _ = buf.index_rect_mut(0, 16, 4, 256);
        }))
        .is_err()
    );
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            let _ = buf.index_rect_mut(0, 16, 24, 256);
        }))
        .is_err()
    );
    assert!(buf.is_frozen());
}

#[test]
fn poisoned_buffer_refuses_freeze_and_unfreeze() {
    if !IS_TRACKED || !cfg!(feature = "std") {
        // Automatic poison-on-panic in Drop requires checked tracking + `std`.
        return;
    }
    let mut buf = DisjointMut::new_eager(vec![0u8; 1024]);
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let _g = buf.index_mut(0..8);
        panic!("boom while holding mut guard");
    }));
    assert!(catch_unwind(AssertUnwindSafe(|| buf.freeze())).is_err());
    assert!(catch_unwind(AssertUnwindSafe(|| buf.is_frozen())).is_err());
    assert!(catch_unwind(AssertUnwindSafe(|| buf.frozen_slice())).is_err());
    assert!(catch_unwind(AssertUnwindSafe(|| buf.unfreeze())).is_err());
    // Poisoned rect borrows must panic even without declare_row_stride.
    assert!(catch_unwind(AssertUnwindSafe(|| buf.index_rect(0, 16, 4, 64))).is_err());
    assert!(catch_unwind(AssertUnwindSafe(|| buf.index_rect_mut(0, 16, 4, 64))).is_err());
}

#[test]
fn multithreaded_freeze_and_concurrent_readers() {
    let mut dm = DisjointMut::new_eager(vec![0u8; 16 * 1024]);
    dm.configure_parallelism(4, 4);
    dm.declare_row_stride(256);
    let buf = Arc::new(dm);

    // Phase 1: parallel disjoint writes.
    std::thread::scope(|s| {
        for t in 0..4usize {
            let b = Arc::clone(&buf);
            s.spawn(move || {
                let start = t * 4096;
                let mut g = b.index_mut(start..start + 4096);
                g.fill((t + 1) as u8);
            });
        }
    });

    // Phase 2: freeze and concurrently read across threads.
    buf.freeze();
    std::thread::scope(|s| {
        for t in 0..4usize {
            let b = Arc::clone(&buf);
            s.spawn(move || {
                if IS_TRACKED {
                    let sl = b.frozen_slice().expect("frozen");
                    assert_eq!(sl[t * 4096], (t + 1) as u8);
                }
                let g = b.index(0..16 * 1024);
                assert_eq!(g[t * 4096 + 100], (t + 1) as u8);
                let r = b.index_rect(t * 4096, 64, 4, 256).expect("rect");
                assert_eq!(r.row(2)[10], (t + 1) as u8);
            });
        }
    });
}

#[test]
fn arc_slice_freeze_and_concurrent_reads() {
    let arc: DisjointMutArcSlice<u32> = (0..1024u32).collect();
    {
        let mut g = arc.index_mut(0..16);
        for (i, v) in g.iter_mut().enumerate() {
            *v = (i as u32) * 3;
        }
    }
    arc.freeze();
    if IS_TRACKED {
        assert!(arc.is_frozen());
        let s = arc.frozen_slice().expect("frozen arc slice");
        assert_eq!(s[5], 15);
        assert_eq!(s[100], 100);
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                let _ = arc.index_mut(0..4);
            }))
            .is_err()
        );
    } else {
        assert!(!arc.is_frozen());
        assert!(arc.frozen_slice().is_none());
    }
    assert_eq!(*arc.index(5), 15);
    assert_eq!(*arc.index(100), 100);
}

#[cfg(feature = "pic-buf")]
#[test]
fn pic_buf_freeze_aligned_reads_and_unfreeze() {
    // Mirrors rav1d picture planes: 64-byte aligned PicBuf inside DisjointMut.
    let raw = vec![0u8; 4096 + 63];
    let pic = PicBuf::from_vec_aligned(raw, 64, 4096);
    let mut dm = DisjointMut::new_eager(pic);
    dm.declare_row_stride(256);

    {
        let mut g = dm.mut_slice_as::<_, u16>(0..512);
        for (i, v) in g.iter_mut().enumerate() {
            *v = i as u16;
        }
    }
    dm.freeze();
    if IS_TRACKED {
        assert!(dm.is_frozen());
        let sl = dm.frozen_slice().expect("frozen PicBuf");
        let g_u16 = dm.slice_as::<_, u16>(0..512);
        let rect = dm.index_rect(0, 64, 4, 256).expect("frozen PicBuf rect");
        assert_eq!(g_u16[17], 17);
        assert_eq!(u16::from_ne_bytes([sl[34], sl[35]]), 17);
        assert_eq!(u16::from_ne_bytes([rect.row(0)[34], rect.row(0)[35]]), 17);
        drop(rect);
        drop(g_u16);
    }
    dm.unfreeze();
    assert!(!dm.is_frozen());
    dm.mut_slice_as::<_, u16>(0..4)[0] = 0x1234;
    assert_eq!(dm.slice_as::<_, u16>(0..4)[0], 0x1234);
}

#[test]
fn unchecked_freeze_is_noop() {
    // SAFETY: test only performs sequential accesses.
    let mut buf = unsafe { DisjointMut::dangerously_unchecked(vec![42u8; 64]) };
    buf.freeze();
    assert!(!buf.is_frozen());
    assert!(buf.frozen_slice().is_none());
    buf.index_mut(0..4)[0] = 99;
    buf.unfreeze();
    assert_eq!(buf.index(0..4)[0], 99);
}

#[test]
fn cold_lazy_freeze_and_racing_first_borrow() {
    // Cold `DisjointMut::new` (tracker not yet initialized) racing between
    // `freeze()` and a first reader/writer across threads.
    for round in 0..8usize {
        let buf = Arc::new(DisjointMut::new(vec![round as u8; 1024]));
        let b1 = Arc::clone(&buf);
        let b2 = Arc::clone(&buf);
        let t1 = std::thread::spawn(move || {
            b1.freeze();
        });
        let t2 = std::thread::spawn(move || {
            // Concurrent first borrow: either succeeds before freeze or sees frozen.
            let g = b2.index(0..16);
            assert_eq!(g[0], round as u8);
            if let Some(sl) = b2.frozen_slice() {
                assert_eq!(sl[0], round as u8);
            }
        });
        t1.join().unwrap();
        t2.join().unwrap();
        if IS_TRACKED {
            assert!(buf.is_frozen());
            assert_eq!(buf.frozen_slice().unwrap()[0], round as u8);
        }
    }
}

#[test]
fn pre_freeze_wide_reader_retires_cleanly() {
    // Large buffer triggers KIND_WIDE for a full-buffer immutable guard.
    let mut dm = DisjointMut::new_eager(vec![7u8; 1 << 20]);
    dm.configure_parallelism(4, 4);
    let wide_guard = dm.index(0..1 << 20);
    assert_eq!(wide_guard[0], 7);
    dm.freeze();
    if IS_TRACKED {
        assert!(dm.is_frozen());
        let sl = dm.frozen_slice().expect("frozen");
        assert_eq!(sl[1024], 7);
    }
    drop(wide_guard);
    if IS_TRACKED {
        assert!(dm.is_frozen());
    }
    dm.unfreeze();
    dm.index_mut(0..16)[0] = 9;
    assert_eq!(dm.index(0..16)[0], 9);
}

#[test]
fn exclusive_get_mut_while_frozen() {
    let mut buf = DisjointMut::new_eager(vec![1u8; 64]);
    buf.freeze();
    if IS_TRACKED {
        assert!(buf.is_frozen());
    }
    // `&mut self` statically excludes all frozen slices and shared guards.
    buf.get_mut()[0] = 55;
    if IS_TRACKED {
        assert!(buf.is_frozen());
        assert_eq!(buf.frozen_slice().unwrap()[0], 55);
    }
    buf.unfreeze();
    assert!(!buf.is_frozen());
    assert_eq!(buf.index(0..1)[0], 55);
}

#[test]
fn freeze_rejection_releases_lock_before_panic_hook() {
    // Regression for count-backend TinyLock deadlock: a panic hook accessing a
    // disjoint element on the same buffer while `freeze()` rejects an active
    // mutable borrow must not deadlock.
    if !IS_TRACKED {
        return;
    }
    let buf = Arc::new(DisjointMut::new_eager(vec![11u8, 22u8, 33u8, 44u8]));
    let writer = buf.index_mut(0..1);
    let hook_buf = Arc::clone(&buf);
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |_| {
        let r = hook_buf.index(1..2);
        assert_eq!(r[0], 22);
    }));
    let res = catch_unwind(AssertUnwindSafe(|| {
        buf.freeze();
    }));
    std::panic::set_hook(prev);
    assert!(res.is_err());
    drop(writer);
    assert!(!buf.is_frozen());
}
