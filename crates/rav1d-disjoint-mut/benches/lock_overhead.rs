//! Benchmark the borrow-tracking lock overhead in DisjointMut.
//!
//! Measures the cost of checked borrow/release cycles, which is dominated
//! by the lock acquisition in BorrowTracker. Useful for comparing spinlock
//! vs Mutex implementations.

use std::hint::black_box;
use std::sync::Arc;

use rav1d_disjoint_mut::DisjointMut;
use zenbench::prelude::*;

fn bench_lock_overhead(suite: &mut Suite) {
    let buf = DisjointMut::new(vec![0u8; 4096]);

    suite.bench_fn("uncontended_mut_borrow", move || {
        let guard = buf.index_mut(black_box(0usize)..black_box(32usize));
        drop(black_box(guard));
    });

    let buf = DisjointMut::new(vec![0u8; 4096]);
    suite.bench_fn("uncontended_immut_borrow", move || {
        let guard = buf.index(black_box(0usize)..black_box(32usize));
        drop(black_box(guard));
    });

    let buf = DisjointMut::new(vec![0u8; 4096]);
    suite.bench_fn("disjoint_mut_4_regions", move || {
        for i in 0..4 {
            let start = i * 1024;
            let guard = buf.index_mut(black_box(start)..black_box(start + 1024));
            drop(black_box(guard));
        }
    });

    let buf = DisjointMut::new(vec![0u8; 4096]);
    suite.bench_fn("concurrent_4_immut_borrows", move || {
        let g1 = buf.index(black_box(0usize)..black_box(1024usize));
        let g2 = buf.index(black_box(1024usize)..black_box(2048usize));
        let g3 = buf.index(black_box(2048usize)..black_box(3072usize));
        let g4 = buf.index(black_box(3072usize)..black_box(4096usize));
        drop(black_box(g4));
        drop(black_box(g3));
        drop(black_box(g2));
        drop(black_box(g1));
    });

    let buf = Arc::new(DisjointMut::new(vec![0u8; 4096]));
    suite.bench_fn("two_thread_disjoint_mut", move || {
        let buf2 = Arc::clone(&buf);
        let handle = std::thread::spawn(move || {
            for _ in 0..100 {
                let guard = buf2.index_mut(black_box(2048usize)..black_box(4096usize));
                drop(black_box(guard));
            }
        });
        for _ in 0..100 {
            let guard = buf.index_mut(black_box(0usize)..black_box(2048usize));
            drop(black_box(guard));
        }
        handle.join().unwrap();
    });
}

zenbench::main!(bench_lock_overhead);
