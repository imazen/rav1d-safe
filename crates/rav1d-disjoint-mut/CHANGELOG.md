# Changelog

All notable changes to `rav1d-disjoint-mut` are documented in this file. Format follows [Keep a Changelog](https://keepachangelog.com/). Versions before `0.3.1` were not changelogged; see git history.

## [Unreleased]

## [0.5.0] - 2027-01-01

### Added
- Added completion-gated read-only freeze mode: `DisjointMut::freeze(&self)`,
  `DisjointMut::unfreeze(&mut self)`, `DisjointMut::is_frozen(&self)`, and
  `DisjointMut::frozen_slice(&self)`. Once frozen with zero live mutable
  borrows, immutable borrows (`index`, `slice_as`, `index_rect`,
  `frozen_slice`) bypass shard locks and drop retires via a single `Acquire`
  load while interior `&self` mutable borrows panic immediately (#563).
- Added layered formal verification in CI (excluded from the published crate;
  MSRV 1.85 preserved): 11 in-crate Kani (CBMC) geometry and `BorrowId`
  harnesses, standalone Verus (Z3) 64-bit footprint and freeze-protocol proofs
  (44 verified), standalone Creusot (Why3/Z3) weak-memory `Release`/`Acquire`
  handoff proof, and non-vacuous 3-thread Loom freeze handoff tests (#568).

### Changed (breaking)
- Migrated from `zerocopy` to `bytemuck 1.25`: `PlainData` now requires
  `Copy + bytemuck::AnyBitPattern`, immutable typed casts (`slice_as`,
  `element_as`, `index_rect_as`) require `bytemuck::AnyBitPattern`, and mutable
  typed casts (`mut_slice_as`, `mut_element_as`, `index_rect_mut_as`) require
  `bytemuck::AnyBitPattern + bytemuck::NoUninit`. `MaybeUninit<T>` is now only
  accepted as `PlainData` when `T: AnyBitPattern` (rejecting `MaybeUninit<*mut u8>`
  and other pointer-bearing types at compile time) (#562).
- Replaced the external `aligned` (`as-slice`, `stable_deref_trait`) dependency
  with in-crate `align::Aligned<A, T>` and `align::{A4, A8, A16, A32, A64}`
  markers (`Align4`..`Align64` type aliases preserved). Migration: construct
  values with `Aligned::new(x)` instead of tuple syntax `aligned::Aligned(x)`;
  external `aligned::Aligned` values are no longer accepted (#562).
- Replaced `spin::Once` with `std::sync::OnceLock` (`std`) and a lock-free
  atomic `OnceTracker` (`no_std + alloc`), removing `spin` from dependencies (#560).

### Removed (breaking)
- Removed the deprecated no-op `__bench` feature (benchmarks use `zenbench`
  in `[dev-dependencies]`) (#562).

## [0.4.2] - 2026-12-31

### Added
- Added `forbid-untracked` feature overriding `untracked` so runtime overlap
  tracking remains unconditionally enabled even under Cargo feature unification.

### Changed
- Removed optional `criterion` from `[dependencies]`. Benchmarks now use `zenbench`
  as a dev-dependency only, keeping `criterion` and its transitive tree out of
  production dependency graphs.
- Added `[package.metadata.cargo-all-features]` `denylist` for internal diagnostic
  and mutually-exclusive features (`__bench`, `__probe_*`, `untracked`).

## [0.4.1] - 2026-12-14

### Changed
- `TinyLock` bounds relaxed-load spinning to 64 iterations before
  `std::thread::yield_now` on `std` targets. Measurement behind the port showed
  no regression through thread count eight and a median win only in the
  oversubscribed sixteen-thread cell; the originally hypothesized fat-tail
  collapse was refuted. `no_std` retains the pure spin because no yield primitive
  exists there.
- Gate the 65,536-wide-id exhaustion test in `tests/audit_pins.rs` off under
  Miri so CI Miri runs complete within timeout.

## [0.4.0] - 2026-10-01

Breaking release (see "Changed (breaking)" and "Removed"). The 0.3 line continues
on the `release/disjoint-mut-0.3` branch.

### Changed (breaking)
- `AsMutPtr::Target` / `ExternalAsMutPtr::Target` and the container impls now
  require the new `PlainData` trait (`Copy + zerocopy::FromBytes`) instead of
  plain `Copy`. `zerocopy` is now a required dependency.
- The `zerocopy` feature is removed. The guard cast API it gated
  (`cast_slice`, `mut_slice_as`, ...) is now always available. Manifests that
  name `features = ["zerocopy"]` must drop it.

Why this is 0.4.0 and not 0.3.3: the `PlainData` bound is what makes the opt-in
`untracked` mode well-defined (a racy read must still yield a valid value), so it cannot
be reverted to `Copy`. `cargo semver-checks` against 0.3.2 (forced patch) reports only
the removed `zerocopy` feature; it does not model the bound changes, which were
diffed from `cargo public-api` output by hand.

### Removed
- `AlignedVec32` and `DisjointMutArcSlice::try_new_unchecked` (no consumer; `rav1d-safe` uses
  `AlignedVec64` and `try_new`). The measurement hooks `probe_declare_rows`,
  `probe_declare_stride`, `probe_eval_rect` and `is_checked` are `#[doc(hidden)]`.
- The `aligned-vec` dependency: `AlignedVec64` now uses an in-crate buffer
  (`src/aligned_buf.rs`, same public types and trait impls). `aligned-vec` 0.6.4's
  `extend_from_slice` bit-copies non-`Copy` elements; the wrappers never exposed it.
- Internal measurement features (outside the supported API): `__tracker_legacy`,
  `__probe_noscan`, `__probe_lockonly`, `__probe_tinynop`, `__probe_addnop`,
  `__probe_shardsim`, `__probe_shiftpin`, `__probe_lock_{backoff,yield,relax,park}`,
  `__shards_{1,4,8,16,32,64,128,256}`, `__shard_ident`,
  `__blockshift_{8,10,13,14,15,16,adaptive}`, `__bps_{quarter,half,1,4,8,blocks}`,
  `__rpb_{2,8,16}`, `__msb_5`, `__rect_1shard`, and the `__probe_untracked`
  alias of `untracked`. Each was an A/B arm whose shipped value was already the
  default; tracker constants and placement are unchanged. The optional
  `parking_lot` dependency (used only by `__probe_lock_park`) is gone. The Loom
  model now gets its 4-shard table from `cfg(disjoint_mut_loom)` instead of
  `--features __shards_4`.

### Added
- `LICENSE-BSD-2-Clause` in the package (the README linked a file outside it).
- Opt-in `untracked` feature: no overlap tracking on
  any instance, bounds checks unchanged. Overlap is UB by design; see the README
  and `PlainData` docs for what is and is not claimed.

### Fixed
- `PicBuf::set_usable_len` checked `align_offset + usable_len <= storage_len` with an
  unchecked addition, which wraps in release builds: a safe caller could authorise a
  usable region far larger than the allocation, and every later guard trusted it
  (unsound). The sum is now checked, like the constructor's (`pic-buf` feature).
- `probe::Slot::loc` (feature `__probe_count`, internal) was a public `AtomicUsize`
  that `report` turned back into a `&Location` with `unsafe`; storing any integer
  there made `report` form an invalid reference. It is now a `OnceLock<&'static
  Location>` and the `unsafe` is gone.
- A panic inside the tracker's all-shard section left every shard locked for the life
  of the instance, so later borrows (even of disjoint bytes) spun forever. Two safe
  sequences reached it: a leaked rectangle guard followed by `resize` (the stale
  record was decoded with the zeroed stride: division by zero) and exhausting the
  `u16` wide-record ids (the capacity assert ran after the record was pushed). Stale
  rectangle records without a stride are now their plain hull (conservative), the wide
  path checks capacity before mutating and releases its locks before panicking, and an
  RAII guard releases them on any unwind.
- A poisoned `DisjointMut` now also refuses empty-range borrows (the empty-range
  early return in the tracker skipped the poison check). Found by an independent
  adversarial review.
- The zerocopy cast API (`slice_as`, `mut_slice_as`, `element_as`,
  `mut_element_as`) now refuses byte-range overflow: scaling an element range by
  the element size used unchecked `*`/`+`, so in RELEASE builds a huge range such
  as `(usize::MAX/4+1)..(usize::MAX/4+2)` of `u32` wrapped to bytes `0..4` and
  silently returned a view of element 0 (no UB, but a wrong view from a safe
  API); debug builds already panicked. Found by the same review.
- `adversarial_review_default::panic_in_other_thread_with_live_mut_guard_poisons` needs
  `std` (poisoning on unwind uses `std::thread::panicking()`); it is now gated on `std`
  and a no-`std` counterpart pins the documented behavior (test-only change).

## [0.3.2] - 2026-09-08

This release keeps the current sharded tracker and soundness fixes while
preserving the published `const fn DisjointMut::new` API. A 0.4.0 bump is not
needed: removal of const construction is deferred. See
`audit/disjoint-032-current` in the repository for this candidate's evidence.

### Changed
- Lower the concurrent-sharding threshold from 65,536 to 1,024 container
  elements. Medium-sized shared scratch buffers can spread registrations
  without exhausting a single shard; tiny and explicitly serial buffers keep
  one shard. All overlap checks and the publication/retirement protocol remain
  intact. The borrowing API and `const new()` are unchanged. See the parent
  repository's `benchmarks/tracker-sharding-2026-09-07` for A/B evidence and
  adversarial tests. This work on main does not advance the separate 0.3
  release bookmark.
- `DisjointMut::new` remains `const`. It initializes one boxed tracker on first
  use via `spin::Once` (no_std compatible); all concurrent first callers share
  that tracker. `is_checked` remains const and returns true before initialization.
- Added `DisjointMut::new_eager` for allocation at construction, avoiding the
  Once check on subsequent borrows. `Default`, allocating slice constructors,
  and the decoder use this path. Both constructors use identical borrow checks.
- Historical measurement features that disable overlap enforcement now fail to
  compile, preventing Cargo feature unification from weakening the safe API.
- The external storage contract explicitly requires stable pointer identity,
  initialized elements, a single storage authority, and correct thread traits.

### Validation
- Added Loom models for the production record protocol, with tracked metadata
  and payload cells and an explicit Acquire/Release lock abstraction.
- Added safe-client element-set oracle, lifetime compile-fail, leak, move,
  typed-endpoint, and extreme-geometry regressions. The release protocol records
  Miri runs and deliberate-defect controls; finite tests are not a universal proof.

### Fixed
- `aligned` builds without `std` now use `alloc::collections::TryReserveError`,
  the same type re-exported by `std`, for allocation-error paths.
- **`index_rect{,_mut}` registered the rectangle in bytes while every other
  borrow is registered in `T::Target` elements** (soundness, safe API). On a
  buffer whose element is wider than a byte — `DisjointMut<Vec<u16>>`, say —
  a rectangle over elements `{0,1,8,9}` was recorded as bytes `{0..4,
  16..20}`, so an `index_mut(8..10)` over the same elements was compared in the
  wrong coordinate system, found no overlap, and a second live `&mut` was
  handed out from safe code; the inter-row gap was a false positive for the
  same reason, and the in-bounds check divided the element count by
  `size_of::<V>()` and refused the upper part of the buffer. Not reachable
  from rav1d-safe (every call site is `index_rect{,_mut}_as` over a `u8`
  plane, where bytes are elements), reachable from the crate's public API. The
  rectangle path now scales by `size_of::<V>() / size_of::<T::Target>()` —
  asserted exact — and bounds against the element length;
  `declare_row_stride`'s unit is documented as `T::Target` elements.
  `tests/rect_units.rs` (8 tests: both miss orders, an immutable/mutable mix,
  a negative stride, the gap control writing through both guards, the bound,
  two byte-buffer controls) fails 6/8 on the previous revision and passes
  under Miri (Stacked and Tree Borrows). Found by the 2026-08-28 deductive
  review in `AUDIT.md`, which also carries the proofs for the sharded tracker,
  the exact rectangle records and the rect guards.

### Added
- **Exact strided-rectangle borrow records.** `BorrowTracker::add_rect_immut`
  registers `rows` segments of `seg` bytes, the instance's declared row stride
  apart, as ONE record whose footprint is exactly those segments — no inter-row
  gap is reserved, so it does not invent the false positive a hull extent does.
  `DisjointMut::index_rect` / `index_rect_as` return a
  `DisjointImmutRectGuard`, which has **no `Deref`**: `row(r)` derives that row's
  slice from the buffer's own pointer, so no reference wider than one row is ever
  materialised (the reverted March-2026 strided tracker had an exact record and a
  hull-wide reference, which is UB under both aliasing models).
  Storage is free — the record stores the hull in the two words a plain interval
  already used, and `(rows, seg)` is recovered from the hull and the stride by an
  exact bijection, so `Shard` remains exactly 128 bytes with no side table. The
  per-slot `mutable: u8` bitmap became `flags: u16` (high byte = rectangle),
  keeping `alloc`'s empty-shard arm at ONE store.
  `add_rect` DECLINES — never approximates — when there is no declared stride, the
  stride does not match, `seg > stride`, `rows > MAX_RECT_ROWS`, the hull spans
  more than `MAX_SHARDS_PER_BORROW` blocks, a shard is full, or a wide record is
  live; the caller then takes its own per-row path. Declining rather than
  promoting is why the wide list needs no rectangle support.
  `find`'s hot loop is unchanged: its hit is a PREFILTER and the caller passes it
  through `refine`, which is one load and one branch when the shard holds no
  rectangle record and otherwise defers to a cold exact rescan.
  12 tests against a brute-force byte-set oracle; Miri clean under Stacked
  Borrows on every non-timeout target. Consumer status and measurements:
  `docs/RECT_RECORDS.md` in the rav1d-safe repo.

### Fixed
- **Soundness: moving a guard by value was UB while another thread held the
  same region.** `DisjointMutGuard`/`DisjointImmutGuard` carried the borrowed
  region as `&'a mut V` / `&'a V`. Passing a guard by value into a call —
  `drop(g)` above all — gives that reference a *protector*, which requires it
  to stay valid for the whole call; but the guard's `Drop` runs inside that
  call and retires the tracker record, which is precisely what lets ANOTHER
  thread take the region and retag those bytes. The protected reference is
  invalidated mid-call. Reachable from safe code, on the release path the
  whole crate is built around. Both guards hold `NonNull<V>` now and
  materialise the reference in `Deref`/`DerefMut`, where borrowck bounds it to
  a region in which the guard cannot be dropped — the same reason
  `core::cell::RefMut` holds a `NonNull<T>`. `NonNull` rather than `*mut V`
  because a reference field carries `nonnull` into every load and a bare raw
  pointer does not: measured +1.1-1.2% at v4k_8tile t=1 in two independent
  interleaved runs, recovered to 1.0005 by `NonNull` plus `#[inline(always)]`
  on the three `Deref`/`DerefMut` bodies. The four `Send`/`Sync` impls
  restore, exactly, what the compiler derived from the reference fields
  (verified by compiling the same positive and negative bound probes against
  both revisions), so there is no auto-trait change. Found by
  `tests/narrow_release.rs` under Miri (CI run 31292996318); reproduces under
  **both** Stacked Borrows and Tree Borrows; gated by the new
  `tests/guard_move_release.rs`, which fails under both models against the old
  guards. No change to the tracker, and no bitstream change: 766/766
  dav1d-test-data vectors byte-identical at `--threads 1`, set-diffed by name
  with the MD5 in the value.

### Added
- **Overlap panics now report the EXISTING borrow's registration site.**
  `BorrowSlots` records `&'static Location` per active borrow, and
  `overlap_panic` prints it: `existing: &mut _[a..b] at src/file.rs:L:C`.
  With `debug_assertions` the callers propagate `#[track_caller]`, so the
  location names the true borrow site; in release it names the `DisjointMut`
  wrapper method. This is how zenavif#30's racing pair (rav1d-safe CDEF
  padding vs the loop filter's compact write-back) was identified — the old
  message named only the panicking side. One pointer store per borrow
  registration.

## [0.3.1] - 2026-05-26

### Fixed
- **Memory safety: `PicBuf::from_vec_aligned` arithmetic overflow** (`3341e58`). `align_offset + usable_len` was an unchecked add; with a non-zero `align_offset` and a `usable_len` near `usize::MAX` it could wrap, letting the bounds `assert!` pass while `usable_len > vec.len()` — exposing an out-of-bounds region (reachable on 32-bit targets with crafted picture dimensions). Now uses `checked_add` and panics on overflow. Regression tests added in `tests/pic_buf_overflow.rs`.

### Changed (technically breaking — see note)
- **Sealed the load-bearing index traits** `DisjointMutIndex`, `SliceBounds`, `TranslateRange` via a private `sealed::IndexLike` supertrait (`a9efcc1`), closing a soundness hole: these traits are `unsafe`-adjacent (the `DisjointMut` core trusts impls to return in-bounds pointers matching their registered `Bounds`, mirroring `std::slice::SliceIndex`), so an incorrect external impl could violate memory safety. `cargo-semver-checks` flags trait-sealing as a major change, and external implementations no longer compile, including implementations that may have been correct. Shipped as a patch deliberately so all `^0.3` dependents receive the soundness + overflow fixes automatically.

### Notes
- `[0.3.0]` (2026-02-14) predates these fixes; `^0.3` users should upgrade to `0.3.1`.
