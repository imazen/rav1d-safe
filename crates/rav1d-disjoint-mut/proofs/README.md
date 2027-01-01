# Formal Proofs for `rav1d-disjoint-mut`

Layered verification of `rav1d-disjoint-mut` without adding any proof-tool
dependencies to the published crate (MSRV 1.85 preserved).

Kani checks 11 harnesses over compiled geometry and ID helpers within bounded
domains. Verus verifies standalone arithmetic algorithms and an abstract
interval protocol conditional on correct admission and retirement. Creusot
verifies payload visibility for one initially active writer, one freezer, and
one consuming reader on successful observation. Mapping these standalone models
to production code remains a review obligation. Loom explores bounded tracker
executions. Miri exercises the default tracker with `aligned` and `pic-buf`
features under Stacked Borrows and Tree Borrows. Other feature configurations
have separate test coverage.

| Layer | Tool | Target | Scope & Bounds |
|---|---|---|---|
| **1. Compiled geometry & IDs** | **Kani** (CBMC) | `src/footprint.rs`, `src/tracker_shard.rs` (`#[cfg(kani)]`) | Compiled Rust helpers within bounded domains: exact iff `normalize_rect` + `rect_to_tracker_coords` (`u8`, `u16`, `u16`-over-`u8`, ZST refusal, `isize::MIN`), `rect_decode`, `rect_hit_range` (sound + gap-excluding + empty-query rejection), `BorrowId` bit-packing round-trips. |
| **2. Unbounded geometry & abstract protocol** | **Verus** (Z3) | `proofs/verus/footprint_proof.rs`, `proofs/verus/freeze_protocol_proof.rs` | Standalone 64-bit mirror of `rect_decode`, `rect_hit_range`, exact iff `normalize_rect_exec`, and `rect_to_tracker_coords_exec`; standalone abstract `tokenized_state_machine!` proving writer-writer exclusion, writer-reader exclusion, unique writer tokens, and `frozen ==> zero writer tokens` for contiguous-interval transitions. |
| **3. One-shot weak-memory handoff** | **Creusot** (Why3 / Z3) | `proofs/creusot/src/lib.rs` | Standalone C11/Rust `Release`/`Acquire` proof of a single-shot 3-thread `Writer (Release retire) -> Freezer (Acquire scan + Release freeze) -> Reader (Acquire frozen)` publication chain without join barriers. |
| **4. Bounded schedules & aliasing** | **Loom** + **Miri** | `.github/workflows/disjoint-mut-ci.yml` | Loom: bounded schedule exploration (2 preemptions, 4 shards) over sharded locks, wide/multi/rect/poison/freeze/3-thread handoff. Miri: Stacked Borrows & Tree Borrows on default tracker + `aligned,pic-buf` + doctests. |

## Running Locally

All commands run from the repository root:

```sh
# 1. Kani (in-crate #[cfg(kani)] harnesses on compiled Rust helpers)
cargo kani --manifest-path crates/rav1d-disjoint-mut/Cargo.toml --no-default-features

# 2. Verus (standalone unbounded SMT proofs)
verus crates/rav1d-disjoint-mut/proofs/verus/footprint_proof.rs
verus crates/rav1d-disjoint-mut/proofs/verus/freeze_protocol_proof.rs

# 3. Creusot (standalone weak-memory Acquire/Release proof)
# With cargo-creusot installed locally:
(cd crates/rav1d-disjoint-mut/proofs/creusot && cargo creusot)

# Or reproducibly via Nix (prebuilt Creusot v0.16.0 + Z3/CVC5 from cache.creusot.rs):
(cd crates/rav1d-disjoint-mut/proofs/creusot && \
  nix --extra-experimental-features "nix-command flakes" --accept-flake-config \
    shell github:creusot-rs/creusot/v0.16.0#free -c cargo creusot)
```

## Trusted Computing Base & Open Obligations

- **Trusted base:** Rust and its memory model; compiler and verifier translations; Kani/CBMC models; Verus macros and `vstd`; Creusot atomic, `PCell`, scoped-thread, and ghost contracts; Why3 drivers and SMT solvers (Z3/CVC5); allocator soundness; `AsMutPtr` / `ExternalAsMutPtr` storage contracts; `bytemuck::AnyBitPattern` / `NoUninit` cast contracts.
- **Open refinement obligations (not checked by standalone Verus/Creusot models):** correspondence between standalone Verus/Creusot models and production `src/lib.rs` / `src/tracker_shard.rs`; multi-shard/wide admission, slot reuse (`0 -> 1 -> 0` cycles), and rollback; `refine`/`find_from_rect` over multi-row sets; Relaxed post-freeze wide-reader `fetch_sub` release-sequence reasoning; allocation size, alignment, provenance, `Send`/`Sync`, lazy tracker initialization, guard move/forget/drop/unwind, and unchecked caller obligations. Miri and Loom provide execution evidence for parts of this list.
