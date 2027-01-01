# Proving memory safety of the `asm` feature's hand-written assembly

Status: ACTIVE (updated 2027-01-01; original design 2026-07-19).
Valgrind Memcheck gating for `--features asm` is now live in CI
(`asm-valgrind` job, `just test-asm-valgrind`) and has already caught and fixed
two real heap OOB bugs on `main` (`GrainBD::scaling` leading/trailing gather
bounds and `default_picture_alloc_with_pool` trailing 64-byte padding).
The declarative contract + BUMS symbolic-verification track is the plan of
record for making `asm` / `partial_asm` builds carry a machine-checked safety
story instead of "trust dav1d's asm".

## 1. Problem statement

rav1d-safe's default build is `forbid(unsafe_code)` end to end. The `asm`
feature (and `partial_asm` = msac + loopfilter only) re-enables dav1d's
hand-written assembly kernels — ~160k+ lines of NEON (`.S`, gas) and
AVX2/AVX-512 (`.asm`, nasm) — called through `extern "C"` fn pointers in
per-ISA dispatch tables. Each call site lowers safe types
(`Rav1dPictureDataComponentOffset`, `DisjointMut` guards) to
`(ptr, stride, w, h, edges, …)` raw arguments. The safety contract at every
call is:

> Given arguments satisfying the kernel's (implicit, undocumented)
> precondition, the asm reads and writes only within the picture/scratch
> allocations implied by those arguments, restores sp and callee-saved
> registers, and jumps only within its own code.

Today that contract is enforced by nothing but dav1d's track record and
checkasm. The goal: make it *checked* — per kernel, per ISA level, in CI —
with a maintenance burden that survives dav1d upstream asm updates.

## 2. Prior art: CLAMS/BUMS (scaspin/memory-safe-assembly)

The closest existing work is CLAMS ("Checking Linked Assembly for Memory
Safety"; engine crate `bums`), Caspin/Pimpalkhare/Levy, PLOS '25:
"From Rust Till Run: Extending Memory Safety From Rust to Cryptographic
Assembly" — https://amitlevy.com/papers/2025-plos-clams.pdf, repo
https://github.com/scaspin/memory-safe-assembly.

How it works:

- A proc macro `#[bums_macros::check_mem_safe("file.S", args…, [preconds])]`
  wraps a safe Rust signature around an asm symbol. Memory regions are
  derived from the Rust types (`&mut [u8]` → writable region of symbolic
  length `param_len`; `&[u32; 8]` → readable 32-byte region).
- At **build time** (inside macro expansion) a from-scratch symbolic
  execution engine (own aarch64 model, Z3 backend) explores every path of
  the asm and proves: every load hits accessible memory, every store hits
  mutable memory, sp/callee-saved registers are restored, jumps stay
  in-program. Loops with symbolic trip counts are handled by constant-step
  loop acceleration (inductive proof over the induction variable).
- Preconditions double as runtime `assert!`s at the call site, so the proof
  is "safe *given* preconditions" and the preconditions are enforced by
  panic, not UB.

Why it was not initially usable, and what changed in BUMS's Dec 2026 rework
(`scaspin/memory-safe-assembly@262facf`):

- **Whole-crate parallel CLI (`bums-check`)**: verification moved out of
  macro expansion into a standalone driver (`bums-check <crate-dir> --jobs N
  --timeout SECS --mem-gb G --out results.tsv`) that checks each function in
  its own bounded process with nonzero CI exit on `FAIL`/`ERROR`.
- **Dual-ISA support**: BUMS now checks **both AArch64 (GNU syntax) and
  x86-64 (AT&T syntax)** — with `x86/extract-asm.py` assembling dav1d NASM
  sources to ELF, rewriting `.rodata` + PC32 relocations, and lowering
  `JMP_TABLE` dispatches to `bums.jump_table`.
- **Documented over-reads (`rejects` + `_padded` twin contracts)**: functions
  that intentionally over-read into caller-allocated padding carry a `rejects`
  exact contract (must fail; verifying is a regression) paired with a
  `symbol = "..."` `<name>_padded` twin stating the required padding.
- **Coverage on `playgrounds/rav1d-playground` (AArch64 NEON)**: jumped from
  4 functions to **539 verified / 41 `rejected` / 9 `TIMEOUT` / 2 `FAIL`**
  across 591 annotations (`asm-status.tsv`, plus `bugs/contract-audit/rav1d.md`
  auditing every caller-side assumption). The 41 `rejected` contracts are 40
  MC 8-tap filter over-reads (1–3 bytes into picture/emu_edge padding) and
  `save_tmvs_neon` (8-byte `ld1` on 7-byte `mfmv_sign` — already fixed in
  `rav1d-safe` via an 8-byte stack copy in `src/refmvs.rs`).
- **Remaining gaps for `rav1d-safe`**:
  1. x86-64 `rav1d` annotations are still embryonic (`pal_idx_finish` only so
     far; AVX2/AVX-512 filmgrain/LR/MC/itx are not yet annotated in BUMS, and
     `rav1d-safe`'s `crates/rav1d-asm` x86-64 kernels still rely on Valgrind
     Memcheck today).
  2. Negative picture strides (`stride < 0`) and mid-buffer pointers remain
     under-approximated, and 9 complex kernels (`wiener_filter7`, `emu_edge`,
     `msac_decode_hi_tok`, `load_tmvs`, `ipred_z{2,3}_fill1`) still hit the
     300 s solver timeout.
  3. Caller-side allocation padding (`Dav1dPicAllocator`, `PaddedGrainScaling`,
     `ScratchEdgeBuf`) is outside BUMS's per-function scope and must be backed
     by Rust-side invariants + Valgrind/guard-page tests.

What CLAMS/BUMS gets *right*, and what we adopt: `bums-check` as an offline
per-symbol verifier (`just check-asm-bums`), `rejects` + `_padded` twin
contracts to keep padding requirements explicit, and co-located preconditions
that double as executable documentation and debug asserts.

## 3. The insight that makes video tractable: finite shape lattices

Crypto verification needs symbolic loop bounds ("any number of 64-byte
blocks"). Video kernels are the opposite: **every shape parameter ranges
over a tiny finite set** — `w, h ∈ {4, 8, 16, 32, 64, 128}` (per-kernel
subsets), `mx, my ∈ 0..16`, `edges` is a small flag set, bitdepth ∈
{8, 10, 12}. Only the buffer base pointers and **stride** are genuinely
unbounded. So instead of one hard inductive proof per kernel, verification
decomposes into thousands of small, embarrassingly-parallel checks with all
shapes concrete and only pointers/strides symbolic — under which most
data-dependent branches collapse and the paths are near-straight-line.

## 4. Plan of record: three layers

Layers 1–2 are engineering (buildable now, no research risk) and produce
the artifacts layer 3 consumes. Layer 3 is the eventual full proof.

### Layer 1 — `asm-contracts`: one declarative contract per kernel

A small crate (or module under `src/asm_contract.rs`) where every asm entry
point in the dispatch tables gets a machine-readable region contract,
co-located with its `wrap_fn_ptr!` site:

```rust
asm_contract! {
    fn put_8tap_regular_8bpc_neon;
    reads:  region(src, stride = src_stride, rows = h + 7, cols = w + 7,
                   elem = u8, align = 1, may_read_padding = true),
    writes: region(dst, stride = dst_stride, rows = h, cols = w,
                   elem = u8, align = 16),
    shapes: w in [2, 4, 8, 16, 32, 64, 128], h in 2..=128,
            mx in 0..16, my in 0..16,
    clobbers: callee_saved_restored, stack_bounded(512),
}
```

Key contract subtleties the DSL must express (all real dav1d behaviors):

- **Padding reads**: some kernels intentionally read within dav1d's picture
  padding (alignment + edge padding). The true region is "allocation
  bounds", not "tight w×h" — `may_read_padding` widens the read region by
  the documented padding geometry, and the *allocator side* of the contract
  (layer 3 of the Rust code: `Rav1dPictureDataComponent` construction)
  guarantees that padding exists.
- **Negative strides** (flipped pictures) where legal.
- **Scratch buffers** (`itx` intermediate arrays, cdef tmp) with exact
  sizes.
- The trailing `FFISafe<…>` shadow params are declared inert (asm never
  dereferences them).

Deliverable value even before any verifier exists: the contracts are the
first precise, greppable documentation of what each kernel is allowed to
touch, and they generate debug-build `debug_assert!`s at every dispatch
call site (CLAMS-style precondition enforcement).

### Layer 2 — Valgrind Memcheck (live in CI) + enumerative guard-page validation

**Live today (`asm-valgrind` CI job, `just test-asm-valgrind`):**
`valgrind --vex-guest-max-insns=25 --error-exitcode=42 --leak-check=no` runs
over the `--features asm` unit tests (including `fgy_and_fguv_scaling_extremes_*`
targeting `scaling[-2]` and `scaling[MAX+3]`), `decode_md5_committed`,
`safe_simd_crashes`, and `fuzz_regression` (all 124 committed fuzz repros).
(`--vex-guest-max-insns=25` avoids LibVEX temporary-storage exhaustion on large
unrolled AVX2 `itx_avx2.asm` blocks.)

This live layer immediately caught two real heap OOB bugs on `main`:
1. `GrainBD::scaling`: AVX2 `vpgatherdd` reads 2 bytes before `scaling[0]` and
   3 bytes after `scaling[2]`; fixed via `PaddedGrainScaling` with 64-byte
   leading + trailing zero-initialized padding in a single 64-byte-aligned heap
   allocation.
2. `Rav1dPicAllocator::default_picture_alloc_with_pool`: `pic_cap = pic_size + 64`
   consumed up to 63 bytes for `align_offset`, leaving as little as 1–16 bytes of
   trailing padding instead of the documented 64 bytes; AVX2 SGR loop restoration
   (`dav1d_sgr_filter_{3x3,5x5}_{8,16}bpc_avx2`) read 12–28 bytes past the heap
   block. Fixed by reserving `pic_size + 2 * RAV1D_PICTURE_ALIGNMENT`.

**Next extension — enumerative guard-page bounds-shadowing:**
Extend the checkasm pattern rav1d already ships to *empirically falsify*
contracts deterministically for every enumerated shape:

1. **Guard-page placement**: allocate each declared region so its contract
   boundary lands exactly on a `PROT_NONE` page edge — one pass with the
   end at the page edge, one with the start. Any read/write even 1 byte
   outside the declared region faults immediately. Sweep stride regimes:
   minimal legal, huge, negative-where-legal, and the
   "row-end-on-page-edge" placement that catches per-row overreads that a
   tail guard page misses.
2. **Canary tiling** for the interior structure (unwritten gaps between
   rows of the write region must remain poison).
3. **Differential output check** vs the safe-Rust implementation of the
   same kernel — rav1d-safe uniquely *has* a complete safe reference for
   every kernel (`src/safe_simd/`), so bit-exact output equality is
   checkable at the same time (correctness ⊃ "the writes that matter landed
   in the right place").
4. **Clobber checking**: keep checkasm's callee-saved/stack-canary checks.
5. **Full shape-lattice enumeration** from the layer-1 contract's `shapes`
   clause — not random sampling. Content bytes are randomized (content
   never affects addressing in these kernels except via documented paths
   like palette indices; where it does, enumerate that too).

This is not a proof, but it is *deterministic detection of any spatial
violation reachable under any enumerated shape* — for NEON, AVX2 and
AVX-512 alike, today, with zero per-kernel annotation beyond the layer-1
contract it shares. It survives dav1d asm updates untouched (re-run CI).
Ship `asm` builds gated on this.

### Layer 3 — machine-checked proofs, two halves

**(a) Caller side, provable now with Kani/Verus**: for each dispatch call
site, prove that the safe-Rust argument lowering is *total* into the
contract — "for all inputs accepted by the safe wrapper, the derived
(ptr, stride, w, h, …) tuple satisfies the layer-1 contract's precondition
and the referenced allocation really contains the declared region." This is
pure safe-Rust verification (Kani bounded model checking fits; the
picture-allocation padding invariant becomes a proven lemma, not a comment).
It also covers hazards asm verification never sees: the `DisjointMut`
aliasing discipline and the `FFISafe` shadow-arg conventions.

**(b) Asm side**: per-kernel symbolic execution proving no access outside the
contract regions + callee-saved restoration. Run in CI as a cached matrix
(key: asm-object hash × contract hash), never inside rustc. Backend options,
in preference order:

  1. **`bums-check`** (already functional locally on AArch64 NEON with 539/591
     `rav1d` symbols verified and 41 padding over-reads tracked via `rejects`,
     and gaining x86-64 AT&T coverage via `extract-asm.py` — see
     `just check-asm-bums`);
  2. an existing maintained lifter (angr/VEX or BINSEC) driven by a small
     contract-compiler for x86-64 AVX2/AVX-512 kernels ahead of BUMS x86
     coverage;
  3. a Sail-derived executor (Islaris-style authoritative ARM semantics)
     if lifter SIMD coverage falls short.

When (a) and (b) both hold for a kernel, the composed statement is a real
proof: *Rust never calls outside the contract; the asm never strays inside
it.* Kernels verified under (b) get a `verified` badge in the contract;
`asm` builds could eventually offer a `verified-asm-only` mode that routes
unverified kernels to the safe SIMD fallback.

## 5. What this proves — and does not

Proved (eventually, per kernel): spatial memory safety within declared
regions under all enumerated shapes, control-flow containment, ABI
(callee-saved/sp) discipline. Enforced at runtime in debug builds:
preconditions. NOT proved: functional correctness (layer 2's differential
check covers it empirically), termination, constant-time, and concurrent
aliasing (that's the `DisjointMut` discipline — layer 3a's caller-side
proofs are the only layer that touches it).

## 6. Sequencing

1. Contract DSL + contracts for the `partial_asm` surface first (msac +
   loopfilter — the small, highest-value set), generating debug asserts.
2. Layer-2 harness over those contracts; wire into CI for `asm` +
   `partial_asm` feature builds.
3. Contracts for the full `asm` surface, family by family (mc → itx →
   ipred → cdef → lr → filmgrain → pal/refmvs), layer-2 gated as they land.
4. Layer-3a Kani proofs for the dispatch call sites of covered families.
5. Layer-3b backend spike: one mc kernel through angr with concrete shapes;
   evaluate solver time; then decide build-out vs CLAMS collaboration.

## 7. References

- CLAMS paper: https://dl.acm.org/doi/10.1145/3764860.3768333 (PDF:
  https://amitlevy.com/papers/2025-plos-clams.pdf)
- CLAMS/BUMS repo + rav1d playground:
  https://github.com/scaspin/memory-safe-assembly
- DJB, symbolic execution of emulators instead of hand ISA models:
  https://cr.yp.to/papers/symexemu-20260201.pdf
- Islaris (authoritative ISA semantics proofs):
  https://dl.acm.org/doi/10.1145/3519939.3523434
- Jasmin (verified-asm rewrite alternative, rejected: loses dav1d upstream
  sync): https://github.com/jasmin-lang/jasmin
- Kani: https://model-checking.github.io/kani · Verus:
  https://github.com/verus-lang/verus
- dav1d checkasm (the existing per-kernel differential + clobber harness
  this plan extends).
