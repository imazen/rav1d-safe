# Wasm size: thread gating + ITX dispatch collapse — 2026-11-23

Host:      dev (measurements), i134 (i5-13400F, `taskset -c 2`, nice, flock;
           `ZENBENCH_CPU_POLICY=unrestricted` — placement `UNVERIFIED_UNRESTRICTED`,
           `cpu_thread_effective=[2]`)
Baseline:  `1c1377c4` chore(deps): upgrade archmage to 0.9.33
Candidate: `@` (docs-only amendments possible; source identical to benched tree)
Scope:     three brief items — (1) wasm32 spawns worker threads / pulls
           `std::thread` machinery into the artifact; (2) 344 const-generic
           `inv_txfm_add_rust` monomorphs duplicate dispatch stubs;
           (3) inspect `summon_avx512`/`lf_mask` per-block dispatch cost.
           `tracker_shard.rs` and `rav1d-disjoint-mut/` untouched (PR #471).

## Changes

### 1. wasm32 thread gating (`src/lib.rs`, `src/cpu.rs`, `src/internal.rs`, `src/thread_task.rs`)

- `get_num_threads` gains a `#[cfg(target_family = "wasm")]` arm returning
  `NumThreads { n_tc: 1, n_fc: 1 }` — wasm runs single-context, single-frame.
- The `std::thread::Builder::spawn` loop and `available_parallelism` import in
  `src/lib.rs` are `#[cfg(not(target_family = "wasm"))]`; wasm declares
  `worker_handles: Vec<JoinHandle<()>>` typed but never populated.
- `rav1d_num_logical_processors`, `rav1d_worker_task`, and worker-only items
  (`TaskKind`, `TaskType`, `Rav1dTaskContext`, worker structs/fields) get
  `#[cfg_attr(target_family = "wasm", allow(dead_code))]` — dead only on wasm,
  still compiled and linted on native. Chose `cfg_attr(allow)` over `cfg` so
  native `deny(warnings)`-style builds keep checking the worker path.
- No public API change; `Rav1dSettings::n_threads`/`max_frame_delay` still
  exist and still apply to native.

### 2. ITX dispatch collapse (`src/itx.rs`)

`inv_txfm_add_rust<const W, const H, const TYPE, BD>` was instantiated once
per (W,H,TYPE,BD) table slot: 172 slot combos × 2 bit depths = 344 stubs.
Each stub resolved `shift`, `first_1d_fn`/`second_1d_fn`, and a `has_dc_only`
flag at compile time, then called the BD-generic `inv_txfm_add` (2 copies).
Stubs were ~47 B each plus per-stub resolve tables.

- `resolve_1d_fn` hoisted from inside the generic fn to module scope
  (non-generic over BD — `Itx1dFn` is already the erased fn-ptr type).
- New `fn inv_txfm_add_dyn<BD: BitDepth>(w, h, tx_type, dst, coeff, eob, bd)`
  computes `shift`/`has_dc_only`/(first,second) at runtime via the *identical*
  match tables, then calls `itx_scratch::<N>` with N ∈ {64,256,1024,4096}
  (`[0i32; N]` sliced to `w*h`, replacing per-(W,H) `[[0i32; W]; H]`).
- `itx_scratch` keeps the 8×8 8-bit `inv_txfm_add_body` specialization —
  the `w == 8 && h == 8` runtime check still lets LLVM constant-propagate
  inside the branch, same as before.
- Both call sites — the non-asm `itxfm` `call` path (tx_size+tx_type → w/h/type
  match) and the asm `c_erased` FFI wrapper (W,H,TYPE from table metadata) —
  now call `inv_txfm_add_dyn`. Table entry metadata is unchanged; the public
  `itxfm::Fn::call` signature is unchanged.
- Semantics verified line-by-line against baseline: shift table, flipped
  `(second, first)` tuple mapping, `has_dc_only = TYPE == DCT_DCT`,
  `WHT_WHT`-only-at-4×4 early return, `resolve_1d_fn(first, w)` /
  `resolve_1d_fn(second, h)` pairing.

### 3. `summon_avx512` / `lf_mask` inspection — no change warranted

`summon_avx2`/`summon_avx512` (`src/cpu.rs`) are `#[inline(always)]` gates:
`simd_enabled(flag)` reads the cached `rav1d_get_cpu_flags` mask, then
`Desktop64::summon()` performs archmage's memoized feature check — i.e. a
couple of cached loads plus branches per call, not a fresh CPUID. They are
called per-kernel-dispatch in `safe_simd/mc.rs` (once per MC kernel call)
and per candidate edge in the loopfilter vertical fast path
(`src/safe_simd/loopfilter.rs:2735` — the `idx == 16 && … &&
let Some(token) = summon_avx512()` chain evaluates a summon for each
wd=16 candidate edge inside the edge loop). `lf_mask` itself performs no
summons; it fills mask state consumed later by these dispatch sites.

No measurement here shows these calls a bottleneck; on i134 (no AVX-512)
`summon_avx512` returns `None` at the first `simd_enabled` mask check.
Hoisting tokens out of the edge loop would restructure the `lvl`/edge
iteration for an unmeasured gain. Documented, not changed.

## Size evidence

### Native release (`target/release/deps/tier_isolation-*`, dev x86_64)

| artifact | before | after | delta |
|---|---|---|---|
| tier_isolation bench binary | 21,398,592 | 21,141,920 | −256,672 (−1.20%) |

`nm -C` demangled-symbol counts, both binaries logged in
`rav1d-wasm-sizes.log` (BEFORE built from the `git archive 1c1377c4`
extraction; counts are emitted symbols, not code presence):

| symbol (emitted) | before | after |
|---|---|---|
| `inv_txfm_add_rust::<…>` | 344 | 0 |
| `inv_txfm_add_dyn::<BD>` | 0 | 2 |
| `inv_txfm_add::<BD>` | 2 | 2 |
| `inv_txfm_add_body` standalone | 0 | 0 |
| `itx_scratch` standalone | n/a | 0 |

`inv_txfm_add_body` and `itx_scratch` emit no standalone symbols at all —
`inv_txfm_add_body` was inlined into the 344 stubs at baseline and is now
inlined into `itx_scratch` (itself inlined into the 2 `inv_txfm_add_dyn`
copies). The `safe_simd::itx::inv_txfm_add_*_inner` AVX2 kernel symbols
are a separate namespace and unaffected.

### Wasm32 probe (`cdylib`, `wasm32-unknown-unknown`, release)

Probe crate: `~/tmp/bench-lanes-2026-11-23/rav1d-wasm-probe/` — `cdylib`
linking `rav1d-safe` with `bitdepth_8,bitdepth_16`, `lto=true`,
`codegen-units=1`. Full command log and symbol greps retained in
`~/tmp/bench-lanes-2026-11-23/rav1d-wasm-sizes.log`. BEFORE was built from
a `git archive 1c1377c4` extraction (isolated dir, repo WIP untouched).

| artifact | before (1c1377c4) | after (@) | delta |
|---|---|---|---|
| raw `.wasm` | 1,632,595 | 1,495,770 | −136,825 (−8.38%) |
| `llvm-strip`ped | 1,513,570 | 1,425,467 | −88,103 (−5.82%) |
| `gzip -9` | 467,688 | 453,645 | −14,043 (−3.00%) |

Name-section counts (`strings wasm | grep -c`):

| symbol | before | after |
|---|---|---|
| `inv_txfm_add_rust` monomorphs | 344 | 0 |
| `spawn_unchecked` | 4 | 0 |
| `thread.*Builder` | 1 | 0 |
| `inv_txfm_add_dyn` | 0 | 2 |

An earlier unlogged BEFORE probe build measured 1,631,131 B (−1.5 KB vs
this run — lockfile/artifact drift between probe builds); the table uses
the logged pair. The raw delta (−137 KB) exceeds the stub body total —
LLVM now sees 2 dispatch copies instead of 344 inlined resolve tables,
and the `std::thread`/`Builder::spawn`/`JoinHandle` machinery is absent
from the artifact.

## Throughput (i134, tier_isolation, n=30 per arm)

BEFORE = `1c1377c4`, AFTER = `@`. `cpu_placement=UNVERIFIED_UNRESTRICTED`
disclosed in every record; external `taskset -c 2` + `nice -n 19` + flock.

| arm | BEFORE mean | AFTER mean | Δ | min B → A |
|---|---|---|---|---|
| 8-bit/data/00000795 native_simd    | 27.94 ms | 27.69 ms | −0.9% | 25.98 → 26.17 |
| 8-bit/data/00000795 forced_scalar  | 296.72 ms | 293.47 ms | −1.1% | 286.99 → 287.60 |
| 10-bit/data/00000775 native_simd   | 5.78 ms | 5.51 ms | −4.7% | 5.10 → 5.09 |
| 10-bit/data/00000775 forced_scalar | 50.01 ms | 50.01 ms |  0.0% | 47.42 → 47.38 |
| 12-bit/data/00000790 native_simd   | 5.56 ms | 5.30 ms | −4.7% | 5.13 → 5.10 |
| 12-bit/data/00000790 forced_scalar | 51.75 ms | 51.41 ms | −0.7% | 48.60 → 48.57 |
| 8-bit/film_grain native_simd       | 20.03 ms | 19.60 ms | −2.1% | 19.01 → 18.94 |
| 8-bit/film_grain forced_scalar     | 62.53 ms | 62.68 ms | +0.2% | 58.74 → 58.76 |
| 10-bit/film_grain native_simd      | 25.54 ms | 25.82 ms | +1.1% | 23.87 → 23.83 |
| 10-bit/film_grain forced_scalar    | 76.89 ms | 76.49 ms | −0.5% | 72.70 → 72.78 |

Observed deltas: mean −4.7%…+1.1%, minimum −0.6%…+0.7%. One paired
BEFORE/AFTER measurement per arm; per-arm CV (native 7–34%, scalar 1.5–7.4%)
is within-run spread, not uncertainty on the between-run difference, so no
equivalence claim is made. No regression is visible in this data: the
largest mean deltas (−4.7%) sit on the highest-variance arms, and every
minimum moved ≤0.7%. No throughput improvement is claimed either — the
dispatch table still resolves through fn pointers; this was a code-size
change.

## Verification gates

All gates green. `cargo nextest run --release --no-default-features
--features "bitdepth_8,bitdepth_16"`: **264/264 pass** (3 slow), 18 skipped.

- Cross-tier MD5 identity (CLAUDE.md gate 2): `decode_cpu_levels`
  comprehensive + per-depth legs pass; `argon_cover` decodes the 57-stream
  greedy Argon subset at every CPU level × grain pinned to the suite's own
  MD5s (375 s).
- Token permutations (gate 3): `decode_permutations` 19/19 — every
  CPU-token permutation decodes bit-identical through `inv_txfm_add_dyn`.
- Owned corpus (gate 5): `gen_cover` 28 committed streams bit-exact at every
  level × grain.
- Cross-arch compile (gate 6): `cargo check --target
  aarch64-unknown-linux-gnu` and `--target wasm32-unknown-unknown` both pass;
  wasm32 check is warning-free.
- `mt_stress_4k` decodes a generated 3840×2160 AVIF at threads ∈
  {1,2,4,8,16} × 5 trials — passes (native thread spawn path intact).
  Fixture generated locally with `magick`+`avifenc` since the campaign's
  `photo_4k.avif` is not on this host; the test asserts decode-success
  consistency across thread counts, not pinned pixels.
- `cargo check` native default + `--features asm` + `--release
  --all-targets`: pass (`--features asm` emits 68 pre-existing dead-code
  warnings in `cpu.rs`/`wrap_fn_ptr`, none from this change).
- `cargo clippy --all-targets --release -- -D warnings`: pass.
- `cargo fmt --check` + `cargo test --doc` (10/10): pass.
- Debug `cargo check --all-targets` fails identically on baseline
  (`compile_error!` guards in tests require release); pre-existing.
