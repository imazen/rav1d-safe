//! AV1 decoding through a native Rust API.
//!
//! Import [`Decoder`], [`Settings`], [`Frame`], and [`Planes`] directly from this
//! crate. Default features select checked Rust SIMD; Rust callers do not need
//! the optional C FFI or assembly features.
//!
//! Feed raw AV1 OBU data, such as packets emitted by zenrav1e. For complete AVIF
//! files and RGB output, use zenavif, which wraps this decoder with container
//! handling and color conversion. Decoded [`Frame`] values expose borrowed YUV
//! plane views and own the storage that keeps those views alive.
//!
//! ```no_run
//! use rav1d_safe::{Decoder, Frame};
//!
//! fn decode_still(obu: &[u8]) -> rav1d_safe::Result<Vec<Frame>> {
//!     let mut decoder = Decoder::new()?;
//!     let mut frames = Vec::new();
//!     if let Some(frame) = decoder.decode(obu)? {
//!         frames.push(frame);
//!     }
//!     frames.extend(decoder.flush()?);
//!     Ok(frames)
//! }
//! ```
//!
//! # Enforcing safe Rust with `forbid-unsafe`
//!
//! Cargo features are additive across a dependency graph. Enable `forbid-unsafe`
//! in an application or workspace to override `asm`, `partial_asm`, `c-ffi`,
//! `untracked`, and `asm_arm64_*` even if another dependency enables them:
//!
//! - Forces `#![forbid(unsafe_code)]` across `rav1d-safe` and suppresses all
//!   `asm`, `partial_asm`, `c-ffi`, and `untracked` code paths (including C ABI
//!   symbol exports and `extern crate rav1d_asm`).
//! - Propagates `rav1d-asm?/forbid-unsafe` (weak dependency feature: does not
//!   pull `rav1d-asm` into default builds, and suppresses all NASM/C assembly
//!   compilation and linking if another dependency activates `rav1d-asm`).
//! - Propagates `rav1d-disjoint-mut/forbid-untracked` so runtime borrow-overlap
//!   tracking stays unconditionally enabled.
//! - [`enabled_features()`] reports `forbid-unsafe` and `safety:forbid-unsafe`
//!   (and omits overridden `asm`/`partial_asm`/`c-ffi`/`untracked` tokens).

#![allow(non_upper_case_globals)]
#![cfg_attr(target_arch = "arm", feature(stdarch_arm_feature_detection))]
#![cfg_attr(
    any(target_arch = "riscv32", target_arch = "riscv64"),
    feature(stdarch_riscv_feature_detection)
)]
// Crate-wide forbid(unsafe_code) unless `asm`, `partial_asm`, or `c-ffi` is enabled
// (and always active when `forbid-unsafe` is enabled, overriding all other features).
// All unsafe must live in separate crates (rav1d-disjoint-mut, rav1d-align, etc.)
// or be gated behind cfg(use_asm) / cfg(use_c_ffi).
// forbid cannot be overridden by #[allow] — any unsafe in the default or
// `forbid-unsafe` build is a hard error.
#![cfg_attr(
    any(
        feature = "forbid-unsafe",
        not(any(use_asm, use_partial_asm, use_c_ffi))
    ),
    forbid(unsafe_code)
)]
#![cfg_attr(any(use_asm, use_c_ffi), deny(unsafe_op_in_unsafe_fn))]
// Clippy lint policy: suppress pervasive C-port patterns at crate level,
// enable everything else. Each lint has a reason and warning count.
//
// Pervasive C-port patterns (too many to fix individually):
#![allow(clippy::precedence)] // 652: C-style arithmetic
#![allow(clippy::too_many_arguments)] // 282: C function signatures
#![allow(clippy::unnecessary_cast)] // 189: generic/bitdepth code
#![allow(clippy::identity_op)] // 156: readability in transforms
#![allow(clippy::needless_range_loop)] // 143: C-port loop idiom
#![allow(clippy::explicit_auto_deref)] // 85: deref style
#![allow(clippy::erasing_op)] // 53: generic transform constants
#![allow(clippy::needless_return)] // 24: C-port return style
#![allow(clippy::nonminimal_bool)] // 23: C-port booleans
#![allow(clippy::needless_borrow)] // 19: borrow style
#![allow(clippy::doc_overindented_list_items)] // 16: doc formatting
#![allow(clippy::zero_prefixed_literal)] // 12: decimal C constants
#![allow(clippy::collapsible_if)] // 11: nested ifs from C
#![allow(clippy::needless_late_init)] // 10: C-style init
//
// Structural C-port patterns (changing would obscure correspondence):
#![allow(clippy::upper_case_acronyms)] // 9: AV1 spec names
#![allow(clippy::type_complexity)] // 4: internal C-port types
#![allow(clippy::misrefactored_assign_op)] // 4: boundary clamping
#![allow(clippy::neg_multiply)] // 4: C-style negation
//
// Intentional patterns (deny-by-default, false positives here):
#![allow(clippy::eq_op)] // 2: intentional 2-2
#![allow(clippy::overly_complex_bool_expr)] // 2: debug gates
#![allow(clippy::let_underscore_lock)] // 2: lock drop via take()
//
// Informational lints not worth acting on:
#![allow(clippy::module_inception)] // 1: dav1d::dav1d
#![allow(clippy::large_enum_variant)] // 1: internal enum
//
// Newer clippy lints (1.87+) firing on C-port patterns:
#![allow(clippy::duplicated_attributes)] // new in clippy 1.87+: repeated cfg_attr
#![allow(clippy::manual_is_multiple_of)] // new in clippy 1.87+: x % n == 0 patterns
#![allow(clippy::let_and_return)] // new in clippy 1.87+: C-port let-then-return
#![allow(clippy::unnecessary_map_on_constructor)] // new in clippy 1.87+: Option/Result::map on constructor
#![allow(clippy::clone_on_copy)] // new in clippy 1.87+: explicit .clone() on Copy types
#![allow(clippy::option_map_unit_fn)] // new in clippy 1.87+: .map(|x| side_effect)
#![allow(clippy::unnecessary_lazy_evaluations)] // new in clippy 1.87+: .unwrap_or_else(|| val)
#![cfg_attr(any(use_asm, use_c_ffi), deny(clippy::undocumented_unsafe_blocks))]
#![cfg_attr(any(use_asm, use_c_ffi), deny(clippy::missing_safety_doc))]

#[cfg(not(any(feature = "bitdepth_8", feature = "bitdepth_16")))]
compile_error!(
    "No bitdepths enabled. Enable one or more of the following features: `bitdepth_8`, `bitdepth_16`"
);

// Ensure the optional `rav1d-asm` archive is linked whenever `asm` or
// `partial_asm` is enabled, even on targets where no Rust item from
// `rav1d_asm` is directly referenced.
#[cfg(any(use_asm, use_partial_asm))]
extern crate rav1d_asm as _;

/// Compile-time conditional branching in statement/expression position.
macro_rules! cfg_if {
    (
        if #[cfg($first_meta:meta)] { $($first_body:tt)* }
        $(else if #[cfg($rest_meta:meta)] { $($rest_body:tt)* })*
        else { $($else_body:tt)* }
    ) => {
        $crate::cfg_if!(
            @__collect () () ;
            ( ($first_meta) { $($first_body)* } )
            $( ( ($rest_meta) { $($rest_body)* } ) )*
            ( () { $($else_body)* } )
        )
    };
    (
        if #[cfg($first_meta:meta)] { $($first_body:tt)* }
        $(else if #[cfg($rest_meta:meta)] { $($rest_body:tt)* })*
    ) => {
        $crate::cfg_if!(
            @__collect () () ;
            ( ($first_meta) { $($first_body)* } )
            $( ( ($rest_meta) { $($rest_body)* } ) )*
        )
    };
    (@__collect ($($out:tt)*) ($($not:meta,)*) ; ) => {{
        $($out)*
    }};
    (@__collect ($($out:tt)*) ($($not:meta,)*) ; ( ($($m:meta),*) { $($body:tt)* } ) $($tail:tt)*) => {
        $crate::cfg_if!(
            @__collect
            ($($out)* #[cfg(all($($m,)* not(any($($not),*))))] { $($body)* })
            ($($not,)* $($m,)*) ;
            $($tail)*
        )
    };
}
pub(crate) use cfg_if;

/// Generates `COUNT` and/or `const fn from_repr` for unit-variant enums with
/// a compile-time exhaustiveness check so variant lists cannot drift.
macro_rules! impl_enum_repr {
    (count $ty:ident { $($var:ident),+ $(,)? }) => {
        impl $ty {
            #[allow(dead_code)]
            pub const COUNT: usize = 0 $(+ { let _ = Self::$var; 1 })+;
        }
        const _: fn($ty) = |v| match v { $($ty::$var => {}),+ };
    };
    (from_repr $ty:ident : $repr:ty { $($var:ident),+ $(,)? }) => {
        impl $ty {
            #[allow(dead_code)]
            #[inline]
            pub const fn from_repr(repr: $repr) -> Option<Self> {
                $(#[allow(non_upper_case_globals)] const $var: $repr = $ty::$var as $repr;)+
                match repr {
                    $($var => Option::Some(Self::$var),)+
                    _ => Option::None,
                }
            }
        }
        const _: fn($ty) = |v| match v { $($ty::$var => {}),+ };
    };
    (both $ty:ident : $repr:ty { $($var:ident),+ $(,)? }) => {
        impl $ty {
            #[allow(dead_code)]
            pub const COUNT: usize = 0 $(+ { let _ = Self::$var; 1 })+;
            #[allow(dead_code)]
            #[inline]
            pub const fn from_repr(repr: $repr) -> Option<Self> {
                $(#[allow(non_upper_case_globals)] const $var: $repr = $ty::$var as $repr;)+
                match repr {
                    $($var => Option::Some(Self::$var),)+
                    _ => Option::None,
                }
            }
        }
        const _: fn($ty) = |v| match v { $($ty::$var => {}),+ };
    };
}
pub(crate) use impl_enum_repr;

// The dav1d-shaped header types and constants are a complete C-port table; the Rust API only
// reaches some of them, so being private must not turn the rest into dead-code warnings.
#[allow(dead_code, clippy::wrong_self_convention)]
mod include {
    pub mod common {
        pub(crate) mod attributes;
        pub(crate) mod bitdepth;
        pub(crate) mod dump;
        pub(crate) mod intops;
        pub(crate) mod validate;
    } // mod common
    #[cfg_attr(use_c_ffi, allow(unsafe_code))]
    pub mod dav1d {
        pub mod common;
        pub mod data;
        pub mod dav1d;
        pub mod headers;
        pub mod picture;
    } // mod dav1d
} // mod include
mod src {
    // === Module Safety Annotations ===
    // - Modules with zero unsafe use forbid(unsafe_code) internally
    // - Modules with isolated unsafe items use item-level #[allow(unsafe_code)]
    // - Modules that need unsafe only for c-ffi use cfg_attr(feature, allow)
    // - safe_simd sub-modules set their own forbid/deny (no parent blanket allow)

    // Per-kernel SIMD ablation switch (measurement infrastructure). Compiles to
    // a constant `false` guard unless the `__ablate` feature is on; `pub` so the
    // ablation harness in `examples/` can drive it.
    pub mod ablate;

    // Core primitives
    pub(crate) mod align;
    #[cfg(use_c_ffi)]
    pub(crate) mod assume;
    #[cfg_attr(use_c_ffi, allow(unsafe_code))]
    pub(crate) mod c_arc;
    #[cfg_attr(use_c_ffi, allow(unsafe_code))]
    pub(crate) mod c_box;
    // `pub` ONLY under the measurement probe, so `examples/x86_tier_census.rs`
    // can read `cpu::tier_census`. A default build keeps it `pub(crate)` — the
    // public API is unchanged (`docs/public-api/` snapshots are taken without
    // probe features).
    #[cfg(feature = "__probe_x86tier")]
    pub mod cpu;
    #[cfg(not(feature = "__probe_x86tier"))]
    pub(crate) mod cpu;
    pub(crate) mod disjoint_mut;
    mod ffi_safe;
    mod in_range;
    pub(super) mod internal;
    mod intra_edge;
    #[cfg_attr(not(use_c_ffi), deny(unsafe_code))]
    #[cfg_attr(use_c_ffi, allow(unsafe_code))]
    pub(crate) mod log;
    pub(crate) mod pixels;
    pub(crate) mod plain;
    #[cfg(any(use_asm, use_c_ffi))]
    #[allow(unsafe_code)]
    pub mod send_sync_non_null;
    pub(crate) mod sync;
    mod tables;

    // Data/picture management
    mod data;
    #[cfg_attr(not(use_c_ffi), deny(unsafe_code))]
    #[cfg_attr(use_c_ffi, allow(unsafe_code))]
    mod picture;
    // LAYOUT-NOISE CONTROL, measurement only: see src/text_pad.rs.
    #[cfg(feature = "__pad_far")]
    pub(crate) mod text_pad;

    // DSP dispatch modules (contain _erased functions and fn ptr dispatch)
    mod cdef;
    mod filmgrain;
    mod ipred;
    mod itx;
    mod lf_mask;
    mod loopfilter;
    mod looprestoration;
    mod mc;
    mod pal;
    mod recon;
    #[cfg_attr(use_asm, allow(unsafe_code))]
    mod refmvs;

    // Entropy coding (inline SIMD, safe on both x86_64 and aarch64 when asm off)
    #[cfg_attr(use_asm, allow(unsafe_code))]
    mod msac;

    // Safe SIMD implementations (internal, not part of the public API)
    #[cfg(not(use_asm))]
    pub(crate) mod safe_simd;

    // Rust core API (rav1d_open, rav1d_send_data, etc.)
    #[cfg_attr(not(use_c_ffi), deny(unsafe_code))]
    #[cfg_attr(use_c_ffi, allow(unsafe_code))]
    pub(crate) mod lib;

    // C FFI wrappers (dav1d_* extern "C" functions)
    #[cfg(use_c_ffi)]
    #[allow(unsafe_code)]
    pub mod dav1d_api;

    // === Modules WITHOUT unsafe_code (enforced by deny) ===
    #[cfg(all(use_asm, any(target_arch = "arm", target_arch = "aarch64")))]
    mod arm_asm_offsets;
    mod cdef_apply;
    mod cdf;
    mod const_fn;
    mod ctx;
    mod cursor;
    mod decode;
    mod dequant_tables;
    pub(crate) mod enum_map;
    mod env;
    pub(crate) mod error;
    mod extensions;
    mod fg_apply;
    mod getbits;
    mod ipred_prepare;
    mod iter;
    mod itx_1d;
    pub(crate) mod levels;
    mod lf_apply;
    mod lr_apply;
    pub(crate) mod mem;
    mod obu;
    pub(crate) mod owned_recon;
    pub(crate) mod pic_or_buf;
    /// THROWAWAY P1 measurement probe. Never merge.
    #[cfg(feature = "__probe_tasktime")]
    pub mod probe_tasktime;
    mod qm;
    pub(crate) mod relaxed_atomic;
    mod scan;
    pub(crate) mod strided;
    // Public ONLY under the private test feature, for the induced-worker-panic
    // hook (tests/worker_panic_recovery.rs); crate-private otherwise.
    #[cfg(feature = "__test_induce_worker_panic")]
    pub mod thread_task;
    #[cfg(not(feature = "__test_induce_worker_panic"))]
    mod thread_task;
    mod warpmv;
    mod wedge;
    pub(crate) mod with_offset;
    pub(crate) mod wrap_fn_ptr;

    #[cfg(test)]
    mod decode_test;

    // === Managed Safe API ===
    /// 100% safe Rust API for AV1 decoding
    ///
    /// This module provides a fully safe, zero-copy API wrapping rav1d's internal decoder.
    pub mod managed;
} // mod src

// The supported API: the managed decoder, re-exported at the crate root. Everything else in
// this crate (the decoder core under `src`, the dav1d-shaped types under `include`) is private.
pub use how_far::{PlanError, Pulse, SharedPulse};
pub use src::managed::{
    ColorInfo, ColorPrimaries, ColorRange, ContentLightLevel, CpuLevel, DecodeFrameType, Decoder,
    Error, Frame, InloopFilters, MasteringDisplay, MatrixCoefficients, Packet, PixelLayout,
    PlaneView8, PlaneView16, Planes, Planes8, Planes16, RawColorInfo, ReceiveStatus, Result,
    SendStatus, Settings, Strictness, TransferCharacteristics, enabled_features,
};

/// Test, benchmark and measurement hooks. NOT part of the supported API: no stability promise,
/// hidden from the documentation, and free to change or disappear in any release. It exists
/// because this repository's own integration tests, examples and benches live outside the crate.
#[doc(hidden)]
pub mod __internal {
    /// Per-kernel SIMD ablation switch and activity counters.
    pub use crate::src::ablate;
    /// Whether this build was compiled with the `untracked` feature.
    pub use crate::src::managed::is_untracked;

    /// x86 dispatch-tier census (`__probe_x86tier`).
    #[cfg(feature = "__probe_x86tier")]
    pub use crate::src::cpu::tier_census;
    /// Per-worker task timing (`__probe_tasktime`).
    #[cfg(feature = "__probe_tasktime")]
    pub use crate::src::probe_tasktime;
    /// Induced worker panic for the recovery test (`__test_induce_worker_panic`).
    #[cfg(feature = "__test_induce_worker_panic")]
    pub use crate::src::thread_task::TEST_INDUCE_WORKER_PANIC;

    /// Picture-extent budget constants (`__probe_sites`).
    #[cfg(feature = "__probe_sites")]
    pub mod picture {
        pub use crate::include::dav1d::picture::{
            TILE_THREADED_PIC_EXTENT_MAX_BYTES, extent_budget, pic_extent_ceiling_const,
        };
    }

    /// The dav1d-shaped C API as Rust items (`c-ffi`). C callers use the exported `dav1d_*`
    /// symbols; this module is only for in-repository Rust tests.
    #[cfg(use_c_ffi)]
    pub mod ffi {
        pub use crate::include::dav1d::common::Dav1dDataProps;
        pub use crate::include::dav1d::data::Dav1dData;
        pub use crate::include::dav1d::dav1d::{Dav1dContext, Dav1dEventFlags, Dav1dSettings};
        pub use crate::include::dav1d::headers::Dav1dSequenceHeader;
        pub use crate::include::dav1d::picture::Dav1dPicture;
        pub use crate::src::dav1d_api::*;
    }
}
