//! Internal hand-written x86 (NASM) and ARM/AArch64 (`.S`) assembly backend
//! for `rav1d-safe`.
//!
//! This crate exists so `rav1d-safe` can keep `cc` and `nasm-rs` strictly
//! optional behind its `asm` and `partial_asm` features without forcing Pure
//! safe-Rust consumers to pull build-time C/NASM toolchains into `Cargo.lock`.
//!
//! It is not intended for direct standalone use.

#![no_std]
#![forbid(unsafe_code)]

/// Raw contents of `src/arm/asm-offsets.h` for compile-time struct offset
/// assertions in `rav1d-safe`.
#[cfg(feature = "__internals")]
#[doc(hidden)]
pub const ARM_ASM_OFFSETS_HEADER: &[u8] = include_bytes!("arm/asm-offsets.h");
