#![forbid(unsafe_code)]
#![deny(clippy::all)]

fn main() {
    // Tango benchmarks need -rdynamic so the exported binary can dlopen itself.
    // Guard on benches/ existing so `cargo package` (which excludes benches/)
    // doesn't error on an unknown cargo:rustc-link-arg-benches directive.
    if std::path::Path::new(&std::env::var("CARGO_MANIFEST_DIR").unwrap())
        .join("benches")
        .exists()
    {
        println!("cargo:rustc-link-arg-benches=-rdynamic");
    }

    // Register custom cfg flags so the compiler doesn't warn about them.
    // Effective feature flags below are suppressed whenever `forbid-unsafe` is
    // enabled, ensuring `forbid-unsafe` overrides all unsafe/ASM/untracked
    // features even under Cargo feature unification or `--all-features`.
    println!("cargo::rustc-check-cfg=cfg(use_asm)");
    println!("cargo::rustc-check-cfg=cfg(use_partial_asm)");
    println!("cargo::rustc-check-cfg=cfg(use_c_ffi)");
    println!("cargo::rustc-check-cfg=cfg(use_untracked)");
    println!("cargo::rustc-check-cfg=cfg(use_asm_arm64_dotprod)");
    println!("cargo::rustc-check-cfg=cfg(use_asm_arm64_i8mm)");
    println!("cargo::rustc-check-cfg=cfg(use_asm_arm64_sve2)");
    println!("cargo::rustc-check-cfg=cfg(asm_msac)");
    println!("cargo::rustc-check-cfg=cfg(asm_loopfilter)");
    println!("cargo::rustc-check-cfg=cfg(asm_fn_ptrs)");

    // Opt-in cfgs for the modern-ARM MC kernels (R1). OFF by default: the
    // DotProd (`vdotq_s32`) and I8MM (`vusdotq_s32`/`vusmmlaq_s32`) compute
    // intrinsics are still nightly-only unstable library features
    // (rust-lang/rust#117224, #117223) and cannot be used on the project's
    // pinned stable toolchain under `#![forbid(unsafe_code)]`. Set
    // `RUSTFLAGS="--cfg rav1d_arm_dotprod"` (and add the required
    // `#![feature(stdarch_neon_dotprod)]` on a nightly build) once the
    // intrinsics stabilize, to activate the higher-tier dispatch.
    println!("cargo::rustc-check-cfg=cfg(rav1d_arm_dotprod)");
    println!("cargo::rustc-check-cfg=cfg(rav1d_arm_i8mm)");

    if !cfg!(feature = "forbid-unsafe") {
        if cfg!(feature = "asm") {
            println!("cargo:rustc-cfg=use_asm");
        }
        if cfg!(feature = "partial_asm") {
            println!("cargo:rustc-cfg=use_partial_asm");
        }
        if cfg!(feature = "c-ffi") {
            println!("cargo:rustc-cfg=use_c_ffi");
        }
        if cfg!(feature = "untracked") {
            println!("cargo:rustc-cfg=use_untracked");
        }
        if cfg!(feature = "asm_arm64_dotprod") {
            println!("cargo:rustc-cfg=use_asm_arm64_dotprod");
        }
        if cfg!(feature = "asm_arm64_i8mm") {
            println!("cargo:rustc-cfg=use_asm_arm64_i8mm");
        }
        if cfg!(feature = "asm_arm64_sve2") {
            println!("cargo:rustc-cfg=use_asm_arm64_sve2");
        }

        // Emit cfg aliases so individual modules can use simple `#[cfg(asm_msac)]` etc.
        // instead of `#[cfg(any(use_asm, use_partial_asm))]` at many sites.
        //
        // asm_msac / asm_loopfilter: module-level aliases for msac.rs and loopfilter.rs
        // asm_fn_ptrs: enables fn-ptr dispatch infrastructure (wrap_fn_ptr, FFISafe, bd_fn,
        //              Pixels trait, WithOffset methods) — needed by any feature that links ASM
        if cfg!(feature = "asm") || cfg!(feature = "partial_asm") {
            println!("cargo:rustc-cfg=asm_msac");
            println!("cargo:rustc-cfg=asm_loopfilter");
            println!("cargo:rustc-cfg=asm_fn_ptrs");
        }
    }
}
