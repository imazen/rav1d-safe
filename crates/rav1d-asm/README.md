# rav1d-asm

Internal hand-written x86 (NASM) and ARM/AArch64 (`.S`) assembly backend for
[`rav1d-safe`](https://crates.io/crates/rav1d-safe).

This crate is activated optionally by `rav1d-safe`'s `asm` and `partial_asm`
features so default Pure safe-Rust builds of `rav1d-safe` have zero `cc` or
`nasm-rs` build dependencies. Enabling `forbid-unsafe` overrides `asm` and
`partial_asm` so zero assembly is compiled or linked even under Cargo feature
unification. It exposes no public runtime API and is not intended for direct
standalone use.

## License

BSD-2-Clause (see [`COPYING`](COPYING)). `src/ext/x86/x86inc.asm` is ISC-licensed.
