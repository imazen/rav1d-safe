//! Aligned newtypes and aligned Vec for SIMD-friendly data layout.
//!
//! Self-contained `#[repr(C)]` alignment wrappers (`Aligned<A, T>`,
//! `Align{4,8,16,32,64}<T>`) and an in-crate 64-byte-aligned heap buffer
//! (`AlignedVec64<T>`) that integrate with [`DisjointMut`](crate::DisjointMut)
//! via [`ExternalAsMutPtr`] and [`Resizable`].

use crate::ExternalAsMutPtr;
use crate::Resizable;
use crate::TryResizable;
use crate::aligned_buf::AlignedBuf;
use core::fmt;
use core::ops::{Deref, DerefMut};

// =============================================================================
// ArrayDefault — workaround for Default not covering [T; N>32]
// =============================================================================

/// [`Default`] isn't `impl`emented for all arrays `[T; N]`
/// because they were implemented before `const` generics
/// and thus only for low values of `N`.
pub trait ArrayDefault {
    fn default() -> Self;
}

impl<T: ArrayDefault + Copy, const N: usize> ArrayDefault for [T; N] {
    fn default() -> Self {
        [T::default(); N]
    }
}

impl<T> ArrayDefault for Option<T> {
    fn default() -> Self {
        None
    }
}

macro_rules! impl_ArrayDefault {
    ($T:ty) => {
        impl ArrayDefault for $T {
            fn default() -> Self {
                <Self as Default>::default()
            }
        }
    };
}

impl_ArrayDefault!(u8);
impl_ArrayDefault!(i8);
impl_ArrayDefault!(i16);
impl_ArrayDefault!(i32);
impl_ArrayDefault!(u16);

// =============================================================================
// Alignment markers and Aligned<A, T> wrapper
// =============================================================================

/// 4-byte alignment marker.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(align(4))]
pub struct A4;

/// 8-byte alignment marker.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(align(8))]
pub struct A8;

/// 16-byte alignment marker.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(align(16))]
pub struct A16;

/// 32-byte alignment marker.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(align(32))]
pub struct A32;

/// 64-byte alignment marker.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(align(64))]
pub struct A64;

/// A wrapper enforcing at least `align_of::<A>()` alignment on `T`.
///
/// `#[repr(C)]` with a zero-sized `[A; 0]` prefix ensures the wrapper has
/// alignment `max(align_of::<A>(), align_of::<T>())` and that `value` starts at
/// byte offset `0`.
#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(C)]
pub struct Aligned<A, T: ?Sized> {
    _align: [A; 0],
    value: T,
}

impl<A, T> Aligned<A, T> {
    /// Wrap `value` with alignment at least `align_of::<A>()`.
    #[inline(always)]
    pub const fn new(value: T) -> Self {
        Self { _align: [], value }
    }

    /// Consume the wrapper and return the inner value.
    #[inline(always)]
    pub fn into_inner(self) -> T {
        self.value
    }
}

impl<A, T: ?Sized> Aligned<A, T> {
    /// Borrow the inner value in `const` or runtime contexts.
    #[inline(always)]
    pub const fn inner(&self) -> &T {
        &self.value
    }

    /// Mutably borrow the inner value in `const` or runtime contexts.
    #[inline(always)]
    pub const fn inner_mut(&mut self) -> &mut T {
        &mut self.value
    }
}

impl<A, T: ?Sized> Deref for Aligned<A, T> {
    type Target = T;

    #[inline(always)]
    fn deref(&self) -> &T {
        &self.value
    }
}

impl<A, T: ?Sized> DerefMut for Aligned<A, T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut T {
        &mut self.value
    }
}

impl<A, T: ?Sized> AsRef<T> for Aligned<A, T> {
    #[inline(always)]
    fn as_ref(&self) -> &T {
        &self.value
    }
}

impl<A, T: ?Sized> AsMut<T> for Aligned<A, T> {
    #[inline(always)]
    fn as_mut(&mut self) -> &mut T {
        &mut self.value
    }
}

impl<A, T: ?Sized + fmt::Debug> fmt::Debug for Aligned<A, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.value.fmt(f)
    }
}

/// Const-compatible accessor for the inner value of an [`Aligned`] wrapper.
#[inline(always)]
pub const fn aligned_inner<A, T: ?Sized>(aligned: &Aligned<A, T>) -> &T {
    &aligned.value
}

/// 4-byte aligned wrapper.
pub type Align4<T> = Aligned<A4, T>;
/// 8-byte aligned wrapper.
pub type Align8<T> = Aligned<A8, T>;
/// 16-byte aligned wrapper.
pub type Align16<T> = Aligned<A16, T>;
/// 32-byte aligned wrapper.
pub type Align32<T> = Aligned<A32, T>;
/// 64-byte aligned wrapper.
pub type Align64<T> = Aligned<A64, T>;

/// SAFETY: `Aligned<A, [V; N]>` is `#[repr(C)]` with `[A; 0]` at offset 0 and
/// `value: [V; N]` at offset 0. `addr_of_mut!((*ptr).value)` stays strictly in
/// raw-pointer provenance without creating `&Aligned<A, [V; N]>`, avoiding the
/// Stacked Borrows SharedReadOnly retag over inline elements when concurrent
/// mutable guards exist.
unsafe impl<A, V: crate::PlainData, const N: usize> ExternalAsMutPtr for Aligned<A, [V; N]> {
    type Target = V;

    unsafe fn as_mut_ptr(ptr: *mut Self) -> *mut V {
        // SAFETY: caller guarantees `ptr` points to a live `Aligned<A, [V; N]>`.
        unsafe { core::ptr::addr_of_mut!((*ptr).value).cast::<V>() }
    }

    unsafe fn as_mut_slice(ptr: *mut Self) -> *mut [V] {
        // SAFETY: caller guarantees `ptr` points to a live `Aligned<A, [V; N]>`.
        let base = unsafe { core::ptr::addr_of_mut!((*ptr).value).cast::<V>() };
        core::ptr::slice_from_raw_parts_mut(base, N)
    }

    fn len(&self) -> usize {
        N
    }
}

// ArrayDefault for Aligned — allows Default to work for arrays with N > 32.
impl<A, T: ArrayDefault> ArrayDefault for Aligned<A, T> {
    fn default() -> Self {
        Aligned::new(T::default())
    }
}

// =============================================================================
// AlignedVec wrappers — thin newtypes around the in-crate `AlignedBuf`
// =============================================================================

/// A heap-allocated, 64-byte-aligned buffer.
///
/// Wraps an in-crate 64-byte-aligned buffer with a [`Default`] impl and
/// [`ExternalAsMutPtr`] integration for [`DisjointMut`](crate::DisjointMut).
pub struct AlignedVec64<T>(AlignedBuf<T, 64>);

impl<T> AlignedVec64<T> {
    /// Create a new empty aligned vector.
    pub fn new() -> Self {
        Self(AlignedBuf::new())
    }

    /// Resize the buffer, filling new elements with `value`.
    pub fn resize(&mut self, new_len: usize, value: T)
    where
        T: Clone,
    {
        self.0.resize(new_len, value);
    }
}

impl<T> Default for AlignedVec64<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Deref for AlignedVec64<T> {
    type Target = [T];
    #[inline(always)]
    fn deref(&self) -> &[T] {
        self.0.as_slice()
    }
}

impl<T> DerefMut for AlignedVec64<T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [T] {
        self.0.as_mut_slice()
    }
}

impl<T> AsRef<[T]> for AlignedVec64<T> {
    fn as_ref(&self) -> &[T] {
        self.0.as_slice()
    }
}

impl<T> AsMut<[T]> for AlignedVec64<T> {
    fn as_mut(&mut self) -> &mut [T] {
        self.0.as_mut_slice()
    }
}

impl<T: Clone> Resizable for AlignedVec64<T> {
    type Value = T;
    fn resize(&mut self, new_len: usize, value: T) {
        self.0.resize(new_len, value);
    }
}

impl<T: Clone> TryResizable for AlignedVec64<T> {
    type Value = T;
    fn try_resize(
        &mut self,
        new_len: usize,
        value: T,
    ) -> Result<(), alloc::collections::TryReserveError> {
        if new_len > self.0.len() {
            self.0.try_reserve(new_len - self.0.len())?;
        }
        self.0.resize(new_len, value);
        Ok(())
    }
}

/// SAFETY: We only create `&AlignedBuf` (SharedReadOnly), never `&mut AlignedBuf`.
/// `as_ptr()` takes `&self` and returns `*const T`, which we cast to `*mut T`.
/// This avoids the Stacked Borrows hazard of creating `&mut AlignedBuf` through
/// `as_mut_ptr(&mut self)`, which would issue a Unique retag over the heap data.
unsafe impl<T: crate::PlainData> ExternalAsMutPtr for AlignedVec64<T> {
    type Target = T;

    unsafe fn as_mut_ptr(ptr: *mut Self) -> *mut T {
        // SAFETY: Only creates &Self (SharedReadOnly).
        let shared_ref = unsafe { &*ptr };
        shared_ref.0.as_ptr().cast_mut()
    }

    unsafe fn as_mut_slice(ptr: *mut Self) -> *mut [T] {
        // SAFETY: Only creates &Self (SharedReadOnly). Heap data is a
        // separate allocation, so SharedReadOnly doesn't cover it.
        let shared_ref = unsafe { &*ptr };
        core::ptr::slice_from_raw_parts_mut(shared_ref.0.as_ptr().cast_mut(), shared_ref.0.len())
    }

    fn len(&self) -> usize {
        self.0.len()
    }
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DisjointMut;

    #[test]
    fn align_type_alias_layout() {
        assert_eq!(core::mem::align_of::<Align4<[u8; 3]>>(), 4);
        assert_eq!(core::mem::align_of::<Align8<[u8; 3]>>(), 8);
        assert_eq!(core::mem::align_of::<Align16<[u8; 3]>>(), 16);
        assert_eq!(core::mem::align_of::<Align32<[u8; 3]>>(), 32);
        assert_eq!(core::mem::align_of::<Align64<[u8; 3]>>(), 64);
        assert_eq!(core::mem::offset_of!(Align4<[u8; 3]>, value), 0);
        assert_eq!(core::mem::offset_of!(Align64<[u8; 3]>, value), 0);
    }

    #[test]
    fn align_constructor_and_deref() {
        let x: Align16<[u16; 4]> = Aligned::new([1u16, 2, 3, 4]);
        assert_eq!(x[2], 3);
        assert_eq!(aligned_inner(&x)[2], 3);

        let mut y: Align32<[u8; 8]> = Aligned::new([0u8; 8]);
        y[5] = 42;
        assert_eq!(y[5], 42);
    }

    #[test]
    fn align_copy() {
        let x: Align16<[u8; 3]> = Aligned::new([1u8, 2, 3]);
        let y = x;
        let _ = x; // still valid (Copy)
        assert_eq!(y[0], 1);
    }

    #[test]
    fn align_array_default() {
        // Small array (N <= 32) — uses standard Default
        let x: Align16<[u16; 4]> = ArrayDefault::default();
        assert_eq!(x[0], 0);

        // Large array (N > 32) — uses ArrayDefault
        let y: Align8<[[u16; 4]; 41]> = ArrayDefault::default();
        assert_eq!(y[40][3], 0);
    }

    #[test]
    fn align_in_repr_c_struct() {
        #[repr(C)]
        struct Foo {
            a: Align4<[u16; 2]>,
            b: Align16<[u8; 32]>,
        }

        let f = Foo {
            a: Aligned::new([100u16, 200]),
            b: Aligned::new([0u8; 32]),
        };
        assert_eq!(f.a[1], 200);
    }

    #[test]
    fn align_disjoint_mut() {
        let dm = DisjointMut::new(Aligned::<A16, _>::new([0u8; 64]));
        dm.index_mut(0..32).fill(1);
        dm.index_mut(32..64).fill(2);
        assert!(dm.index(0..32).iter().all(|&x| x == 1));
        assert!(dm.index(32..64).iter().all(|&x| x == 2));
    }

    #[test]
    fn aligned_vec64_basic() {
        let mut v = AlignedVec64::<u8>::new();
        assert_eq!(v.len(), 0);
        v.0.resize(100, 0u8);
        assert_eq!(v.len(), 100);
        v[50] = 42;
        assert_eq!(v[50], 42);
    }

    #[test]
    fn aligned_vec64_default() {
        let v: AlignedVec64<u8> = Default::default();
        assert_eq!(v.len(), 0);
    }

    #[test]
    fn aligned_vec64_disjoint_mut() {
        let mut v = AlignedVec64::<u8>::new();
        v.0.resize(100, 0u8);
        let dm = DisjointMut::new(v);

        dm.index_mut(0..50).fill(1);
        dm.index_mut(50..100).fill(2);

        assert!(dm.index(0..50).iter().all(|&x| x == 1));
        assert!(dm.index(50..100).iter().all(|&x| x == 2));
    }

    #[test]
    fn aligned_vec64_resizable() {
        let v = AlignedVec64::<u8>::new();
        let mut dm = DisjointMut::new(v);
        dm.resize(64, 0xFFu8);
        assert_eq!(dm.index(0..64).len(), 64);
        assert!(dm.index(0..64).iter().all(|&x| x == 0xFF));
    }

    #[test]
    fn aligned_inner_matches_deref() {
        let x: Align64<[u8; 4]> = Aligned::new([1, 2, 3, 4]);
        assert_eq!(aligned_inner(&x), &*x);
        assert_eq!(aligned_inner(&x).as_ptr(), x.as_ptr());
    }
}
