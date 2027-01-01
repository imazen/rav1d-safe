#![forbid(unsafe_code)]
use core::num::NonZeroU32;
use std::sync::atomic::{
    AtomicBool, AtomicI8, AtomicI16, AtomicI32, AtomicU8, AtomicU16, AtomicU32, AtomicU64, Ordering,
};

/// Backing `std::sync::atomic` primitive for [`Atomic`].
pub trait AtomicStorage {
    type Repr: Copy;
    fn new(v: Self::Repr) -> Self;
    fn load(&self, order: Ordering) -> Self::Repr;
    fn store(&self, v: Self::Repr, order: Ordering);
    fn compare_exchange(
        &self,
        current: Self::Repr,
        new: Self::Repr,
        success: Ordering,
        failure: Ordering,
    ) -> Result<Self::Repr, Self::Repr>;
}

macro_rules! impl_atomic_storage {
    ($($atomic:ty => $repr:ty),* $(,)?) => {
        $(
            impl AtomicStorage for $atomic {
                type Repr = $repr;

                #[inline]
                fn new(v: Self::Repr) -> Self {
                    Self::new(v)
                }

                #[inline]
                fn load(&self, order: Ordering) -> Self::Repr {
                    Self::load(self, order)
                }

                #[inline]
                fn store(&self, v: Self::Repr, order: Ordering) {
                    Self::store(self, v, order);
                }

                #[inline]
                fn compare_exchange(
                    &self,
                    current: Self::Repr,
                    new: Self::Repr,
                    success: Ordering,
                    failure: Ordering,
                ) -> Result<Self::Repr, Self::Repr> {
                    Self::compare_exchange(self, current, new, success, failure)
                }
            }
        )*
    };
}

impl_atomic_storage!(
    AtomicBool => bool,
    AtomicU8 => u8,
    AtomicI8 => i8,
    AtomicU16 => u16,
    AtomicI16 => i16,
    AtomicU32 => u32,
    AtomicI32 => i32,
    AtomicU64 => u64,
);

/// Type that can be stored atomically in [`Atomic`] / [`RelaxedAtomic`].
pub trait Atom: Sized {
    type Repr: Copy;
    type Storage: AtomicStorage<Repr = Self::Repr>;

    fn pack(self) -> Self::Repr;
    fn unpack(src: Self::Repr) -> Self;
}

macro_rules! impl_identity_atom {
    ($($ty:ty => $atomic:ty),* $(,)?) => {
        $(
            impl Atom for $ty {
                type Repr = $ty;
                type Storage = $atomic;

                #[inline]
                fn pack(self) -> Self::Repr {
                    self
                }

                #[inline]
                fn unpack(src: Self::Repr) -> Self {
                    src
                }
            }
        )*
    };
}

impl_identity_atom!(
    bool => AtomicBool,
    u8 => AtomicU8,
    i8 => AtomicI8,
    u16 => AtomicU16,
    i16 => AtomicI16,
    u32 => AtomicU32,
    i32 => AtomicI32,
);

impl Atom for Option<NonZeroU32> {
    type Repr = u32;
    type Storage = AtomicU32;

    #[inline]
    fn pack(self) -> u32 {
        self.map_or(0, NonZeroU32::get)
    }

    #[inline]
    fn unpack(src: u32) -> Self {
        NonZeroU32::new(src)
    }
}

impl Atom for [i8; 4] {
    type Repr = u32;
    type Storage = AtomicU32;

    #[inline]
    fn pack(self) -> u32 {
        u32::from_ne_bytes(self.map(|b| b as u8))
    }

    #[inline]
    fn unpack(src: u32) -> Self {
        src.to_ne_bytes().map(|b| b as i8)
    }
}

impl Atom for [i16; 4] {
    type Repr = u64;
    type Storage = AtomicU64;

    #[inline]
    fn pack(self) -> u64 {
        let [a, b, c, d] = self.map(i16::to_ne_bytes);
        u64::from_ne_bytes([a[0], a[1], b[0], b[1], c[0], c[1], d[0], d[1]])
    }

    #[inline]
    fn unpack(src: u64) -> Self {
        let [a0, a1, b0, b1, c0, c1, d0, d1] = src.to_ne_bytes();
        [
            i16::from_ne_bytes([a0, a1]),
            i16::from_ne_bytes([b0, b1]),
            i16::from_ne_bytes([c0, c1]),
            i16::from_ne_bytes([d0, d1]),
        ]
    }
}

/// Generic atomic wrapper backed by `std::sync::atomic::Atomic*`.
pub struct Atomic<T: Atom> {
    inner: T::Storage,
}

impl<T: Atom + Default> Default for Atomic<T> {
    #[inline]
    fn default() -> Self {
        Self::new(T::default())
    }
}

impl<T: Atom> Atomic<T> {
    #[inline]
    pub fn new(value: T) -> Self {
        Self {
            inner: T::Storage::new(value.pack()),
        }
    }

    #[inline]
    pub fn load(&self, order: Ordering) -> T {
        T::unpack(self.inner.load(order))
    }

    #[inline]
    pub fn store(&self, value: T, order: Ordering) {
        self.inner.store(value.pack(), order);
    }

    #[inline]
    pub fn compare_exchange(
        &self,
        current: T,
        new: T,
        success: Ordering,
        failure: Ordering,
    ) -> Result<T, T> {
        self.inner
            .compare_exchange(current.pack(), new.pack(), success, failure)
            .map(T::unpack)
            .map_err(T::unpack)
    }
}

/// A [`Atomic`] type that can only be accessed
/// through [`Ordering::Relaxed`] loads and stores,
/// which are essentially normal loads and stores.
///
/// This prevents the usage of methods like [`AtomicU8::fetch_or`]
/// that compile down to contended `lock *` instructions
/// even with [`Ordering::Relaxed`].
///
/// [`AtomicU8::fetch_or`]: std::sync::atomic::AtomicU8::fetch_or
pub struct RelaxedAtomic<T: Atom> {
    inner: Atomic<T>,
}

impl<T: Atom + Default> Default for RelaxedAtomic<T> {
    #[inline]
    fn default() -> Self {
        Self::new(T::default())
    }
}

impl<T: Atom> RelaxedAtomic<T> {
    #[inline]
    pub fn new(value: T) -> Self {
        Self {
            inner: Atomic::new(value),
        }
    }

    #[inline]
    pub fn get(&self) -> T {
        self.inner.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn set(&self, value: T) {
        self.inner.store(value, Ordering::Relaxed);
    }

    #[inline]
    pub fn update(&self, f: impl Fn(T) -> T) {
        self.set(f(self.get()));
    }
}

impl<T: Atom + Copy> RelaxedAtomic<T> {
    #[inline]
    pub fn get_update(&self, f: impl Fn(T) -> T) -> T {
        let old = self.get();
        self.set(f(old));
        old
    }
}

impl<T: Atom> Clone for RelaxedAtomic<T> {
    #[inline]
    fn clone(&self) -> Self {
        Self::new(self.get())
    }
}

impl<T: Atom> From<T> for RelaxedAtomic<T> {
    #[inline]
    fn from(value: T) -> Self {
        Self::new(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_unpack_roundtrips_all_composite_atoms() {
        let a_opt = Atomic::new(Option::<NonZeroU32>::None);
        assert_eq!(a_opt.load(Ordering::SeqCst), None);
        let nz = NonZeroU32::new(42).unwrap();
        assert_eq!(
            a_opt.compare_exchange(None, Some(nz), Ordering::SeqCst, Ordering::SeqCst),
            Ok(None)
        );
        assert_eq!(a_opt.load(Ordering::SeqCst), Some(nz));

        let r_i8 = RelaxedAtomic::new([-128i8, -1, 0, 127]);
        assert_eq!(r_i8.get(), [-128, -1, 0, 127]);
        r_i8.set([1, -2, 3, -4]);
        assert_eq!(r_i8.get(), [1, -2, 3, -4]);

        let r_i16 = RelaxedAtomic::new([i16::MIN, -1, 0, i16::MAX]);
        assert_eq!(r_i16.get(), [i16::MIN, -1, 0, i16::MAX]);
        let prev = r_i16.get_update(|[a, b, c, d]| [d, c, b, a]);
        assert_eq!(prev, [i16::MIN, -1, 0, i16::MAX]);
        assert_eq!(r_i16.get(), [i16::MAX, 0, -1, i16::MIN]);
    }
}
