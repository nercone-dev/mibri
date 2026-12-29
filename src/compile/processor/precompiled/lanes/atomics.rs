//! Numbers that several threads change at once.

use super::{Lanes, Mask, Memory};
use std::array::from_fn;
use std::sync::atomic::*;

impl Memory {
    /// Changes one element at once, and gives what it was.
    ///
    /// # Safety
    ///
    /// As for [`write_if`](Self::write_if).
    #[inline(always)]
    pub unsafe fn atomic_if<T: Default>(is_inside: bool, place: *mut u8, value: T, f: unsafe fn(*mut T, T) -> T) -> T {
        // SAFETY: the caller vouches for the place.
        if is_inside { unsafe { f(place.cast(), value) } } else { T::default() }
    }

    /// The same for the lanes of a mask, one after the other. The others get zero.
    ///
    /// # Safety
    ///
    /// As for [`write_if`](Self::write_if), in the lanes of the mask.
    #[inline(always)]
    pub unsafe fn atomic_each<T: Copy + Default, const N: usize>(
        mask: Mask<N>,
        places: Lanes<*mut u8, N>,
        value: Lanes<T, N>,
        f: unsafe fn(*mut T, T) -> T,
    ) -> Lanes<T, N> {
        // SAFETY: the caller vouches for the places.
        mask.zip3(places, value, |mask, place, value| unsafe { Self::atomic_if(mask != 0, place, value, f) })
    }

    /// Reads the bits of a number that other threads may add to.
    ///
    /// # Safety
    ///
    /// The place is aligned, and other threads change it with atomic operations only.
    #[inline(always)]
    pub unsafe fn seen(place: *mut u32) -> u32 {
        // SAFETY: the caller vouches for the place.
        unsafe { AtomicU32::from_ptr(place) }.load(Ordering::Relaxed)
    }

    /// Adds to an `f32`, given as its bits, and gives those from before. `seen` is what the place
    /// held a moment ago, which mostly is still there.
    ///
    /// # Safety
    ///
    /// As for [`seen`](Self::seen).
    #[inline]
    pub unsafe fn add_float(place: *mut u32, value: u32, mut seen: u32) -> u32 {
        // SAFETY: the caller vouches for the place.
        let place = unsafe { AtomicU32::from_ptr(place) };
        loop {
            let sum = (f32::from_bits(seen) + f32::from_bits(value)).to_bits();
            match place.compare_exchange_weak(seen, sum, Ordering::SeqCst, Ordering::SeqCst) {
                Ok(before) => return before,
                Err(now) => seen = now,
            }
        }
    }

    /// The same for the lanes of a mask. The others get zero.
    ///
    /// # Safety
    ///
    /// As for [`seen`](Self::seen), in the lanes of the mask.
    #[inline(always)]
    pub unsafe fn add_floats<const N: usize>(
        mask: Mask<N>,
        places: Lanes<*mut u8, N>,
        value: Lanes<u32, N>,
    ) -> Lanes<u32, N> {
        // All are read first: a processor waits for several places at once, but for none while it
        // changes another one.
        // SAFETY: the caller vouches for the places.
        let seen = mask.zip(places, |mask, place| if mask != 0 { unsafe { Self::seen(place.cast()) } } else { 0 });
        Lanes(from_fn(|lane| {
            if mask.0[lane] == 0 {
                return 0;
            }
            // SAFETY: as above.
            unsafe { Self::add_float(places.0[lane].cast(), value.0[lane], seen.0[lane]) }
        }))
    }

    /// Exchanges what equals `expected` in the lanes of a mask.
    ///
    /// # Safety
    ///
    /// As for [`atomic_each`](Self::atomic_each).
    #[inline(always)]
    pub unsafe fn exchange_each<T: Atomic, const N: usize>(
        mask: Mask<N>,
        places: Lanes<*mut u8, N>,
        expected: Lanes<T, N>,
        value: Lanes<T, N>,
    ) -> Lanes<T, N> {
        Lanes(from_fn(|lane| {
            if mask.0[lane] == 0 {
                return T::default();
            }
            // SAFETY: the caller vouches for the places.
            unsafe { T::compare_exchange(places.0[lane].cast(), expected.0[lane], value.0[lane]) }
        }))
    }
}

/// A number that all threads can change at once. The functions give what it
/// was before.
///
/// # Safety
///
/// Every function changes nothing but the number.
#[allow(clippy::missing_safety_doc)]
pub unsafe trait Atomic: Copy + Default {
    // All of them need a place where such a number is, at a multiple of its size.
    unsafe fn load(place: *mut Self, value: Self) -> Self;
    unsafe fn store(place: *mut Self, value: Self) -> Self;
    unsafe fn add(place: *mut Self, value: Self) -> Self;
    unsafe fn sub(place: *mut Self, value: Self) -> Self;
    unsafe fn min(place: *mut Self, value: Self) -> Self;
    unsafe fn max(place: *mut Self, value: Self) -> Self;
    unsafe fn and(place: *mut Self, value: Self) -> Self;
    unsafe fn or(place: *mut Self, value: Self) -> Self;
    unsafe fn xor(place: *mut Self, value: Self) -> Self;
    unsafe fn exchange(place: *mut Self, value: Self) -> Self;
    unsafe fn compare_exchange(place: *mut Self, expected: Self, value: Self) -> Self;
}

macro_rules! atomics {
    ($($(#[$condition:meta])* $type:ty, $atomic:ident;)*) => {
        $(
            // SAFETY: these are the operations of the standard library.
            $(#[$condition])*
            unsafe impl Atomic for $type {
                #[inline(always)]
                unsafe fn load(place: *mut Self, _value: Self) -> Self {
                    // SAFETY: the caller vouches for the place, as below.
                    unsafe { $atomic::from_ptr(place) }.load(Ordering::SeqCst)
                }

                #[inline(always)]
                unsafe fn store(place: *mut Self, value: Self) -> Self {
                    // SAFETY: as above.
                    unsafe { $atomic::from_ptr(place) }.store(value, Ordering::SeqCst);
                    value
                }

                atomics!(@change $atomic, add fetch_add, sub fetch_sub, min fetch_min, max fetch_max,
                    and fetch_and, or fetch_or, xor fetch_xor, exchange swap);

                #[inline(always)]
                unsafe fn compare_exchange(place: *mut Self, expected: Self, value: Self) -> Self {
                    // SAFETY: as above.
                    let place = unsafe { $atomic::from_ptr(place) };
                    let order = Ordering::SeqCst;
                    place.compare_exchange(expected, value, order, order).unwrap_or_else(|old| old)
                }
            }
        )*
    };
    (@change $atomic:ident, $($name:ident $function:ident),*) => {
        $(
            #[inline(always)]
            unsafe fn $name(place: *mut Self, value: Self) -> Self {
                // SAFETY: as above.
                unsafe { $atomic::from_ptr(place) }.$function(value, Ordering::SeqCst)
            }
        )*
    };
}

atomics! {
    i32, AtomicI32;
    u32, AtomicU32;
    #[cfg(target_has_atomic = "64")] i64, AtomicI64;
    #[cfg(target_has_atomic = "64")] u64, AtomicU64;
}
