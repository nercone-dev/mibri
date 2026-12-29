//! What the source of precompiled kernels is made of: [`Lanes`], a value of a whole subgroup, and
//! how lanes reach [`Memory`].
//!
//! The source has all of this in scope and calls it by these names. Everything is inlined into the
//! kernel, whose compiler turns the loops over lanes into vectors.

mod atomics;
mod memory;
mod tiles;

#[cfg(target_arch = "x86_64")]
pub use super::vectors::AVX2;
pub use super::vectors::{FloatRows, IntegerRows, NumberRows, Usual, Vectors};
pub use crate::compile::processor::Frame;
pub use crate::compile::processor::scalar::{
    Anywhere, Convert, Element, Flag, Float, Half, Integer, Number, Reinterpret, Word,
};
pub use crate::ir::{Scalar, Tile, TileShape, TileUse};
pub use atomics::Atomic;
pub use memory::Memory;
use std::array::from_fn;
pub use tiles::Tiles;

/// One value for each lane.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(transparent)]
pub struct Lanes<T, const N: usize>(pub [T; N]);

/// The lanes for which something is true: they have all bits set, and the others none.
pub type Mask<const N: usize> = Lanes<u32, N>;

impl<T: Default, const N: usize> Default for Lanes<T, N> {
    #[inline(always)]
    fn default() -> Self {
        Self(from_fn(|_| T::default()))
    }
}

impl<T: Copy, const N: usize> Lanes<T, N> {
    /// (Not `[value; N]`, whose loop becomes a call of the system's library on
    /// Apple's systems.)
    #[inline(always)]
    pub fn splat(value: T) -> Self {
        Self(from_fn(|_| value))
    }

    #[inline(always)]
    pub fn map<R>(self, f: impl Fn(T) -> R) -> Lanes<R, N> {
        Lanes(from_fn(|lane| f(self.0[lane])))
    }

    #[inline(always)]
    pub fn zip<B: Copy, R>(self, b: Lanes<B, N>, f: impl Fn(T, B) -> R) -> Lanes<R, N> {
        Lanes(from_fn(|lane| f(self.0[lane], b.0[lane])))
    }

    #[inline(always)]
    pub fn zip3<B: Copy, C: Copy, R>(self, b: Lanes<B, N>, c: Lanes<C, N>, f: impl Fn(T, B, C) -> R) -> Lanes<R, N> {
        Lanes(from_fn(|lane| f(self.0[lane], b.0[lane], c.0[lane])))
    }

    #[inline(always)]
    pub fn compare(self, b: Self, f: impl Fn(T, T) -> bool) -> Mask<N> {
        self.zip(b, |a, b| if f(a, b) { !0 } else { 0 })
    }

    /// The value of one lane, whose number wraps.
    #[inline(always)]
    pub fn lane(self, lane: u32) -> T {
        self.0[lane as usize % N]
    }

    /// The same bits as another type of the same size.
    #[inline(always)]
    pub fn reinterpret<R: Copy>(self) -> Lanes<R, N>
    where
        T: Reinterpret<R>,
    {
        const { assert!(size_of::<T>() == size_of::<R>()) };
        // SAFETY: both are rows of numbers of one size, for which any bits are
        // right, as `Reinterpret` says.
        unsafe { std::mem::transmute_copy(&self) }
    }

    /// For each lane the value of another one.
    #[inline(always)]
    pub fn shuffle(self, lanes: Lanes<u32, N>) -> Self {
        lanes.map(|lane| self.lane(lane))
    }

    /// Puts the lanes together, half of them with the other half each time.
    #[inline(always)]
    pub fn reduce(self, f: impl Fn(T, T) -> T) -> T {
        let mut row = self.0;
        let mut left = N;
        while left > 1 {
            left /= 2;
            for lane in 0..left {
                row[lane] = f(row[lane], row[lane + left]);
            }
        }
        row[0]
    }

    /// Puts each lane together with all before it, or only those before it.
    #[inline(always)]
    pub fn scan(self, nothing: T, is_inclusive: bool, f: impl Fn(T, T) -> T) -> Self {
        let mut total = nothing;
        Self(from_fn(|lane| {
            let before = total;
            total = f(total, self.0[lane]);
            if is_inclusive { total } else { before }
        }))
    }
}

impl<const N: usize> Mask<N> {
    /// `first`, and `step` more for each lane, wrapping.
    #[inline(always)]
    pub fn count(first: u32, step: u32) -> Self {
        Self(from_fn(|lane| first.wrapping_add(step.wrapping_mul(lane as u32))))
    }

    /// The same for all lanes.
    #[inline(always)]
    pub fn all_or_none(value: bool) -> Self {
        Self::splat(if value { !0 } else { 0 })
    }

    #[inline(always)]
    pub fn any(self) -> bool {
        self.0.into_iter().fold(0, |any, lane| any | lane) != 0
    }

    #[inline(always)]
    pub fn all(self) -> bool {
        self.0.into_iter().fold(!0, |all, lane| all & lane) == !0
    }

    /// Lane by lane `yes` or `no`.
    #[inline(always)]
    pub fn select<T: Copy>(self, yes: Lanes<T, N>, no: Lanes<T, N>) -> Lanes<T, N> {
        self.zip3(yes, no, |mask, yes, no| if (mask as i32) < 0 { yes } else { no })
    }

    #[inline(always)]
    pub fn from_flags(flags: Lanes<u8, N>) -> Self {
        flags.map(|flag| if flag != 0 { !0 } else { 0 })
    }

    #[inline(always)]
    pub fn flags(self) -> Lanes<u8, N> {
        self.map(|mask| mask as u8 & 1)
    }
}
