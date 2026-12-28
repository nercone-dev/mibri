//! What the source of precompiled kernels is made of: values of a whole
//! subgroup, and the ways its lanes reach memory.
//!
//! Everything is inlined into the kernel, whose compiler turns the loops over
//! lanes into vectors. A row of `bool` is a mask: all bits of a lane are equal.

pub use super::super::Frame;
pub use super::super::scalar::{Anywhere, Convert, Element, Flag, Float, Half, Integer, Number, Reinterpret, Word};
use super::super::tile::ProcessorTile;
#[cfg(target_arch = "x86_64")]
pub use super::vectors::AVX2;
pub use super::vectors::{FloatRows, IntegerRows, NumberRows, Usual, Vectors};
pub use crate::ir::{Scalar, Tile, TileShape, TileUse};
use std::array::from_fn;
use std::sync::atomic::*;

/// One value for each lane.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(transparent)]
pub struct Lanes<T, const N: usize>(pub [T; N]);

/// The lanes for which something is true, with all bits.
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

/// Where lanes that must not touch memory read instead.
#[repr(align(64))]
struct Nothing([u8; 64]);

static NOTHING: Nothing = Nothing([0; 64]);

/// How kernels reach memory. Addresses were made from Mibri's allocations or
/// of imports, all of which are exposed.
///
/// Other threads may write to what a kernel reads. The value is of no use then,
/// but an index has to be the same when it is compared and when it is used:
/// such values are read with the functions called `fetch`, which the compiler
/// can neither repeat nor split. (A processor that only loads aligned numbers takes one of
/// [`Anywhere`] byte by byte, each of them once.)
pub struct Memory;

impl Memory {
    /// The start of memory with this address.
    #[inline(always)]
    pub fn start(address: u64) -> *mut u8 {
        std::ptr::with_exposed_provenance_mut(address as usize)
    }

    /// # Safety
    ///
    /// The address is that of the start of a writable byte buffer
    /// with at least `bound` elements.
    #[inline(always)]
    pub(crate) unsafe fn fill_range(base: *mut u8, start: u32, end: u32, bound: u32, byte: u8) {
        let end = end.min(bound);
        if start < end {
            // SAFETY: the nonempty range is wholly inside the buffer.
            unsafe { base.add(start as usize).write_bytes(byte, (end - start) as usize) };
        }
    }

    /// Fill one contiguous range per active lane, clipping checked stores.
    ///
    /// # Safety
    ///
    /// For each active lane, `base` is the start of a writable byte buffer
    /// of at least the indicated length.
    #[inline(always)]
    pub unsafe fn fill_bytes<const N: usize>(
        base: *mut u8,
        mask: Mask<N>,
        start: Lanes<u32, N>,
        end: Lanes<u32, N>,
        bound: Lanes<u32, N>,
        byte: Lanes<u8, N>,
    ) {
        for i in 0..N {
            if mask.0[i] != 0 {
                // SAFETY: the caller vouches for active lanes.
                unsafe { Self::fill_range(base, start.0[i], end.0[i], bound.0[i], byte.0[i]) };
            }
        }
    }

    #[inline(always)]
    fn or_nothing(is_inside: bool, place: *mut u8) -> *mut u8 {
        if is_inside { place } else { NOTHING.0.as_ptr().cast_mut() }
    }

    /// The address of each lane's element.
    #[inline(always)]
    pub fn places<const N: usize>(start: Lanes<*mut u8, N>, index: Lanes<u32, N>, stride: u32) -> Lanes<*mut u8, N> {
        start.zip(index, |start, index| Self::place(start, index, stride))
    }

    /// (Compilers follow a pointer and what is added to it, but not a number that becomes a
    /// pointer in the end.)
    #[inline(always)]
    pub fn place(start: *mut u8, index: u32, stride: u32) -> *mut u8 {
        start.wrapping_add((index as u64 * stride as u64) as usize)
    }

    /// Where the elements of a buffer start that has some before them.
    #[inline(always)]
    pub fn displaced(start: *mut u8, base: u64, stride: u32) -> *mut u8 {
        start.wrapping_add(base.wrapping_mul(stride as u64) as usize)
    }

    /// Whether all lanes have an index below `bound`, if they count from `first`.
    #[inline(always)]
    pub fn has_row<const N: usize>(first: u32, bound: u32) -> bool {
        first as u64 + (N as u64 - 1) < bound as u64
    }

    /// # Safety
    ///
    /// An element of the argument block, or of the buffers and arrays of the
    /// kernel, lies there, aligned as its type is ([`Anywhere`] needs nothing).
    #[inline(always)]
    pub unsafe fn read<E: Element>(place: *mut u8) -> E::Held {
        // SAFETY: the caller vouches for the place.
        unsafe { place.cast::<E>().read() }.held()
    }

    /// Zero if it is not inside.
    ///
    /// # Safety
    ///
    /// As for [`read`](Self::read), if it is inside.
    #[inline(always)]
    pub unsafe fn read_if<E: Element>(is_inside: bool, place: *mut u8) -> E::Held {
        // SAFETY: the caller vouches for the place, and nothing can be read.
        unsafe { Self::read::<E>(Self::or_nothing(is_inside, place)) }
    }

    /// # Safety
    ///
    /// As for [`read`](Self::read), with an element for each lane.
    #[inline(always)]
    pub unsafe fn read_row<E: Element, const N: usize>(place: *mut u8) -> Lanes<E::Held, N> {
        // SAFETY: the caller vouches for the place.
        Lanes(unsafe { place.cast::<[E; N]>().read() }).map(E::held)
    }

    /// An element for each lane, so many bytes from one to the next.
    ///
    /// # Safety
    ///
    /// As for [`read`](Self::read), in all lanes.
    #[inline(always)]
    pub unsafe fn read_strided<E: Element, const N: usize>(place: *mut u8, bytes: usize) -> Lanes<E::Held, N> {
        // SAFETY: the caller vouches for the places.
        Lanes(from_fn(|lane| unsafe { place.wrapping_add(lane * bytes).cast::<E>().read() })).map(E::held)
    }

    /// Zero in lanes that are not in the mask.
    ///
    /// # Safety
    ///
    /// As for [`read`](Self::read), in the lanes of the mask.
    #[inline(always)]
    pub unsafe fn read_each<E: Element, const N: usize>(mask: Mask<N>, places: Lanes<*mut u8, N>) -> Lanes<E::Held, N> {
        // SAFETY: the caller vouches for the places.
        mask.zip(places, |mask, place| unsafe { Self::read_if::<E>(mask != 0, place) })
    }

    /// # Safety
    ///
    /// As for [`read`](Self::read).
    #[inline(always)]
    pub unsafe fn fetch<E: Element>(place: *mut u8) -> E::Held {
        // SAFETY: the caller vouches for the place.
        unsafe { place.cast::<E>().read_volatile() }.held()
    }

    /// # Safety
    ///
    /// As for [`read_if`](Self::read_if).
    #[inline(always)]
    pub unsafe fn fetch_if<E: Element>(is_inside: bool, place: *mut u8) -> E::Held {
        // SAFETY: as there.
        unsafe { Self::fetch::<E>(Self::or_nothing(is_inside, place)) }
    }

    /// # Safety
    ///
    /// As for [`read_row`](Self::read_row).
    #[inline(always)]
    pub unsafe fn fetch_row<E: Element, const N: usize>(place: *mut u8) -> Lanes<E::Held, N> {
        // Four words at a time, where the processor has registers for them.
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        if size_of::<E>() == 4 && N.is_multiple_of(4) {
            #[cfg(target_arch = "aarch64")]
            use std::arch::aarch64::uint32x4_t as Words;
            #[cfg(target_arch = "x86_64")]
            use std::arch::x86_64::__m128i as Words;
            let mut row = std::mem::MaybeUninit::<[E; N]>::uninit();
            // SAFETY: the caller vouches for the place, whose elements have the
            // size of four words together. (The reads are of an unaligned wrapper: they
            // need no alignment.)
            unsafe {
                #[derive(Clone, Copy)]
                #[repr(C, packed)]
                struct Unaligned(Words);
                for part in 0..N / 4 {
                    let words = place.cast::<Unaligned>().add(part).read_volatile();
                    row.as_mut_ptr().cast::<Unaligned>().add(part).write(words);
                }
                return Lanes(row.assume_init()).map(E::held);
            }
        }
        // SAFETY: the caller vouches for the place.
        Lanes(from_fn(|lane| unsafe { Self::fetch::<E>(place.wrapping_add(lane * size_of::<E>())) }))
    }

    /// # Safety
    ///
    /// As for [`read_each`](Self::read_each).
    #[inline(always)]
    pub unsafe fn fetch_each<E: Element, const N: usize>(
        mask: Mask<N>,
        places: Lanes<*mut u8, N>,
    ) -> Lanes<E::Held, N> {
        // SAFETY: as there.
        mask.zip(places, |mask, place| unsafe { Self::fetch_if::<E>(mask != 0, place) })
    }

    /// # Safety
    ///
    /// As for [`read`](Self::read), and the kernel may write there.
    #[inline(always)]
    pub unsafe fn write<E: Element>(place: *mut u8, value: E::Held) {
        // SAFETY: the caller vouches for the place.
        unsafe { place.cast::<E>().write(E::stored(value)) };
    }

    /// Writes to the `sink` if it is not inside.
    ///
    /// # Safety
    ///
    /// As for [`write`](Self::write), and the sink has room for an element.
    #[inline(always)]
    pub unsafe fn write_if<E: Element>(is_inside: bool, place: *mut u8, value: E::Held, sink: *mut u8) {
        // SAFETY: the caller vouches for both places.
        unsafe { Self::write::<E>(if is_inside { place } else { sink }, value) };
    }

    /// # Safety
    ///
    /// As for [`write`](Self::write), with an element for each lane.
    #[inline(always)]
    pub unsafe fn write_row<E: Element, const N: usize>(place: *mut u8, value: Lanes<E::Held, N>) {
        // SAFETY: the caller vouches for the place.
        unsafe { place.cast::<[E; N]>().write(value.map(E::stored).0) };
    }

    /// # Safety
    ///
    /// As for [`write`](Self::write), in all lanes.
    #[inline(always)]
    pub unsafe fn write_strided<E: Element, const N: usize>(place: *mut u8, bytes: usize, value: Lanes<E::Held, N>) {
        for (lane, value) in value.map(E::stored).0.into_iter().enumerate() {
            // SAFETY: the caller vouches for the places.
            unsafe { place.wrapping_add(lane * bytes).cast::<E>().write(value) };
        }
    }

    /// The same, but the compiler can neither repeat nor split it.
    ///
    /// # Safety
    ///
    /// As for [`read_strided`](Self::read_strided).
    #[inline(always)]
    pub unsafe fn fetch_strided<E: Element, const N: usize>(place: *mut u8, bytes: usize) -> Lanes<E::Held, N> {
        // SAFETY: as there.
        Lanes(from_fn(|lane| unsafe { Self::fetch::<E>(place.wrapping_add(lane * bytes)) }))
    }

    /// One lane after the other; those that are not in the mask write to the
    /// `sink`.
    ///
    /// # Safety
    ///
    /// As for [`write_if`](Self::write_if), in the lanes of the mask.
    #[inline(always)]
    pub unsafe fn write_each<E: Element, const N: usize>(
        mask: Mask<N>,
        places: Lanes<*mut u8, N>,
        value: Lanes<E::Held, N>,
        sink: *mut u8,
    ) {
        let value = value.map(E::stored);
        for lane in 0..N {
            let place = if mask.0[lane] != 0 { places.0[lane] } else { sink };
            // SAFETY: the caller vouches for the places.
            unsafe { place.cast::<E>().write(value.0[lane]) };
        }
    }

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

    /// The same for the lanes of a mask, one after the other. Others get zero.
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

    /// Keeps a value until the kernel goes on after a barrier.
    ///
    /// # Safety
    ///
    /// The context of the kernel has room for it there.
    #[inline(always)]
    pub unsafe fn keep<T>(place: *mut u8, value: T) {
        // SAFETY: the caller vouches for the place.
        unsafe { place.cast::<T>().write_unaligned(value) };
    }

    /// # Safety
    ///
    /// Such a value was [kept](Self::keep) there.
    #[inline(always)]
    pub unsafe fn recall<T>(place: *mut u8) -> T {
        // SAFETY: the caller vouches for the place.
        unsafe { place.cast::<T>().read_unaligned() }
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

/// Matrix tiles, which lie in the context of a subgroup.
pub struct Tiles;

impl Tiles {
    /// # Safety
    ///
    /// Such a tile lies there.
    #[inline(always)]
    pub unsafe fn clear(tile: Tile, place: *mut u8) {
        // SAFETY: the caller vouches for the tile.
        unsafe { ProcessorTile::clear(place.cast(), (tile.rows() * tile.columns()) as u64) };
    }

    /// Reads a tile from memory, or writes it there. The stride is in elements.
    ///
    /// # Safety
    ///
    /// Such a tile lies there, and all of its rows, or columns if it is
    /// transposed, are in memory that the kernel can reach.
    #[inline(always)]
    pub unsafe fn transfer(tile: Tile, place: *mut u8, memory: *mut u8, stride: u32, transposed: bool, is_load: bool) {
        let transfer = ProcessorTile::transfer(&tile, is_load, transposed);
        // SAFETY: the caller vouches for the tile and the memory.
        unsafe { transfer(place.cast(), memory.cast(), stride as u64) };
    }

    /// `sum += a * b`
    ///
    /// # Safety
    ///
    /// The tiles of the product lie there.
    #[inline(always)]
    pub unsafe fn multiply(shape: TileShape, sum: *mut u8, a: *mut u8, b: *mut u8) {
        let multiply = ProcessorTile::multiply(&shape);
        // SAFETY: the caller vouches for the tiles.
        unsafe { multiply(sum.cast(), a.cast(), b.cast()) };
    }
}
