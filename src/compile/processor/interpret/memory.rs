use super::{Interpreter, Registers, Row, Slot};
use crate::ir::{AtomicOp, Scalar};
use half::f16;
use std::sync::atomic::*;

/// How the lanes reach memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Reach {
    /// All at the same address.
    Same,
    /// At neighbouring addresses, if every lane is inside of the bound or, where
    /// there is none, active.
    Row,
    /// At neighbouring addresses that every lane may use.
    WholeRow,
    /// Each for itself.
    Lanes,
}

/// A place in memory for each lane:
/// `root + (base + index) * stride + offset + lane * apart` bytes.
pub(super) struct Place {
    /// `u64`
    pub root: Slot,
    /// `u64`
    pub base: Option<Slot>,
    /// `u32`
    pub index: Slot,
    /// `u32`; lanes whose index is not below it have no place.
    pub bound: Option<Slot>,
    pub stride: u32,
    pub offset: u32,
    pub apart: u32,
    pub reach: Reach,
}

pub(super) type Load = unsafe fn(Registers, &Place, to: Slot, mask: Slot);
pub(super) type Store = unsafe fn(Registers, &Place, from: Slot, mask: Slot);
pub(super) type Atomic = unsafe fn(Registers, &Place, to: Slot, mask: Slot, with: [Slot; 2]);

impl Place {
    /// # Safety
    ///
    /// The slots hold what the fields say.
    pub unsafe fn address(&self, registers: Registers, lane: usize) -> *mut u8 {
        // SAFETY: passed on to the caller.
        unsafe {
            let (root, index) = (registers.row::<u64>(self.root)[lane], registers.row::<u32>(self.index)[lane]);
            let base = self.base.map_or(0, |base| registers.row::<u64>(base)[lane]);
            let bytes = base.wrapping_add(index as u64).wrapping_mul(self.stride as u64);
            Self::pointer(root.wrapping_add(bytes).wrapping_add(self.offset as u64 + lane as u64 * self.apart as u64))
        }
    }

    /// The address was made from one of Mibri's allocations or of an import,
    /// all of which are exposed ([`Allocation::address`]).
    ///
    /// [`Allocation::address`]: crate::backend::Allocation::address
    #[inline(always)]
    fn pointer(address: u64) -> *mut u8 {
        std::ptr::with_exposed_provenance_mut(address as usize)
    }

    /// [`address`](Self::address) for all lanes.
    ///
    /// # Safety
    ///
    /// The slots hold what the fields say.
    #[inline(always)]
    unsafe fn addresses(&self, registers: Registers) -> Row<u64> {
        let (stride, offset, apart) = (self.stride as u64, self.offset as u64, self.apart as u64);
        // SAFETY: passed on to the caller.
        unsafe {
            let (root, index) = (registers.row::<u64>(self.root), registers.row::<u32>(self.index));
            let mut addresses = [0u64; Interpreter::LANES];
            for lane in 0..Interpreter::LANES {
                let start = root[lane].wrapping_add(offset + lane as u64 * apart);
                addresses[lane] = start.wrapping_add(index[lane] as u64 * stride);
            }
            if let Some(base) = self.base {
                let base = registers.row::<u64>(base);
                for lane in 0..Interpreter::LANES {
                    addresses[lane] = addresses[lane].wrapping_add(base[lane].wrapping_mul(stride));
                }
            }
            addresses
        }
    }

    /// The lanes of the mask that have a place.
    ///
    /// # Safety
    ///
    /// The slots hold what the fields say.
    #[inline(always)]
    unsafe fn inside(&self, registers: Registers, mask: Slot) -> Row<u8> {
        // SAFETY: passed on to the caller.
        unsafe {
            let mut inside = *registers.row::<u8>(mask);
            if let Some(bound) = self.bound {
                let (index, bound) = (registers.row::<u32>(self.index), registers.row::<u32>(bound));
                for lane in 0..Interpreter::LANES {
                    inside[lane] &= (index[lane] < bound[lane]) as u8;
                }
            }
            inside
        }
    }

    /// Whether the elements from the first lane's on are there for all lanes.
    /// `is_load` says that lanes which are not active may read theirs, too.
    ///
    /// # Safety
    ///
    /// The slots hold what the fields say.
    #[inline(always)]
    unsafe fn has_row(&self, registers: Registers, mask: Slot, is_load: bool) -> bool {
        // SAFETY: passed on to the caller.
        unsafe {
            let is_active = || *registers.row::<u8>(mask) == [1; Interpreter::LANES];
            let is_inside = self.bound.map(|bound| {
                let last = registers.row::<u32>(self.index)[0] as u64 + Interpreter::LANES as u64 - 1;
                last < registers.row::<u32>(bound)[0] as u64
            });
            match self.reach {
                Reach::Row => is_inside.unwrap_or(true) && ((is_load && is_inside.is_some()) || is_active()),
                Reach::WholeRow => is_load || is_active(),
                _ => false,
            }
        }
    }
}

/// How an element is in memory, and how a row holds it.
pub(super) trait Element: Copy {
    type Held: Copy + Default;

    fn held(self) -> Self::Held;
    fn stored(value: Self::Held) -> Self;
}

macro_rules! plain {
    ($($type:ty),*) => {
        $(
            impl Element for $type {
                type Held = Self;

                #[inline(always)]
                fn held(self) -> Self {
                    self
                }

                #[inline(always)]
                fn stored(value: Self) -> Self {
                    value
                }
            }
        )*
    };
}

plain!(i8, u8, i16, u16, i32, u32, i64, u64, f32, f64);

/// A `bool`, of which one bit counts: shared memory that nobody wrote to can
/// hold any byte.
#[derive(Clone, Copy)]
#[repr(transparent)]
struct Flag(u8);

impl Element for Flag {
    type Held = u8;

    #[inline(always)]
    fn held(self) -> u8 {
        self.0 & 1
    }

    #[inline(always)]
    fn stored(value: u8) -> Self {
        Self(value)
    }
}

/// An `f16`, which is computed with as `f32`.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub(super) struct Half(pub u16);

impl Half {
    /// The nearest half, ties to even.
    #[inline(always)]
    pub fn nearest(value: f32) -> Self {
        let bits = value.to_bits();
        let magnitude = bits & 0x7fff_ffff;
        // Subnormal: adding 0.5 leaves the wanted bits at the end of the sum.
        let subnormal = (f32::from_bits(magnitude) + 0.5).to_bits().wrapping_sub(0.5f32.to_bits());
        // Normal: the exponent gets smaller by 112, and the rest is rounded.
        let normal = magnitude.wrapping_add(0xc800_0fff).wrapping_add((magnitude >> 13) & 1) >> 13;
        let finite = if magnitude < 113 << 23 { subnormal } else { normal };
        // The upper bits of a NaN are kept. If they are zero it needs another.
        let payload = (magnitude >> 13) & 0x03ff;
        let payload = if payload == 0 { 0x0200 } else { payload };
        let special = if magnitude > f32::INFINITY.to_bits() { 0x7c00 | payload } else { 0x7c00 };
        let half = if magnitude < 0x4780_0000 { finite } else { special };
        Self((half | (bits >> 16 & 0x8000)) as u16)
    }

    #[inline(always)]
    pub fn single(self) -> f32 {
        let magnitude = self.0 as u32 & 0x7fff;
        // The exponent is 112 too small, also for subnormal halves.
        let scaled = f32::from_bits(magnitude << 13) * f32::from_bits(0x7780_0000);
        let exponent = if magnitude > f16::MAX.to_bits() as u32 { f32::INFINITY.to_bits() } else { 0 };
        f32::from_bits(scaled.to_bits() | exponent | (self.0 as u32 & 0x8000) << 16)
    }

    /// A single with no more digits than a half has.
    #[inline(always)]
    pub fn round(value: f32) -> f32 {
        Self::nearest(value).single()
    }
}

impl Element for Half {
    type Held = f32;

    #[inline(always)]
    fn held(self) -> f32 {
        self.single()
    }

    #[inline(always)]
    fn stored(value: f32) -> Self {
        Self::nearest(value)
    }
}

/// The steps that reach memory. Kernels may do so at the same time as others,
/// without an order; then what is read is of no use, but nothing else happens:
/// an element is read once, and an index compared after that.
pub(super) struct Memory;

impl Memory {
    pub fn load(scalar: Scalar) -> Load {
        match scalar {
            Scalar::Bool => Self::load_row::<Flag>,
            Scalar::I8 | Scalar::U8 => Self::load_row::<u8>,
            Scalar::I16 | Scalar::U16 => Self::load_row::<u16>,
            Scalar::F16 => Self::load_row::<Half>,
            Scalar::I32 | Scalar::U32 | Scalar::F32 => Self::load_row::<u32>,
            Scalar::I64 | Scalar::U64 | Scalar::F64 => Self::load_row::<u64>,
        }
    }

    pub fn store(scalar: Scalar) -> Store {
        match scalar {
            Scalar::Bool => Self::store_row::<Flag>,
            Scalar::I8 | Scalar::U8 => Self::store_row::<u8>,
            Scalar::I16 | Scalar::U16 => Self::store_row::<u16>,
            Scalar::F16 => Self::store_row::<Half>,
            Scalar::I32 | Scalar::U32 | Scalar::F32 => Self::store_row::<u32>,
            Scalar::I64 | Scalar::U64 | Scalar::F64 => Self::store_row::<u64>,
        }
    }

    /// # Safety
    ///
    /// The slots hold what their names say, and every lane of the mask whose
    /// index is below the bound has a place that can be read.
    unsafe fn load_row<T: Element>(registers: Registers, place: &Place, to: Slot, mask: Slot) {
        // SAFETY: the caller vouches for the slots and the memory. The
        // elements are aligned as the types of the host are.
        unsafe {
            let to = registers.row_mut::<T::Held>(to);
            if place.reach == Reach::Same {
                let is_inside = place
                    .bound
                    .is_none_or(|bound| registers.row::<u32>(place.index)[0] < registers.row::<u32>(bound)[0]);
                // (Some lane is active, or the step would not run.)
                let value = is_inside.then(|| place.address(registers, 0).cast::<T>().read().held());
                *to = [value.unwrap_or_default(); Interpreter::LANES];
            } else if place.has_row(registers, mask, true) {
                let from = place.address(registers, 0).cast::<T>();
                for (lane, to) in to.iter_mut().enumerate() {
                    *to = from.add(lane).read().held();
                }
            } else {
                let (addresses, inside) = (place.addresses(registers), place.inside(registers, mask));
                for (lane, to) in to.iter_mut().enumerate() {
                    let is_inside = inside[lane] != 0;
                    let value = is_inside.then(|| Place::pointer(addresses[lane]).cast::<T>().read().held());
                    *to = value.unwrap_or_default();
                }
            }
        }
    }

    /// # Safety
    ///
    /// As for [`load_row`](Self::load_row), for writing.
    unsafe fn store_row<T: Element>(registers: Registers, place: &Place, from: Slot, mask: Slot) {
        // SAFETY: as for loads.
        unsafe {
            let from = registers.row::<T::Held>(from);
            if place.has_row(registers, mask, false) {
                let to = place.address(registers, 0).cast::<T>();
                for (lane, value) in from.iter().enumerate() {
                    to.add(lane).write(T::stored(*value));
                }
                return;
            }
            let (addresses, inside) = (place.addresses(registers), place.inside(registers, mask));
            for (lane, value) in from.iter().enumerate() {
                if inside[lane] != 0 {
                    Place::pointer(addresses[lane]).cast::<T>().write(T::stored(*value));
                }
            }
        }
    }

    /// The function for an atomic operation, or `None` if the processor has
    /// none for the type.
    pub fn atomic(op: AtomicOp, scalar: Scalar) -> Option<Atomic> {
        macro_rules! choose {
            ($atomic:ident, $type:ty, |$place:ident, $value:ident| $($op:ident => $body:expr),* $(,)?) => {
                match op {
                    $(
                        AtomicOp::$op => {
                            /// # Safety
                            ///
                            /// As for `load_row`, for reading and writing.
                            unsafe fn run(registers: Registers, place: &Place, to: Slot, mask: Slot, with: [Slot; 2]) {
                                // SAFETY: passed on to the caller.
                                unsafe {
                                    let values = registers.row::<$type>(with[0]);
                                    Memory::atomic_row(registers, place, to, mask, |pointer, lane| {
                                        // SAFETY: the memory outlives the step, and is aligned.
                                        let ($place, $value) = ($atomic::from_ptr(pointer), values[lane]);
                                        $body
                                    });
                                }
                            }
                            Some(run as Atomic)
                        }
                    )*
                    #[allow(unreachable_patterns)]
                    _ => None,
                }
            };
        }
        macro_rules! integer {
            ($atomic:ident, $type:ty) => {
                choose!($atomic, $type, |place, value|
                    Load => { let _ = value; place.load(Ordering::SeqCst) },
                    Store => { place.store(value, Ordering::SeqCst); value },
                    Add => place.fetch_add(value, Ordering::SeqCst),
                    Sub => place.fetch_sub(value, Ordering::SeqCst),
                    Min => place.fetch_min(value, Ordering::SeqCst),
                    Max => place.fetch_max(value, Ordering::SeqCst),
                    And => place.fetch_and(value, Ordering::SeqCst),
                    Or => place.fetch_or(value, Ordering::SeqCst),
                    Xor => place.fetch_xor(value, Ordering::SeqCst),
                    Exchange => place.swap(value, Ordering::SeqCst),
                )
            };
        }
        match scalar {
            Scalar::I32 => integer!(AtomicI32, i32),
            Scalar::U32 => integer!(AtomicU32, u32),
            #[cfg(target_has_atomic = "64")]
            Scalar::I64 => integer!(AtomicI64, i64),
            #[cfg(target_has_atomic = "64")]
            Scalar::U64 => integer!(AtomicU64, u64),
            // The bits of a float can be moved.
            Scalar::F32 => choose!(AtomicU32, u32, |place, value|
                Load => { let _ = value; place.load(Ordering::SeqCst) },
                Store => { place.store(value, Ordering::SeqCst); value },
                Exchange => place.swap(value, Ordering::SeqCst),
            ),
            _ => None,
        }
    }

    pub fn compare_exchange(scalar: Scalar) -> Option<Atomic> {
        macro_rules! choose {
            ($atomic:ident, $type:ty) => {{
                /// # Safety
                ///
                /// As for `load_row`, for reading and writing.
                unsafe fn run(registers: Registers, place: &Place, to: Slot, mask: Slot, with: [Slot; 2]) {
                    // SAFETY: passed on to the caller.
                    unsafe {
                        let [values, expected] = with.map(|slot| registers.row::<$type>(slot));
                        Memory::atomic_row(registers, place, to, mask, |pointer, lane| {
                            // SAFETY: the memory outlives the step, and is aligned.
                            let place = $atomic::from_ptr(pointer);
                            let (new, order) = (values[lane], Ordering::SeqCst);
                            place.compare_exchange(expected[lane], new, order, order).unwrap_or_else(|old| old)
                        });
                    }
                }
                Some(run as Atomic)
            }};
        }
        match scalar.size() {
            4 => choose!(AtomicU32, u32),
            #[cfg(target_has_atomic = "64")]
            8 => choose!(AtomicU64, u64),
            _ => None,
        }
    }

    /// Calls `f` with the place of each lane that has one, one after the other.
    ///
    /// # Safety
    ///
    /// As for [`load_row`](Self::load_row), for reading and writing.
    #[inline(always)]
    unsafe fn atomic_row<T: Element<Held = T> + Default>(
        registers: Registers,
        place: &Place,
        to: Slot,
        mask: Slot,
        f: impl Fn(*mut T, usize) -> T,
    ) {
        // SAFETY: passed on to the caller.
        unsafe {
            let (addresses, inside) = (place.addresses(registers), place.inside(registers, mask));
            for (lane, to) in registers.row_mut::<T>(to).iter_mut().enumerate() {
                *to = if inside[lane] != 0 { f(Place::pointer(addresses[lane]).cast(), lane) } else { T::default() };
            }
        }
    }
}
