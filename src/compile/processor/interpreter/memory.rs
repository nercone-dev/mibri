//! Steps that reach memory.

use super::{Interpreter, Registers, Row, Slot};
use crate::compile::processor::scalar::{Anywhere, Element, Flag, Half};
use crate::ir::{AtomicOp, Scalar};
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
    /// Whether elements lie at multiples of their size. A pointer may lead anywhere.
    pub is_aligned: bool,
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

/// The steps that reach memory. Kernels may do so at the same time as others,
/// without an order; then what is read is of no use, but nothing else happens:
/// an element is read once, and an index compared after that.
pub(super) struct Memory;

impl Memory {
    /// `is_aligned` says whether elements lie at multiples of their size.
    pub fn load(scalar: Scalar, is_aligned: bool) -> Load {
        match (scalar, is_aligned) {
            (Scalar::Bool, _) => Self::load_row::<Flag>,
            (Scalar::I8 | Scalar::U8, _) => Self::load_row::<u8>,
            (Scalar::I16 | Scalar::U16, true) => Self::load_row::<u16>,
            (Scalar::I16 | Scalar::U16, false) => Self::load_row::<Anywhere<u16>>,
            (Scalar::F16, true) => Self::load_row::<Half>,
            (Scalar::F16, false) => Self::load_row::<Anywhere<Half>>,
            (Scalar::I32 | Scalar::U32 | Scalar::F32, true) => Self::load_row::<u32>,
            (Scalar::I32 | Scalar::U32 | Scalar::F32, false) => Self::load_row::<Anywhere<u32>>,
            (Scalar::I64 | Scalar::U64 | Scalar::F64, true) => Self::load_row::<u64>,
            (Scalar::I64 | Scalar::U64 | Scalar::F64, false) => Self::load_row::<Anywhere<u64>>,
        }
    }

    /// As for [`load`](Self::load).
    pub fn store(scalar: Scalar, is_aligned: bool) -> Store {
        match (scalar, is_aligned) {
            (Scalar::Bool, _) => Self::store_row::<Flag>,
            (Scalar::I8 | Scalar::U8, _) => Self::store_row::<u8>,
            (Scalar::I16 | Scalar::U16, true) => Self::store_row::<u16>,
            (Scalar::I16 | Scalar::U16, false) => Self::store_row::<Anywhere<u16>>,
            (Scalar::F16, true) => Self::store_row::<Half>,
            (Scalar::F16, false) => Self::store_row::<Anywhere<Half>>,
            (Scalar::I32 | Scalar::U32 | Scalar::F32, true) => Self::store_row::<u32>,
            (Scalar::I32 | Scalar::U32 | Scalar::F32, false) => Self::store_row::<Anywhere<u32>>,
            (Scalar::I64 | Scalar::U64 | Scalar::F64, true) => Self::store_row::<u64>,
            (Scalar::I64 | Scalar::U64 | Scalar::F64, false) => Self::store_row::<Anywhere<u64>>,
        }
    }

    /// # Safety
    ///
    /// The slots hold what their names say, and every lane of the mask whose
    /// index is below the bound has a place that can be read, aligned as `T` is.
    unsafe fn load_row<T: Element>(registers: Registers, place: &Place, to: Slot, mask: Slot) {
        // SAFETY: the caller vouches for the slots and the memory.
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
                // Mostly all are, and then nobody has to ask for each.
                if inside == [1; Interpreter::LANES] {
                    for (lane, to) in to.iter_mut().enumerate() {
                        *to = Place::pointer(addresses[lane]).cast::<T>().read().held();
                    }
                    return;
                }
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
