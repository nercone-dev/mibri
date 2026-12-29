//! Buffers that a kernel only counts in.

use super::machine::MachineKernel;
use crate::ir::*;
use std::collections::HashSet;
use std::ops::Range;
use std::sync::atomic::{AtomicU32, Ordering};

/// A buffer whose elements a kernel only adds something to, as with the bins of a histogram, or
/// changes in another way whose order does not matter, without a look at them.
///
/// Threads that do so at the same time take the memory from each other with every element: ten of them
/// were 27 times as slow as one. So each gets a table of its own, and adds it to the buffer when it has
/// nothing left to do.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tally {
    /// Where the buffer is in the argument block.
    offset: u32,
    op: SubgroupOp,
    scalar: Scalar,
}

/// What a kernel does with the buffer of a parameter.
#[derive(Clone, Copy, PartialEq)]
enum Use {
    Nothing,
    Tallies(SubgroupOp, Scalar),
    Other,
}

impl Tally {
    /// Bytes that a table may have: larger ones would leave the caches, and threads seldom meet there.
    const MOST_BYTES: u64 = 256 << 10;
    /// Invocations for each element of the table from which on it is worth to add up two of them.
    const WORTH: u64 = 16;

    /// Those of a kernel.
    pub(super) fn all(kernel: &Kernel) -> Vec<Self> {
        let is_atomic = |op: &Op| matches!(op, Op::Atomic { place: MemoryPlace::Buffer(_), .. });
        if !kernel.uses(&is_atomic) {
            return Vec::new();
        }
        let mut read = HashSet::new();
        Statement::walk(&kernel.body, &mut |statement| {
            let mut operands = Vec::new();
            statement.collect_operands(&mut operands);
            read.extend(operands);
            if let Statement::While { condition, .. } = statement {
                read.insert(*condition);
            }
        });
        let mut uses = vec![Use::Nothing; kernel.parameters.len()];
        let mut has_pointers = false;
        let mut note = |address: &Address, new: Use| match address.root {
            Root::Pointer(_) => has_pointers = true,
            Root::Parameter(index) => {
                let own = &mut uses[index as usize];
                let is_plain = address.base.is_none() && address.offset == 0 && address.stride == 4;
                *own = if is_plain && (*own == Use::Nothing || *own == new) { new } else { Use::Other };
            }
        };
        Statement::walk(&kernel.body, &mut |statement| match statement {
            Statement::Let(id, Op::Atomic { op, place: MemoryPlace::Buffer(address), .. }) => {
                let scalar = kernel.scalar(*id);
                let new = match Self::reduction(*op) {
                    Some(op) if scalar.size() == 4 && !read.contains(id) => Use::Tallies(op, scalar),
                    _ => Use::Other,
                };
                note(address, new);
            }
            Statement::Let(_, Op::Load(address) | Op::CompareExchange { place: MemoryPlace::Buffer(address), .. })
            | Statement::Store { address, .. }
            | Statement::TileLoad { place: MemoryPlace::Buffer(address), .. }
            | Statement::TileStore { place: MemoryPlace::Buffer(address), .. } => note(address, Use::Other),
            _ => {}
        });
        if has_pointers {
            // (They may lead to the same memory.)
            return Vec::new();
        }
        let tallies = uses.iter().zip(&kernel.parameters).filter_map(|(own, parameter)| match (own, parameter) {
            (Use::Tallies(op, scalar), Parameter::Buffer { offset, element: 4, .. }) => {
                Some(Self { offset: *offset, op: *op, scalar: *scalar })
            }
            _ => None,
        });
        tallies.collect()
    }

    /// A kernel with tallies where no other thread reaches their memory: it reads and writes in place of
    /// atomic operations. `None` if it has other ones, too. (Lanes may meet at one place, so it only has
    /// room for one.)
    pub(super) fn without_atomics(kernel: &Kernel) -> Option<Kernel> {
        let tallies = Self::all(kernel);
        let is_other = |op: &Op| match op {
            Op::Atomic { place: MemoryPlace::Buffer(Address { root: Root::Parameter(index), .. }), .. } => {
                let offset = kernel.parameters[*index as usize].offset();
                !tallies.iter().any(|tally| tally.offset == offset)
            }
            Op::Atomic { .. } | Op::CompareExchange { .. } => true,
            _ => false,
        };
        if tallies.is_empty() || kernel.uses(&is_other) {
            return None;
        }
        let mut changed = kernel.clone();
        Self::replace(&mut changed.body, &mut changed.values);
        debug_assert_eq!(Validator::check(&changed), Ok(()));
        Some(changed)
    }

    fn replace(block: &mut Block, values: &mut Vec<Scalar>) {
        for mut statement in std::mem::take(block) {
            statement.blocks_mut().into_iter().flatten().for_each(|inner| Self::replace(inner, values));
            let Statement::Let(id, Op::Atomic { op, place: MemoryPlace::Buffer(address), value }) = statement else {
                block.push(statement);
                continue;
            };
            let combination = match op {
                AtomicOp::Sub => BinaryOp::Sub,
                _ => Self::reduction(op).map_or(BinaryOp::Add, MachineKernel::combination),
            };
            // (Nobody reads what the operation gave.)
            values.push(values[id.0 as usize]);
            let sum = ValueID(values.len() as u32 - 1);
            block.push(Statement::Let(id, Op::Load(address)));
            block.push(Statement::Let(sum, Op::Binary(combination, id, value)));
            block.push(Statement::Store { address, value: sum });
        }
    }

    /// How two tables are put together that an operation has changed.
    const fn reduction(op: AtomicOp) -> Option<SubgroupOp> {
        MachineKernel::reduction(op)
    }

    /// The memory of a buffer, given the argument block.
    fn range(arguments: &[u8], offset: u32, element: u32) -> Range<u64> {
        let at = offset as usize;
        let address = u64::from_ne_bytes(std::array::from_fn(|i| arguments[at + i]));
        let length = u32::from_ne_bytes(std::array::from_fn(|i| arguments[at + 8 + i]));
        address..address.saturating_add(length as u64 * element as u64)
    }

    /// Those that are worth a table in a dispatch of so many `invocations`, and where their buffers are.
    pub(super) fn chosen(
        tallies: &[Self],
        parameters: &[Parameter],
        arguments: &[u8],
        invocations: u64,
    ) -> Vec<(Self, Range<u64>)> {
        let chosen = tallies.iter().filter_map(|tally| {
            let buffer = tally.worthwhile(parameters, arguments, invocations)?;
            Some((*tally, buffer))
        });
        chosen.collect()
    }

    /// The memory of the tallied buffer, if a dispatch of so many `invocations` gains from tables: it
    /// has to be small, and nothing else in the argument block may lead there.
    fn worthwhile(&self, parameters: &[Parameter], arguments: &[u8], invocations: u64) -> Option<Range<u64>> {
        let own = Self::range(arguments, self.offset, 4);
        let bytes = own.end - own.start;
        let is_worth_it = bytes > 0 && bytes <= Self::MOST_BYTES && invocations / Self::WORTH >= bytes / 4;
        let is_alone = parameters.iter().all(|parameter| match parameter {
            Parameter::Buffer { offset, element, .. } if *offset != self.offset => {
                let other = Self::range(arguments, *offset, *element);
                other.end <= own.start || own.end <= other.start
            }
            _ => true,
        });
        (is_worth_it && is_alone).then_some(own)
    }

    /// Lets the argument block name a table in place of the buffer, and fills that with what changes
    /// nothing.
    pub fn begin(&self, arguments: &mut [u8], table: &mut [u32]) {
        let at = self.offset as usize;
        table.fill(self.nothing());
        // (Last, as the kernel goes on with this pointer, and nobody may use another one before it is done.)
        arguments[at..at + 8].copy_from_slice(&(table.as_mut_ptr().expose_provenance() as u64).to_ne_bytes());
    }

    fn nothing(&self) -> u32 {
        self.op.identity(self.scalar).bits as u32
    }

    /// Adds a table to the buffer that it stood for.
    ///
    /// # Safety
    ///
    /// The buffer has as many elements as the table, and others only change it in the same way
    /// meanwhile.
    pub unsafe fn end(&self, table: &[u32], buffer: u64) {
        let buffer = std::ptr::with_exposed_provenance_mut::<u32>(buffer as usize);
        for (index, value) in table.iter().enumerate().filter(|(_, value)| **value != self.nothing()) {
            // SAFETY: the caller vouches for the buffer. Words of buffers are aligned.
            let place = unsafe { AtomicU32::from_ptr(buffer.add(index)) };
            let update = |change: &dyn Fn(u32) -> u32| {
                let _ = place.try_update(Ordering::Relaxed, Ordering::Relaxed, |old| Some(change(old)));
            };
            match (self.op, self.scalar) {
                (SubgroupOp::Add, Scalar::F32) => {
                    update(&|old| (f32::from_bits(old) + f32::from_bits(*value)).to_bits());
                }
                (SubgroupOp::Min, Scalar::I32) => update(&|old| (old as i32).min(*value as i32) as u32),
                (SubgroupOp::Max, Scalar::I32) => update(&|old| (old as i32).max(*value as i32) as u32),
                (SubgroupOp::Min, _) => update(&|old| old.min(*value)),
                (SubgroupOp::Max, _) => update(&|old| old.max(*value)),
                (SubgroupOp::And, _) => update(&|old| old & *value),
                (SubgroupOp::Or, _) => update(&|old| old | *value),
                (SubgroupOp::Xor, _) => update(&|old| old ^ *value),
                (_, _) => update(&|old| old.wrapping_add(*value)),
            }
        }
    }
}
