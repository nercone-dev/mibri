//! Kernels without machine code of their own.
//!
//! # Rows and registers
//!
//! Each value of a kernel is a [`Row`]: one element for each lane of a subgroup, also where all
//! lanes have the same. Rows are in the context of the subgroup, which is what registers are to
//! a processor ([`Registers`]), and a [`Slot`] says where. A slot is used again after the last
//! use of the value in it. Which lanes a part of the kernel is for is a row, too: a mask of
//! bytes that are 0 or 1.
//!
//! # Steps
//!
//! The [`Writer`] makes a list of [`Step`]s of a kernel, once. Most steps hold a function of this
//! library that computes one row from others ([`Operations`](operations::Operations)) or moves
//! one from or to memory ([`Memory`](memory::Memory)), and the slots it is for. The compiler of
//! the library turned the loops over the lanes in them into vectors. So finding the next step
//! ([`Interpreter::follow`]) takes time once for all lanes, which makes this many times as fast
//! as going through the kernel for each invocation.
//!
//! Branches and loops are jumps between steps. Where lanes go different ways, both are gone, with
//! a mask for each. All state is in the context, so that a barrier only has to remember the step
//! after it.
//!
//! What is the same for every workgroup of a dispatch, such as numbers, is written to its slots
//! only once, by steps of their own ([`Interpreter::prepare`]).

mod memory;
mod operations;
mod write;

use super::Frame;
use super::tiles::{Multiply, ProcessorTile, Transfer};
use crate::ir::{Kernel, Scalar};
use memory::RowAddress;
use write::Writer;

/// One element for each lane.
type Row<T> = [T; Interpreter::LANES];

/// Where a row is, in bytes from the start of the context.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Slot(u32);

/// The context of a subgroup, which holds all rows.
#[derive(Clone, Copy)]
struct Registers(*mut u8);

impl Registers {
    /// # Safety
    ///
    /// The slot is one of the kernel's and holds elements of this size, and
    /// nobody writes to it meanwhile.
    #[inline(always)]
    unsafe fn row<'a, T>(self, slot: Slot) -> &'a Row<T> {
        // SAFETY: the caller vouches for the slot; slots are aligned to 64
        // bytes, and every byte of the context was written to once.
        unsafe { &*self.0.add(slot.0 as usize).cast() }
    }

    /// # Safety
    ///
    /// As for [`row`](Self::row), and nobody else uses the row meanwhile.
    #[inline(always)]
    unsafe fn row_mut<'a, T>(self, slot: Slot) -> &'a mut Row<T> {
        // SAFETY: as above.
        unsafe { &mut *self.0.add(slot.0 as usize).cast() }
    }
}

/// Computes a row from up to three others.
type ComputeRow = unsafe fn(Registers, to: Slot, from: [Slot; 3]);
/// Reads the elements of the lanes in a mask from memory. The others get zeros.
type LoadRow = unsafe fn(Registers, &RowAddress, to: Slot, mask: Slot);
/// Writes the elements of the lanes in a mask to memory.
type StoreRow = unsafe fn(Registers, &RowAddress, from: Slot, mask: Slot);
/// Changes memory for each lane in a mask, one after the other, and gives what was there. The
/// operands are the value, and what a compare-exchange expects.
type AtomicRow = unsafe fn(Registers, &RowAddress, to: Slot, mask: Slot, operands: [Slot; 2]);

/// A row that the [`Frame`] tells.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum FrameRow {
    GroupID(u8),
    GroupsInRow,
    GroupCount(u8),
    SubgroupID,
    /// 0, 1, 2, ...
    Lane,
    /// The position in the workgroup along an axis that is `width` long, with
    /// `below` invocations between two steps along it.
    LocalID {
        below: u32,
        width: u32,
    },
    /// Whether there is an invocation for the lane.
    Exists,
}

/// The memory that an address leads to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Region {
    Arguments,
    Shared,
    Context,
}

/// Steps to jump to are numbers of steps in their list. Tiles are offsets in the context.
enum Step {
    Compute {
        run: ComputeRow,
        to: Slot,
        from: [Slot; 3],
    },
    /// The same bits in all lanes; elements have `size` bytes.
    Fill {
        to: Slot,
        size: u32,
        bits: u64,
    },
    ReadFrame {
        to: Slot,
        row: FrameRow,
    },
    /// The address of a place in a region, in all lanes.
    Address {
        to: Slot,
        region: Region,
        offset: u32,
    },
    Load {
        run: LoadRow,
        to: Slot,
        mask: Slot,
        address: Box<RowAddress>,
    },
    Store {
        run: StoreRow,
        from: Slot,
        mask: Slot,
        address: Box<RowAddress>,
    },
    Atomic {
        run: AtomicRow,
        to: Slot,
        mask: Slot,
        address: Box<RowAddress>,
        operands: [Slot; 2],
    },
    ClearTile {
        tile: u32,
        elements: u32,
    },
    /// What the first lane says counts for all.
    MoveTile {
        run: Transfer,
        tile: u32,
        address: Box<RowAddress>,
        stride: Slot,
    },
    MultiplyTiles {
        run: Multiply,
        tiles: [u32; 3],
    },
    Jump(u32),
    /// If no lane of the mask is set.
    JumpIfNone(Slot, u32),
    /// If the first lane is false.
    JumpUnless(Slot, u32),
    Barrier,
    End,
}

/// The steps of a kernel.
pub(super) struct Interpreter {
    /// What prepares a context: rows that are the same for every workgroup.
    preparation: Vec<Step>,
    steps: Vec<Step>,
    /// Lanes of a subgroup.
    lanes: u32,
    /// Invocations of a workgroup.
    invocations: u32,
    context_size: u32,
}

impl Interpreter {
    /// Lanes that every step computes. Subgroups may have fewer: then nobody
    /// looks at the others.
    pub const LANES: usize = 32;

    /// Whether the code of the library was compiled for a processor that
    /// multiplies and adds in one instruction.
    pub const HAS_FMA: bool = cfg!(any(
        target_feature = "fma",
        target_arch = "aarch64",
        target_arch = "arm64ec",
        target_arch = "loongarch64",
        target_arch = "powerpc",
        target_arch = "powerpc64",
        target_arch = "s390x",
        all(any(target_arch = "riscv32", target_arch = "riscv64"), target_feature = "f"),
    ));

    /// What the lanes of a subgroup can be combined of in a step.
    /// (Not halves: they are added as `f32`, which rounds them before, as in machine code.)
    pub const REDUCTIONS: &[Scalar] = &[
        Scalar::I8,
        Scalar::U8,
        Scalar::I16,
        Scalar::U16,
        Scalar::I32,
        Scalar::U32,
        Scalar::I64,
        Scalar::U64,
        Scalar::F32,
        Scalar::F64,
    ];

    /// Prepares a kernel for subgroups of `lanes`.
    pub fn compile(kernel: &Kernel, lanes: u32) -> Result<Self, String> {
        Writer::write(kernel, lanes)
    }

    /// Bytes of context that a subgroup needs.
    pub fn context_size(&self) -> u32 {
        self.context_size
    }

    /// Prepares the context of a subgroup for all workgroups.
    ///
    /// # Safety
    ///
    /// As for [`ProcessorProgram::prepare`](super::ProcessorProgram::prepare).
    pub unsafe fn prepare(&self, frame: &Frame) {
        // SAFETY: passed on to the caller.
        unsafe { self.follow(&self.preparation, frame, 0) };
    }

    /// Runs a subgroup from `state` on, 0 at first, and gives the state at the
    /// next barrier, or 0 at the end.
    ///
    /// # Safety
    ///
    /// As for [`ProcessorProgram::run`](super::ProcessorProgram::run).
    pub unsafe fn run(&self, frame: &Frame, state: u32) -> u32 {
        // SAFETY: passed on to the caller.
        unsafe { self.follow(&self.steps, frame, state) }
    }

    /// # Safety
    ///
    /// As for [`run`](Self::run), with these steps of the kernel.
    unsafe fn follow(&self, steps: &[Step], frame: &Frame, state: u32) -> u32 {
        let registers = Registers(frame.context);
        let mut next = state as usize;
        loop {
            let step = &steps[next];
            next += 1;
            // SAFETY: the writer gave every value a slot of its own as long as
            // it is used, in the context whose size it told. What else is
            // reached the caller vouches for.
            unsafe {
                match step {
                    Step::Compute { run, to, from } => run(registers, *to, *from),
                    Step::Load { run, to, mask, address } => run(registers, address, *to, *mask),
                    Step::Store { run, from, mask, address } => run(registers, address, *from, *mask),
                    Step::Jump(to) => next = *to as usize,
                    Step::JumpIfNone(mask, to) => {
                        if *registers.row::<u8>(*mask) == [0; Self::LANES] {
                            next = *to as usize;
                        }
                    }
                    Step::JumpUnless(condition, to) => {
                        if registers.row::<u8>(*condition)[0] == 0 {
                            next = *to as usize;
                        }
                    }
                    Step::Fill { to, size, bits } => match size {
                        1 => *registers.row_mut(*to) = [*bits as u8; Self::LANES],
                        2 => *registers.row_mut(*to) = [*bits as u16; Self::LANES],
                        4 => *registers.row_mut(*to) = [*bits as u32; Self::LANES],
                        _ => *registers.row_mut(*to) = [*bits; Self::LANES],
                    },
                    Step::ReadFrame { to, row } => self.read_frame(frame, registers, *to, *row),
                    Step::Address { to, region, offset } => {
                        let start = match region {
                            Region::Arguments => frame.arguments,
                            Region::Shared => frame.shared.cast_const(),
                            Region::Context => frame.context.cast_const(),
                        };
                        let address = start.expose_provenance() as u64 + *offset as u64;
                        *registers.row_mut(*to) = [address; Self::LANES];
                    }
                    Step::Atomic { run, to, mask, address, operands } => {
                        run(registers, address, *to, *mask, *operands);
                    }
                    Step::ClearTile { tile, elements } => {
                        ProcessorTile::clear(frame.context.add(*tile as usize).cast(), *elements as u64);
                    }
                    Step::MoveTile { run, tile, address, stride } => {
                        let stride = registers.row::<u32>(*stride)[0] as u64;
                        let memory = address.of_lane(registers, 0);
                        run(frame.context.add(*tile as usize).cast(), memory, stride);
                    }
                    Step::MultiplyTiles { run, tiles } => {
                        let [sum, a, b] = tiles.map(|tile| frame.context.add(tile as usize).cast::<f32>());
                        run(sum, a, b);
                    }
                    Step::Barrier => return next as u32,
                    Step::End => return 0,
                }
            }
        }
    }

    /// # Safety
    ///
    /// The slot is one of the kernel's for what it is about to hold.
    unsafe fn read_frame(&self, frame: &Frame, registers: Registers, to: Slot, row: FrameRow) {
        let first = frame.subgroup * self.lanes;
        let all = |number: u32| [number; Self::LANES];
        // SAFETY: passed on to the caller.
        unsafe {
            match row {
                FrameRow::GroupID(axis) => *registers.row_mut(to) = all(frame.group[axis as usize]),
                FrameRow::GroupsInRow => *registers.row_mut(to) = all(frame.groups),
                FrameRow::GroupCount(axis) => *registers.row_mut(to) = all(frame.count[axis as usize]),
                FrameRow::SubgroupID => *registers.row_mut(to) = all(frame.subgroup),
                FrameRow::Lane => *registers.row_mut(to) = std::array::from_fn(|lane| lane as u32),
                FrameRow::LocalID { below, width } => {
                    *registers.row_mut(to) = std::array::from_fn(|lane| (first + lane as u32) / below % width);
                }
                FrameRow::Exists => {
                    let exists = self.invocations.saturating_sub(first).min(self.lanes);
                    *registers.row_mut(to) = std::array::from_fn(|lane| ((lane as u32) < exists) as u8);
                }
            }
        }
    }
}
