//! Kernels without machine code of their own.
//!
//! A kernel becomes a list of steps. Each does one operation for all lanes of
//! a subgroup, with a function of this library whose loop over the lanes the
//! compiler turned into vectors. Finding the next step takes time only once
//! for all lanes, which makes this many times as fast as going through the
//! kernel for each invocation.
//!
//! Every value is a row: one element for each lane, in the context of the
//! subgroup. All state is there, so that a barrier only has to remember the
//! step after it.

mod memory;
mod operations;
mod write;

use super::Frame;
use super::tile::{Multiply, ProcessorTile, Transfer};
use crate::ir::{Kernel, Scalar};
use memory::{Atomic, Load, Place, Store};
use write::Writer;

/// One element for each lane.
type Row<T> = [T; Interpreter::LANES];

/// Where a row is, in bytes from the start of the context.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Slot(u32);

/// The context of a subgroup.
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
type Compute = unsafe fn(Registers, Slot, [Slot; 3]);

/// Something that is the same in all lanes, or counts them, and that the
/// frame tells.
#[derive(Clone, Copy)]
enum Known {
    Group(u8),
    Count(u8),
    Subgroup,
    /// 0, 1, 2, ...
    Lane,
    /// The position in the workgroup along an axis that is `width` long, with
    /// `below` invocations between two steps along it.
    Position {
        below: u32,
        width: u32,
    },
    /// Whether there is an invocation for the lane.
    Exists,
}

/// Where an address starts.
#[derive(Clone, Copy)]
enum Start {
    Arguments,
    Shared,
    Context,
}

enum Step {
    Compute {
        run: Compute,
        to: Slot,
        from: [Slot; 3],
    },
    /// The same bits in all lanes; elements have `size` bytes.
    Fill {
        to: Slot,
        size: u32,
        bits: u64,
    },
    Know {
        to: Slot,
        what: Known,
    },
    Address {
        to: Slot,
        start: Start,
        offset: u32,
    },
    Load {
        run: Load,
        to: Slot,
        mask: Slot,
        place: Box<Place>,
    },
    Store {
        run: Store,
        from: Slot,
        mask: Slot,
        place: Box<Place>,
    },
    /// The last two are the value, and what a compare-exchange expects.
    Atomic {
        run: Atomic,
        to: Slot,
        mask: Slot,
        place: Box<Place>,
        with: [Slot; 2],
    },
    ClearTile {
        tile: u32,
        elements: u32,
    },
    /// What the first lane says counts for all.
    MoveTile {
        run: Transfer,
        tile: u32,
        place: Box<Place>,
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
    /// What prepares a context: numbers and addresses that are the same for
    /// every workgroup.
    fixed: Vec<Step>,
    steps: Vec<Step>,
    kernel: Extent,
}

/// What the steps have to know about the kernel.
struct Extent {
    lanes: u32,
    invocations: u32,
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

    /// Prepares a kernel for subgroups of `lanes`, and tells how many bytes of
    /// context it needs.
    pub fn compile(kernel: &Kernel, lanes: u32) -> Result<(Self, u32), String> {
        let (fixed, steps, size) = Writer::write(kernel, lanes)?;
        let kernel = Extent { lanes, invocations: kernel.workgroup.iter().product() };
        Ok((Self { fixed, steps, kernel }, size))
    }

    /// Prepares the context of a subgroup for all workgroups.
    ///
    /// # Safety
    ///
    /// As for [`ProcessorProgram::prepare`](super::ProcessorProgram::prepare).
    pub unsafe fn prepare(&self, frame: &Frame) {
        // SAFETY: passed on to the caller.
        unsafe { self.follow(&self.fixed, frame, 0) };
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
                    Step::Load { run, to, mask, place } => run(registers, place, *to, *mask),
                    Step::Store { run, from, mask, place } => run(registers, place, *from, *mask),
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
                    Step::Know { to, what } => self.know(frame, registers, *to, *what),
                    Step::Address { to, start, offset } => {
                        let start = match start {
                            Start::Arguments => frame.arguments,
                            Start::Shared => frame.shared.cast_const(),
                            Start::Context => frame.context.cast_const(),
                        };
                        let address = start.expose_provenance() as u64 + *offset as u64;
                        *registers.row_mut(*to) = [address; Self::LANES];
                    }
                    Step::Atomic { run, to, mask, place, with } => run(registers, place, *to, *mask, *with),
                    Step::ClearTile { tile, elements } => {
                        ProcessorTile::clear(frame.context.add(*tile as usize).cast(), *elements as u64);
                    }
                    Step::MoveTile { run, tile, place, stride } => {
                        let stride = registers.row::<u32>(*stride)[0] as u64;
                        let memory = place.address(registers, 0);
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
    unsafe fn know(&self, frame: &Frame, registers: Registers, to: Slot, what: Known) {
        let first = frame.subgroup * self.kernel.lanes;
        let all = |number: u32| [number; Self::LANES];
        // SAFETY: passed on to the caller.
        unsafe {
            match what {
                Known::Group(axis) => *registers.row_mut(to) = all(frame.group[axis as usize]),
                Known::Count(axis) => *registers.row_mut(to) = all(frame.count[axis as usize]),
                Known::Subgroup => *registers.row_mut(to) = all(frame.subgroup),
                Known::Lane => *registers.row_mut(to) = std::array::from_fn(|lane| lane as u32),
                Known::Position { below, width } => {
                    *registers.row_mut(to) = std::array::from_fn(|lane| (first + lane as u32) / below % width);
                }
                Known::Exists => {
                    let exists = self.kernel.invocations.saturating_sub(first).min(self.kernel.lanes);
                    *registers.row_mut(to) = std::array::from_fn(|lane| ((lane as u32) < exists) as u8);
                }
            }
        }
    }
}
