//! What both kinds of machine code do with a kernel first, and what their writers share.
//!
//! A processor is at its best in a long loop that does nothing but compute. [`MachineKernel`]
//! makes one of a kernel:
//!
//! - Invocations that need nothing of each other are not called one subgroup at a time. One
//!   run goes through all workgroups of a row ([`Joiner`]).
//! - Divisions by what stays the same in a loop become multiplications ([`DivisionRemover`]).
//! - Loops, this one among them, are divided, so that most of their rounds have nothing to ask
//!   ([`Divider`]).
//! - Loops that add up integers give a round to each lane where the compiler that comes next
//!   would not find these vectors ([`SumVectorizer`]).

mod divisions;
mod joiner;
mod sums;

use super::analysis::{Divergence, Shape};
use super::tallies::Tally;
use crate::ir::loops::{Divided, Divider, Form};
use crate::ir::*;
use divisions::DivisionRemover;
use joiner::Joiner;
use sums::SumVectorizer;

/// A kernel as machine code goes through it.
pub(super) struct MachineKernel {
    pub(super) kernel: Kernel,
    /// Lanes that a subgroup has now. One where the compiler finds vectors in a loop over
    /// invocations by itself.
    pub(super) lanes: u32,
    /// The same for the workgroups that are left when all lanes have had one of their own: then
    /// this kernel only runs for multiples of so many workgroups.
    pub(super) rest: Option<Box<MachineKernel>>,
}

impl MachineKernel {
    /// Lanes for operations that wait for each other: a processor could start several registers of
    /// them until the first one is done.
    const LANES_FOR_CHAINS: u32 = 16;

    /// Lanes of the shortest row, one vector of words.
    const LEAST_LANES: u32 = 4;

    /// Bytes at the start of each context that nobody reads. Lanes that must not write to
    /// memory write there, as they read from [`Zeros`].
    pub(super) const SINK: u32 = 64;

    /// Prepares a kernel for subgroups of `lanes`. `finds_vectors` says whether the compiler
    /// that comes next makes vectors of plain loops.
    pub(super) fn of(kernel: &Kernel, lanes: u32, finds_vectors: bool) -> Self {
        if !Self::joins_groups(kernel) {
            return Self {
                kernel: Self::divide(kernel.clone(), lanes, false, finds_vectors).kernel,
                lanes,
                rest: None,
            };
        }
        let together = Joiner::join(kernel, 1, Joiner::together(kernel));
        let Divided { kernel: single, form, is_plain } = Self::divide(together, 1, true, finds_vectors);
        // Sums that the compiler makes no vectors of are added up in lanes. (Everything else in the
        // kernel gets a single lane then.)
        let is_worth_it = if finds_vectors {
            is_plain && SumVectorizer::is_needed(&single)
        } else {
            form == Form::Single || is_plain && SumVectorizer::is_worth_it(kernel)
        };
        if is_worth_it && let Some(kernel) = SumVectorizer::run(&single) {
            return Self { kernel, lanes: SumVectorizer::LANES, rest: None };
        }
        if matches!(form, Form::Plain | Form::Single) {
            return Self::single(single, finds_vectors);
        }
        // Nobody sees how many lanes there are. But in rows that end in another workgroup than they
        // started in, all that depends on the workgroup would differ from lane to lane.
        let more = lanes.max(Self::LANES_FOR_CHAINS);
        let has_whole_rows = kernel.workgroup[0] == 1 || kernel.workgroup[0].is_multiple_of(more);
        let lanes = if form == Form::Chains && has_whole_rows { more } else { lanes };
        let rows = Self::divide(Joiner::join(kernel, lanes, 1), lanes, true, finds_vectors).kernel;
        // A workgroup of one invocation is one that keeps a processor busy, so there may be fewer of
        // them than lanes.
        let rest = (kernel.workgroup[0] == 1).then(|| Box::new(Self::single(single, finds_vectors)));
        Self { kernel: rows, lanes, rest }
    }

    /// The kernel for a thread that has the memory of all of its [tallies](Tally) for itself: it changes
    /// them without atomic operations, one invocation after the other. `None` if there are other ones.
    pub(super) fn alone(kernel: &Kernel, finds_vectors: bool) -> Option<Self> {
        let kernel = Tally::without_atomics(kernel).filter(Self::joins_groups)?;
        let together = Joiner::join(&kernel, 1, Joiner::together(&kernel));
        Some(Self::single(Self::divide(together, 1, true, finds_vectors).kernel, finds_vectors))
    }

    /// A kernel that goes through invocations one after the other.
    fn single(kernel: Kernel, finds_vectors: bool) -> Self {
        // (Without vectors there are as few lanes as a row can have, which all do the same.)
        let lanes = if finds_vectors { 1 } else { Self::LEAST_LANES };
        Self { kernel, lanes, rest: None }
    }

    /// Workgroups that make the best use of the lanes, if they are taken together.
    pub(super) fn groups_together(&self) -> u32 {
        if self.rest.is_some() { self.lanes } else { 1 }
    }

    /// A kernel for the interpreter whose lanes go through all invocations of a row of
    /// workgroups, if one of these alone would leave half of the lanes or more without work.
    pub(super) fn of_small_groups(kernel: &Kernel, lanes: u32) -> Option<Kernel> {
        let is_small = kernel.workgroup.iter().product::<u32>() <= lanes / 2;
        (is_small && Self::joins_groups(kernel)).then(|| Joiner::join(kernel, lanes, 1))
    }

    /// Whether one run goes through all workgroups of a row: no invocation can tell which
    /// others run beside it.
    pub(super) fn joins_groups(kernel: &Kernel) -> bool {
        // The end of an invocation becomes the end of a round, which only the loop over
        // invocations has.
        let returns_from_loop = |statement: &Statement| {
            matches!(statement, Statement::For { .. } | Statement::While { .. })
                && statement.contains(&|inner| matches!(inner, Statement::Return))
        };
        kernel.is_independent() && !kernel.contains(&returns_from_loop)
    }

    /// What puts two lanes together in an operation of a subgroup.
    pub(super) const fn combination(op: SubgroupOp) -> BinaryOp {
        match op {
            SubgroupOp::Add | SubgroupOp::ExclusiveAdd | SubgroupOp::InclusiveAdd => BinaryOp::Add,
            SubgroupOp::Mul => BinaryOp::Mul,
            SubgroupOp::Min => BinaryOp::Min,
            SubgroupOp::Max => BinaryOp::Max,
            SubgroupOp::And => BinaryOp::And,
            SubgroupOp::Or => BinaryOp::Or,
            SubgroupOp::Xor => BinaryOp::Xor,
        }
    }

    /// What lanes that change one place can do among themselves first, so that memory is changed
    /// once for all of them. `None` if each has to go there.
    pub(super) const fn reduction(op: AtomicOp) -> Option<SubgroupOp> {
        match op {
            AtomicOp::Load | AtomicOp::Store | AtomicOp::Exchange => None,
            AtomicOp::Add | AtomicOp::Sub => Some(SubgroupOp::Add),
            AtomicOp::Min => Some(SubgroupOp::Min),
            AtomicOp::Max => Some(SubgroupOp::Max),
            AtomicOp::And => Some(SubgroupOp::And),
            AtomicOp::Or => Some(SubgroupOp::Or),
            AtomicOp::Xor => Some(SubgroupOp::Xor),
        }
    }

    /// [`Divider::run`] with what is known about the lanes.
    fn divide(mut kernel: Kernel, lanes: u32, is_joined: bool, finds_vectors: bool) -> Divided {
        DivisionRemover::run(&mut kernel);
        let divergence = Divergence::of(&kernel, lanes);
        let varying = (0..kernel.values.len() as u32).map(|id| divergence.shape(ValueID(id)) != Shape::Uniform);
        let varying = varying.collect();
        Divider::run(kernel, varying, lanes, is_joined, finds_vectors)
    }
}

/// Where lanes are after a statement was written.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Next {
    /// At the statement after it.
    Statement,
    /// At the end of its block: all lanes that were here have left it.
    End,
    /// Somewhere else: the statement jumped away.
    Elsewhere,
}

/// Memory that lanes read which must not touch any, so that there is no branch for them.
#[repr(align(64))]
pub(super) struct Zeros([u8; 64]);

impl Zeros {
    #[inline(always)]
    pub(super) fn address() -> *const u8 {
        static ZEROS: Zeros = Zeros([0; 64]);
        ZEROS.0.as_ptr()
    }
}
