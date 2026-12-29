//! What both kinds of machine code do with a kernel first, and what their writers share.
//!
//! A processor is at its best in a long loop that does nothing but compute. [`MachineKernel`]
//! makes one of a kernel:
//!
//! - Invocations that need nothing of each other are not called one subgroup at a time. One
//!   run goes through all workgroups of a row ([`Joiner`]).
//! - Loops, this one among them, are divided, so that most of their rounds have nothing to ask
//!   ([`Divider`]).
//! - Loops that add up integers give a round to each lane where the compiler that comes next
//!   would not find these vectors ([`SumVectorizer`]).

mod joiner;
mod sums;

use super::analysis::{Divergence, Shape};
use crate::ir::loops::{Divider, Form};
use crate::ir::*;
use joiner::Joiner;
use sums::SumVectorizer;

/// A kernel as machine code goes through it.
pub(super) struct MachineKernel {
    pub(super) kernel: Kernel,
    /// Lanes that a subgroup has now. One where the compiler finds vectors in a loop over
    /// invocations by itself.
    pub(super) lanes: u32,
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
            return Self { kernel: Self::divide(kernel.clone(), lanes, false).0, lanes };
        }
        let (single, form) = Self::divide(Joiner::join(kernel, 1, Joiner::together(kernel)), 1, true);
        let is_plain = form == Form::Plain || kernel.workgroup[0] == 1;
        // Compilers know no products of four bytes that they could make of plain code.
        let has_products = single.uses(&|op| matches!(op, Op::Dot4 { .. }));
        // (Everything else in the kernel gets a single lane then. A compiler that finds vectors has
        // no other way for these products.)
        if is_plain
            && (if finds_vectors { has_products } else { SumVectorizer::is_worth_it(kernel) })
            && let Some(kernel) = SumVectorizer::run(&single)
        {
            return Self { kernel, lanes: SumVectorizer::LANES };
        }
        if finds_vectors && is_plain {
            return Self { kernel: single, lanes: 1 };
        }
        // Nobody sees how many lanes there are.
        let lanes = if form == Form::Chains { lanes.max(Self::LANES_FOR_CHAINS) } else { lanes };
        // A workgroup of one invocation is one that keeps a processor busy: lanes do not share it,
        // and there are as few as a row can have.
        let (sharing, lanes) = if kernel.workgroup[0] == 1 { (1, Self::LEAST_LANES) } else { (lanes, lanes) };
        Self { kernel: Self::divide(Joiner::join(kernel, sharing, 1), lanes, true).0, lanes }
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
    fn divide(kernel: Kernel, lanes: u32, is_joined: bool) -> (Kernel, Form) {
        let divergence = Divergence::of(&kernel, lanes);
        let varying = (0..kernel.values.len() as u32).map(|id| divergence.shape(ValueID(id)) != Shape::Uniform);
        let varying = varying.collect();
        Divider::run(kernel, varying, lanes, is_joined)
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
