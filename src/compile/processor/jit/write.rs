//! Writes a kernel as a function of Cranelift.
//!
//! The writer of Rust for kernels that are compiled with a program (`precompiled/write`) works in
//! the same way. The files and functions for the same steps have the same names there.
//!
//! # Rows
//!
//! What is the same in all lanes is computed once, as a scalar. If lanes differ by a constant
//! step, the scalar of the first one is enough, too. Everything else is a *row*: a list of
//! vectors of 128 bits, the only ones that Cranelift has for every processor. Each of them holds
//! four lanes, or two of 64 bits. [`Data`] is a value in one of these forms, and [`Divergence`]
//! tells which one it gets.
//!
//! # Masks
//!
//! Where lanes go different ways, the code goes all of them, one after the other. A *mask* says
//! which lanes a statement is for ([`active`](CraneliftWriter::active)): a row whose lanes have all
//! bits set, or none. The others compute as well, but nobody sees it: their variables keep what
//! they hold, their loads go to [`Zeros`], and their stores to the [sink](MachineKernel::SINK). A
//! loop goes on until no lane is left in it. Lanes that `break`, `continue` or `return` are taken
//! out of the masks around.
//!
//! # Barriers
//!
//! At a barrier the function returns a number, its *state*. The caller runs all other subgroups
//! of the workgroup up to the same barrier, and calls the function again with this state, which
//! begins with a jump to where that barrier was ([`resumes`](CraneliftWriter::resumes)).
//!
//! Between two calls only the *context* of the subgroup is left. What is read after the barrier is
//! written there before it, and read again behind it ([`barrier`](CraneliftWriter::barrier)).
//! Private arrays and tiles are in the context all the time.
//!
//! [`Zeros`]: crate::compile::processor::machine::Zeros

mod arrays;
mod atomics;
mod control;
mod conversions;
mod elements;
mod interface;
mod library;
mod masks;
mod memory;
mod operations;
mod subgroups;
mod tiles;
mod types;
mod values;
mod variables;

use super::JITCode;
use crate::compile::processor::analysis::{Divergence, Shape, Uses};
use crate::compile::processor::machine::MachineKernel;
use crate::ir::*;
use cranelift_codegen::ir::types::I32;
use cranelift_codegen::ir::{Block as Label, InstBuilder, StackSlot, Type, Value};
use cranelift_codegen::isa::{CallConv, TargetFrontendConfig};
use cranelift_frontend::{FunctionBuilder, Switch, Variable};
use interface::FrameValues;
use std::collections::HashMap;
use variables::ScopedVariable;

/// How a value is held. Integers of up to 32 bits are extended to 32 bits as
/// their type says, `F16` is held as `F32`, and a `Bool` is a byte if uniform
/// and otherwise 32 equal bits in each lane.
#[derive(Clone, Debug)]
enum Data {
    Uniform(Value),
    /// The value of the first lane and the difference between lanes.
    Linear(Value, u32),
    /// A row.
    Varying(Vec<Value>),
    /// Variables that hold a value of this shape.
    Kept(Shape, Vec<Variable>),
}

/// Whether an operation is for one lane or for a row.
#[derive(Clone, Copy, PartialEq)]
enum Width {
    Scalar,
    Vector,
}

/// Where a private variable or array is.
enum LocalSlot {
    Variable(Vec<Variable>),
    /// The offset in the context. Each element is a row.
    Array(u32),
}

/// A loop around the statement being written.
#[derive(Clone)]
struct Loop {
    next: Label,
    exit: Label,
    /// For loops that lanes leave at different times: the lanes that are still
    /// in the loop, and those that are still in this round.
    masks: Option<[Vec<Variable>; 2]>,
}

/// Writes one kernel as a function of Cranelift.
pub(super) struct CraneliftWriter<'a, 'b> {
    kernel: &'a Kernel,
    divergence: &'a Divergence<'a>,
    lanes: u32,
    uses: Uses<'a>,
    /// Builds the function: `b.ins()` adds an instruction.
    b: FunctionBuilder<'b>,
    call: CallConv,
    frame: FrameValues,
    /// The end of the function.
    end: Label,
    /// Where the function goes on after each barrier: at the first one with state 1.
    resumes: Vec<Label>,
    context_size: u32,
    values: Vec<Option<Data>>,
    locals: Vec<LocalSlot>,
    /// Offsets in the shared memory.
    shared: Vec<u32>,
    /// Offsets in the context.
    tiles: Vec<u32>,
    loops: Vec<Loop>,
    /// The ends of the blocks around the current statement.
    ends: Vec<Label>,
    /// Lanes that have not returned, if they return at different times.
    alive: Option<Vec<Variable>>,
    /// Lanes the current statement is for; `None` for all.
    active: Option<Vec<Variable>>,
    /// Variables that hold something the current statement can see.
    scope: Vec<ScopedVariable>,
    /// Variables that hold nothing any more, to be used again. Cranelift keeps a table of all
    /// blocks for each variable: with new ones each time that took gigabytes.
    spare: HashMap<Type, Vec<ScopedVariable>>,
    /// Memory where shuffles look for the lanes of a value.
    lookup: Option<StackSlot>,
}

impl<'a, 'b> CraneliftWriter<'a, 'b> {
    /// Writes the function and gives the bytes of context it needs.
    pub fn write(
        kernel: &'a Kernel,
        divergence: &'a Divergence<'a>,
        lanes: u32,
        mut b: FunctionBuilder<'b>,
        config: TargetFrontendConfig,
    ) -> u32 {
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        b.switch_to_block(entry);
        let (frame, state) = (b.block_params(entry)[0], b.block_params(entry)[1]);
        let frame = FrameValues::read(&mut b, kernel, lanes, frame);
        let end = b.create_block();
        let mut writer = Self {
            kernel,
            divergence,
            lanes,
            uses: Uses::of(kernel),
            b,
            call: config.default_call_conv,
            frame,
            end,
            resumes: Vec::new(),
            context_size: MachineKernel::SINK,
            values: vec![None; kernel.values.len()],
            locals: Vec::new(),
            shared: kernel.shared_offsets(),
            tiles: Vec::new(),
            loops: Vec::new(),
            ends: Vec::new(),
            alive: None,
            active: None,
            scope: Vec::new(),
            spare: HashMap::new(),
            lookup: None,
        };
        let (start, dispatch) = (writer.b.create_block(), writer.b.create_block());
        writer.b.ins().jump(dispatch, &[]);
        writer.b.switch_to_block(start);
        writer.declare();
        writer.start_masks();
        if writer.block(&kernel.body) {
            writer.b.ins().jump(end, &[]);
        }
        writer.b.switch_to_block(end);
        let done = writer.b.ins().iconst(I32, 0);
        writer.b.ins().return_(&[done]);
        writer.b.switch_to_block(dispatch);
        let mut switch = Switch::new();
        for (state, resume) in (1..).zip(&writer.resumes) {
            switch.set_entry(state, *resume);
        }
        switch.emit(&mut writer.b, state, start);
        writer.b.seal_all_blocks();
        writer.b.finalize(config);
        writer.context_size
    }

    /// Whether so much was written that nobody will compile it.
    fn is_too_large(&self) -> bool {
        self.b.func.dfg.num_insts() > JITCode::MOST_INSTRUCTIONS
    }

    /// Bytes of the context for something. Gives their offset.
    fn reserve(&mut self, size: u32, alignment: u32) -> u32 {
        let offset = self.context_size.next_multiple_of(alignment);
        self.context_size = offset + size;
        offset
    }
}
