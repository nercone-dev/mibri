//! Writes a kernel as Rust, for the compiler that builds a program.
//!
//! The function is made of what is in [`lanes`](super::lanes). The writer for Cranelift
//! (`jit/write`) works in the same way. The files and functions for the same steps have the same
//! names there.
//!
//! # Rows
//!
//! What is the same in all lanes is computed once, as a scalar. If lanes differ by a constant
//! step, the scalar of the first one is enough, too. Everything else is a *row*,
//! [`Lanes`](super::lanes::Lanes). [`Data`] is a value in one of these forms, and [`Divergence`]
//! tells which one it gets. Some kernels have a single lane ([`MachineKernel`]): there everything
//! is a scalar, and the compiler finds vectors in the loops by itself.
//!
//! # Masks
//!
//! Where lanes go different ways, the code goes all of them, one after the other. A *mask* says
//! which lanes a statement is for ([`active`](RustWriter::active)): a row whose lanes have all bits
//! set, or none. The others compute as well, but nobody sees it: their variables keep what they
//! hold, their loads go to [`Zeros`], and their stores to the [sink](MachineKernel::SINK). A loop
//! goes on until no lane is left in it. Lanes that `break`, `continue` or `return` are taken out of
//! the masks around.
//!
//! # Barriers
//!
//! At a barrier the function returns a number, its *state*. The caller runs all other subgroups
//! of the workgroup up to the same barrier, and calls the function again with this state.
//!
//! Rust has no jump into the middle of a function, so whatever has a barrier inside is written as
//! a *machine* ([`Code`]): a loop around a `match` over its *parts*. Each of them says which one is
//! next, or returns. The state is the number of the part behind the barrier. Everything without a
//! barrier is a piece of one part, with the `if`s and `loop`s of Rust.
//!
//! Between two calls only the *context* of the subgroup is left. What is read after the barrier is
//! written there before it, and read again behind it ([`barrier`](RustWriter::barrier)). Private
//! arrays and tiles are in the context all the time.
//!
//! [`Zeros`]: crate::compile::processor::machine::Zeros

mod arrays;
mod atomics;
mod code;
mod control;
mod conversions;
mod function;
mod indices;
mod interface;
mod masks;
mod memory;
mod operations;
mod order;
mod subgroups;
mod tiles;
mod types;
mod values;
mod variables;

use crate::compile::processor::ProcessorProgram;
use crate::compile::processor::analysis::{Divergence, Uses};
use crate::compile::processor::machine::MachineKernel;
use crate::ir::loops::Divider;
use crate::ir::*;
use code::{Code, Label};
use indices::Indices;
use order::Order;
use std::collections::HashSet;
use variables::{ScopedVariable, Variable};

/// A function that runs a kernel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RustSource {
    /// The function, which needs all of [`lanes`](super::lanes) in scope.
    pub text: String,
    /// Bytes of context that it needs for each subgroup.
    pub context_size: u32,
    /// Numbers that its values are made of, about.
    pub numbers: u32,
    /// Workgroups that make the best use of its lanes, if one call goes through them together.
    pub groups_together: u32,
    /// Whether there is another function, whose name ends with `_alone`, for a thread that has the
    /// memory of all buffers for itself that the kernel only counts in.
    pub runs_alone: bool,
}

/// How a value is held, as expressions. They are names or constants, so that they can be
/// used more than once. `F16` is held as `f32`, and a `bool` as 32 equal bits in each lane of a row.
#[derive(Clone, Debug)]
enum Data {
    Uniform(String),
    /// The value of the first lane and the difference between lanes.
    Linear(String, u32),
    /// A row.
    Varying(String),
}

/// Where a private variable or array is.
enum LocalSlot {
    Variable(Variable),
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
    masks: Option<[Variable; 2]>,
}

/// Writes one kernel as a function.
pub struct RustWriter<'a> {
    kernel: &'a Kernel,
    divergence: Divergence<'a>,
    lanes: u32,
    uses: Uses<'a>,
    /// Values that say where memory is reached.
    indices: HashSet<ValueID>,
    /// Sums that the compiler may rearrange.
    free: HashSet<ValueID>,
    code: Code,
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
    alive: Option<Variable>,
    /// Lanes the current statement is for; `None` for all.
    active: Option<Variable>,
    /// Variables of the machine that hold something the current statement can see.
    scope: Vec<ScopedVariable>,
}

impl<'a> RustWriter<'a> {
    /// Writes a compute kernel for subgroups of `lanes`, a power of two from 4
    /// to 32, as a function called `name`. The processor has the `features`
    /// when it is called.
    pub fn write(kernel: &Kernel, lanes: u32, name: &str, features: &str) -> Result<RustSource, String> {
        ProcessorProgram::check(kernel, lanes)?;
        let mut source = Self::write_usual(kernel, lanes, name, features);
        if let Some(machine) = MachineKernel::alone(kernel, true) {
            let alone = RustWriter::write_machine(&machine, &format!("{name}_alone"), features);
            source.text += &alone.text;
            source.context_size = source.context_size.max(alone.context_size);
            source.numbers = source.numbers.max(alone.numbers);
            source.runs_alone = true;
        }
        Ok(source)
    }

    fn write_usual(kernel: &Kernel, lanes: u32, name: &str, features: &str) -> RustSource {
        let machine = MachineKernel::of(kernel, lanes, true);
        let Some(rest) = &machine.rest else { return RustWriter::write_machine(&machine, name, features) };
        let [rows, rest] = [(&machine, "rows"), (&**rest, "rest")]
            .map(|(machine, part)| RustWriter::write_machine(machine, &format!("{name}_{part}"), features));
        RustSource {
            text: Self::both(name, features, machine.lanes) + &rows.text + &rest.text,
            context_size: rows.context_size.max(rest.context_size),
            numbers: rows.numbers.max(rest.numbers),
            groups_together: machine.groups_together(),
            runs_alone: false,
        }
    }

    /// A function that gives as many workgroups as there are lanes to one function, and what is left
    /// to another.
    fn both(name: &str, features: &str, lanes: u32) -> String {
        let features =
            if features.is_empty() { String::new() } else { format!("#[target_feature(enable = {features:?})]\n") };
        format!(
            "{features}pub unsafe fn {name}(frame: &Frame, state: u32) -> u32 {{\n\
             \x20   let [rows, rest] = frame.divided({lanes});\n\
             \x20   if rows.groups > 0 {{\n        {name}_rows(&rows, state);\n    }}\n\
             \x20   if rest.groups > 0 {{\n        {name}_rest(&rest, state);\n    }}\n\
             \x20   0\n}}\n"
        )
    }

    fn write_machine(machine: &'a MachineKernel, name: &str, features: &str) -> RustSource {
        let MachineKernel { kernel, lanes, .. } = machine;
        let has_barriers = kernel.contains(&|statement| matches!(statement, Statement::Barrier));
        let mut writer = Self {
            kernel,
            divergence: Divergence::of(kernel, *lanes),
            lanes: *lanes,
            uses: Uses::of(kernel),
            indices: Indices::of(kernel),
            free: Order::free(kernel),
            code: Code::new(has_barriers),
            context_size: MachineKernel::SINK,
            values: vec![None; kernel.values.len()],
            locals: Vec::new(),
            shared: kernel.shared_offsets(),
            tiles: Vec::new(),
            loops: Vec::new(),
            ends: vec![Label::End],
            alive: None,
            active: None,
            scope: Vec::new(),
        };
        writer.declare();
        writer.start_masks();
        if writer.block(&kernel.body) {
            writer.code.line("return 0;");
        }
        let text = writer.signature(name, features) + &writer.code.finish() + "}\n";
        // (A single lane has pointers and lengths beside its number.)
        let numbers = Divider::size(&kernel.body) as u32 * (*lanes).max(4);
        RustSource { text, context_size: writer.context_size, numbers, groups_together: 1, runs_alone: false }
    }

    /// Bytes of the context for something. Gives their offset.
    fn reserve(&mut self, size: u32, alignment: u32) -> u32 {
        let offset = self.context_size.next_multiple_of(alignment);
        self.context_size = offset + size;
        offset
    }
}
