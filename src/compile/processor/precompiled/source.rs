//! Kernels as Rust, for the compiler that builds a program.
//!
//! A subgroup is one call of a function, or a round of the loop in it where a call goes
//! through many ([`Rows`]). Every value that differs between its
//! lanes becomes a row of [`Lanes`](super::lanes::Lanes), and every value that
//! does not stays a scalar. Conditions that differ between lanes turn into
//! masks. A barrier ends the function, which the caller enters again at that
//! point once every subgroup of the workgroup has come so far: whatever has a
//! barrier inside is written as a machine that goes from one part to the next,
//! and everything else with the `if`s and `loop`s of Rust.

mod arithmetic;
mod atomic;
mod control;
mod indices;
mod masks;
mod memory;
mod subgroup;
mod text;
mod values;

use crate::compile::processor::ProcessorProgram;
use crate::compile::processor::analysis::Analysis;
use crate::compile::processor::rows::Rows;
use crate::compile::processor::tile::ProcessorTile;
use crate::compile::processor::uses::{Span, Uses};
use crate::ir::loops::Divider;
use crate::ir::*;
use indices::Indices;
use std::collections::{HashMap, HashSet};
use std::fmt::Write;

/// A function that runs a kernel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RustSource {
    /// The function, which needs all of [`lanes`](super::lanes) in scope.
    pub text: String,
    /// Bytes of context that it needs for each subgroup.
    pub context_size: u32,
    /// Numbers that its values are made of, about.
    pub numbers: u32,
}

/// The type of a variable of the function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Held {
    scalar: Scalar,
    is_row: bool,
}

/// Expressions for a value. They are names or constants, so that they can be
/// used more than once.
#[derive(Clone, Debug)]
enum Data {
    Uniform(String),
    /// The value of the first lane and the difference between lanes.
    Linear(String, u32),
    Varying(String),
}

/// Something that changes.
#[derive(Clone, Debug)]
struct Variable {
    name: String,
    held: Held,
}

enum LocalSlot {
    Variable(Variable),
    /// The offset in the context. Each element is a row.
    Array(u32),
}

/// A place to go to.
#[derive(Clone, Copy, Debug)]
enum Label {
    /// Behind a block or loop with this number.
    Behind(u32),
    /// A part of the machine.
    Part(u32),
    /// The end of the kernel.
    End,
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

/// What is written after a statement.
#[derive(Clone, Copy, PartialEq)]
enum Next {
    /// The statement after it.
    Statement,
    /// The end of its block: all lanes that were here have left it.
    End,
    /// Something else: the statement jumped away.
    Elsewhere,
}

/// How the lanes of a subgroup reach memory. The conditions say whether the
/// element, or all of the row, is inside of the bound.
enum Reach {
    /// All at the same address.
    Same(String, Option<String>),
    /// At neighbouring addresses, from this one on.
    Row(String, Option<String>),
    /// At addresses that grow by so many bytes.
    Strided(String, u32, Option<String>),
    /// Each for itself.
    Lanes,
}

/// Writes one kernel as a function.
pub struct RustWriter<'a> {
    kernel: &'a Kernel,
    analysis: Analysis<'a>,
    lanes: u32,
    uses: Uses<'a>,
    indices: HashSet<ValueID>,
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
    /// Whether the current statement is one of the machine and not inside of
    /// something that has no barrier.
    is_machine: bool,
    /// What the machine has to keep at a barrier, of what the current statement
    /// can see.
    scope: Vec<Variable>,
    /// Where those of the scope that are values or variables of the kernel are needed. (All
    /// others are, everywhere.)
    spans: HashMap<String, Span>,
    /// Offsets in the context of what was kept.
    kept: Vec<(String, u32)>,
    context_size: u32,
    /// Variables of the function, which all parts of the machine can see.
    declarations: String,
    code: String,
    parts: Vec<String>,
    /// The part that is being written.
    part: usize,
    names: u32,
    /// Blocks and loops that something jumps behind.
    targets: HashSet<u32>,
    depth: usize,
}

impl<'a> RustWriter<'a> {
    /// Bytes at the start of the context that stray writes go to.
    const SINK: u32 = 64;

    /// Writes a compute kernel for subgroups of `lanes`, a power of two from 4
    /// to 32, as a function called `name`. The processor has the `features`
    /// when it is called.
    pub fn write(kernel: &Kernel, lanes: u32, name: &str, features: &str) -> Result<RustSource, String> {
        ProcessorProgram::check(kernel, lanes)?;
        let rows = Rows::of(kernel, lanes, true);
        Ok(RustWriter::write_rows(&rows, name, features))
    }

    fn write_rows(rows: &'a Rows, name: &str, features: &str) -> RustSource {
        let Rows { kernel, lanes } = rows;
        let lanes = *lanes;
        let mut shared = Vec::new();
        let mut size = 0;
        for array in &kernel.shared {
            shared.push(size);
            size += (array.length * array.scalar.size()).next_multiple_of(16);
        }
        let analysis = Analysis::new(kernel, lanes);
        let has_barriers = kernel.contains(&|s| matches!(s, Statement::Barrier));
        let mut writer = Self {
            kernel,
            lanes,
            uses: Uses::of(kernel),
            indices: Indices::of(kernel),
            values: vec![None; kernel.values.len()],
            locals: Vec::new(),
            shared,
            tiles: Vec::new(),
            loops: Vec::new(),
            ends: vec![Label::End],
            alive: None,
            active: None,
            is_machine: has_barriers,
            scope: Vec::new(),
            spans: HashMap::new(),
            kept: Vec::new(),
            context_size: Self::SINK,
            declarations: String::new(),
            code: String::new(),
            parts: vec![String::new()],
            part: 0,
            names: 0,
            targets: HashSet::new(),
            depth: 1,
            analysis,
        };
        writer.declare();
        if writer.block(&kernel.body) {
            writer.line("return 0;");
        }
        // (A single lane has pointers and lengths beside its number.)
        let numbers = Divider::size(&kernel.body) as u32 * lanes.max(4);
        RustSource { text: writer.function(name, features), context_size: writer.context_size, numbers }
    }

    fn function(&mut self, name: &str, features: &str) -> String {
        let mut text = String::new();
        if !features.is_empty() {
            let _ = writeln!(text, "#[target_feature(enable = {features:?})]");
        }
        let _ = writeln!(text, "pub unsafe fn {name}(frame: &Frame, state: u32) -> u32 {{");
        let _ = writeln!(text, "    type V = {};", if features.is_empty() { "Usual" } else { "AVX2" });
        text += "    let arguments = frame.arguments.cast_mut();\n";
        text += "    let shared = frame.shared;\n";
        text += "    let context = frame.context;\n";
        let _ = writeln!(text, "    let first = frame.subgroup * {};", self.lanes);
        for (index, parameter) in self.kernel.parameters.iter().enumerate() {
            if let Parameter::Buffer { offset, .. } = parameter {
                let _ =
                    writeln!(text, "    let p{index} = Memory::start(Memory::read::<u64>(arguments.add({offset})));");
            }
        }
        // (If no barrier can be reached, there is one part, which may be written as a machine.)
        if self.declarations.is_empty() && self.parts.len() == 1 {
            text += &self.code;
        } else {
            self.parts[self.part] = std::mem::take(&mut self.code);
            text += &self.declarations;
            text += "    let mut part = state;\n    'machine: loop {\n        match part {\n";
            for (index, part) in self.parts.iter().enumerate() {
                let _ = writeln!(text, "            {index} => {{\n{part}            }}");
            }
            text += "            _ => return 0,\n        }\n    }\n";
        }
        text += "}\n";
        text
    }

    fn declare(&mut self) {
        for (index, local) in (0..).zip(&self.kernel.locals) {
            let slot = match local.length {
                Some(length) => {
                    let offset = self.context_size.next_multiple_of(64);
                    self.context_size = offset + length * self.lanes * Self::lane_size(local.scalar);
                    LocalSlot::Array(offset)
                }
                None => {
                    let held = Held { scalar: local.scalar, is_row: self.analysis.is_local_varying(LocalID(index)) };
                    let zero = format!("<{}>::default()", self.type_name(held));
                    let variable = self.variable(held, &zero);
                    self.spans.insert(variable.name.clone(), self.uses.locals[index as usize]);
                    LocalSlot::Variable(variable)
                }
            };
            self.locals.push(slot);
        }
        for tile in &self.kernel.tiles {
            let offset = self.context_size.next_multiple_of(64);
            self.context_size = offset + ProcessorTile::size(tile);
            self.tiles.push(offset);
        }
        // The last subgroup of a workgroup may be incomplete.
        let invocations = self.kernel.workgroup.iter().product::<u32>();
        if !invocations.is_multiple_of(self.lanes) {
            let value = format!(
                "<u32 as NumberRows<V>>::lt_row(Lanes::count(first, 1), {})",
                self.splat(Scalar::U32, &format!("{invocations}u32"))
            );
            self.active = Some(self.mask(&value));
        }
        if self.analysis.returns_diverge() {
            let mask = self.active_mask();
            self.alive = Some(self.mask(&mask));
        }
    }
}
