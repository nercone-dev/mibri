//! PTX, the assembly language NVIDIA's driver takes, written without help from
//! NVIDIA's compiler.

mod control;
mod conversions;
mod lanes;
mod memory;
mod operations;
mod tiles;
mod types;

use crate::ir::*;
use std::collections::{HashMap, HashSet};
use std::fmt::Write;

/// Writes one kernel.
///
/// Integers of up to 32 bits are held in registers of 32, extended as their
/// type says, and halves are held as `f32`.
pub struct PTXWriter<'a> {
    kernel: &'a Kernel,
    constants: Vec<Option<Constant>>,
    /// Values the body assigns; the optimizer leaves many without use.
    assigned: Vec<bool>,
    out: String,
    /// How many registers of each class there are.
    registers: HashMap<&'static str, u32>,
    labels: u32,
    /// Where `break` and `continue` go in the loops around.
    loops: Vec<(u32, u32)>,
    /// Values that are the number of the lane.
    lanes: HashSet<ValueID>,
    /// Values that are the number of another lane in the same square of four.
    neighbours: HashSet<ValueID>,
}

impl<'a> PTXWriter<'a> {
    /// The name every program's entry point has.
    pub const ENTRY: &'static str = "mibri_main";
    /// Bytes of arguments a kernel can have, by the specification of PTX.
    pub const MOST_ARGUMENTS: u32 = 32764;
    /// Lanes in a warp.
    pub const LANES: u32 = 32;

    /// The module, for an architecture such as `sm_80`.
    pub fn write(kernel: &'a Kernel, architecture: u32) -> String {
        let mut writer = Self {
            kernel,
            constants: kernel.constants(),
            assigned: kernel.assigned(),
            out: String::new(),
            registers: HashMap::new(),
            labels: 0,
            loops: Vec::new(),
            lanes: HashSet::new(),
            neighbours: HashSet::new(),
        };
        writer.declarations();
        writer.block(&kernel.body);
        writer.line("ret;");
        writer.module(architecture)
    }

    /// Puts what the body needs before it.
    fn module(self, architecture: u32) -> String {
        let kernel = self.kernel;
        // Later versions allow longer blocks, but fewer drivers know them.
        let version = if kernel.argument_size > 4352 { "8.1" } else { "7.0" };
        let mut module = format!(".version {version}\n.target sm_{architecture}\n.address_size 64\n");
        let entry = Self::ENTRY;
        let [x, y, z] = kernel.workgroup;
        // Writing to a string cannot fail.
        let _ = writeln!(module, ".visible .entry {entry}(.param .align 16 .b8 args[{}])", kernel.argument_size);
        let _ = writeln!(module, ".reqntid {x}, {y}, {z}\n{{");
        for (index, shared) in kernel.shared.iter().enumerate() {
            let bytes = shared.length * shared.scalar.size();
            let _ = writeln!(module, "  .shared .align 16 .b8 s{index}[{bytes}];");
        }
        for (index, local) in kernel.locals.iter().enumerate() {
            if let Some(length) = local.length {
                let _ = writeln!(module, "  .local .align 8 .b8 l{index}[{}];", length * local.scalar.size());
            }
        }
        for class in ["p", "r", "d", "f", "g", "h"] {
            if let Some(count) = self.registers.get(class) {
                let _ = writeln!(module, "  .reg .{} %{class}<{count}>;", Self::class_type(class));
            }
        }
        // Constants are literals and need none.
        for (index, scalar) in kernel.values.iter().enumerate() {
            if self.assigned[index] && self.constants[index].is_none() {
                let _ = writeln!(module, "  .reg .{} %v{index};", Self::class_type(Self::class(*scalar)));
            }
        }
        for (index, local) in kernel.locals.iter().enumerate() {
            if local.length.is_none() {
                let _ = writeln!(module, "  .reg .{} %l{index};", Self::class_type(Self::class(local.scalar)));
            }
        }
        for (index, tile) in kernel.tiles.iter().enumerate() {
            let ty = if tile.scalar() == Scalar::F32 { "f32" } else { "b32" };
            let _ = writeln!(module, "  .reg .{ty} %t{index}_<{}>;", Self::parts(tile).len());
        }
        module.push_str(&self.out);
        module.push_str("}\n");
        module
    }

    fn register(&mut self, class: &'static str) -> String {
        let count = self.registers.entry(class).or_insert(0);
        *count += 1;
        format!("%{class}{}", *count - 1)
    }

    fn line(&mut self, text: impl AsRef<str>) {
        self.out.push_str("  ");
        self.out.push_str(text.as_ref());
        self.out.push('\n');
    }

    /// A value as an operand: a literal if it is a constant.
    fn operand(&mut self, id: ValueID) -> String {
        match self.constants[id.0 as usize] {
            Some(constant) if constant.scalar == Scalar::Bool => {
                let register = self.register("p");
                self.line(format!("setp.eq.u32 {register}, {}, 1;", constant.bits));
                register
            }
            Some(constant) => Self::literal(constant),
            None => format!("%v{}", id.0),
        }
    }

    /// A value in a register, for instructions that take no literals.
    fn value(&mut self, id: ValueID) -> String {
        let scalar = self.kernel.scalar(id);
        let operand = self.operand(id);
        if operand.starts_with('%') {
            return operand;
        }
        let register = self.register(Self::class(scalar));
        self.line(format!("mov.{} {register}, {operand};", Self::held(scalar)));
        register
    }

    fn declarations(&mut self) {
        for (index, local) in self.kernel.locals.iter().enumerate() {
            match (local.length, local.scalar) {
                (None, Scalar::Bool) => self.line(format!("setp.ne.u32 %l{index}, 0, 0;")),
                (None, Scalar::F16 | Scalar::F32) => self.line(format!("mov.f32 %l{index}, 0f00000000;")),
                (None, Scalar::F64) => self.line(format!("mov.f64 %l{index}, 0d0000000000000000;")),
                (None, scalar) => self.line(format!("mov.{} %l{index}, 0;", Self::untyped(scalar))),
                (Some(_), _) => {}
            }
        }
    }

    fn copy(&mut self, scalar: Scalar, to: &str, from: &str) {
        if scalar == Scalar::Bool {
            self.line(format!("or.pred {to}, {from}, {from};"));
        } else {
            self.line(format!("mov.{} {to}, {from};", Self::untyped(scalar)));
        }
    }
}
