//! PTX, the assembly language NVIDIA's driver takes, written without help from
//! NVIDIA's compiler.
//!
//! [`PTXWriter`] writes the body first, because that shows which registers are needed, and then puts the declarations
//! before it. Methods with a parameter `to` write instructions whose result is in that register afterwards.
//!
//! In the written code `%v1` is a value, `%l1` a local variable, `l1` a local array, `s1` shared memory and `%t1_0` a
//! part of a tile. Other registers have the letter of their class (`PTXWriter::class`).

mod control;
mod conversions;
mod interface;
mod memory;
mod operations;
mod subgroups;
mod tiles;
mod types;

use crate::ir::*;
use std::collections::{HashMap, HashSet};

/// Where `break` and `continue` go in a loop.
#[derive(Clone, Copy)]
struct Loop {
    exit: u32,
    next: u32,
}

/// Writes one kernel.
///
/// Integers of up to 32 bits are held in registers of 32, extended as their
/// type says, and halves are held as `f32`.
pub struct PTXWriter<'a> {
    kernel: &'a Kernel,
    constants: Vec<Option<Constant>>,
    out: String,
    /// How many registers of each class there are.
    registers: HashMap<&'static str, u32>,
    labels: u32,
    /// The loops around, the innermost last.
    loops: Vec<Loop>,
    /// Values that are the number of the lane.
    lanes: HashSet<ValueID>,
    /// Values that are the number of another lane in the same square of four.
    neighbours: HashSet<ValueID>,
}

impl<'a> PTXWriter<'a> {
    /// The name of every kernel's function.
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
            out: String::new(),
            registers: HashMap::new(),
            labels: 0,
            loops: Vec::new(),
            lanes: HashSet::new(),
            neighbours: HashSet::new(),
        };
        writer.clear_locals();
        writer.block(&kernel.body);
        writer.line("ret;");
        let body = std::mem::take(&mut writer.out);
        writer.signature(architecture);
        writer.declarations();
        writer.out + &body + "}\n"
    }

    fn line(&mut self, text: impl AsRef<str>) {
        self.out.push_str("  ");
        self.out.push_str(text.as_ref());
        self.out.push('\n');
    }

    /// A new register.
    fn register(&mut self, class: &'static str) -> String {
        let count = self.registers.entry(class).or_insert(0);
        *count += 1;
        format!("%{class}{}", *count - 1)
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
        self.line(format!("mov.{} {register}, {operand};", Self::type_name(scalar)));
        register
    }
}
