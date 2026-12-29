//! Source code in the Metal Shading Language and in HIP's C++.
//!
//! [`CWriter`] writes what both languages have in common. What they only call differently is in [`Dialect`]; where they
//! need different code, the method for it matches on the dialect. Functions and types named `mibri_...` or `Mibri...`
//! are defined in the preludes beside this file.
//!
//! In the written code `v1` is a value, `l1` a local variable or array, `s1` shared memory, `p1` a buffer and `t1` a
//! tile.

mod control;
mod conversions;
mod dialect;
mod interface;
mod memory;
mod operations;
mod subgroups;
mod textures;
mod tiles;
mod types;

pub use dialect::Dialect;

use crate::ir::*;

/// Writes one kernel or shader.
pub struct CWriter<'a> {
    kernel: &'a Kernel,
    dialect: Dialect,
    constants: Vec<Option<Constant>>,
    out: String,
    indent: usize,
}

impl<'a> CWriter<'a> {
    /// The name of every kernel's function.
    pub const ENTRY: &'static str = "mibri_main";
    /// The name of every vertex shader's function.
    pub const VERTEX_ENTRY: &'static str = "mibri_vertex";
    /// The name of every fragment shader's function.
    pub const FRAGMENT_ENTRY: &'static str = "mibri_fragment";

    /// The function, without the [prelude](Self::prelude) it needs.
    pub fn write(dialect: Dialect, kernel: &'a Kernel) -> String {
        let mut writer = Self { kernel, dialect, constants: kernel.constants(), out: String::new(), indent: 0 };
        writer.signature();
        writer.declarations();
        writer.inputs();
        writer.block(&kernel.body);
        writer.outputs();
        writer.close("}");
        if kernel.stage == Stage::Fragment {
            writer.line("");
        }
        writer.out
    }

    /// Definitions the written code uses.
    pub fn prelude(dialect: Dialect) -> &'static str {
        match dialect {
            Dialect::Metal => include_str!("c/prelude.metal"),
            Dialect::HIP => include_str!("c/prelude.hip"),
        }
    }

    /// Definitions for kernels with [tensors](Self::has_tensors), which come
    /// before the others.
    pub fn tensor_prelude() -> &'static str {
        include_str!("c/tensors.metal")
    }

    fn line(&mut self, text: impl AsRef<str>) {
        for _ in 0..self.indent {
            self.out.push_str("  ");
        }
        self.out.push_str(text.as_ref());
        self.out.push('\n');
    }

    /// Writes a line that begins a block.
    fn open(&mut self, text: impl AsRef<str>) {
        self.line(text);
        self.indent += 1;
    }

    /// Writes a line that ends a block.
    fn close(&mut self, text: &str) {
        self.indent -= 1;
        self.line(text);
    }

    /// A value as an operand: a literal if it is a constant.
    fn value(&self, id: ValueID) -> String {
        match self.constants[id.0 as usize] {
            Some(constant) => self.literal(constant),
            None => format!("v{}", id.0),
        }
    }
}
