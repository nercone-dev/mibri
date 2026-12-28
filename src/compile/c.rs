//! Source code in the Metal Shading Language and in HIP's C++, which differ in
//! names more than in structure.

mod control;
mod interface;
mod memory;
mod operations;
mod textures;
mod tiles;
mod types;

use crate::ir::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dialect {
    Metal,
    HIP,
}

/// Writes one kernel or shader.
pub struct CWriter<'a> {
    dialect: Dialect,
    kernel: &'a Kernel,
    constants: Vec<Option<Constant>>,
    out: String,
    indent: usize,
}

impl<'a> CWriter<'a> {
    /// The name every program's entry point has.
    pub const ENTRY: &'static str = "mibri_main";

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

    /// Whether the kernel uses matrix units that Metal calls tensor operations:
    /// all tiles but those of 8 x 8 elements, which are SIMD-group matrices.
    pub fn has_tensors(kernel: &Kernel) -> bool {
        kernel.tiles.iter().any(Self::has_other_shape)
    }

    /// The function with everything it needs. Shaders are named by their
    /// stage, so that both fit into one library.
    pub fn write(dialect: Dialect, kernel: &'a Kernel) -> String {
        let mut writer = Self { dialect, kernel, constants: kernel.constants(), out: String::new(), indent: 0 };
        match (dialect, kernel.stage) {
            (Dialect::HIP, _) => writer.hip_kernel(),
            (Dialect::Metal, Stage::Compute) => writer.metal_kernel(),
            (Dialect::Metal, Stage::Vertex) => writer.metal_vertex(),
            (Dialect::Metal, Stage::Fragment) => writer.metal_fragment(),
        }
        writer.out
    }

    fn line(&mut self, text: impl AsRef<str>) {
        for _ in 0..self.indent {
            self.out.push_str("  ");
        }
        self.out.push_str(text.as_ref());
        self.out.push('\n');
    }

    fn open(&mut self, text: impl AsRef<str>) {
        self.line(text);
        self.indent += 1;
    }

    fn close(&mut self, text: &str) {
        self.indent -= 1;
        self.line(text);
    }

    fn metal(&self) -> bool {
        self.dialect == Dialect::Metal
    }

    fn value(&self, id: ValueID) -> String {
        match self.constants[id.0 as usize] {
            Some(constant) => self.literal(constant),
            None => format!("v{}", id.0),
        }
    }

    /// Declares what the body refers to.
    fn declarations(&mut self) {
        for (index, parameter) in self.kernel.parameters.iter().enumerate() {
            if let Parameter::Buffer { offset, .. } = parameter {
                if self.metal() {
                    self.line(format!("device uchar* p{index} = *(device uchar* constant*)(args + {offset});"));
                } else {
                    self.line(format!("uchar* p{index} = *(uchar* const*)(args.bytes + {offset});"));
                }
            }
        }
        for (index, local) in self.kernel.locals.iter().enumerate() {
            let name = self.type_name(local.scalar);
            match local.length {
                Some(length) => self.line(format!("{name} l{index}[{length}];")),
                None => self.line(format!("{name} l{index} = 0;")),
            }
        }
        for (index, shared) in self.kernel.shared.iter().enumerate() {
            let space = if self.metal() { "threadgroup" } else { "__shared__" };
            let align = if self.metal() { "" } else { " __attribute__((aligned(16)))" };
            // Memory that nobody wrote to may hold what is no `bool`.
            let held = if shared.scalar == Scalar::Bool { Scalar::U8 } else { shared.scalar };
            let (name, length) = (self.type_name(held), shared.length);
            self.line(format!("{space} {name} s{index}[{length}]{align};"));
        }
        for (index, tile) in self.kernel.tiles.iter().enumerate() {
            let part = match tile.role {
                _ if !self.is_tensor(tile) => "",
                TileUse::A => "::Left",
                TileUse::B => "::Right",
                TileUse::Accumulator => "::Sum",
            };
            self.line(format!("{}{part} t{index};", self.tile_type(tile)));
        }
    }

    fn body(&mut self) {
        let kernel = self.kernel;
        self.block(&kernel.body);
    }
}
