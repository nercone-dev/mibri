//! What goes into the function, and what it declares.

use super::PTXWriter;
use super::memory::Element;
use crate::ir::*;

impl<'a> PTXWriter<'a> {
    /// Begins the module and its function.
    pub(super) fn signature(&mut self, architecture: u32) {
        let (entry, size) = (Self::ENTRY, self.kernel.argument_size);
        let [x, y, z] = self.kernel.workgroup;
        // Later versions allow longer blocks, but fewer drivers know them.
        let version = if size > 4352 { "8.1" } else { "7.0" };
        self.out += &format!(".version {version}\n.target sm_{architecture}\n.address_size 64\n");
        self.out +=
            &format!(".visible .entry {entry}(.param .align 16 .b8 args[{size}])\n.reqntid {x}, {y}, {z}\n{{\n");
    }

    /// Declares what the body refers to.
    pub(super) fn declarations(&mut self) {
        let kernel = self.kernel;
        for (index, shared) in kernel.shared.iter().enumerate() {
            self.line(format!(".shared .align 16 .b8 s{index}[{}];", shared.length * shared.scalar.size()));
        }
        for (index, local) in kernel.locals.iter().enumerate() {
            if let Some(length) = local.length {
                self.line(format!(".local .align 8 .b8 l{index}[{}];", length * local.scalar.size()));
            }
        }
        for class in ["p", "r", "d", "f", "g", "h"] {
            if let Some(count) = self.registers.get(class) {
                self.line(format!(".reg .{} %{class}<{count}>;", Self::class_type(class)));
            }
        }
        for (index, scalar) in kernel.values.iter().enumerate() {
            // Constants are literals and need none.
            if self.constants[index].is_none() {
                self.line(format!(".reg .{} %v{index};", Self::class_type(Self::class(*scalar))));
            }
        }
        for (index, local) in kernel.locals.iter().enumerate() {
            if local.length.is_none() {
                self.line(format!(".reg .{} %l{index};", Self::class_type(Self::class(local.scalar))));
            }
        }
        for (index, tile) in kernel.tiles.iter().enumerate() {
            let ty = if tile.scalar() == Scalar::F32 { "f32" } else { "b32" };
            self.line(format!(".reg .{ty} %t{index}_<{}>;", Self::parts(tile).len()));
        }
    }

    /// Local variables begin as zero.
    pub(super) fn clear_locals(&mut self) {
        for (index, local) in self.kernel.locals.iter().enumerate() {
            match (local.length, local.scalar) {
                (Some(_), _) => {}
                (None, Scalar::Bool) => self.line(format!("setp.ne.u32 %l{index}, 0, 0;")),
                (None, Scalar::F16 | Scalar::F32) => self.line(format!("mov.f32 %l{index}, 0f00000000;")),
                (None, Scalar::F64) => self.line(format!("mov.f64 %l{index}, 0d0000000000000000;")),
                (None, scalar) => self.line(format!("mov.{} %l{index}, 0;", Self::untyped(scalar))),
            }
        }
    }

    /// Loads a scalar of the argument block.
    pub(super) fn argument(&mut self, to: &str, scalar: Scalar, offset: u32) {
        let base = "args".to_owned();
        let element = Element { space: "param", base, offset: Some(offset as u64), guard: String::new() };
        self.load_from(to, scalar, &element);
    }

    pub(super) fn builtin(&mut self, to: &str, builtin: Builtin) {
        let axis = |axis: u8| ["x", "y", "z"][axis as usize];
        let subgroups = self.kernel.workgroup.iter().product::<u32>().div_ceil(Self::LANES);
        match builtin {
            Builtin::LocalID(a) => self.line(format!("mov.u32 {to}, %tid.{};", axis(a))),
            Builtin::GroupID(a) => self.line(format!("mov.u32 {to}, %ctaid.{};", axis(a))),
            Builtin::GroupCount(a) => self.line(format!("mov.u32 {to}, %nctaid.{};", axis(a))),
            Builtin::Lane => {
                let index = self.invocation_index();
                self.line(format!("and.b32 {to}, {index}, {};", Self::LANES - 1));
            }
            Builtin::SubgroupSize => self.line(format!("mov.u32 {to}, {};", Self::LANES)),
            Builtin::SubgroupID => {
                let index = self.invocation_index();
                self.line(format!("shr.u32 {to}, {index}, {};", Self::LANES.trailing_zeros()));
            }
            Builtin::SubgroupCount => self.line(format!("mov.u32 {to}, {subgroups};")),
            Builtin::GroupsInRow => self.line(format!("mov.u32 {to}, 1;")),
            Builtin::VertexIndex | Builtin::InstanceIndex => {
                unreachable!("vertex shaders are parts of kernels for this target")
            }
        }
    }

    /// The index of the invocation in its workgroup.
    pub(super) fn invocation_index(&mut self) -> String {
        let [width, height, depth] = self.kernel.workgroup;
        let index = self.register("r");
        self.line(format!("mov.u32 {index}, %tid.x;"));
        for (axis, size, below) in [("y", height, width), ("z", depth, width * height)] {
            if size > 1 {
                let at = self.register("r");
                self.line(format!("mov.u32 {at}, %tid.{axis};"));
                self.line(format!("mad.lo.u32 {index}, {at}, {below}, {index};"));
            }
        }
        index
    }
}
