//! What goes into the function and comes out of it.

use super::{CWriter, Dialect};
use crate::ir::*;

impl<'a> CWriter<'a> {
    /// The parameters of every function for Metal: the arguments, and where
    /// textures and samplers are found by number.
    const METAL_TABLES: &'static str = "constant uchar* args [[buffer(0)]], \
        constant MibriTexture* textures [[buffer(1)]], constant MibriSampler* samplers [[buffer(2)]]";

    /// Begins the function, after the types it needs.
    pub(super) fn signature(&mut self) {
        match (self.dialect, self.kernel.stage) {
            (Dialect::HIP, _) => self.hip_kernel(),
            (Dialect::Metal, Stage::Compute) => self.metal_kernel(),
            (Dialect::Metal, Stage::Vertex) => self.metal_vertex(),
            (Dialect::Metal, Stage::Fragment) => self.metal_fragment(),
        }
    }

    fn hip_kernel(&mut self) {
        let (entry, size) = (Self::ENTRY, self.kernel.argument_size);
        let invocations = self.kernel.workgroup.iter().product::<u32>();
        self.line(format!("struct alignas(16) MibriArguments {{ uchar bytes[{size}]; }};"));
        self.open(format!(
            "extern \"C\" __global__ __launch_bounds__({invocations}) void {entry}(MibriArguments args) {{"
        ));
    }

    fn metal_kernel(&mut self) {
        let (entry, tables) = (Self::ENTRY, Self::METAL_TABLES);
        let invocations = self.kernel.workgroup.iter().product::<u32>();
        self.line(format!("[[max_total_threads_per_threadgroup({invocations})]]"));
        self.open(format!(
            "kernel void {entry}({tables}, uint3 local_id [[thread_position_in_threadgroup]], \
             uint3 group_id [[threadgroup_position_in_grid]], uint3 group_count [[threadgroups_per_grid]], \
             uint lane [[thread_index_in_simdgroup]], uint subgroup_size [[threads_per_simdgroup]], \
             uint subgroup_id [[simdgroup_index_in_threadgroup]], \
             uint subgroup_count [[simdgroups_per_threadgroup]]) {{"
        ));
    }

    fn metal_vertex(&mut self) {
        let (entry, tables) = (Self::VERTEX_ENTRY, Self::METAL_TABLES);
        self.varyings();
        self.open(format!(
            "vertex MibriVaryings {entry}({tables}, \
             uint vertex_index [[vertex_id]], uint instance_index [[instance_id]]) {{"
        ));
    }

    fn metal_fragment(&mut self) {
        let (entry, tables) = (Self::FRAGMENT_ENTRY, Self::METAL_TABLES);
        self.varyings();
        self.open("struct MibriColors {");
        for i in 0..self.kernel.interface.colors.len() {
            self.line(format!("float4 c{i} [[color({i})]];"));
        }
        if self.kernel.interface.depth.is_some() {
            self.line("float depth [[depth(any)]];");
        }
        self.close("};");
        let result = if self.has_colors() { "MibriColors" } else { "void" };
        self.open(format!(
            "fragment {result} {entry}(MibriVaryings in [[stage_in]], {tables}, bool front [[front_facing]]) {{"
        ));
    }

    /// Whether a fragment shader gives anything.
    fn has_colors(&self) -> bool {
        !self.kernel.interface.colors.is_empty() || self.kernel.interface.depth.is_some()
    }

    /// The structure that goes from the vertex to the fragment shader: four
    /// numbers at a time, floats apart from the rest.
    fn varyings(&mut self) {
        let floats = self.kernel.interface.varyings.iter().filter(|(_, v)| v.scalar.is_float()).count();
        let others = self.kernel.interface.varyings.len() - floats;
        self.open("struct MibriVaryings {");
        self.line("float4 position [[position, invariant]];");
        for i in 0..floats.div_ceil(4) {
            self.line(format!("float4 f{i} [[user(f{i})]];"));
        }
        for i in 0..others.div_ceil(4) {
            self.line(format!("uint4 u{i} [[user(u{i}), flat]];"));
        }
        self.close("};");
    }

    /// Each varying's variable, type, and member of `MibriVaryings`.
    fn varying_places(&self) -> Vec<(LocalID, Scalar, String)> {
        let (mut floats, mut others) = (0, 0);
        let places = self.kernel.interface.varyings.iter().map(|(id, varying)| {
            let (letter, next) = if varying.scalar.is_float() { ("f", &mut floats) } else { ("u", &mut others) };
            let place = format!("{letter}{}[{}]", *next / 4, *next % 4);
            *next += 1;
            (*id, varying.scalar, place)
        });
        places.collect()
    }

    /// Declares what the body refers to.
    pub(super) fn declarations(&mut self) {
        for (index, parameter) in self.kernel.parameters.iter().enumerate() {
            if let Parameter::Buffer { offset, .. } = parameter {
                self.line(self.dialect.buffer(&format!("p{index}"), *offset));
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
            // Memory that nobody wrote to may hold what is no `bool`.
            let element = if shared.scalar == Scalar::Bool { Scalar::U8 } else { shared.scalar };
            self.line(self.dialect.shared_array(element, &format!("s{index}"), shared.length));
        }
        for (index, tile) in self.kernel.tiles.iter().enumerate() {
            self.line(format!("{} t{index};", self.tile_type(tile)));
        }
    }

    /// Reads what a fragment shader gets.
    pub(super) fn inputs(&mut self) {
        if self.kernel.stage != Stage::Fragment {
            return;
        }
        for (id, scalar, place) in self.varying_places() {
            let value = format!("in.{place}");
            let value = if scalar.is_float() { value } else { self.dialect.bitcast(scalar, &value) };
            self.line(format!("l{} = {value};", id.0));
        }
        if let Some(position) = self.kernel.interface.fragment_position {
            for (id, component) in position.iter().zip(["x", "y", "z", "w"]) {
                self.line(format!("l{} = in.position.{component};", id.0));
            }
        }
        if let Some(id) = self.kernel.interface.front_facing {
            self.line(format!("l{} = front;", id.0));
        }
    }

    /// Returns what a shader gives.
    pub(super) fn outputs(&mut self) {
        match self.kernel.stage {
            Stage::Compute => {}
            Stage::Vertex => self.vertex_outputs(),
            Stage::Fragment if self.has_colors() => self.fragment_outputs(),
            Stage::Fragment => {}
        }
    }

    fn vertex_outputs(&mut self) {
        self.line("MibriVaryings out = {};");
        if let Some(position) = self.kernel.interface.position {
            let [x, y, z, w] = position.map(|id| format!("l{}", id.0));
            self.line(format!("out.position = float4({x}, {y}, {z}, {w});"));
        }
        for (id, scalar, place) in self.varying_places() {
            let value = format!("l{}", id.0);
            let value = if scalar.is_float() { value } else { self.dialect.bitcast(Scalar::U32, &value) };
            self.line(format!("out.{place} = {value};"));
        }
        self.line("return out;");
    }

    fn fragment_outputs(&mut self) {
        self.line("MibriColors out;");
        for (i, color) in self.kernel.interface.colors.iter().enumerate() {
            let [r, g, b, a] = color.map(|id| format!("l{}", id.0));
            self.line(format!("out.c{i} = float4({r}, {g}, {b}, {a});"));
        }
        if let Some(id) = self.kernel.interface.depth {
            self.line(format!("out.depth = l{};", id.0));
        }
        self.line("return out;");
    }
}
